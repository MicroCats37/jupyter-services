"""Player: muestra una imagen en un Canvas dentro de Jupyter.

El frame viaja como mensaje binario transitorio por el canal interno del widget
(no base64, no dentro del ``.ipynb``). El estado ligero (meta, layout, codec) sí
se sincroniza como traitlets.

Importar este módulo no inicializa CUDA ni abre conexiones: sólo necesita NumPy,
AnyWidget y Pillow.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import anywidget
import numpy as np
import traitlets
from PIL import Image


def to_rgb_uint8(image: Any) -> np.ndarray:
    """Lleva la imagen a RGB uint8 HWC.

    Acepta tensor de torch (CHW o ``[1, C, H, W]``), NumPy RGB uint8 HWC, gris
    HW y flotantes en ``[0, 1]``. Rechaza formatos ambiguos con un error claro.
    """

    array = image
    if hasattr(array, "detach"):  # tensor de torch
        array = array.detach().to("cpu").numpy()

    array = np.asarray(array)

    if array.ndim == 4 and array.shape[0] == 1:  # [1, C, H, W] -> [C, H, W]
        array = array[0]

    if (
        array.ndim == 3
        and array.shape[0] in (1, 3)
        and array.shape[-1] not in (1, 3)
    ):
        array = np.transpose(array, (1, 2, 0))  # CHW -> HWC

    if array.ndim == 2:  # gris HW -> RGB
        array = np.stack([array] * 3, axis=-1)

    if array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)

    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            f"formato de imagen ambiguo: {array.shape}. Se espera RGB uint8 HWC, "
            "gris HW o tensor CHW/[1, C, H, W]."
        )

    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating):
            array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        else:
            array = array.astype(np.uint8)

    return array


def encode(image: np.ndarray, codec: str = "jpeg", quality: int = 80) -> bytes:
    """Codifica la imagen a JPEG (previsualización) o PNG (sin pérdidas)."""

    pil = Image.fromarray(image, mode="RGB")
    buffer = io.BytesIO()

    if codec == "png":
        pil.save(buffer, format="PNG")
    else:
        pil.save(buffer, format="JPEG", quality=int(quality))

    return buffer.getvalue()


_ASSET_DIR = Path(__file__).resolve().parent


class Player(anywidget.AnyWidget):
    """Un visor de imágenes dentro del notebook.

    ``display()`` lo muestra una vez; ``update()`` reenvía el frame sin
    regenerar la salida de la celda; ``close()`` libera el widget sin detener
    otras salidas. Las llamadas repetidas a ``close()`` son seguras.
    """

    _esm = _ASSET_DIR / "player.js"
    _css = _ASSET_DIR / "player.css"

    meta = traitlets.Dict(default_value={}).tag(sync=True)
    layout = traitlets.Dict(default_value={}).tag(sync=True)
    codec = traitlets.Unicode("jpeg").tag(sync=True)
    quality = traitlets.Int(80).tag(sync=True)

    overlays = traitlets.List(default_value=[]).tag(sync=True)
    selectable = traitlets.Bool(False).tag(sync=True)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._closed = False
        self._last_message: dict | None = None
        self._last_payload: bytes | None = None
        self._selection_callbacks: list[Any] = []
        self.on_msg(self._handle_custom_message)

    def set_overlays(self, overlays: list[dict[str, Any]]) -> "Player":
        """Reemplaza los rectángulos dibujados sobre el frame.

        Cada rectángulo es un ``dict`` con ``x1``, ``y1``, ``x2``, ``y2`` en
        coordenadas de la imagen origen, más ``color``, ``label`` y
        ``selected`` opcionales.
        """

        if self._closed:
            return self
        self.overlays = [dict(item) for item in overlays]
        return self

    def on_selection(self, callback: Any) -> "Player":
        """Registra un callback ``callback(rect)`` para arrastres del puntero.

        ``rect`` es ``[x1, y1, x2, y2]`` en coordenadas de la imagen origen,
        ya normalizado y recortado a los límites del frame.
        """

        if callback not in self._selection_callbacks:
            self._selection_callbacks.append(callback)
        return self

    @property
    def closed(self) -> bool:
        return self._closed

    def display(self) -> "Player":
        from IPython.display import display

        display(self)
        return self

    def update(
        self,
        image: Any,
        *,
        meta: dict | None = None,
        layout: dict | None = None,
        codec: str | None = None,
        quality: int | None = None,
    ) -> "Player":
        """Reenvía un frame al visor sin regenerar la salida de la celda."""

        if self._closed:
            return self

        if meta is not None:
            self.meta = dict(meta)
        if layout is not None:
            self.layout = dict(layout)
        if codec is not None:
            self.codec = codec
        if quality is not None:
            self.quality = int(quality)

        rgb = to_rgb_uint8(image)
        payload = encode(rgb, self.codec, self.quality)

        self._last_message = {
            "kind": "frame",
            "codec": self.codec,
            "meta": self.meta,
            "layout": self.layout,
            "size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "overlays": self.overlays,
            "selectable": self.selectable,
        }
        self._last_payload = payload
        self._send_last_frame()
        return self

    def _handle_custom_message(
        self, _widget: Any, content: dict, _buffers: list[bytes]
    ) -> None:
        if content.get("kind") == "ready":
            self._send_last_frame()
            return

        if content.get("kind") != "selection":
            return

        rect = content.get("rect")
        if not isinstance(rect, (list, tuple)) or len(rect) != 4:
            return
        try:
            normalized = [int(round(float(value))) for value in rect]
        except (TypeError, ValueError):
            return

        for callback in list(self._selection_callbacks):
            callback(normalized)

    def _send_last_frame(self) -> None:
        if self._closed or self._last_message is None or self._last_payload is None:
            return
        self.send(self._last_message, buffers=[self._last_payload])

    def close(self) -> None:
        """Libera el widget. No detiene otras salidas."""

        if self._closed:
            return
        self._closed = True
        self.send({"kind": "close"})
        self._last_message = None
        self._last_payload = None
        self._selection_callbacks.clear()
