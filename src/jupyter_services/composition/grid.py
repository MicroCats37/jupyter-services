"""Grid: compone un mosaico de varias vistas del mismo fotograma.

Todas las celdas comparten ``stream_epoch``, ``frame_id`` y ``config_version``.
Si falta una etapa, su celda queda marcada como "sin datos": nunca se rellena
con la máscara del frame anterior.

Cada celda del layout lleva el rectángulo de contenido y el recorte de origen,
de modo que el reproductor pueda invertir la transformación al dibujar una ROI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CellLayout:
    """La geometría de una celda dentro del mosaico."""

    view: str
    source_xywh: tuple[int, int, int, int]
    content_xywh: tuple[int, int, int, int]
    available: bool = True


@dataclass(frozen=True)
class Mosaic:
    """El mosaico compuesto y su mapa de celdas."""

    image: Any
    rows: int
    cols: int
    size: tuple[int, int]
    cells: list[CellLayout] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def layout(self) -> dict:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "size": [self.size[0], self.size[1]],
            "cells": [
                {
                    "view": cell.view,
                    "source_xywh": list(cell.source_xywh),
                    "content_xywh": list(cell.content_xywh),
                    "available": cell.available,
                }
                for cell in self.cells
            ],
        }


def _is_torch(value: Any) -> bool:
    return hasattr(value, "detach") and hasattr(value, "shape")


def _to_chw_float(value: Any) -> tuple[Any, bool]:
    """Lleva la vista a CHW float en [0,1]. Devuelve (tensor, es_torch)."""

    if _is_torch(value):
        tensor = value
        if tensor.dim() == 4 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if tensor.dim() == 2:  # HW -> 1HW
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 3:
            raise ValueError(f"vista con forma ambigua: {tuple(tensor.shape)}")
        return tensor, True

    array = np.asarray(value)
    if array.ndim == 2:  # HW -> 1HW
        array = array[None, :, :]
    if array.ndim == 3 and array.shape[0] not in (1, 3) and array.shape[-1] in (1, 3):
        array = np.transpose(array, (2, 0, 1))  # HWC -> CHW
    if array.ndim != 3:
        raise ValueError(f"vista con forma ambigua: {array.shape}")
    if array.dtype != np.float32:
        array = array.astype(np.float32)
        if array.max() > 1.0:
            array = array / 255.0
    return array, False


def _resize(view: Any, size: tuple[int, int], *, nearest: bool) -> Any:
    """Escala la vista a ``size`` (ancho, alto) manteniendo la relación de aspecto.

    ``nearest`` para máscaras binarias, bilineal para imágenes. Se añaden bandas
    para conservar la relación de aspecto.
    """

    width, height = size

    if _is_torch(view):
        import torch
        import torch.nn.functional as F

        channels, source_h, source_w = view.shape
        scale = min(width / source_w, height / source_h)
        target_w = max(1, int(round(source_w * scale)))
        target_h = max(1, int(round(source_h * scale)))
        resized = F.interpolate(
            view.unsqueeze(0),
            size=(target_h, target_w),
            mode="nearest" if nearest else "bilinear",
            align_corners=False if nearest else None,
        )[0]
        canvas = torch.zeros((channels, height, width), dtype=resized.dtype)
        top = (height - target_h) // 2
        left = (width - target_w) // 2
        canvas[:, top : top + target_h, left : left + target_w] = resized
        return canvas

    array = view
    channels, source_h, source_w = array.shape
    scale = min(width / source_w, height / source_h)
    target_w = max(1, int(round(source_w * scale)))
    target_h = max(1, int(round(source_h * scale)))

    from PIL import Image

    resample = Image.NEAREST if nearest else Image.BILINEAR
    kept = min(channels, 3)

    # Se escala canal por canal en modo "F" para preservar la precisión float.
    out_channels = []
    for channel in range(kept):
        pil = Image.fromarray(array[channel], mode="F").resize(
            (target_w, target_h), resample
        )
        out_channels.append(np.asarray(pil, dtype=np.float32))
    resized = np.stack(out_channels, axis=0)

    canvas = np.zeros((kept, height, width), dtype=np.float32)
    top = (height - target_h) // 2
    left = (width - target_w) // 2
    canvas[:, top : top + target_h, left : left + target_w] = resized
    return canvas


def _to_rgb(view: Any) -> Any:
    """Lleva la vista a tres canales (las máscaras se repiten)."""

    if view.shape[0] == 3:
        return view
    if view.shape[0] == 1:
        if _is_torch(view):
            return view.repeat(3, 1, 1)
        return np.repeat(view, 3, axis=0)
    # más de tres canales: se toman los tres primeros
    return view[:3]


class Grid:
    """Compone un mosaico de ``rows`` × ``cols`` celdas del mismo fotograma."""

    def __init__(
        self,
        rows: int,
        cols: int,
        tile_size: tuple[int, int] = (384, 216),
    ) -> None:
        if rows <= 0 or cols <= 0:
            raise ValueError("rows y cols deben ser positivos")
        self.rows = rows
        self.cols = cols
        self.tile_size = (int(tile_size[0]), int(tile_size[1]))

    def compose(
        self,
        views: Sequence[Any] | dict[str, Any],
        *,
        names: Sequence[str] | None = None,
        meta: dict | None = None,
    ) -> Mosaic:
        """Compone el mosaico a partir de las vistas en orden de celda.

        ``views`` puede ser una lista (en orden fila × columna) o un dict
        nombre → vista. Las etapas ausentes quedan como "sin datos".
        """

        if isinstance(views, dict):
            keys = list(views.keys())
            ordered = [views[key] for key in keys]
            labels = list(names) if names else keys
        else:
            ordered = list(views)
            labels = list(names) if names else [f"view_{i}" for i in range(len(ordered))]

        capacity = self.rows * self.cols
        tile_w, tile_h = self.tile_size

        # Primera pasada: convertir y saber si alguna vista es de torch.
        converted: list[Any] = []
        masks: list[bool] = []
        uses_torch = False
        for view in ordered:
            if view is None:
                converted.append(None)
                masks.append(False)
                continue
            is_mask = bool(getattr(view, "dtype", None) == bool)
            chw, is_torch = _to_chw_float(view)
            converted.append(chw)
            masks.append(is_mask)
            uses_torch = uses_torch or is_torch

        def empty_tile() -> Any:
            if uses_torch:
                import torch

                return torch.zeros((3, tile_h, tile_w), dtype=torch.float32)
            return np.zeros((3, tile_h, tile_w), dtype=np.float32)

        cells: list[CellLayout] = []
        tiles: list[Any] = []

        for index in range(capacity):
            row, col = divmod(index, self.cols)
            content = (col * tile_w, row * tile_h, tile_w, tile_h)
            label = labels[index] if index < len(labels) else f"view_{index}"

            chw = converted[index] if index < len(converted) else None
            if chw is None:
                # "sin datos": celda vacía, nunca la máscara del frame anterior.
                tiles.append(empty_tile())
                cells.append(
                    CellLayout(
                        view=label,
                        source_xywh=(0, 0, 0, 0),
                        content_xywh=content,
                        available=False,
                    )
                )
                continue

            source_h, source_w = int(chw.shape[1]), int(chw.shape[2])
            resized = _resize(chw, self.tile_size, nearest=masks[index])
            tiles.append(_to_rgb(resized))
            cells.append(
                CellLayout(
                    view=label,
                    source_xywh=(0, 0, source_w, source_h),
                    content_xywh=content,
                    available=True,
                )
            )

        if uses_torch:
            import torch

            rows = [
                torch.cat(tiles[r * self.cols : (r + 1) * self.cols], dim=-1)
                for r in range(self.rows)
            ]
            image = torch.cat(rows, dim=-2)
        else:
            image = np.concatenate(
                [
                    np.concatenate(tiles[r * self.cols : (r + 1) * self.cols], axis=-1)
                    for r in range(self.rows)
                ],
                axis=-2,
            )

        return Mosaic(
            image=image,
            rows=self.rows,
            cols=self.cols,
            size=(self.cols * tile_w, self.rows * tile_h),
            cells=cells,
            meta=dict(meta or {}),
        )
