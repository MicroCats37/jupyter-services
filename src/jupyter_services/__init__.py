"""jupyter-services: reproductor modular dentro de JupyterLab.

El núcleo (Player, Grid, Overlay, controles) sólo necesita NumPy y AnyWidget:
importar este paquete no inicializa CUDA ni abre conexiones. PyTorch, Kornia y
GStreamer viven en adaptadores opcionales.

Las exportaciones del paquete son **perezosas** (PEP 562): importar un
submódulo (por ejemplo ``jupyter_services.composition``) no arrastra las
dependencias de los widgets.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "Player",
    "Grid",
    "Mosaic",
    "LocalVideoSource",
    "VideoFrame",
    "VideoInfo",
    "Slider",
    "Playback",
    "Runner",
]

_LAZY: dict[str, tuple[str, str]] = {
    "Player": ("jupyter_services.widgets", "Player"),
    "Grid": ("jupyter_services.composition", "Grid"),
    "Mosaic": ("jupyter_services.composition", "Mosaic"),
    "LocalVideoSource": ("jupyter_services.sources", "LocalVideoSource"),
    "VideoFrame": ("jupyter_services.sources", "VideoFrame"),
    "VideoInfo": ("jupyter_services.sources", "VideoInfo"),
    "Slider": ("jupyter_services.controls", "Slider"),
    "Playback": ("jupyter_services.runtime", "Playback"),
    "Runner": ("jupyter_services.runtime", "Runner"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute = target
    import importlib

    return getattr(importlib.import_module(module_name), attribute)


def __dir__() -> list[str]:
    return sorted(__all__)
