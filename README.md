# jupyter-services

Native JupyterLab components for inspecting and validating computer-vision
pipelines on NVIDIA Jetson systems.

The project is intentionally independent from the production pantograph worker.
Its core can display NumPy images without opening RTSP connections or initializing
CUDA. PyTorch, Kornia, GStreamer, and JupyterLab are optional integrations.

> **Status:** Work in progress. The reusable player, grid compositor, and initial
> pantograph geometry experiment are present. RTSP sources, runtime orchestration,
> and the Jetson `systemd` deployment are not implemented yet.

## Current capabilities

- AnyWidget image player with binary JPEG or PNG frame updates.
- NumPy or PyTorch grid compositor with letterboxing.
- Explicit unavailable cells instead of reusing stale frame data.
- Experimental A/B/C/P pantograph geometry and configurable 120/80 cm rule.
- Pure CPU tests that require no camera, CUDA device, or Jetson connection.

## Development

Python 3.10 or newer is required.

```bash
python -m venv .venv
python -m pip install -e ".[test]"
python -m pytest -q
```

Optional integrations can be installed independently:

```bash
python -m pip install -e ".[notebook]"
python -m pip install -e ".[torch]"
python -m pip install -e ".[gstreamer]"
```

## Grid example

```python
import numpy as np

from jupyter_services import Grid, Player

views = [np.random.rand(360, 640).astype(np.float32) for _ in range(4)]
mosaic = Grid(rows=2, cols=2).compose(views)

player = Player().display()
player.update(mosaic.image, layout=mosaic.layout)
```

## Jetson deployment

The intended target is an NVIDIA Jetson AGX Orin running the service natively,
without Docker. Deployment files and `systemd` units will be added only after the
runtime, RTSP source, and device-specific dependencies have been validated.

Do not place camera URLs, passwords, tokens, or other credentials in this
repository. Device configuration must be supplied through ignored environment
files or host-level service configuration.
