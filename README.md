# jupyter-services

Native JupyterLab components for inspecting and validating computer-vision
pipelines on NVIDIA Jetson systems.

The project is intentionally independent from the production pantograph worker.
Its core can display NumPy images without opening RTSP connections or initializing
CUDA. PyTorch, Kornia, GStreamer, and JupyterLab are optional integrations.

> **Status:** Work in progress. V0/V1 references and validation-ready V2/V3
> multiprofile experiments are present. The detectors are not yet validated on
> annotated real footage; physical calibration and production integration remain
> future work.

## Current capabilities

- AnyWidget image player with binary JPEG or PNG frame updates.
- Indexed OpenCV local-file source with deterministic seeks and bounded memory.
- NumPy or PyTorch grid compositor with letterboxing.
- Explicit unavailable cells instead of reusing stale frame data.
- Experimental A/B/C/P pantograph geometry and configurable 120/80 cm rule.
- One-frame directional Torch/Kornia detector with named intermediate views,
  bounded batched line scoring, explicit indeterminate states, and an optional
  read-only adapter for comparison with the production detector.
- Stateful V2 paired-bar and V3 Gaussian-prior experiments with eight-column gap
  coverage, grouped two-edge profiles, independent IDs and intersections,
  reset/snapshot/restore, JSON-safe diagnostics, and no production side effects.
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

## Local video example

```python
from jupyter_services import LocalVideoSource

with LocalVideoSource("/path/to/clip.mp4") as source:
    frame = source.read(0)
    print(source.info.to_dict(), frame.to_dict())
```

Frames are RGB `uint8` arrays in CHW layout, ready for the experimental
`compare_frame` pipeline. Sequential reads decode forward; indexed reads seek
without loading the complete video into memory.

## Jetson deployment

The target is an NVIDIA Jetson AGX Orin running Ubuntu/JetPack. JupyterLab runs
natively in a dedicated virtual environment as a lingering user service; Docker,
root access, and the unrelated `jupyterlab.service` are not used.

Run these commands as the `jetson` user on the AGX:

```bash
mkdir -p "$HOME/services"
git clone https://github.com/MicroCats37/jupyter-services.git \
  "$HOME/services/jupyter-services"
cd "$HOME/services/jupyter-services"
./deployment/install-user-service.sh
```

The installer creates:

- Repository: `$HOME/services/jupyter-services`
- Virtual environment: `$HOME/.venvs/jupyter-services`
- Notebook root: `$HOME/jupyter-workspace`
- Service environment: `$HOME/.config/jupyter-services/environment` (mode `600`)
- User unit: `$HOME/.config/systemd/user/jupyter-services.service`

The defaults are the Tailscale address `100.105.57.2`, port `8890`, and
`$HOME/jupyter-workspace`. To override them, pass all desired values whenever the
installer is rerun:

```bash
JUPYTER_SERVICES_BIND=100.105.57.2 \
JUPYTER_SERVICES_PORT=8890 \
JUPYTER_SERVICES_ROOT="$HOME/jupyter-workspace" \
./deployment/install-user-service.sh
```

Only IPv4 addresses in Tailscale's `100.64.0.0/10` range are accepted. Wildcard,
loopback, and LAN binds are rejected. Ports `8888` and `8892` are already in use
on the target and must not be selected.

Check the installed service without `sudo`:

```bash
systemctl --user status jupyter-services.service
journalctl --user -u jupyter-services.service -n 100 --no-pager
systemctl --user is-enabled jupyter-services.service
```

From a device connected to the same tailnet, open:

```text
http://100.105.57.2:8890/lab
```

For an explicit source update, update the clone first and then rerun the
installer. The installer intentionally does not run Git commands:

```bash
cd "$HOME/services/jupyter-services"
git pull --ff-only
./deployment/install-user-service.sh
```

### Deployment security

- Authentication is intentionally disabled for this fixed edge workspace. Anyone
  on the same tailnet who can reach the port can execute code as the `jetson` user.
- Jupyter binds only to the configured Tailscale IPv4 address and uses no port
  fallback. The service is not exposed on `0.0.0.0`.
- Jupyter's origin and XSRF checks remain enabled. Remote Host headers are allowed
  because direct access uses a non-loopback Tailscale IP.
- The URL uses HTTP because Tailscale encrypts traffic between tailnet devices.
  Do not expose this listener to the public internet or a non-Tailscale network.
- A Jupyter session permits arbitrary code execution as the `jetson` user. Keep
  tailnet membership restricted and notebook contents trusted.

Do not place camera URLs, passwords, tokens, or other credentials in this
repository. Device configuration belongs in the generated host environment file.
