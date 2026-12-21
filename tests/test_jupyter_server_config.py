from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest


CONFIG_PATH = (
    Path(__file__).parents[1] / "deployment" / "jupyter_server_config.py"
)
CONFIG_MODULE = runpy.run_path(str(CONFIG_PATH))
configure = CONFIG_MODULE["configure"]
load_settings = CONFIG_MODULE["load_settings"]


def environment(**overrides):
    values = {
        "JUPYTER_SERVICES_BIND": "100.105.57.2",
        "JUPYTER_SERVICES_PORT": "8890",
        "JUPYTER_SERVICES_ROOT": "/home/jetson/jupyter-workspace",
        "JUPYTER_SERVICES_TOKEN": "a" * 64,
    }
    values.update(overrides)
    return values


def test_configure_applies_secure_server_settings():
    config = SimpleNamespace(
        ServerApp=SimpleNamespace(),
        IdentityProvider=SimpleNamespace(),
    )

    settings = configure(config, environment())

    assert settings.bind == "100.105.57.2"
    assert config.ServerApp.ip == "100.105.57.2"
    assert config.ServerApp.port == 8890
    assert config.ServerApp.root_dir == "/home/jetson/jupyter-workspace"
    assert config.ServerApp.open_browser is False
    assert config.ServerApp.port_retries == 0
    assert config.ServerApp.log_level == "WARNING"
    assert config.ServerApp.allow_remote_access is True
    assert config.ServerApp.allow_unauthenticated_access is False
    assert config.IdentityProvider.token == "a" * 64
    assert not hasattr(config.ServerApp, "disable_check_xsrf")
    assert not hasattr(config.ServerApp, "allow_origin")


def test_token_is_required():
    with pytest.raises(RuntimeError, match="TOKEN is required"):
        load_settings(environment(JUPYTER_SERVICES_TOKEN=""))


@pytest.mark.parametrize(
    "bind",
    ["0.0.0.0", "127.0.0.1", "192.168.1.20", "not-an-address", "::"],
)
def test_bind_must_be_a_tailscale_ipv4_address(bind):
    with pytest.raises(RuntimeError, match="Tailscale IPv4|IPv4 address"):
        load_settings(environment(JUPYTER_SERVICES_BIND=bind))


@pytest.mark.parametrize("port", ["0", "65536", "not-a-port"])
def test_port_must_be_valid(port):
    with pytest.raises(RuntimeError, match="PORT"):
        load_settings(environment(JUPYTER_SERVICES_PORT=port))


def test_root_must_be_absolute():
    with pytest.raises(RuntimeError, match="ROOT must be an absolute path"):
        load_settings(environment(JUPYTER_SERVICES_ROOT="relative/path"))
