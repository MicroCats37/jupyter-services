"""Jupyter Server configuration for the native Jetson user service."""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path
import posixpath
from typing import Mapping


DEFAULT_BIND = "100.105.57.2"
DEFAULT_PORT = 8890
TAILSCALE_IPV4_NETWORK = ipaddress.ip_network("100.64.0.0/10")


@dataclass(frozen=True)
class Settings:
    bind: str
    port: int
    root: str
    token: str


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Read and validate service settings without importing Jupyter packages."""
    env = os.environ if environ is None else environ

    bind_value = env.get("JUPYTER_SERVICES_BIND", DEFAULT_BIND).strip()
    try:
        bind_address = ipaddress.ip_address(bind_value)
    except ValueError as exc:
        raise RuntimeError("JUPYTER_SERVICES_BIND must be an IPv4 address") from exc
    if not isinstance(bind_address, ipaddress.IPv4Address):
        raise RuntimeError("JUPYTER_SERVICES_BIND must be an IPv4 address")
    if bind_address not in TAILSCALE_IPV4_NETWORK:
        raise RuntimeError("JUPYTER_SERVICES_BIND must be a Tailscale IPv4 address")

    port_value = env.get("JUPYTER_SERVICES_PORT", str(DEFAULT_PORT)).strip()
    try:
        port = int(port_value)
    except ValueError as exc:
        raise RuntimeError("JUPYTER_SERVICES_PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise RuntimeError("JUPYTER_SERVICES_PORT must be between 1 and 65535")

    default_root = Path.home() / "jupyter-workspace"
    root = os.path.expanduser(env.get("JUPYTER_SERVICES_ROOT", str(default_root)))
    if not posixpath.isabs(root):
        raise RuntimeError("JUPYTER_SERVICES_ROOT must be an absolute path")

    token = env.get("JUPYTER_SERVICES_TOKEN", "").strip()
    if not token:
        raise RuntimeError("JUPYTER_SERVICES_TOKEN is required")
    if any(character.isspace() for character in token):
        raise RuntimeError("JUPYTER_SERVICES_TOKEN must not contain whitespace")

    return Settings(
        bind=str(bind_address),
        port=port,
        root=root,
        token=token,
    )


def configure(config, environ: Mapping[str, str] | None = None) -> Settings:
    """Apply validated settings to a traitlets config object."""
    settings = load_settings(environ)

    config.ServerApp.ip = settings.bind
    config.ServerApp.port = settings.port
    config.ServerApp.root_dir = settings.root
    config.ServerApp.open_browser = False
    config.ServerApp.port_retries = 0
    config.ServerApp.log_level = "WARNING"
    config.ServerApp.allow_remote_access = True
    config.ServerApp.allow_unauthenticated_access = False
    config.IdentityProvider.token = settings.token
    return settings


# Jupyter injects get_config when it executes a Python configuration file.
if "get_config" in globals():
    configure(get_config())
