import pytest
import numpy as np

pytest.importorskip("anywidget")

from jupyter_services import Player


def _asset_source(asset):
    """AnyWidget exposes assets as a path string or as a FileContents wrapper."""

    text = str(asset)
    assert text.strip()
    return text


def test_player_assets_resolve_from_the_installed_package():
    assert _asset_source(Player._esm).strip()
    assert _asset_source(Player._css).strip()


def test_player_resends_latest_frame_when_frontend_becomes_ready(monkeypatch):
    player = Player()
    sent = []
    monkeypatch.setattr(
        player,
        "send",
        lambda content, buffers=None: sent.append((content, buffers)),
    )

    player.update(np.zeros((2, 3, 3), dtype=np.uint8))
    player._handle_custom_message(player, {"kind": "ready"}, [])

    assert [item[0]["kind"] for item in sent] == ["frame", "frame"]
    assert sent[0][1][0] == sent[1][1][0]


def test_overlays_and_selection_are_forwarded_to_the_frontend(monkeypatch):
    player = Player()
    sent = []
    monkeypatch.setattr(
        player,
        "send",
        lambda content, buffers=None: sent.append((content, buffers)),
    )

    player.set_overlays(
        [{"x1": 1, "y1": 2, "x2": 30, "y2": 40, "color": "#fff", "selected": True}]
    )
    player.selectable = True
    player.update(np.zeros((2, 3, 3), dtype=np.uint8))

    assert sent[-1][0]["overlays"] == [
        {"x1": 1, "y1": 2, "x2": 30, "y2": 40, "color": "#fff", "selected": True}
    ]
    assert sent[-1][0]["selectable"] is True


def test_frontend_selection_reaches_registered_callbacks():
    player = Player()
    received = []
    player.on_selection(received.append)

    player._handle_custom_message(player, {"kind": "selection", "rect": [3, 4, 30, 40]}, [])
    player._handle_custom_message(player, {"kind": "selection", "rect": [1, 2]}, [])
    player._handle_custom_message(player, {"kind": "selection", "rect": "nope"}, [])

    assert received == [[3, 4, 30, 40]]


def test_selection_callbacks_are_dropped_on_close():
    player = Player()
    received = []
    player.on_selection(received.append)

    player.close()
    player._handle_custom_message(player, {"kind": "selection", "rect": [3, 4, 30, 40]}, [])

    assert received == []


def test_player_assets_support_pointer_selection():
    source = _asset_source(Player._esm)

    assert "pointerdown" in source
    assert "getBoundingClientRect" in source
    assert 'kind: "selection"' in source
    assert 'change:selectable' in source
