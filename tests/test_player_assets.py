import pytest
import numpy as np

pytest.importorskip("anywidget")

from jupyter_services import Player


def test_player_assets_resolve_from_the_installed_package():
    assert isinstance(Player._esm, str) and Player._esm.strip()
    assert isinstance(Player._css, str) and Player._css.strip()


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
