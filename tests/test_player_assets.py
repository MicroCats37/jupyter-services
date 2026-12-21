import pytest

pytest.importorskip("anywidget")

from jupyter_services import Player


def test_player_assets_resolve_from_the_installed_package():
    assert isinstance(Player._esm, str) and Player._esm.strip()
    assert isinstance(Player._css, str) and Player._css.strip()
