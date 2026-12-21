from pathlib import Path

import pytest

pytest.importorskip("anywidget")

from jupyter_services import Player


def test_player_assets_resolve_from_the_installed_package():
    assert Path(Player._esm.path).is_file()
    assert Path(Player._css.path).is_file()
