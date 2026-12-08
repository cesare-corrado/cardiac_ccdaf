"""The electrogram panel never shows a map that is no longer loaded.

Regression: File -> Close, and importing a map without electrograms after
one with them, left the previous map's traces in the panel.
"""
import numpy as np
import pytest
import pyvista as pv
import scipy.io as sio
from PyQt5 import QtWidgets

from ccdaf.io.openep_functions import load_openep_case
from test_openep_io import _userdata


@pytest.fixture(scope="module")
def win():
    from ccdaf.app.ccdaf import CCDAF
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # Another test module sets pv.OFF_SCREEN for the whole session; the
    # window's Qt plotter needs an interactor, so not while it exists.
    off_screen, pv.OFF_SCREEN = pv.OFF_SCREEN, False
    w = CCDAF()
    w._confirm_discard = lambda *_a: True
    yield w
    w.close()
    pv.OFF_SCREEN = off_screen


@pytest.fixture
def case(tmp_path):
    path = tmp_path / "case.mat"
    sio.savemat(path, {"userdata": _userdata(np.random.default_rng(0))})
    return str(path)


def _with_egm(win, case):
    win._adopt_eam(load_openep_case(case))
    win._on_egm_available()
    assert win.egm_panel._egm is not None and win.act_egm_view.isEnabled()


def test_close_empties_the_panel(win, case):
    _with_egm(win, case)
    win._action_close()
    assert win.egm_panel._egm is None
    assert not win.act_egm_view.isEnabled()
    assert win._eam_data is None


def test_map_without_egm_empties_the_panel(win, case):
    _with_egm(win, case)
    win._adopt_eam(load_openep_case(case, with_egm=False))
    assert win.egm_panel._egm is None
    assert not win.act_egm_view.isEnabled()
    assert win._eam_data is not None
