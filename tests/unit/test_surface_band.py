"""
test_surface_band.py
====================
Bachmann's bundle on a left atrium given as a surface alone: the band
starts at a fixed UAC point (or a picked node), runs to the LAA's ring, and
its fibres follow it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pytest
import pyvista as pv

from ccdaf.core import atrial_labels as al
from ccdaf.core import carp_export as ce
from ccdaf.core.uac import surface_band as sb

LAA = al.LA.regions["LAA"]


@pytest.fixture(scope="module")
def qapp():
    from PyQt5 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def _strip(laa=True):
    """A flat 60 x 20 mm strip: the body, and the LAA beyond x = 50. α runs
    along x and β along y, so the default entry is at (8.4, 13) mm."""
    mesh = pv.Plane(center=(30, 10, 0), i_size=60, j_size=20,
                    i_resolution=60, j_resolution=20).triangulate()
    x = mesh.cell_centers().points[:, 0]
    tags = np.full(mesh.n_cells, al.LA.body)
    if laa:
        tags[x > 50] = LAA
    mesh.cell_data["elemTag"] = tags
    mesh.point_data["uac_alpha"] = mesh.points[:, 0] / 60
    mesh.point_data["uac_beta"] = mesh.points[:, 1] / 20
    return mesh


def test_the_band_runs_from_the_entry_to_the_laa():
    mesh = _strip()
    r = sb.la_band(mesh)
    P = mesh.points[r.path]
    assert np.allclose(P[0, :2], (8, 13), atol=1.0)          # the default entry
    assert P[-1, 0] == pytest.approx(50.0)                    # the LAA's ring
    c = mesh.cell_centers().points[r.band]
    assert np.abs(c[:, 1] - 13).max() <= 4.3 + 1e-9           # half of 8.6 mm
    assert c[:, 0].min() > 3 and c[:, 0].max() < 55
    # fibres along the path (x), unit, in the plane
    f = r.fibre[r.band]
    assert np.allclose(np.linalg.norm(f, axis=1), 1.0)
    assert np.median(np.abs(f[:, 0])) > 0.99 and np.allclose(f[:, 2], 0.0)
    assert np.isnan(r.fibre[~r.band]).all()
    assert "from where it enters the LA (α 0.14, β 0.65)" in r.notes[0]


def test_a_picked_entry_moves_the_band():
    mesh = _strip()
    start = sb.node_at(mesh, (10.0, 3.0, 0.0))
    r = sb.la_band(mesh, start=start)
    assert r.path[0] == start
    assert np.abs(mesh.cell_centers().points[r.band][:, 1] - 3).max() <= 4.3 + 1e-9
    assert "(picked)" in r.notes[0]


def test_the_band_is_written_where_the_export_reads_it():
    mesh = _strip()
    sb.write(mesh, sb.la_band(mesh))
    assert (sb.BUNDLE, sb.BUNDLE_FIBRE) == ce.BUNDLE_FIELDS
    assert mesh.cell_data[sb.BUNDLE].dtype == np.int32 and mesh.cell_data[sb.BUNDLE].any()


@pytest.mark.parametrize("change, message", [
    (lambda m: m.point_data.remove("uac_alpha"), "compute UAC"),
    (lambda m: m.cell_data.__setitem__("elemTag", np.full(m.n_cells, al.LA.body)), "tag the LAA"),
    (lambda m: m.cell_data.__setitem__("elemTag", np.full(m.n_cells, al.RA.regions["SVC"])),
     "left atrium"),
])
def test_what_the_band_needs(change, message):
    mesh = _strip()
    change(mesh)
    ok, why = sb.availability(mesh)
    assert not ok and message in why
    with pytest.raises(ValueError):
        sb.la_band(mesh)


def test_the_window_picks_and_goes_back(qapp):
    from ccdaf.gui.bundle_dialog import BundleDialog
    mesh = _strip()
    dlg = BundleDialog(mesh)
    marks, draws = [], []
    dlg.entry_changed.connect(marks.append)
    dlg.draw_requested.connect(draws.append)
    auto = dlg.entry()
    assert auto == sb.entry_node(mesh) and not dlg.picked()
    dlg.set_entry_at((40.0, 2.0, 0.0))
    assert dlg.picked() and dlg.entry() != auto and marks[-1] == dlg.entry()
    dlg.btn_draw.click()
    assert draws == [dlg.entry()]
    dlg.use_automatic()
    assert dlg.entry() == auto and not dlg.picked()
    assert dlg.matches(mesh) and not dlg.matches(pv.Sphere())
    dlg.reject()
    assert marks[-1] is None
