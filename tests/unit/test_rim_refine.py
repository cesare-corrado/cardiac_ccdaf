"""
test_rim_refine.py
==================
Splitting the rim edges where a chamber's tissue meets its caps, on a bar
of tetrahedra: LA body, then an LSPV cap.

* every rim edge ends no longer than the target, other edges untouched;
* the mesh stays conforming, no tetrahedron turns over, each tag keeps
  its volume and the boundary keeps its area;
* cell arrays follow the halves, point arrays are interpolated, the tag
  map is kept;
* extraction still records the openings on the refined mesh;
* refusals: no cap tags, no tags, a bad target.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pytest
import pyvista as pv

from ccdaf.core import tag_map
from ccdaf.core.chamber_extract import OPENING_FIELD, extract_chambers
from ccdaf.core.rim_refine import refine_rims, rim_edge_lengths
from ccdaf.core.volume_mesh import tetrahedra

NAMES = tag_map.from_json({
    "3": {"name": "LA body", "chamber": "LA", "role": "wall"},
    "30": {"name": "LSPV cap", "chamber": "LA", "role": "cap"},
    "1": {"name": "LV", "chamber": "LV", "role": "wall"},
})


def _bar(n=13):
    bar = pv.ImageData(dimensions=(n, 4, 4)).cast_to_unstructured_grid().triangulate()
    x = np.asarray(bar.cell_centers().points)[:, 0]
    bar.cell_data["elemTag"] = np.select([x < 3, x < 8], [1, 3], 30)
    bar.cell_data["fiber"] = np.tile([1.0, 0.0, 0.0], (bar.n_cells, 1))
    bar.point_data["value"] = np.asarray(bar.points)[:, 1].copy()
    bar.point_data["flag"] = (np.asarray(bar.points)[:, 2] > 1.5).astype(np.int32)
    tag_map.write(bar, NAMES)
    return bar


def _volumes(g):
    T = tetrahedra(g)
    P = np.asarray(g.points, float)
    return np.linalg.det(P[T[:, 1:]] - P[T[:, :1]]) / 6


def _face_counts(g):
    T = tetrahedra(g)
    f = np.sort(np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]],
                                T[:, [0, 2, 3]], T[:, [1, 2, 3]]]), 1)
    return np.unique(f, axis=0, return_counts=True)[1]


@pytest.fixture(scope="module")
def refined():
    bar = _bar()
    return bar, refine_rims(bar, NAMES, ["LA"], 0.4)


def test_rim_edges_end_below_the_target(refined):
    bar, r = refined
    assert rim_edge_lengths(bar, NAMES, ["LA"]).max() > 1.0
    after = rim_edge_lengths(r.grid, NAMES, ["LA"])
    assert after.max() <= 0.4 + 1e-12 and r.longest_after == pytest.approx(after.max())
    assert r.split > 0 and r.passes >= 2
    # points away from the rim plane x = 8 are not added
    new = np.asarray(r.grid.points)[bar.n_points:]
    assert np.allclose(new[:, 0], 8.0)


def test_the_mesh_stays_whole(refined):
    bar, r = refined
    g = r.grid
    v0, v1 = _volumes(bar), _volumes(g)
    assert (np.sign(v1) == np.sign(np.median(v0))).all()
    t0, t1 = np.asarray(bar.cell_data["elemTag"]), np.asarray(g.cell_data["elemTag"])
    for t in np.unique(t0):
        assert v1[t1 == t].sum() == pytest.approx(v0[t0 == t].sum(), rel=1e-12)
    assert _face_counts(g).max() == 2                     # conforming
    s0 = bar.extract_surface(algorithm="dataset_surface")
    s1 = g.extract_surface(algorithm="dataset_surface")
    assert s1.area == pytest.approx(s0.area, rel=1e-12)


def test_fields_follow(refined):
    bar, r = refined
    g = r.grid
    assert np.allclose(g.cell_data["fiber"], [1.0, 0.0, 0.0])
    P = np.asarray(g.points)
    assert np.allclose(g.point_data["value"], P[:, 1])    # linear: exact at midpoints
    flag = np.asarray(g.point_data["flag"])
    assert flag.dtype == np.int32 and set(np.unique(flag)) <= {0, 1}
    assert (flag[P[:, 2] < 1.5] == 0).all()
    assert tag_map.read(g) == tag_map.read(bar)


def test_extraction_still_finds_the_openings(refined):
    _, r = refined
    la = extract_chambers(r.grid, NAMES, ["LA"]).grid
    on = np.asarray(la.point_data[OPENING_FIELD]) == 30
    assert np.allclose(np.asarray(la.points)[on][:, 0], 8.0)
    assert on.sum() > 16                                  # 4 x 4 nodes before


def test_refusals():
    bar = _bar()
    no_cap = tag_map.from_json({"3": {"name": "LA body", "chamber": "LA", "role": "wall"}})
    with pytest.raises(ValueError, match="cap or valve"):
        refine_rims(bar, no_cap, ["LA"], 0.4)
    with pytest.raises(ValueError, match="greater than 0"):
        refine_rims(bar, NAMES, ["LA"], 0.0)
    with pytest.raises(ValueError, match="no chamber"):
        refine_rims(bar, NAMES, [], 0.4)
    bare = bar.copy()
    del bare.cell_data["elemTag"]
    with pytest.raises(ValueError, match="elemTag"):
        refine_rims(bare, NAMES, ["LA"], 0.4)
    # a target above every rim edge changes nothing
    r = refine_rims(bar, NAMES, ["LA"], 5.0)
    assert r.split == 0 and r.grid.n_cells == bar.n_cells


def test_the_dialog_gives_chambers_and_a_length():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets
    from ccdaf.gui.chamber_extract_dialog import (
        DEFAULT_RIM_EDGE_MM, ChamberExtractDialog, RimRefineDialog,
    )
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    d = RimRefineDialog(["LV", "LA"], NAMES, [1, 3, 30])
    assert d.windowTitle() == "Refine opening rims"
    assert d.chambers() == ["LA"] and d.target_mm() == DEFAULT_RIM_EDGE_MM
    d.spn_target.setValue(0.3)
    assert d.target_mm() == pytest.approx(0.3)
    assert ChamberExtractDialog(["LA"], NAMES, [3]).windowTitle() == "Extract chambers"
