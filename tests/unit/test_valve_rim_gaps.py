"""
test_valve_rim_gaps.py
======================
A valve's recorded rim with a gap: next to the valve, a sector of the
atrium touches the AV plane instead. The endocardium joins the epicardium
through the gap, so labelling from the recorded rims alone fails. ccdaf
then grows the rim over the faces touching the AV plane, and says so.

* the gap is closed, the endocardium is the inner sphere, the note says so;
* a heart without a gap gets the same labels as before, with no note;
* with two atria, an atrium left without an endocardium is repaired too;
* the tissue round a valve is the AV plane and ventricular tissue.
"""
from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv

from ccdaf.core import atrial_surfaces as AS
from ccdaf.core import tag_map
from ccdaf.core.chamber_extract import extract_chambers, valve_plane_tags
from ccdaf.core.surface_labels import (
    EPI, LA_ENDO, RA_ENDO, _areas, _as_boundary, _faces,
)
from ccdaf.core.orifice_labels import _manifold_adjacency

from test_atrial_surfaces import R_IN, R_OUT, _radius_of, _shell

AV = 27
NAMES = {1: "LA body", 11: "LSPV cap", 7: "MV", AV: "AV plane",
         2: "RA body", 16: "SVC cap", 8: "TV", 28: "FEC_RV"}


def _gapped(centre=(0.0, 0.0, 0.0), body=1, valve=7, cap=11, gap=AV):
    """A shell whose valve plug has an AV plane sector at its edge."""
    grid = _shell(centre=centre, body=body, plugs=((cap, (0, 0, 1)), (valve, (1, 0, 0))))
    d = np.asarray(grid.cell_centers().points) - centre
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(d[:, 0], -1, 1)))
    azimuth = np.degrees(np.arctan2(d[:, 2], d[:, 1]))
    tags = np.asarray(grid.cell_data["elemTag"]).copy()
    tags[(tags == valve) & (angle > 15) & (np.abs(azimuth) < 60)] = gap
    grid.cell_data["elemTag"] = tags
    return grid


def _recorded_only(grid):
    surface = _as_boundary(grid)
    tri = _faces(surface)
    fa, fb, _ = _manifold_adjacency(tri, surface.n_points)
    return AS._label_from_tags(surface, tri, _areas(surface), fa, fb, tag_map.read(grid))


def test_a_gap_in_the_valve_rim_is_closed():
    ex = extract_chambers(_gapped(), NAMES, ["LA"]).grid
    with pytest.raises(ValueError, match="rims leave"):
        _recorded_only(ex)
    labels = AS.label_atria(ex, tag_map.read(ex))
    assert np.allclose(_radius_of(labels, ex, LA_ENDO), R_IN, atol=0.3)
    assert np.allclose(_radius_of(labels, ex, EPI), R_OUT, atol=0.3)
    assert "valve rim was grown" in labels.note and "AV plane" in labels.note


@pytest.mark.parametrize("gap", [AV, 28])
def test_ventricular_tissue_closes_the_gap_too(gap):
    ex = extract_chambers(_gapped(gap=gap), NAMES, ["LA"]).grid
    labels = AS.label_atria(ex, tag_map.read(ex))
    assert labels.areas[LA_ENDO] > 0 and NAMES[gap] in labels.note


def test_without_a_gap_nothing_changes():
    grid = _shell(plugs=((11, (0, 0, 1)), (7, (1, 0, 0))))
    ex = extract_chambers(grid, NAMES, ["LA"]).grid
    labels = AS.label_atria(ex, tag_map.read(ex))
    assert np.array_equal(labels.face_labels, _recorded_only(ex).face_labels)
    assert "grown" not in labels.note


def test_an_atrium_left_without_an_endocardium_is_repaired():
    la = _shell(plugs=((11, (0, 0, 1)), (7, (1, 0, 0))))
    ra = _gapped(centre=(60.0, 0.0, 0.0), body=2, valve=8, cap=16)
    both = la.merge(ra, merge_points=False)
    ex = extract_chambers(both, NAMES, ["LA", "RA"]).grid
    first = _recorded_only(ex)
    assert first.areas[LA_ENDO] > 0 and first.areas[RA_ENDO] == 0
    labels = AS.label_atria(ex, tag_map.read(ex))
    assert labels.areas[LA_ENDO] > 0 and labels.areas[RA_ENDO] > 0
    assert "valve rim was grown" in labels.note


def test_the_tissue_round_a_valve():
    named = tag_map.normalise(NAMES)
    grid = pv.UnstructuredGrid()
    assert valve_plane_tags(grid, named) == {AV: "AV plane", 28: "FEC_RV"}
    assert valve_plane_tags(grid, None) == {}
