"""
test_volume_uac.py
==================
Volume UAC (:mod:`ccdaf.core.uac.volume`) pieces that need no surface UAC
run: when a volume can be given UAC, the fold test, and what is written.
The full run is validated on real atria (see the module notes); a
synthetic atrium with four veins and an appendage laid out as the template
expects is beyond a unit test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pytest

from ccdaf.core import atrial_labels as al
from ccdaf.core import tag_map
from ccdaf.core.atrial_surfaces import label_atria
from ccdaf.core.chamber_extract import extract_chambers
from ccdaf.core.surface_labels import LABEL_MASK_FIELD, node_label_mask
from ccdaf.core.uac import volume as vu
from test_atrial_surfaces import LA_MAP, _shell


@pytest.fixture(scope="module")
def labelled():
    grid = extract_chambers(_shell(), LA_MAP, ["LA"]).grid
    labels = label_atria(grid, tag_map.read(grid))
    grid.point_data[LABEL_MASK_FIELD] = node_label_mask(grid, labels)
    return grid


def test_a_volume_without_surface_labels_is_refused():
    ok, why = vu.availability(_shell())
    assert not ok and "Label the atrial surfaces" in why


def test_a_volume_without_regions_is_refused(labelled):
    grid = labelled.copy()
    grid.cell_data["elemTag"] = np.full(grid.n_cells, al.LA.body)
    ok, why = vu.availability(grid)
    assert not ok and "Tag the endocardium" in why
    with pytest.raises(vu.VolumeUacError):
        vu.compute(grid)


def test_a_surface_is_refused():
    import pyvista as pv
    ok, _why = vu.availability(pv.Sphere())
    assert not ok


def test_the_jacobian_of_the_coordinates_themselves_is_one():
    X = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    tet = np.array([[0, 1, 2, 3]])
    j = vu._jacobians(X, tet, X[:, 0], X[:, 1], X[:, 2])
    assert j[0] == pytest.approx(1.0)
    # Swapping two coordinates turns the tetrahedron inside out.
    assert vu._jacobians(X, tet, X[:, 1], X[:, 0], X[:, 2])[0] == pytest.approx(-1.0)


def test_write_adds_every_field(labelled):
    grid = labelled.copy()
    n, m = grid.n_points, grid.n_cells
    run = vu.VolumeUac(alpha=np.zeros(n), beta=np.zeros(n), depth=np.zeros(n),
                       alpha_tet=np.zeros(m), beta_tet=np.zeros(m),
                       half=np.zeros(m, np.int32), atrium="LA",
                       epicardium=vu.FROM_ENDO, endo_run=None,
                       folded_mask=np.zeros(m, bool))
    vu.write(grid, run)
    for name in vu.written_names():
        assert name in grid.point_data or name in grid.cell_data


def test_a_right_atrium_without_cs_and_appendage_needs_its_contact():
    # A right atrium with an SVC cap and the valve, and left-atrial tissue
    # against the outside of its wall: extracted, it records where it
    # touched the LA.
    shell = _shell(body=2, plugs=((16, (0, 0, 1)), (8, (1, 0, 0))))
    c = np.asarray(shell.cell_centers().points)
    outside = (np.linalg.norm(c, axis=1) > 22.0) & (c[:, 0] < -18.0)
    shell.cell_data["elemTag"] = np.where(outside, 1, shell.cell_data["elemTag"])
    grid = extract_chambers(shell, LA_MAP, ["RA"]).grid
    labels = label_atria(grid, tag_map.read(grid))
    grid.point_data[LABEL_MASK_FIELD] = node_label_mask(grid, labels)
    z = np.asarray(grid.cell_centers().points)[:, 2]
    grid.cell_data["elemTag"] = np.select([z > 15, z < -15], [al.RA.regions["SVC"],
                                                              al.RA.regions["IVC"]], al.RA.body)
    grid.field_data["sourceTagMap"] = np.array([tag_map.encode(tag_map.read(grid))])
    tag_map.write(grid, None)
    assert vu.availability(grid) == (True, "")
    del grid.point_data["contactTag"]
    ok, why = vu.availability(grid)
    assert not ok and "septal" in why


def _fake_run():
    """A surface run of two points, one per half, with working-frame values."""
    import types
    from ccdaf.core.uac.flatten import ANTERIOR, POSTERIOR
    P = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    half = lambda side, node, uv: types.SimpleNamespace(   # noqa: E731
        side=side, nodes=np.array([node]), uv=np.array([uv]),
        triangles=np.zeros(0, int))
    return types.SimpleNamespace(
        surface=types.SimpleNamespace(P=P, t=np.zeros((0, 3), int)),
        attempt=types.SimpleNamespace(halves=[
            half(POSTERIOR, 0, (0.2, 0.9)), half(ANTERIOR, 1, (0.7, 0.3))])), P


def test_the_right_atrium_s_halves_are_turned_to_its_own_frame():
    """The right atrium's run keeps its halves in the left atrium's working
    frame and transposes only its point arrays: read raw, every RA volume
    had α and β swapped (the SVC at α 0.89, β 0.55 instead of 0.55, 0.89)."""
    run, P = _fake_run()
    vol = np.array([10, 11])
    la, _ = vu._halves(run, P, vol, "LA")
    ra, _ = vu._halves(run, P, vol, "RA")
    assert la[0][10] == (0.2, 0.9) and la[1][11] == (0.7, 0.3)
    assert ra[0][10] == (0.9, 0.2) and ra[1][11] == (0.3, 0.7)


def test_a_held_surface_node_keeps_its_half_s_value_and_all_stay_on_the_map():
    """The other half's solve leaves a held node free and writes its own
    value there; the held value comes back, the posterior's on the cut,
    and a node no half holds is put back on the map's edge."""
    alpha = np.array([0.95, 0.40, 0.50, -0.004, 0.3])
    beta = np.array([0.10, 0.20, 0.30, 1.002, 0.6])
    anterior = {0: (0.20, 0.90), 2: (0.55, 0.70)}       # node 2 on the cut
    posterior = {1: (0.40, 0.20), 2: (0.55, 0.30)}
    vu._keep_held(alpha, beta, (anterior, {}), (posterior, {}))
    assert np.allclose(alpha, [0.20, 0.40, 0.55, 0.0, 0.3])
    assert np.allclose(beta, [0.90, 0.20, 0.30, 1.0, 0.6])
