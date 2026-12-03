"""
test_biatrial_volume.py
=======================
A volume holding both atria: which atrium owns each tetrahedron, tagging
one atrium without touching the other's, and volume UAC computed for each
atrium on its own tetrahedra.

* tissue of one atrium is that atrium's; the shared bundle is split along
  itself, and the answer is the same once the regions are tagged;
* tagging one atrium changes only the tetrahedra it owns;
* each atrium's own volume has the faces where the other touched as
  epicardium, and knows the other is there;
* the two runs are put together with the LA's values on shared nodes, each
  atrium's on its tetrahedra, and ``uac_atrium`` saying which;
* a volume holding both atria is refused until both are tagged, and fibres
  are refused on it.
"""
from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv

from ccdaf.core import atrial_labels as al
from ccdaf.core import tag_map
from ccdaf.core import volume_tags as vt
from ccdaf.core.atrial_surfaces import label_atria
from ccdaf.core.chamber_extract import CONTACT_FIELD, atrium_owner, extract_chambers
from ccdaf.core.surface_labels import EPI, LA_ENDO, LABEL_MASK_FIELD, MASK_BITS, node_label_mask
from ccdaf.core.uac import volume as vu
from ccdaf.core.uac import volume_fibres
from ccdaf.core.volume_mesh import tetrahedra

from test_atrial_surfaces import _shell

NAMES = {1: "LA body", 11: "LSPV cap", 7: "MV", 2: "RA body", 16: "SVC cap",
         8: "TV", 26: "BB"}


# -- ownership -------------------------------------------------------------
def _bar():
    """LA body for x < 3, RA body for x > 17, BB between."""
    bar = pv.ImageData(dimensions=(21, 3, 3)).cast_to_unstructured_grid().triangulate()
    x = np.asarray(bar.cell_centers().points)[:, 0]
    bar.cell_data["elemTag"] = np.where(x < 3, 1, np.where(x > 17, 2, 26))
    tag_map.write(bar, NAMES)
    return bar, x


def test_each_atrium_owns_its_tissue_and_the_bundle_is_split():
    bar, x = _bar()
    owner = atrium_owner(bar)
    tags = np.asarray(bar.cell_data["elemTag"])
    assert set(owner[tags == 1]) == {"LA"} and set(owner[tags == 2]) == {"RA"}
    bb = tags == 26
    assert set(owner[bb]) == {"LA", "RA"}
    # Along the bundle: the half nearer the LA body is the LA's.
    assert np.all(owner[bb & (x < 9)] == "LA") and np.all(owner[bb & (x > 11)] == "RA")


def test_ownership_reads_the_tags_the_volume_came_with():
    bar, _x = _bar()
    before = atrium_owner(bar)
    tagged = bar.copy()
    tagged.cell_data["sourceTag"] = np.asarray(bar.cell_data["elemTag"])
    tagged.field_data["sourceTagMap"] = np.array([tag_map.encode(tag_map.read(bar))])
    tagged.cell_data["elemTag"] = np.where(before == "LA", al.LA.body, al.RA.body)
    tag_map.write(tagged, None)
    assert np.array_equal(atrium_owner(tagged), before)


def test_without_names_nothing_is_owned():
    bar, _x = _bar()
    tag_map.write(bar, None)
    assert set(atrium_owner(bar)) == {""}


# -- two atria in one volume -------------------------------------------------
@pytest.fixture(scope="module")
def both():
    """Two separate shells, an LA and an RA, extracted together, labelled."""
    la = _shell(plugs=((11, (0, 0, 1)), (7, (1, 0, 0))))
    ra = _shell(centre=(60.0, 0.0, 0.0), body=2, plugs=((16, (0, 0, 1)), (8, (1, 0, 0))))
    grid = extract_chambers(la.merge(ra, merge_points=False), NAMES, ["LA", "RA"]).grid
    grid.point_data[LABEL_MASK_FIELD] = node_label_mask(grid, label_atria(grid, tag_map.read(grid)))
    return grid


def test_tagging_one_atrium_leaves_the_other_s_tissue(both, monkeypatch):
    x = np.asarray(both.cell_centers().points)[:, 0]
    owner = np.where(x < 30, "LA", "RA").astype(object)
    lent = (x > 20) & (x < 30)                 # LA tissue said to be the RA's
    owner[lent] = "RA"
    monkeypatch.setattr(vt, "atrium_owner", lambda _g: owner)
    res = vt.apply_to_volume(both, vt.endocardium(both, "LA"), "LA")
    assert np.all(res.tags[lent] == al.RA.body)
    assert np.all(np.isin(res.tags[owner == "LA"], al.LA.values))


def test_both_atria_are_refused_until_each_is_tagged(both):
    ok, why = vu.availability(both)
    assert not ok and "Tag the endocardium" in why
    grid = both.copy()                         # the LA tagged, the RA not
    x = np.asarray(grid.cell_centers().points)[:, 0]
    la = np.where(x < 30)[0]
    tags = np.full(grid.n_cells, al.RA.body)
    tags[la] = np.resize(al.LA.values, len(la))
    grid.cell_data["elemTag"] = tags
    ok, why = vu.availability(grid)
    assert not ok and "RA tetrahedra carry no SVC" in why


def test_fibres_on_both_atria_need_their_volume_uac(both):
    grid = both.copy()
    grid.point_data[vu.ALPHA] = np.zeros(grid.n_points)
    grid.point_data[vu.DEPTH] = np.zeros(grid.n_points)
    ok, why = volume_fibres.availability(grid)
    assert not ok and why == volume_fibres.BOTH_ATRIA
    grid.cell_data[vu.ATRIUM_TET] = np.ones(grid.n_cells, np.int32)
    assert volume_fibres.availability(grid)[0]


# -- each atrium on its own tetrahedra ------------------------------------
def _block():
    """A block split at x = 10 into an LA half (body 1) and an RA half (2),
    its whole boundary labelled LA endocardium, the RA's tissue tag 4."""
    block = pv.ImageData(dimensions=(21, 4, 4)).cast_to_unstructured_grid().triangulate()
    x = np.asarray(block.cell_centers().points)[:, 0]
    block.cell_data["elemTag"] = np.where(x < 10, al.LA.body, al.RA.body)
    block.point_data[LABEL_MASK_FIELD] = np.full(block.n_points, MASK_BITS[LA_ENDO], np.int32)
    return block, x


def test_where_the_other_atrium_touched_is_epicardium(both):
    block, x = _block()
    cells = np.where(x < 10)[0]
    sub, pid = vu._sub_volume(block, cells, lambda tri: np.where(
        np.isclose(np.asarray(block.points)[tri][:, :, 0], 10).all(1), EPI, LA_ENDO), 4)
    P = np.asarray(block.points)[pid]
    on_cut = np.isclose(P[:, 0], 10)
    mask = np.asarray(sub.point_data[LABEL_MASK_FIELD])
    assert np.all(mask[on_cut] & MASK_BITS[EPI])
    contact = np.asarray(sub.point_data[CONTACT_FIELD])
    assert np.all(contact[on_cut] == 4) and np.all(contact[~on_cut] == 0)


def test_both_runs_are_put_together(monkeypatch):
    block, x = _block()

    def one(sub, atrium, epicardium, **_kw):
        n, m = sub.n_points, sub.n_cells
        value = 1.0 if atrium == "LA" else 2.0
        return vu.VolumeUac(alpha=np.full(n, value), beta=np.full(n, value),
                            depth=np.full(n, value), alpha_tet=np.full(m, value),
                            beta_tet=np.full(m, value), half=np.zeros(m, np.int32),
                            atrium=atrium, epicardium=epicardium, endo_run=None,
                            folded_mask=np.zeros(m, bool))

    monkeypatch.setattr(vu, "_compute_one", one)
    run = vu._compute_both(block, vu.FROM_ENDO)
    tets = tetrahedra(block)
    la_nodes = np.unique(tets[x < 10])
    ra_only = np.setdiff1d(np.unique(tets[x > 10]), la_nodes)
    assert np.all(run.alpha[la_nodes] == 1.0) and np.all(run.alpha[ra_only] == 2.0)
    assert np.all(run.alpha_tet[x < 10] == 1.0) and np.all(run.alpha_tet[x > 10] == 2.0)
    assert np.array_equal(run.owner, np.where(x < 10, -1, 1))
    assert list(run.parts) == ["LA", "RA"] and "LA and RA" in run.summary()
    grid = vu.write(block.copy(), run)
    assert np.array_equal(grid.cell_data[vu.ATRIUM_TET], run.owner)


def test_the_second_atrium_s_openings_are_named_by_the_tags_it_came_with():
    bar, _x = _bar()
    names = tag_map.read(bar)
    assert vt.opening_names(bar, names) == names
    tagged = bar.copy()
    tagged.field_data["sourceTagMap"] = np.array([tag_map.encode(names)])
    tag_map.write(tagged, None)                # as Apply to volume leaves it
    assert vt.opening_names(tagged, None) == names
    tag_map.write(bar, None)
    assert vt.opening_names(bar, None) is None


def test_the_ra_gets_its_own_values_back_on_shared_nodes():
    """On shared nodes the grid holds the LA's values; the RA's own come
    back from Laplace in each half of the RA, because in the RA's run they
    were free nodes of a Laplace problem, as here."""
    from ccdaf.core.laplace import DirichletSystem, stiffness_matrix
    block, x = _block()
    owner = np.where(x < 10, -1, 1)
    tets = tetrahedra(block)
    shared = np.intersect1d(np.unique(tets[owner == -1]), np.unique(tets[owner == 1]))
    # The RA's run: held at its far end, free elsewhere (shared nodes too).
    ra_nodes, loc = np.unique(tets[owner == 1], return_inverse=True)
    X = np.asarray(block.points, float)
    held = np.where(X[ra_nodes, 0] >= 18)[0]
    u, _ = DirichletSystem(stiffness_matrix(X[ra_nodes], loc.reshape(-1, 4)), held).solve(
        X[ra_nodes[held], 1] + 0.5 * X[ra_nodes[held], 2], rtol=1e-12)
    truth = np.zeros(block.n_points)
    truth[ra_nodes] = u
    alpha = truth.copy()
    alpha[shared] = 0.9                         # the LA's value, say
    block.point_data[vu.ALPHA] = alpha
    block.point_data[vu.BETA] = truth.copy()
    block.point_data[vu.DEPTH] = np.zeros(block.n_points)
    block.cell_data[vu.ALPHA_TET] = np.full(block.n_cells, 0.2)  # lateral half
    _owner, volumes = vu.atrium_volumes(block)
    sub, pid, cells = volumes["RA"]
    a, _b, d = vu.own_values(block, "RA", sub, pid, cells)
    assert np.allclose(a, truth[pid], atol=1e-6)
    assert np.all(d[np.isin(pid, shared)] == 1.0)
    la, pla, cla = volumes["LA"]
    assert np.array_equal(vu.own_values(block, "LA", la, pla, cla)[0], alpha[pla])


# -- Bachmann's bundle ------------------------------------------------------
def _slab():
    """A wall 40 x 10 x 4 mm, in micrometres as the cohort is: the RA (SVC
    at its left end) then the LA (LAA at its right end), the top face the
    epicardium."""
    slab = pv.ImageData(dimensions=(41, 11, 5), spacing=(1000.0,) * 3
                        ).cast_to_unstructured_grid().triangulate()
    x = np.asarray(slab.cell_centers().points)[:, 0] / 1000
    slab.cell_data["elemTag"] = np.select(
        [x < 3, x < 20, x < 37], [al.RA.regions["SVC"], al.RA.body, al.LA.body],
        al.LA.regions["LAA"])
    surface = volume_fibres.boundary_surface(slab)
    top = np.asarray(surface.cell_centers().points)[:, 2] > 3900
    labels = np.where(top, EPI, LA_ENDO)
    return slab, surface, labels


def test_the_band_runs_from_the_svc_to_the_laa():
    slab, surface, labels = _slab()
    bb = volume_fibres.bachmann_band(slab, surface, labels, band_mm=4.0)
    X = np.asarray(slab.points) / 1000
    assert X[bb.path[0], 0] <= 3 and X[bb.path[-1], 0] >= 37
    c = np.asarray(slab.cell_centers().points) / 1000
    assert bb.band.any() and np.all(np.abs(c[bb.band, 1] - X[bb.path, 1].mean()) <= 2.5)
    # Along the band: the gradient of its own Laplace runs along x.
    g = volume_fibres._band_direction(slab, bb)
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    assert np.median(np.abs(g[:, 0])) > 0.95


def test_no_band_without_the_rings():
    slab, surface, labels = _slab()
    slab.cell_data["elemTag"] = np.full(slab.n_cells, al.LA.body)
    bb = volume_fibres.bachmann_band(slab, surface, labels)
    assert not bb.band.any() and "SVC and LAA" in bb.notes[0]


def test_the_export_writes_the_band_with_its_own_tag():
    from ccdaf.core import carp_export as ce
    slab, _s, _l = _slab()
    band = np.zeros(slab.n_cells, np.int32)
    band[:7] = 1
    slab.cell_data[ce.BAND_FIELD] = band
    options = ce.CarpExportOptions(directory=".", name="x", region_field="elemTag",
                                   band_tag=50)
    tags = ce._tags(slab, options, slab.n_cells, [])
    assert np.all(tags[:7] == 50)
    assert np.array_equal(tags[7:], np.asarray(slab.cell_data["elemTag"])[7:])
    options.band_tag = None
    assert np.array_equal(ce._tags(slab, options, slab.n_cells, []),
                          np.asarray(slab.cell_data["elemTag"]))
    assert volume_fibres.BB_BAND == ce.BAND_FIELD


def test_each_atrium_s_fibres_use_its_own_endocardium(monkeypatch):
    """An atrium cut from a biatrial volume can hold a few faces of the
    other's endocardium (shared tissue split by nearness): its fibres must
    still be mapped on its own."""
    block, x = _block()
    block.point_data[vu.ALPHA] = np.zeros(block.n_points)
    block.point_data[vu.BETA] = np.zeros(block.n_points)
    block.point_data[vu.DEPTH] = np.zeros(block.n_points)
    block.cell_data[vu.ALPHA_TET] = np.full(block.n_cells, 0.2)
    block.cell_data[vu.BETA_TET] = np.full(block.n_cells, 0.2)
    seen = []

    def one(grid, surface, labels, endo_key=None):
        seen.append(endo_key)
        n = grid.n_cells
        return volume_fibres.VolumeFibres(fibre=np.zeros((n, 3)), sheet=np.zeros((n, 3)))

    monkeypatch.setattr(volume_fibres, "_compute_one", one)
    monkeypatch.setattr(volume_fibres, "bachmann_band", lambda *a, **k: volume_fibres.Band(
        np.zeros(block.n_cells, bool), np.zeros(0, np.int64), 0.0, []))
    volume_fibres._compute_both(block, None, None, 8.6)
    from ccdaf.core.surface_labels import RA_ENDO
    assert seen == [LA_ENDO, RA_ENDO]               # the LA first, then the RA


def _two_blocks():
    """Two atria side by side in x, sharing the plane x = 3, and a strip
    of tetrahedra at y < 1 across that plane standing in for the band."""
    grid = pv.ImageData(dimensions=(7, 5, 4)).triangulate().cast_to_unstructured_grid()
    centre = grid.cell_centers().points
    owner = np.where(centre[:, 0] < 3.0, -1, 1)
    band = (centre[:, 1] < 1.0) & (np.abs(centre[:, 0] - 3.0) < 1.0)
    return grid, owner, band


def test_the_insulation_leaves_the_band_as_the_only_bridge():
    grid, owner, band = _two_blocks()
    tets = tetrahedra(grid)
    ins, notes = volume_fibres.septal_insulation(grid, owner, band)
    assert ins.any() and np.all(owner[ins] < 0) and not np.any(ins & band)
    # one layer: only the LA tetrahedra holding a node of the shared plane
    on_plane = np.isclose(grid.points[:, 0], 3.0)
    assert np.array_equal(ins, (owner < 0) & on_plane[tets].any(1) & ~band)
    n = grid.n_points
    assert volume_fibres.bridged(tets, owner, np.ones(len(tets), bool), n)
    assert volume_fibres.bridged(tets, owner, ~ins, n)
    assert not volume_fibres.bridged(tets, owner, ~ins & ~band, n)
    assert notes[0].startswith("Septal insulation:") and len(notes) == 1


def test_without_a_band_the_insulation_says_the_atria_are_apart():
    grid, owner, band = _two_blocks()
    _ins, notes = volume_fibres.septal_insulation(grid, owner, np.zeros_like(band))
    assert "do not meet at all" in notes[-1]


def test_the_export_writes_the_insulation_under_the_band():
    from ccdaf.core import carp_export as ce
    slab, _s, _l = _slab()
    band = np.zeros(slab.n_cells, np.int32)
    band[:7] = 1
    ins = np.zeros(slab.n_cells, np.int32)
    ins[5:12] = 1                                  # overlaps the band on 5, 6
    slab.cell_data[ce.BAND_FIELD] = band
    slab.cell_data[ce.INSULATION_FIELD] = ins
    options = ce.CarpExportOptions(directory=".", name="x", region_field="elemTag",
                                   band_tag=50, insulation_tag=51)
    tags = ce._tags(slab, options, slab.n_cells, [])
    assert np.all(tags[:7] == 50) and np.all(tags[7:12] == 51)
    assert volume_fibres.INSULATION == ce.INSULATION_FIELD
    options.insulation_tag = -1
    with pytest.raises(ValueError):
        options.validate()
