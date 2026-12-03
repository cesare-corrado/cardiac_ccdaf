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


def test_fibres_are_refused_on_both_atria(both):
    grid = both.copy()
    grid.point_data[vu.ALPHA] = np.zeros(grid.n_points)
    grid.point_data[vu.DEPTH] = np.zeros(grid.n_points)
    ok, why = volume_fibres.availability(grid)
    assert not ok and why == volume_fibres.BOTH_ATRIA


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
