"""
test_seed_select.py
===================
Working on some seeds only: Select seeds… names the seeds Start, Undo and
Reset act on, and the others stay where they are. An empty seed means the
region is absent (for a seed the atrium does without) or, when it is not
ticked and its region is already on the mesh, that the region is kept.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from ccdaf.core import atrial_labels as al
from ccdaf.core.region_tagger import RegionTagger, TaggerConfig
from ccdaf.core.seed_profiles import SEED_LA_PROFILE, SEED_RA_PROFILE
from ccdaf.core.seed_state_machine import CommitResult, Seed, SeedStateMachine
from ccdaf.core.uac import template_ra

from test_right_atrium_tagging import _seeds
from test_seed_persistence import POSITIONS, StubPlotter, make_mesh
from test_uac_right import _atrium


def _seed(name, vid):
    return Seed(name, vid, np.array([float(vid), 0.0, 0.0]))


def _full():
    sm = SeedStateMachine()
    for i, name in enumerate(sm.order):
        assert sm.try_commit(_seed(name, i)) is CommitResult.OK
    return sm


# -- the state machine ---------------------------------------------------
def test_reassign_two_seeds_keeps_the_others():
    sm = _full()
    sm.select(["LIPV", "LAA"])
    assert sm.clear() == ["LIPV", "LAA"]
    assert sm.queue() == ["LIPV", "LAA"]
    assert sm.next_name() == "LIPV"
    assert sm.try_commit(_seed("LIPV", 20)) is CommitResult.OK
    assert sm.try_commit(_seed("LAA", 21)) is CommitResult.OK
    assert sm.selection_done and sm.is_complete
    assert sm.seeds["LSPV"].vertex_id == 0                 # untouched
    assert sm.seeds["LIPV"].vertex_id == 20


def test_undo_touches_only_the_selected_seeds():
    sm = _full()
    sm.select(["LSPV"])
    assert sm.undo() == "LSPV"                              # MV was placed later
    assert sm.undo() is None
    assert set(sm.seeds) == set(sm.order) - {"LSPV"}


def test_a_selected_seed_that_was_never_placed_is_just_absent():
    sm = _full()
    sm.select(["LAA"])
    sm.clear()
    assert not sm.is_complete
    sm.select()
    assert sm.next_name() == "LAA"


def test_reset_clears_everything_and_selects_all_again():
    sm = _full()
    sm.select(["LAA"])
    sm.reset()
    assert not sm.seeds and sm.selected == sm.order


# -- the selector ---------------------------------------------------------
def _placed_selector():
    from ccdaf.interaction.seed_selector import SeedSelector
    done: list = []
    sel = SeedSelector(mesh=make_mesh(), plotter=StubPlotter(),
                       on_complete=lambda s: done.append(dict(s)))
    assert sel.apply_positions(POSITIONS) == []
    return sel, done


def test_start_on_ticked_seeds_asks_only_for_them():
    sel, done = _placed_selector()
    before = {n: s.vertex_id for n, s in sel.seeds.items()}
    sel.start(["LAA"])
    assert sel.next_name() == "LAA"
    assert set(sel.seeds) == set(before) - {"LAA"}
    sel._on_pick(np.asarray(POSITIONS["LAA"], float))
    assert sel.selection_done and not sel.is_active
    assert len(done) == 2                                   # load, then re-pick
    assert {n: s.vertex_id for n, s in sel.seeds.items()} == before


def test_clear_selected_removes_them_and_does_not_pick():
    sel, _ = _placed_selector()
    sel.select(["LAA", "LIPV"])
    assert sel.clear_selected() == ["LIPV", "LAA"]
    assert not sel.is_active
    assert set(sel.seeds) == set(POSITIONS) - {"LAA", "LIPV"}


def test_a_file_without_an_optional_seed_loads_without_complaint():
    from ccdaf.interaction.seed_selector import SeedSelector
    ref = _atrium()
    seeds = _seeds(ref)
    seeds["TV"] = ref.points[0]
    del seeds["RAA"]
    sel = SeedSelector(mesh=ref.extract_surface(), plotter=StubPlotter(),
                       profile=SEED_RA_PROFILE)
    # The synthetic vessels are caps, not tubes: skip the PV prior here.
    sel._geom.validate_pv = lambda vid: (True, "")
    assert sel.apply_positions(seeds) == []
    assert "RAA" not in sel.seeds and "TV" in sel.seeds


# -- the profiles ---------------------------------------------------------
def test_the_ra_seeds_left_out_are_the_ones_the_coordinates_do_without():
    optional = {al.RA.regions[n] for n in SEED_RA_PROFILE.optional_names}
    assert optional == set(template_ra.OPTIONAL)
    assert not SEED_LA_PROFILE.optional_names                # LAA untested


# -- the tagger -----------------------------------------------------------
def _tagger():
    ref = _atrium()
    m = ref.copy()
    cfg = TaggerConfig(svc_radius_factor=8, ivc_radius_factor=8,
                       cs_radius_factor=6, raa_radius_factor=8)
    return ref, m, RegionTagger(m, cfg)


def test_a_kept_band_stays_and_an_absent_region_joins_the_body():
    ref, m, tg = _tagger()
    truth = np.asarray(ref.cell_data["elemTag"])
    seeds = _seeds(ref)
    band = truth == al.RA.regions["SVC"]
    start = np.full(m.n_cells, al.RA.body, np.int32)
    start[band] = al.RA.regions["SVC"]                     # the band
    m.cell_data["elemTag"] = start
    tag = tg.tag({"IVC": seeds["IVC"], "RAA": seeds["RAA"]}, atrium=al.RA,
                 keep=["SVC"], absent=["CS"])
    assert np.array_equal(tag == al.RA.regions["SVC"], band)
    assert not np.any(tag == al.RA.regions["CS"])
    assert np.any(tag == al.RA.regions["RAA"]) and np.any(tag == al.RA.regions["IVC"])


def test_a_region_with_no_seed_and_no_excuse_is_refused():
    ref, m, tg = _tagger()
    seeds = _seeds(ref)
    del seeds["SVC"]
    with pytest.raises(ValueError, match="SVC"):
        tg.tag(seeds, atrium=al.RA, absent=["CS"])


# -- what Run tagging does with each region ------------------------------
def _plan_host(placed, ticks, on_mesh):
    from ccdaf.app.ccdaf import CCDAF
    host = MagicMock()
    host._current_profile.return_value = SEED_RA_PROFILE
    host._atrium.return_value = al.RA
    host._ticks.return_value = tuple(ticks)
    sel = MagicMock()
    sel.seeds_for_tagging.return_value = {n: 0 for n in placed}
    host._seed_selector.return_value = sel
    host.tagger.mesh.cell_data = {"elemTag": np.asarray(on_mesh, np.int32)}
    return CCDAF._tag_plan(host)


def test_four_chamber_ra_with_bands_grows_only_the_appendage():
    plan = _plan_host(placed=["RAA"], ticks=["RAA"], on_mesh=[2, 21, 23])
    assert plan["keep"] == ["SVC", "IVC"]
    assert plan["absent"] == ["CS"]
    assert plan["missing"] == []


def test_a_ticked_empty_vessel_is_missing_even_with_a_band():
    plan = _plan_host(placed=["RAA"], ticks=["SVC", "RAA"], on_mesh=[2, 21, 23])
    assert plan["missing"] == ["SVC"]


def test_a_ticked_empty_appendage_is_absent_even_if_tagged_before():
    plan = _plan_host(placed=["SVC", "IVC", "CS"], ticks=["RAA"],
                      on_mesh=[2, 21, 23, 25, 27])
    assert plan["absent"] == ["RAA"] and plan["keep"] == []


def test_no_band_and_no_seed_is_missing():
    plan = _plan_host(placed=["IVC"], ticks=SEED_RA_PROFILE.order, on_mesh=[2])
    assert plan["missing"] == ["SVC"]


def test_with_no_seed_at_all_kept_regions_stay_and_absent_ones_go():
    ref, m, tg = _tagger()
    truth = np.asarray(ref.cell_data["elemTag"])
    m.cell_data["elemTag"] = truth.copy()
    tag = tg.tag({}, atrium=al.RA, keep=["SVC", "IVC", "CS"], absent=["RAA"])
    for name in ("SVC", "IVC", "CS"):
        L = al.RA.regions[name]
        assert np.array_equal(tag == L, truth == L)
    assert not np.any(tag == al.RA.regions["RAA"])
