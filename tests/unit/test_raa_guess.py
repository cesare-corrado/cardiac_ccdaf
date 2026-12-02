"""
test_raa_guess.py
=================
Guess RAA: the right atrium is mapped without its appendage, and the RAA
seed goes to the vertex at the appendage's place on that map. The seed is
labelled a guess until the user replaces it.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from ccdaf.core import atrial_labels as al
from ccdaf.core.seed_profiles import SEED_RA_PROFILE
from ccdaf.core.uac import right, template_ra as tr
from ccdaf.core.uac.pipeline import Options

from test_seed_persistence import StubPlotter
from test_uac_right import SEPTAL, _atrium, _inputs, _septum


def _pouched(without=(tr.CS,), height=7.0):
    """The test atrium with its appendage raised into a pouch, as a real one is."""
    from test_uac_right import RAA_DIR
    m = _atrium(without=without)
    P = np.asarray(m.points, float)
    u = P / np.linalg.norm(P, axis=1, keepdims=True)
    d = np.asarray(RAA_DIR) / np.linalg.norm(RAA_DIR)
    ang = np.arccos(np.clip(u @ d, -1, 1))
    m.points = P + (height * np.clip(1 - ang / 0.4, 0, None) ** 2)[:, None] * u
    return m


@pytest.fixture(scope="module")
def atrium():
    return _pouched()


@pytest.fixture(scope="module")
def guessed(atrium):
    P, T, tags = _inputs(atrium)
    return right.guess_raa(P, T, tags, Options(iterations=10), septum=_septum(SEPTAL))


def test_the_guess_takes_the_highest_bulge_near_the_map_s_guess(atrium, monkeypatch):
    """Step 2 on its own: a bulge field with one peak near the map's guess
    and a higher one beyond the search radius; the near one wins."""
    P, T, tags = _inputs(atrium)
    from scipy.sparse.csgraph import dijkstra
    from ccdaf.core.uac.mesh_ops import graph
    start = right.guess_raa(P, T, tags, Options(iterations=10), septum=_septum(SEPTAL))
    d = dijkstra(graph(P, T), indices=[start], min_only=True)
    body = np.unique(T[tags == tr.BODY])
    near = body[(d[body] > 10) & (d[body] < 20)][0]
    far = body[d[body] > right.GUESS_SEARCH_MM + 10][0]
    field = np.zeros(len(P))
    field[near], field[far] = 1.0, 5.0
    monkeypatch.setattr(right, "bulge", lambda *_a, **_k: field)
    assert right.guess_raa(P, T, tags, Options(iterations=10),
                           septum=_septum(SEPTAL)) == near


def test_the_bulge_is_highest_on_a_pouch():
    import pyvista as pv
    # An even mesh: a UV sphere's crowded poles make the smoothing shrink it.
    s = pv.Icosphere(radius=25.0, nsub=5)
    P = np.asarray(s.points, float)
    u = P / np.linalg.norm(P, axis=1, keepdims=True)
    d = np.array([0.6, 0.0, 0.8])
    ang = np.arccos(np.clip(u @ d, -1, 1))
    P = P + (7.0 * np.clip(1 - ang / 0.4, 0, None) ** 2)[:, None] * u
    b = right.bulge(P, s.faces.reshape(-1, 4)[:, 1:])
    assert ang[int(np.argmax(b))] < 0.15                   # the top of the pouch


def test_the_guess_lands_on_the_surface(atrium, guessed):
    assert 0 <= guessed < atrium.n_points


def test_the_guess_ignores_an_appendage_already_tagged(atrium, guessed):
    P, T, tags = _inputs(atrium)
    a = guessed
    b = right.guess_raa(P, T, np.where(tags == tr.RAA, tr.BODY, tags),
                        Options(iterations=10), septum=_septum(SEPTAL))
    assert a == b


def test_units_follow_the_mesh(atrium, guessed):
    P, T, tags = _inputs(atrium)
    a = guessed
    b = right.guess_raa(P * 1000.0, T, tags, Options(iterations=10),
                        septum=_septum(SEPTAL) * 1000.0, mm=1e-3)
    assert a == b


def test_without_anything_to_side_it_the_guess_is_refused():
    bare = _pouched(without=(tr.CS, tr.RAA))
    with pytest.raises(Exception, match="septal"):
        right.guess_raa(*_inputs(bare), Options(iterations=10))


# -- the seed --------------------------------------------------------------
def _selector(m):
    from ccdaf.interaction.seed_selector import SeedSelector
    return SeedSelector(mesh=m, plotter=StubPlotter(), profile=SEED_RA_PROFILE)


def test_a_placed_guess_is_labelled_until_replaced(atrium):
    sel = _selector(atrium.extract_surface())
    sel.place("RAA", 5, guess=True)
    assert sel.seeds["RAA"].vertex_id == 5 and sel.guessed == {"RAA"}
    sel.place("RAA", 7)
    assert sel.seeds["RAA"].vertex_id == 7 and not sel.guessed


def test_reset_or_start_on_the_guess_forgets_it(atrium):
    sel = _selector(atrium.extract_surface())
    sel.place("RAA", 5, guess=True)
    sel.select(["RAA"])
    assert sel.clear_selected() == ["RAA"]
    assert not sel.guessed and "RAA" not in sel.seeds
    sel.place("RAA", 5, guess=True)
    sel.start(["RAA"])
    assert not sel.guessed and sel.next_name() == "RAA"


def test_placing_keeps_the_selection(atrium):
    sel = _selector(atrium.extract_surface())
    sel.select(["SVC"])
    sel.place("RAA", 5, guess=True)
    assert sel.selected == ("SVC",)


# -- when the button is active -------------------------------------------
def _host(tags, contact=None):
    import pyvista as pv
    from ccdaf.app.ccdaf import CCDAF
    host = MagicMock()
    m = pv.Sphere().triangulate()
    m.cell_data["elemTag"] = np.resize(np.asarray(tags, np.int32), m.n_cells)
    host.loader.mesh = m
    host._volume_mode.return_value = False
    host._guess_worker = None
    host._on_endocardium.return_value = False
    return CCDAF, host, contact or {"septum": None, "aorta": None}


@pytest.mark.parametrize("tags, contact, ok", [
    ([2, 21, 23], {"septum": np.zeros((3, 3)), "aorta": None}, True),
    ([2, 21, 23, 25], None, True),                           # the CS sides it
    ([2, 21, 23], None, False),                              # nothing sides it
    ([2, 21], {"septum": np.zeros((3, 3)), "aorta": None}, False),   # no IVC
])
def test_guess_needs_the_cavae_and_a_side(monkeypatch, tags, contact, ok):
    from ccdaf.app import ccdaf as app
    CCDAF, host, contact = _host(tags, contact)
    monkeypatch.setattr(app.uac_core, "contact_points", lambda _ds: contact)
    mesh, why = CCDAF._guess_inputs(host)
    assert (mesh is not None) == ok, why


def test_the_button_shows_for_the_right_atrial_seeds_only():
    from ccdaf.app.ccdaf import CCDAF
    from ccdaf.core.seed_profiles import SEED_LA_PROFILE
    host = MagicMock()
    host._current_profile.return_value = SEED_LA_PROFILE
    CCDAF._sync_guess(host)
    host.seed_widget.set_guess.assert_called_once_with(False)
    host = MagicMock()
    host._current_profile.return_value = SEED_RA_PROFILE
    host._guess_inputs.return_value = (object(), {})
    CCDAF._sync_guess(host)
    host.seed_widget.set_guess.assert_called_once_with(True, True, "")


def test_ra_labels_match_the_template():
    assert al.RA.regions["RAA"] == tr.RAA and al.RA.body == tr.BODY
