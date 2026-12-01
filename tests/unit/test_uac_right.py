"""
test_uac_right.py
=================
Universal atrial coordinates for the right atrium.

The test atrium is a sphere of radius 25 mm. The tricuspid valve is an
opening on the anterior side (+y); the SVC and IVC are open vessels high
and low on the posterior side, so the shortest line between them (the
roof) runs down the posterior wall; the appendage is a patch on the
lateral (+x) side next to the SVC; the CS is a small open vessel on the
septal (-x) side between the IVC and the valve.

The contract:

* the action needs all five labels, and says why not;
* the left atrium's layout is the left atrium's template, unchanged;
* a full run: no folded triangles, every ring near its template target,
  alpha and beta in [0, 1], the appendage on the lateral half, the CS on
  the septal half, each structure at its template place;
* the flat map from the stored values is the run's own map;
* SVC and IVC labels swapped are refused;
* without the CS (no vessel there at all, as in a four-chamber mesh) and
  without the appendage, what the atrium touched decides the side: points
  outside the septal wall, as the extraction of a right atrium records
  them, for the aorta and the left atrium; the cut with the larger mean
  septal share of the two is taken. The run is fold-free, the cavae land
  in their places, and moving the contact to the other wall moves the
  septal half with it. With the appendage and no CS, the appendage
  decides. With nothing, with the two markers on opposite walls, and with
  an appendage on the contact's side, the run is refused and says why.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pytest
import pyvista as pv

from ccdaf.core import surface_repair
from ccdaf.core.uac import layout as lay
from ccdaf.core.uac import right
from ccdaf.core.uac import template as la
from ccdaf.core.uac import template_ra as tr
from ccdaf.core.uac.cut import CutError

#: label -> (direction, label radius, opening radius) in radians
VESSELS = {tr.SVC: ((0.0, -0.5, 0.85), 0.30, 0.14),
           tr.IVC: ((0.0, -0.5, -0.85), 0.30, 0.14),
           tr.CS: ((-0.6, 0.35, -0.6), 0.20, 0.09)}
RAA_DIR = (0.7, 0.3, 0.6)


def _atrium(res: int = 90, radius: float = 25.0, swap: bool = False,
            without=()) -> pv.PolyData:
    s = pv.Sphere(radius=radius, theta_resolution=res, phi_resolution=res).triangulate().clean()
    P = np.asarray(s.points)
    t = s.faces.reshape(-1, 4)[:, 1:]
    c = P[t].mean(1)
    u = c / np.linalg.norm(c, axis=1, keepdims=True)
    tag = np.full(len(t), tr.BODY, int)
    keep = u[:, 1] < 0.75                                     # tricuspid valve opening
    d = np.array(RAA_DIR) / np.linalg.norm(RAA_DIR)
    if tr.RAA not in without:
        tag[np.arccos(np.clip(u @ d, -1, 1)) < 0.32] = tr.RAA
    for L, (dv, r_label, r_open) in VESSELS.items():
        if L in without:
            continue
        dv = np.array(dv) / np.linalg.norm(dv)
        ang = np.arccos(np.clip(u @ dv, -1, 1))
        if swap and L in (tr.SVC, tr.IVC):
            L = tr.IVC if L == tr.SVC else tr.SVC
        tag[ang < r_label] = L
        keep &= ang > r_open
    m = pv.PolyData(P, np.c_[np.full(keep.sum(), 3), t[keep]].ravel())
    m.cell_data["elemTag"] = tag[keep]
    return m.clean()


def _inputs(m):
    return (np.asarray(m.points, float), m.faces.reshape(-1, 4)[:, 1:].astype(np.int64),
            np.asarray(m.cell_data["elemTag"]).astype(int))


@pytest.fixture(scope="module")
def atrium():
    return _atrium()


@pytest.fixture(scope="module")
def run(atrium):
    from ccdaf.core.uac.pipeline import Options
    return right.compute(*_inputs(atrium), Options(iterations=40))


def test_availability_says_why_not(atrium):
    ok, _ = right.availability(atrium)
    assert ok
    m = atrium.copy()
    tag = np.asarray(m.cell_data["elemTag"]).copy()
    tag[tag == tr.CS] = tr.BODY
    m.cell_data["elemTag"] = tag
    assert right.availability(m)[0]                 # the appendage sides it
    tag[tag == tr.RAA] = tr.BODY
    m.cell_data["elemTag"] = tag
    ok, why = right.availability(m)
    assert not ok and "septal" in why
    assert right.availability(m, contact=True)[0]
    tag[tag == tr.SVC] = tr.BODY
    m.cell_data["elemTag"] = tag
    ok, why = right.availability(m, contact=True)
    assert not ok and "SVC" in why
    assert not right.availability(None)[0]


def test_the_left_layout_is_the_left_template():
    assert lay.LA.far_c == la.LSPV_C and lay.LA.near_c == la.RSPV_C
    assert lay.LA.closed[la.LAA].c == la.LAA_C and lay.LA.closed[la.LAA].side == 1
    assert {L: c for L, (c, _) in lay.LA.ends.items()} == la.END_C


def test_the_right_template_fits_the_square_without_overlap():
    boxes = {tr.RAA: (tr.RAA_C, tr.RAA_R_ALPHA, tr.RAA_R_BETA),
             tr.CS: (tr.CS_C, tr.CS_R, tr.CS_R),
             tr.SVC: ((tr.SVC_C[0] + tr.CAVA_ACROSS / 2, tr.SVC_C[1]), tr.CAVA_ACROSS / 2,
                      tr.CAVA_ALONG),
             tr.IVC: ((tr.IVC_C[0] + tr.CAVA_ACROSS / 2, tr.IVC_C[1]), tr.CAVA_ACROSS / 2,
                      tr.CAVA_ALONG)}
    for c, ra, rb in boxes.values():
        assert 0 < c[0] - ra and c[0] + ra < 1 and 0 < c[1] - rb and c[1] + rb < 1
    keys = list(boxes)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            (ca, ra1, rb1), (cb, ra2, rb2) = boxes[a], boxes[b]
            assert (abs(ca[0] - cb[0]) > ra1 + ra2) or (abs(ca[1] - cb[1]) > rb1 + rb2), (a, b)
    assert tr.RAA_C[0] + tr.RAA_R_ALPHA < 0.5 < tr.CS_C[0] - tr.CS_R   # lateral / septal


def test_a_run_is_fold_free_and_on_template(run):
    a = run.attempt
    assert a.folded_real == 0 and a.collapsed == []
    assert a.worst_miss < 0.02
    for x in (run.alpha, run.beta):
        assert np.isfinite(x).all() and x.min() >= -1e-6 and x.max() <= 1 + 1e-6
    assert run.atrium is right.RIGHT
    assert "Lateral" in run.details() and "SVC" in run.details()


def test_each_structure_lands_in_its_template_place(run):
    s = run.surface
    places = {tr.RAA: tr.RAA_C, tr.CS: tr.CS_C,
              tr.SVC: (0.55, tr.SVC_C[1]), tr.IVC: (0.55, tr.IVC_C[1])}
    for L, (a0, b0) in places.items():
        pts = np.unique(s.t[s.tag == L])
        centre = (np.median(run.alpha[pts]), np.median(run.beta[pts]))
        assert abs(centre[0] - a0) < 0.08 and abs(centre[1] - b0) < 0.08, (tr.NAMES[L], centre)
    # the appendage's side of the sphere is the lateral half
    P = s.P
    lateral = run.alpha < 0.5
    body = np.unique(s.t[s.tag == tr.BODY])
    assert np.median(P[body][lateral[body], 0]) > 0 > np.median(P[body][~lateral[body], 0])


def test_the_flat_map_from_the_stored_values_is_the_run_s_own(run):
    s = run.surface
    uv, tri, cells, src = right.flat_from_values(run.alpha, run.beta, s.t)
    assert uv.min() >= -1e-6 and uv.max() <= 1 + 1e-6
    assert len(src) > len(np.unique(src))                   # cut points appear once per half
    n0 = len(s.P)
    want: dict = {}
    for h in run.attempt.halves:                            # halves are in the working frame
        ok = h.nodes < n0
        for p, q in zip(h.nodes[ok], h.uv[ok][:, ::-1]):
            want.setdefault(int(p), []).append(q)
    got: dict = {}
    for p, q in zip(src, uv):
        got.setdefault(int(p), []).append(q)
    assert got.keys() == want.keys()
    for p in got:
        g = np.array(sorted(map(tuple, got[p])))
        w = np.array(sorted(map(tuple, want[p])))
        assert len(g) == len(w) and np.abs(g - w).max() < 1e-12, p


def test_the_run_writes_back_like_the_left_atrium(run, atrium):
    out = surface_repair.apply(atrium, run.surface, label="elemTag")
    assert out.n_points == len(run.alpha)


def test_swapped_cavae_are_refused():
    from ccdaf.core.uac.cut_ra import check_sides
    P, t, tag = _inputs(_atrium(res=60, swap=True))
    with pytest.raises(CutError, match="swapped"):
        check_sides(P, t, tag)
    P, t, tag = _inputs(_atrium(res=60))
    check_sides(P, t, tag)


def _stored_map_folds(alpha, beta, t):
    """Folds of the flat map drawn from the stored values, counted the
    caller's way: sign against the median sign, collapsed triangles skipped."""
    from ccdaf.core.uac.flatten import signed_areas
    uv, tri, _, _ = right.flat_from_values(alpha, beta, t)
    sa = signed_areas(uv, tri)
    e = np.stack([np.linalg.norm(uv[tri[:, k]] - uv[tri[:, (k + 1) % 3]], axis=1)
                  for k in range(3)], 1).max(1)
    ok = e >= 1e-6
    return int((ok & (np.sign(sa) == -np.sign(np.median(sa[ok])))).sum())


def test_the_report_counts_every_fold_of_the_stored_map(run):
    s = run.surface
    assert run.attempt.folded_real == _stored_map_folds(run.alpha, run.beta, s.t)
    # a fold made on purpose (one point pushed across its neighbours) is counted
    from ccdaf.core.uac.pipeline import stored_folds
    a, b = run.alpha.copy(), run.beta.copy()
    body = np.unique(s.t[s.tag == tr.BODY])
    inner = body[(np.abs(a[body] - 0.25) < 0.1) & (np.abs(b[body] - 0.5) < 0.2)]
    v = int(inner[0])
    nb = np.unique(s.t[(s.t == v).any(1)])
    nb = nb[nb != v]
    c = np.array([a[nb].mean(), b[nb].mean()])
    a[v], b[v] = c + 3.0 * (c - (a[v], b[v])) + (0.01, 0.0)
    want = _stored_map_folds(a, b, s.t)
    assert want > 0
    assert sum(stored_folds(b, a, s.t)) == want                 # working frame is transposed


def test_both_halves_hold_the_cut_at_the_same_place():
    """Starting the warp with the hard points at their targets keeps them
    there exactly, whatever the step sizes."""
    from ccdaf.core.uac.slim import slim
    disk = pv.Disc(inner=0.0, outer=1.0, r_res=12, c_res=48).triangulate().clean()
    R = np.asarray(disk.points)[:, :2]
    t = disk.faces.reshape(-1, 4)[:, 1:]
    rim = np.where(np.isclose(np.linalg.norm(R, axis=1), 1.0))[0]
    target = R[rim] * np.c_[1.0 + 0.2 * R[rim, 0] ** 2, np.ones(len(rim))]   # stretched rim
    init = R.copy()
    init[:, 0] *= 1.0 + 0.2 * R[:, 0] ** 2                                    # same stretch inside
    U, _, _ = slim(R, t, np.zeros(0, int), np.zeros((0, 2)), rim, target, iters=5, init=init)
    assert np.abs(U[rim] - target).max() == 0.0
    U2, _, _ = slim(R, t, np.zeros(0, int), np.zeros((0, 2)), rim, target, iters=5)
    assert np.abs(U2[rim] - target).max() > 0.0                              # without: only in the limit


# ---------------------------------------------------------------- no CS, no appendage
def _septum(direction, radius: float = 27.0, spread: float = 0.5, n: int = 300):
    """Points just outside the wall round *direction*, as the nodes a right
    atrium shares with left-atrial tissue."""
    rng = np.random.default_rng(0)
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    v = d + spread * rng.normal(size=(n, 3)) / 2
    return radius * v / np.linalg.norm(v, axis=1, keepdims=True)


SEPTAL = (-1.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def bare():
    return _atrium(without=(tr.CS, tr.RAA))


@pytest.fixture(scope="module")
def bare_run(bare):
    from ccdaf.core.uac.pipeline import Options
    return right.compute(*_inputs(bare), Options(iterations=40), septum=_septum(SEPTAL))


def test_the_template_leaves_out_what_is_missing():
    assert tr.layout_for({tr.BODY, tr.SVC, tr.IVC, tr.CS, tr.RAA}) is tr.LAYOUT
    lay_ = tr.layout_for({tr.BODY, tr.SVC, tr.IVC})
    assert set(lay_.closed) == set() and set(lay_.ends) == {tr.SVC, tr.IVC}
    assert lay_.far_c == tr.LAYOUT.far_c and lay_.near_c == tr.LAYOUT.near_c
    assert tr.vessels_for({tr.SVC, tr.IVC, tr.RAA}) == (tr.SVC, tr.IVC)


def test_the_septum_sides_a_bare_atrium(bare_run):
    a = bare_run.attempt
    assert a.folded_real == 0 and a.worst_miss < 0.02
    s = bare_run.surface
    for L, (a0, b0) in {tr.SVC: (0.55, tr.SVC_C[1]), tr.IVC: (0.55, tr.IVC_C[1])}.items():
        pts = np.unique(s.t[s.tag == L])
        centre = (np.median(bare_run.alpha[pts]), np.median(bare_run.beta[pts]))
        assert abs(centre[0] - a0) < 0.08 and abs(centre[1] - b0) < 0.08, (tr.NAMES[L], centre)
    body = np.unique(s.t[s.tag == tr.BODY])
    septal = bare_run.alpha[body] > 0.5
    assert np.median(s.P[body][septal, 0]) < 0 < np.median(s.P[body][~septal, 0])


def test_the_septum_on_the_other_wall_moves_the_septal_half(bare):
    from ccdaf.core.uac.pipeline import Options
    run = right.compute(*_inputs(bare), Options(iterations=10), septum=_septum((1.0, 0.0, 0.0)))
    s = run.surface
    body = np.unique(s.t[s.tag == tr.BODY])
    septal = run.alpha[body] > 0.5
    assert np.median(s.P[body][septal, 0]) > 0 > np.median(s.P[body][~septal, 0])


def test_without_the_cs_the_appendage_sides_it():
    from ccdaf.core.uac.pipeline import Options
    run = right.compute(*_inputs(_atrium(without=(tr.CS,))), Options(iterations=10))
    s = run.surface
    pts = np.unique(s.t[s.tag == tr.RAA])
    assert np.median(run.alpha[pts]) < 0.5
    assert abs(np.median(run.alpha[pts]) - tr.RAA_C[0]) < 0.08


def test_nothing_to_side_it_is_refused(bare):
    from ccdaf.core.uac.pipeline import UacError
    with pytest.raises(UacError, match="which side is septal"):
        right.compute(*_inputs(bare))


def test_an_appendage_on_the_septum_is_refused():
    from ccdaf.core.uac.pipeline import Options, UacError
    m = _atrium(without=(tr.CS,))
    with pytest.raises(UacError, match=r"left atrium \(\d+%\)"):
        right.compute(*_inputs(m), Options(iterations=10), septum=_septum(RAA_DIR))


def test_the_aorta_and_the_left_atrium_side_it_together(bare):
    from ccdaf.core.uac.pipeline import Options, UacError
    # The left atrium round the roof (half on each side), the aorta septal:
    # their mean sides it. On opposite walls, the mean is a half: refused.
    run = right.compute(*_inputs(bare), Options(iterations=10),
                        aorta=_septum((-1.0, 0.6, 0.0), spread=0.3),
                        septum=_septum((-0.4, -1.0, 0.0), spread=0.3))
    s = run.surface
    body = np.unique(s.t[s.tag == tr.BODY])
    septal = run.alpha[body] > 0.5
    assert np.median(s.P[body][septal, 0]) < 0 < np.median(s.P[body][~septal, 0])
    with pytest.raises(UacError, match=r"left atrium \(\d+%\)"):
        right.compute(*_inputs(bare), Options(iterations=10),
                      aorta=_septum((-1.0, 0.6, 0.0), spread=0.3),
                      septum=_septum((1.0, 0.0, 0.0)))
