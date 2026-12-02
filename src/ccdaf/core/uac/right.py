"""
right
=====
Universal atrial coordinates for a labelled right-atrial surface.

Input: a triangle surface with ``elemTag`` 2 (body), 21 (SVC), 23 (IVC),
25 (CS) and 27 (RAA), open at the tricuspid valve and at the end of each
vessel (SVC, IVC, CS). Lengths in millimetres. No landmarks.

The CS and the appendage may be missing (a right atrium from a
four-chamber mesh): the template then leaves them out
(:func:`ccdaf.core.uac.template_ra.layout_for`), and the septal side comes
from the appendage, the CS, or where the atrium touched the aorta or the
left atrium, whichever is there
(:mod:`ccdaf.core.uac.cut_ra`).

Output: ``uac_alpha`` from the lateral tricuspid valve (0) over the roof
between the venae cavae (0.5) to the septal tricuspid valve (1), and
``uac_beta`` from the IVC side (0) to the SVC side (1), with every vessel
and the appendage at its fixed place (:mod:`ccdaf.core.uac.template_ra`).

The run is the left atrium's (:mod:`ccdaf.core.uac.pipeline`): the same
repairs, vessel extensions, fold-free first map and template warp, with the
right atrium's cut (:mod:`ccdaf.core.uac.cut_ra`) and template. It is done
in the left atrium's working frame and transposed at the end, so the
halves of the run (``run.attempt.halves``) keep working-frame values; the
point arrays ``run.alpha`` and ``run.beta`` are the right atrium's.

A point on the cut has two values; the point arrays carry the lateral
one. Its septal copy is ``(1 - alpha, beta)`` on the lines from the cavae
to the valve (``beta`` 0 or 1) and the same value on the roof;
:func:`flat_from_values` recovers it.
"""
from __future__ import annotations

import dataclasses
import functools
from typing import Callable, Optional, Tuple

import numpy as np
import pyvista as pv

from ccdaf.core.uac import cut_ra
from ccdaf.core.uac import pipeline as pl
from ccdaf.core.uac import template_ra as tr

TAG = pl.TAG
REQUIRED = tr.NEEDED

RIGHT = pl.Atrium(layout=tr.LAYOUT, vessels=tr.VESSELS, sleeve_ratio=tr.SLEEVE_RATIO,
                  check_sides=cut_ra.check_sides, anatomy=cut_ra.anatomy,
                  find_cut=cut_ra.find_cut, half_names=("Lateral", "Septal"),
                  roof_first=False)


def atrium_for(tags: np.ndarray, septum=None, aorta=None) -> pl.Atrium:
    """The run for a right atrium with these labels: the CS and the
    appendage left out of the template when absent, and the cut told where
    the atrium touches the left atrium (*septum*) and the aorta (points in
    mm, or None)."""
    present = set(np.unique(np.asarray(tags).astype(int)).tolist())
    if all(L in present for L in tr.OPTIONAL) and septum is None and aorta is None:
        return RIGHT
    return dataclasses.replace(
        RIGHT, layout=tr.layout_for(present), vessels=tr.vessels_for(present),
        find_cut=functools.partial(cut_ra.find_cut, septum=septum, aorta=aorta))


def availability(dataset, contact: bool = False) -> Tuple[bool, str]:
    """Whether right-atrial UAC apply to *dataset*, and if not, why.
    *contact*: whether what the atrium touched is recorded (see
    :mod:`ccdaf.core.uac.cut_ra`)."""
    if dataset is None:
        return False, "Load a mesh first."
    if not isinstance(dataset, pv.PolyData):
        return False, "UAC are computed on an atrial surface, not a volume."
    if TAG not in dataset.cell_data:
        return False, "The surface has no elemTag labels."
    present = set(np.unique(np.asarray(dataset.cell_data[TAG]).astype(int)).tolist())
    missing = [tr.NAMES[L] for L in REQUIRED if L not in present]
    if missing:
        return False, ("Label the right atrium first: missing " + ", ".join(missing)
                       + f" (body {tr.BODY}, SVC {tr.SVC}, IVC {tr.IVC}; CS {tr.CS} and "
                       f"RAA {tr.RAA} when present).")
    if not (contact or present & set(tr.OPTIONAL)):
        return False, cut_ra.NO_SIDE
    return True, ""


def compute(points: np.ndarray, triangles: np.ndarray, tags: np.ndarray,
            options: Optional[pl.Options] = None, *, septum=None, aorta=None,
            on_status: Optional[Callable[[str], None]] = None,
            should_stop: Optional[Callable[[], bool]] = None) -> pl.UacRun:
    """Right-atrial UAC on a labelled surface. *septum* and *aorta*: points
    (mm) where the atrium touches the left atrium and the aorta, or None.
    Raises
    :class:`~ccdaf.core.uac.pipeline.UacError`."""
    run = pl.run_atrium(atrium_for(tags, septum, aorta), points, triangles, tags, options, on_status=on_status,
                        should_stop=should_stop)
    return dataclasses.replace(run, alpha=run.beta, beta=run.alpha)


#: How far from the map's guess the appendage is looked for, along the
#: wall (mm), and how close to an opening it may not be.
GUESS_SEARCH_MM = 35.0
GUESS_RIM_MM = 5.0
#: Smoothing passes for the wall the bulge is measured from: enough to
#: flatten an appendage, so that it stands out.
GUESS_SMOOTH_ITER = 1000

GUESS_NOTE = ("The RAA seed is a guess: the most bulging point near the "
              "appendage's place on a map made without it. Check it, and "
              "re-pick it if it is not inside the appendage.")


def bulge(points: np.ndarray, triangles: np.ndarray,
          n_iter: int = GUESS_SMOOTH_ITER) -> np.ndarray:
    """How far each point stands out of the wall: its distance outward
    (away from the middle of the atrium) from a heavily smoothed copy of
    the surface. An appendage is a pouch, so it stands out most."""
    P = np.asarray(points, float)
    m = pv.PolyData(P, np.c_[np.full(len(triangles), 3), triangles].ravel())
    flat = m.smooth_taubin(n_iter=n_iter, pass_band=0.001, boundary_smoothing=False)
    flat = flat.compute_normals(point_normals=True, cell_normals=False,
                                consistent_normals=True, auto_orient_normals=False,
                                split_vertices=False)
    n = np.asarray(flat.point_data["Normals"])
    Q = np.asarray(flat.points)
    if np.mean(np.sum(n * (Q - Q.mean(0)), axis=1)) < 0:
        n = -n
    return np.sum((P - Q) * n, axis=1)


def guess_raa(points: np.ndarray, triangles: np.ndarray, tags: np.ndarray,
              options: Optional[pl.Options] = None, *, septum=None, aorta=None,
              mm: float = 1.0,
              on_status: Optional[Callable[[str], None]] = None,
              should_stop: Optional[Callable[[], bool]] = None) -> int:
    """A vertex of the surface where the appendage probably is.

    Two steps, because neither works alone:

    1. The atrium is mapped without its appendage (any RAA label becomes
       body), and the vertex nearest the appendage's place on the template
       (:data:`template_ra.RAA_C`) is taken. That is near the appendage,
       but on the 14 published right atria it was inside it on 5 only.
    2. Within :data:`GUESS_SEARCH_MM` of that vertex along the wall, away
       from the openings and the vessels, the point that stands out most
       (:func:`bulge`) is returned. The bulge alone, over the whole wall,
       finds other bumps.

    On the 14 published right atria plus one four-chamber atrium tagged by
    hand, the result was inside the appendage on 12 of 15 (against 5 with
    step 1 alone), and up to 33.5 mm away on the others. The settings were
    chosen on those atria, so expect fewer on new ones: it is a seed for
    the user to check (:data:`GUESS_NOTE`).

    *points* are in mesh units, *mm* the size of one in millimetres;
    *septum* and *aorta* are contact points in mesh units, or None (see
    :func:`ccdaf.core.uac.contact_points`). Raises
    :class:`~ccdaf.core.uac.pipeline.UacError` when the atrium cannot be
    mapped.
    """
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from ccdaf.core.uac.mesh_ops import boundary_loops, graph
    P = np.asarray(points, float) * mm
    T = np.asarray(triangles)
    tags = np.asarray(tags).astype(int)
    scaled = {k: None if v is None else np.asarray(v, float) * mm
              for k, v in (("septum", septum), ("aorta", aorta))}
    run = compute(P, T, np.where(tags == tr.RAA, tr.BODY, tags), options, **scaled,
                  on_status=on_status, should_stop=should_stop)
    best = int(np.argmin(np.hypot(run.alpha - tr.RAA_C[0], run.beta - tr.RAA_C[1])))
    # The run's surface is a repaired copy: back to the vertex it came from.
    start = int(cKDTree(P).query(np.asarray(run.surface.P)[best])[1])

    if on_status is not None:
        on_status("looking for the pouch near the map's guess")
    G = graph(P, T)
    near = dijkstra(G, indices=[start], min_only=True) <= GUESS_SEARCH_MM
    loops = boundary_loops(T)
    if loops:
        rim = np.unique(np.concatenate(loops))
        near &= dijkstra(G, indices=rim, min_only=True) > GUESS_RIM_MM
    vessel = np.unique(T[~np.isin(tags, (tr.BODY, tr.RAA))])
    near[vessel] = False
    candidates = np.where(near)[0]
    if not len(candidates):
        return start
    return int(candidates[np.argmax(bulge(P, T)[candidates])])


def flat_from_values(alpha: np.ndarray, beta: np.ndarray, t: np.ndarray, eps: float = 1e-9):
    """The flat map from the stored right-atrial coordinates; returns what
    :func:`ccdaf.core.uac.pipeline.flat_from_values` returns, with points
    as ``(alpha, beta)``."""
    uv, tri, cells, src = pl.flat_from_values(beta, alpha, t, eps)
    return uv[:, ::-1].copy(), tri, cells, src


__all__ = ["RIGHT", "REQUIRED", "GUESS_NOTE", "GUESS_SEARCH_MM", "GUESS_RIM_MM",
           "GUESS_SMOOTH_ITER", "atrium_for", "availability", "compute", "bulge",
           "guess_raa", "flat_from_values"]
