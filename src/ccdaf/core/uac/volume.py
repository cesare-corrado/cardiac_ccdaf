"""
volume
======
Universal atrial coordinates in the wall of an atrium: α and β carried
through the wall from the surface UAC, and a third coordinate, the depth,
from the endocardium (0) to the epicardium (1). A volume holding both atria
gets each atrium's own (see *Both atria* below).

Following Roney et al. 2023 (*Interface Focus* 13: 20230038, §2.5), with
one change the cut of ccdaf's surface UAC needs.

The input
---------
An atrial volume holding one atrium, whose boundary is labelled (rim,
epicardium, endocardium: :mod:`ccdaf.core.atrial_surfaces`) and whose
tetrahedra carry the atrial regions (body, veins, appendage:
:mod:`ccdaf.core.volume_tags`). A right atrium may lack the CS and the
appendage when what it touched is recorded: the nodes it shares with the
aorta and with left-atrial tissue, from its extraction out of a
four-chamber mesh
(:func:`ccdaf.core.chamber_extract.contact_nodes`; see
:mod:`ccdaf.core.uac.cut_ra`).

The steps
---------
1. **Surface UAC on the endocardium**: :func:`ccdaf.core.uac.compute`,
   unchanged, on the endocardium with the labels of the tetrahedra behind
   it. With ``epicardium="own"`` the epicardium gets its own surface UAC
   too, as in the paper.
2. **Halves through the wall.** The surface UAC open the atrium along a
   cut into a posterior and an anterior half; on the lateral and septal
   lines β jumps from b to 1 − b. Each tetrahedron takes the half of the
   endocardium behind it, by harmonic extension (as the regions do in
   :mod:`ccdaf.core.volume_tags`).
3. **α and β in the wall**, one Laplace problem per half, solved on that
   half's tetrahedra alone: a node on the face between the halves has a
   copy in each, so β keeps its jump instead of being averaged across it.
   Held at the surface UAC of that half on the endocardium (and, with
   ``"own"``, on the epicardium); free (homogeneous Neumann) on the rims,
   on the face between the halves and, with ``"endo"``, on the
   epicardium, so the values run straight out through the wall.
4. **Depth**: Laplace with 0 on the endocardium and 1 on the epicardium,
   free on the rims.

Which epicardium
----------------
Measured on one four-chamber left atrium (wall 2.35 mm, median): the
epicardium's own cut lies a median 2.5 mm from the endocardium's, so the
jump surface runs almost straight through the wall, and the two choices
differ by a median 0.004 in α and 0.002 in β (95%: 0.018, 0.014), more
towards the epicardium. The epicardium's own surface map had 122 folded
triangles (the endocardium's none): ``"own"`` carries those onto the
epicardium, ``"endo"`` does not. ``"endo"`` is the default; it is also what
the paper's published code does.

Both atria
----------
A volume holding the left and the right atrium (extracted together from a
four-chamber mesh, both endocardia labelled, both atria's regions tagged)
is computed one atrium at a time, each on its own tetrahedra, exactly as
that atrium alone: the tetrahedra of the left atrium's labels, then those
of the right's. Where the two touch, the faces between them are each
atrium's epicardium, as they are when that atrium is extracted alone, and
the right atrium knows the left is there (its septal side, see
:mod:`ccdaf.core.uac.cut_ra`). The interatrial bundle was given to one
atrium or the other by the tagging
(:func:`ccdaf.core.chamber_extract.atrium_owner`). α and β of the two atria
are different coordinates, so a node the two share holds the left
atrium's values, as UVC give a node shared by the ventricles to the left;
the cell fields are exact on both sides. Measured on one four-chamber
heart against each atrium extracted and computed alone: the same
coordinates (95% of the tetrahedra within 0.0006 in α and β).

What is written
---------------
Node fields ``uac_alpha``, ``uac_beta`` (on the face between the halves,
the posterior value, as the surface UAC store it) and ``uac_depth``. Cell
fields ``uac_alpha_tet`` and ``uac_beta_tet`` (each tetrahedron's mean in
its own half, exact on both sides of the cut), and ``uac_atrium``: -1 for
a tetrahedron of the left atrium, +1 for the right. The half of each
tetrahedron and the folded ones are counted in the report, not written.

Folded tetrahedra
-----------------
Each tetrahedron belongs wholly to one half, so the face between the
halves follows tetrahedron faces in steps rather than the cut itself, and
a few tetrahedra just on the wrong side are turned inside out. Measured on
one four-chamber left atrium with ``"endo"``: 526 folded (0.24%), 377 of
them touching the face between the halves (3.8% of the tetrahedra there),
114 touching a rim. With ``"own"``: 1,390 (0.62%).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from ccdaf.core import atrial_labels as al
from ccdaf.core import tag_map
from ccdaf.core.laplace import DirichletSystem, stiffness_matrix
from ccdaf.core.orifice_labels import UNITS, guess_unit
from ccdaf.core.surface_labels import (
    EPI, LA_ENDO, LABEL_MASK_FIELD, MASK_BITS, RA_ENDO, face_labels_from_mask,
)
from ccdaf.core.chamber_extract import CONTACT_FIELD, _SOURCE_TAG_MAP, contact_nodes
from ccdaf.core.uac.cut_ra import NO_SIDE
from ccdaf.core.uac.flatten import POSTERIOR
from ccdaf.core.volume_mesh import boundary_surface, is_volume, tetrahedra

ALPHA, BETA, DEPTH = "uac_alpha", "uac_beta", "uac_depth"
ALPHA_TET, BETA_TET = "uac_alpha_tet", "uac_beta_tet"
#: Cell field: -1 for a tetrahedron of the left atrium, +1 for the right.
ATRIUM_TET = "uac_atrium"
SIGN: Dict[str, int] = {"LA": -1, "RA": 1}
#: The value _atrium_of gives a volume holding both atria.
BOTH = "LA+RA"
#: Choices for the epicardium.
FROM_ENDO, OWN = "endo", "own"


class VolumeUacError(RuntimeError):
    """The volume cannot be given UAC, with the reason in words."""


@dataclass
class VolumeUac:
    """A finished run."""

    alpha: np.ndarray          # per node
    beta: np.ndarray
    depth: np.ndarray
    alpha_tet: np.ndarray      # per tetrahedron
    beta_tet: np.ndarray
    half: np.ndarray
    atrium: str
    epicardium: str
    endo_run: object           # the surface UacRun (None for both atria)
    epi_run: Optional[object] = None
    seconds: float = 0.0
    notes: List[str] = field(default_factory=list)
    #: Tetrahedra the coordinates turn inside out (0 is the normal result).
    folded: int = 0
    folded_mask: Optional[np.ndarray] = None
    #: Each atrium's run, for a volume holding both.
    parts: Dict[str, "VolumeUac"] = field(default_factory=dict)
    #: Per tetrahedron, -1 (LA) or +1 (RA).
    owner: Optional[np.ndarray] = None

    def summary(self) -> str:
        which = " and ".join(self.parts) if self.parts else self.atrium
        return (f"Volume UAC of the {which} computed in "
                f"{self.seconds:.0f} s (epicardium "
                f"{'from the endocardium' if self.epicardium == FROM_ENDO else 'with its own UAC'}).")

    def details(self) -> str:
        if self.parts:
            lines = [self.summary()]
            for atrium, part in self.parts.items():
                lines += ["", f"{atrium} ({part.seconds:.0f} s)"]
                lines += part.details().splitlines()[2:]
            lines += [""] + self.notes
            return "\n".join(lines).strip()
        lines = [self.summary(), "", "Endocardium: " + self.endo_run.summary()]
        if self.epi_run is not None:
            lines.append("Epicardium: " + self.epi_run.summary())
        n = np.bincount(self.half, minlength=2)
        names = ("lateral", "septal") if self.atrium == "RA" else ("posterior", "anterior")
        lines.append(f"Tetrahedra: {n[0]:,} {names[0]}, {n[1]:,} {names[1]}; "
                     f"{self.folded:,} folded ({100 * self.folded / max(n.sum(), 1):.2f}%).")
        lines += self.notes
        return "\n".join(lines)


def _atrium_of(grid) -> Tuple[str, str]:
    """``(atrium, reason)``: which atrium the volume is, or "" and why not."""
    if LABEL_MASK_FIELD not in grid.point_data:
        return "", "Label the atrial surfaces first (Actions > Label atrial surfaces…)."
    from ccdaf.core.volume_tags import endocardium_present
    atria = endocardium_present(grid)
    if not atria:
        return "", "Label the atrial surfaces first (Actions > Label atrial surfaces…)."
    elem = np.asarray(grid.cell_data["elemTag"]).astype(int)
    if len(atria) > 1:
        if not np.all(np.isin(elem, al.LA.values + al.RA.values)):
            return "", ("This volume holds both atria: tag the regions of each "
                        "first (Actions > Tag the endocardium…, once per atrium, "
                        "then Apply to volume).")
        for atrium, own in (("LA", al.LA), ("RA", al.RA)):
            tags = set(np.unique(elem[np.isin(elem, own.values)]).tolist())
            why = _missing(atrium, own, tags)
            if why:
                return "", why
        return BOTH, ""
    atrium = atria[0]
    own = al.LA if atrium == "LA" else al.RA
    tags = set(np.unique(elem).tolist())
    why = _missing(atrium, own, tags)
    if why:
        return "", why
    if (atrium == "RA" and not {own.regions[n] for n in ("CS", "RAA")} & tags
            and not len(contact_nodes(grid, "LA"))
            and not len(contact_nodes(grid, name="Ao"))):
        return "", NO_SIDE
    return atrium, ""


def _missing(atrium: str, own, tags) -> str:
    """Why the tetrahedra's regions of *atrium* are not enough, or ""."""
    # A right atrium may lack the CS and the appendage (see
    # ccdaf.core.uac.cut_ra); something must still say which side is septal.
    optional = ({"CS", "RAA"} if atrium == "RA" else set())
    missing = [n for n, v in own.regions.items() if v not in tags and n not in optional]
    if missing:
        return (f"The {atrium} tetrahedra carry no {', '.join(missing)}: tag "
                "the regions first (Actions > Tag the endocardium…).")
    return ""


def availability(dataset) -> Tuple[bool, str]:
    """Whether volume UAC can be computed on *dataset*, and if not, why."""
    if dataset is None or not is_volume(pv.wrap(dataset)):
        return False, "Load an atrial volume first."
    atrium, why = _atrium_of(pv.wrap(dataset))
    return bool(atrium), why


def _surface(grid, surface, labels, key):
    """Points (mesh units), triangles, tags and volume node ids of the
    boundary faces labelled *key*."""
    origin = np.asarray(surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
    tri = np.asarray(surface.faces).reshape(-1, 4)[:, 1:]
    faces = np.where(labels == key)[0]
    nodes, local = np.unique(tri[faces], return_inverse=True)
    tags = np.asarray(surface.cell_data["elemTag"]).astype(int)[faces]
    return (np.asarray(surface.points, dtype=float)[nodes], local.reshape(-1, 3),
            tags, origin[nodes])


def _halves(run, points, vol, atrium: str = "LA"
            ) -> Tuple[Dict[int, Dict[int, Tuple[float, float]]], np.ndarray]:
    """Per half, volume node -> (α, β) of that half; and each repaired
    triangle's half. The repaired surface may copy a point (a pinch, a
    tunnel's cut): copies are matched back to the volume node they sit on;
    a tunnel patch's new centre point has none and is left out.

    The right atrium's run is made in the left atrium's working frame and
    only its point arrays are transposed (see :mod:`ccdaf.core.uac.right`),
    so its halves are turned to the right atrium's (α, β) here. Half 0 is
    then the lateral half (α below 0.5) and half 1 the septal one."""
    P = np.asarray(run.surface.P, dtype=float)
    d, idx = cKDTree(points).query(P)
    tol = 1e-6 * max(float(np.ptp(points, axis=0).max()), 1.0)
    to_vol = np.where(d <= tol, vol[idx], -1)
    att = run.attempt
    n_real = len(P)
    values: Dict[int, Dict[int, Tuple[float, float]]] = {0: {}, 1: {}}
    for h in att.halves:
        side = 0 if h.side == POSTERIOR else 1
        ok = h.nodes < n_real
        uvs = h.uv[ok][:, ::-1] if atrium == "RA" else h.uv[ok]
        for node, uv in zip(h.nodes[ok], uvs):
            v = to_vol[node]
            if v >= 0:
                values[side][int(v)] = (float(uv[0]), float(uv[1]))
    t = np.asarray(run.surface.t)
    face_half = np.zeros(len(t), dtype=int)
    for h in att.halves:
        tri = h.triangles[h.triangles < len(t)]
        face_half[tri] = 0 if h.side == POSTERIOR else 1
    return values, (to_vol[t], face_half)


def _status(cb, text):
    if cb is not None:
        cb(text)


def compute(grid, epicardium: str = FROM_ENDO, *, options=None,
            on_status: Optional[Callable[[str], None]] = None,
            should_stop: Optional[Callable[[], bool]] = None,
            rtol: float = 1e-8) -> VolumeUac:
    """Volume UAC of the atrium, or both atria, *grid* holds (see the
    module notes). Raises :class:`VolumeUacError` with the reason when it
    cannot."""
    grid = pv.wrap(grid)
    atrium, why = _atrium_of(grid)
    if not atrium:
        raise VolumeUacError(why)
    if epicardium not in (FROM_ENDO, OWN):
        raise ValueError(f"epicardium must be {FROM_ENDO!r} or {OWN!r}")
    if atrium == BOTH:
        return _compute_both(grid, epicardium, options=options,
                             on_status=on_status, should_stop=should_stop,
                             rtol=rtol)
    return _compute_one(grid, atrium, epicardium, options=options,
                        on_status=on_status, should_stop=should_stop, rtol=rtol)


def _sub_volume(grid, cells: np.ndarray, face_label, neighbour_tag: int,
                atrium: str = "") -> Tuple[pv.UnstructuredGrid, np.ndarray]:
    """The tetrahedra *cells* of *grid* as an atrium of their own, and the
    id in *grid* of each of its points.

    Its boundary keeps the labels *face_label* gives the faces of *grid*'s
    boundary; a face that was inside *grid* (where the other atrium
    touches) is epicardium, and so is a face of the other atrium's
    endocardium (where shared tissue went to *atrium* by nearness), as
    when *atrium* is extracted alone. A node shared with the rest of
    *grid* is recorded as touching *neighbour_tag* (0: not recorded).
    """
    sub = grid.extract_cells(cells)
    pid = np.asarray(sub.point_data["vtkOriginalPointIds"], dtype=np.int64)
    surface = boundary_surface(sub)
    origin = np.asarray(surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
    tri = pid[origin[np.asarray(surface.faces).reshape(-1, 4)[:, 1:]]]
    labels = face_label(tri)
    if atrium in SIGN:
        other = RA_ENDO if atrium == "LA" else LA_ENDO
        labels = np.where(labels == other, EPI, labels)
    mask = np.zeros(grid.n_points, dtype=np.int32)
    for key, bit in MASK_BITS.items():
        on = labels == key
        if on.any():
            np.bitwise_or.at(mask, tri[on].ravel(), bit)
    sub.point_data[LABEL_MASK_FIELD] = mask[pid]
    if neighbour_tag:
        inside = np.ones(grid.n_cells, dtype=bool)
        inside[cells] = False
        rest = np.zeros(grid.n_points, dtype=bool)
        rest[np.unique(tetrahedra(grid)[inside])] = True
        contact = (np.asarray(sub.point_data[CONTACT_FIELD]).astype(np.int32).copy()
                   if CONTACT_FIELD in sub.point_data else np.zeros(sub.n_points, np.int32))
        contact[rest[pid]] = neighbour_tag
        sub.point_data[CONTACT_FIELD] = contact
    return sub, pid


def _tissue_tag(grid, atrium: str) -> int:
    """A tag of *atrium*'s own wall in the map of the tags *grid* came
    with, or 0."""
    named = tag_map.read(grid)
    if not named and _SOURCE_TAG_MAP in grid.field_data:
        named = tag_map.decode(str(np.asarray(grid.field_data[_SOURCE_TAG_MAP])[0]))
    for t, e in (named or {}).items():
        if e.chambers == (atrium,) and e.role == tag_map.WALL:
            return int(t)
    return 0


def atrium_volumes(grid) -> Tuple[np.ndarray, Dict[str, Tuple[pv.UnstructuredGrid,
                                                              np.ndarray, np.ndarray]]]:
    """A volume holding both atria as two atria of their own.

    Returns each tetrahedron's atrium (-1 LA, +1 RA, from its label) and,
    per atrium, ``(volume, point ids in grid, cell ids in grid)``: its
    tetrahedra with their boundary labelled as when that atrium is
    extracted alone (see :func:`_sub_volume`)."""
    elem = np.asarray(grid.cell_data["elemTag"]).astype(int)
    owner = np.where(np.isin(elem, al.LA.values), SIGN["LA"], SIGN["RA"]).astype(np.int32)
    surface = boundary_surface(grid)
    origin = np.asarray(surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
    whole_tri = np.sort(origin[np.asarray(surface.faces).reshape(-1, 4)[:, 1:]], axis=1)
    whole_lab = face_labels_from_mask(
        surface, np.asarray(grid.point_data[LABEL_MASK_FIELD])[origin])

    def face_label(tri):
        both = np.concatenate([whole_tri, np.sort(tri, axis=1)])
        _u, inverse = np.unique(both, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        found = np.full(inverse.max() + 1, EPI, dtype=whole_lab.dtype)
        found[inverse[:len(whole_tri)]] = whole_lab
        return found[inverse[len(whole_tri):]]

    out = {}
    for atrium, other in (("LA", "RA"), ("RA", "LA")):
        cells = np.where(owner == SIGN[atrium])[0]
        sub, pid = _sub_volume(grid, cells, face_label, _tissue_tag(grid, other),
                               atrium)
        out[atrium] = (sub, pid, cells)
    return owner, out


def own_values(grid, atrium: str, sub, pid: np.ndarray, cells: np.ndarray,
               rtol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """α, β and depth of *atrium* on the points of its own volume *sub*
    (from :func:`atrium_volumes`), read from a biatrial *grid* with volume
    UAC.

    A node both atria share holds the LA's values. The RA's own are found
    again exactly: in the RA's run those nodes were free (they lie on the
    faces where the atria touch, its epicardium, with α and β carried from
    the endocardium), so solving Laplace in each half of the RA with every
    other node held at its value gives them back. Depth is 1 there for
    both atria (each one's epicardium). With the epicardium's own UAC the
    RA's values there were held instead, and this is an approximation."""
    alpha = np.asarray(grid.point_data[ALPHA], dtype=float)[pid].copy()
    beta = np.asarray(grid.point_data[BETA], dtype=float)[pid].copy()
    depth = np.asarray(grid.point_data[DEPTH], dtype=float)[pid].copy()
    if atrium == "LA":
        return alpha, beta, depth
    tets = tetrahedra(grid)
    mine = np.zeros(grid.n_cells, dtype=bool)
    mine[cells] = True
    shared_mask = np.zeros(grid.n_points, dtype=bool)
    shared_mask[np.intersect1d(np.unique(tets[mine]), np.unique(tets[~mine]))] = True
    if not shared_mask.any():
        return alpha, beta, depth
    X = np.asarray(sub.points, dtype=float)
    local = tetrahedra(sub)
    shared = shared_mask[pid]
    # Each tetrahedron's half. The right atrium's halves are lateral (α
    # below 0.5) and septal, and where they meet on the lines from the
    # cavae to the valve α jumps from a to 1 - a; half 0 (lateral) is
    # written last, as in the run, so it wins on that cut.
    lateral = np.asarray(grid.cell_data[ALPHA_TET], dtype=float)[cells] < 0.5
    for side in (~lateral, lateral):
        if not side.any():
            continue
        nodes, loc = np.unique(local[side], return_inverse=True)
        loc = loc.reshape(-1, 4)
        free = shared[nodes]
        if not free.any() or free.all():
            continue
        held = np.where(~free)[0]
        system = DirichletSystem(stiffness_matrix(X[nodes], loc), held)
        a, _ = system.solve(alpha[nodes][held], rtol=rtol)
        b, _ = system.solve(beta[nodes][held], rtol=rtol)
        alpha[nodes[free]], beta[nodes[free]] = a[free], b[free]
    depth[shared] = 1.0
    return alpha, beta, depth


def _compute_both(grid, epicardium: str, *, options=None, on_status=None,
                  should_stop=None, rtol: float = 1e-8) -> VolumeUac:
    """Both atria, each on its own tetrahedra; see *Both atria*."""
    t0 = time.time()
    owner, volumes = atrium_volumes(grid)
    tets = tetrahedra(grid)
    shared = np.intersect1d(np.unique(tets[owner == SIGN["LA"]]),
                            np.unique(tets[owner == SIGN["RA"]]))
    parts: Dict[str, VolumeUac] = {}
    subs = {}
    for atrium in ("LA", "RA"):
        sub, pid, cells = volumes[atrium]
        status = None if on_status is None else (
            lambda text, a=atrium: on_status(f"{a}: {text}"))
        parts[atrium] = _compute_one(sub, atrium, epicardium, options=options,
                                     on_status=status, should_stop=should_stop,
                                     rtol=rtol)
        subs[atrium] = (cells, pid)

    alpha = np.full(grid.n_points, np.nan)
    beta = np.full(grid.n_points, np.nan)
    depth = np.full(grid.n_points, np.nan)
    alpha_tet = np.full(grid.n_cells, np.nan)
    beta_tet = np.full(grid.n_cells, np.nan)
    half = np.zeros(grid.n_cells, dtype=np.int32)
    folded_mask = np.zeros(grid.n_cells, dtype=bool)
    for atrium in ("RA", "LA"):                  # the left written last: it wins
        part, (cells, pid) = parts[atrium], subs[atrium]
        alpha[pid], beta[pid], depth[pid] = part.alpha, part.beta, part.depth
        alpha_tet[cells], beta_tet[cells] = part.alpha_tet, part.beta_tet
        half[cells] = part.half
        if part.folded_mask is not None:
            folded_mask[cells] = part.folded_mask
    notes = [f"{len(shared):,} nodes shared by the two atria hold the LA's "
             "values; the tetrahedron fields hold each atrium's own."]
    return VolumeUac(alpha=alpha, beta=beta, depth=depth, alpha_tet=alpha_tet,
                     beta_tet=beta_tet, half=half, atrium=BOTH,
                     epicardium=epicardium, endo_run=None,
                     seconds=time.time() - t0, notes=notes,
                     folded=int(folded_mask.sum()), folded_mask=folded_mask,
                     parts=parts, owner=owner)


def _compute_one(grid, atrium: str, epicardium: str, *, options=None,
                 on_status=None, should_stop=None, rtol: float = 1e-8
                 ) -> VolumeUac:
    from ccdaf.core import uac as uac_core

    t0 = time.time()
    mm = UNITS[guess_unit(grid)]
    surface = boundary_surface(grid)
    origin = np.asarray(surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
    labels = face_labels_from_mask(
        surface, np.asarray(grid.point_data[LABEL_MASK_FIELD])[origin])
    endo_key = LA_ENDO if atrium == "LA" else RA_ENDO

    contact = {}
    if atrium == "RA":
        for key, v in uac_core.contact_points(grid).items():
            contact[key] = None if v is None else v * mm

    def surface_uac(key, what):
        P, T, tags, vol = _surface(grid, surface, labels, key)
        _status(on_status, f"Surface UAC on the {what}…")
        try:
            run = uac_core.compute(P * mm, T, tags, options, **contact,
                                   on_status=on_status, should_stop=should_stop)
        except uac_core.UacError as exc:
            raise VolumeUacError(f"The {what}'s surface UAC failed: {exc}") from None
        return run, *_halves(run, P * mm, vol, atrium)

    endo_run, endo_values, (endo_tri, endo_half) = surface_uac(endo_key, "endocardium")
    epi_run, epi_values = None, {0: {}, 1: {}}
    if epicardium == OWN:
        epi_run, epi_values, _ = surface_uac(EPI, "epicardium")

    if should_stop is not None and should_stop():
        raise VolumeUacError("Stopped.")
    _status(on_status, "Carrying the halves through the wall…")
    X = np.asarray(grid.points, dtype=float) * mm
    tets = tetrahedra(grid)
    K = stiffness_matrix(X, tets)
    # Each endocardial node's half: the half most of its triangles are in.
    ok = (endo_tri >= 0).all(1)
    count = np.zeros((grid.n_points, 2))
    for k in range(3):
        np.add.at(count, (endo_tri[ok, k], endo_half[ok]), 1)
    held = np.where(count.sum(1) > 0)[0]
    u, _ = DirichletSystem(K, held).solve(
        (count[held, 1] > count[held, 0]).astype(float), rtol=rtol)
    half = (u[tets].mean(1) > 0.5).astype(np.int32)

    _status(on_status, "Solving the depth…")
    endo_nodes = np.unique(origin[np.asarray(surface.faces).reshape(-1, 4)[:, 1:][labels == endo_key]])
    epi_nodes = np.setdiff1d(np.unique(origin[np.asarray(surface.faces).reshape(-1, 4)[:, 1:][labels == EPI]]),
                             endo_nodes)
    held = np.concatenate([endo_nodes, epi_nodes])
    values = np.r_[np.zeros(len(endo_nodes)), np.ones(len(epi_nodes))]
    order = np.argsort(held)
    depth, _ = DirichletSystem(K, held[order]).solve(values[order], rtol=rtol)
    depth = np.clip(depth, 0.0, 1.0)

    _status(on_status, "Solving α and β in each half…")
    alpha = np.full(grid.n_points, np.nan)
    beta = np.full(grid.n_points, np.nan)
    alpha_tet = np.empty(len(tets))
    beta_tet = np.empty(len(tets))
    jac = np.empty(len(tets))
    for side in (1, 0):                          # posterior written last: it wins
        sel = half == side
        if not sel.any():
            continue
        sub = tets[sel]
        nodes, loc = np.unique(sub, return_inverse=True)
        loc = loc.reshape(-1, 4)
        position = {int(n): i for i, n in enumerate(nodes)}
        fixed: Dict[int, Tuple[float, float]] = {}
        for source in (endo_values[side], epi_values[side]):
            for n, v in source.items():
                if n in position:
                    fixed[position[n]] = v
        if not fixed:
            raise VolumeUacError("A half of the wall has no endocardium.")
        idx = np.array(sorted(fixed))
        vals = np.array([fixed[i] for i in idx])
        system = DirichletSystem(stiffness_matrix(X[nodes], loc), idx)
        a, _ = system.solve(vals[:, 0], rtol=rtol)
        b, _ = system.solve(vals[:, 1], rtol=rtol)
        alpha[nodes], beta[nodes] = a, b
        alpha_tet[sel], beta_tet[sel] = a[loc].mean(1), b[loc].mean(1)
        jac[sel] = _jacobians(X[nodes], loc, a, b, depth[nodes])
    _keep_held(alpha, beta, (endo_values[1], epi_values[1]),
               (endo_values[0], epi_values[0]))

    # A tetrahedron is folded when (α, β, depth) turn it inside out: its
    # Jacobian has the sign opposite to most tetrahedra's.
    big = np.abs(jac) > 1e-12 * np.abs(jac).max()
    folded_mask = big & (np.sign(jac) == -np.sign(np.median(jac[big])))
    folded = int(folded_mask.sum())
    notes = []
    if epi_run is not None and epi_run.attempt.folded_real:
        notes.append(f"The epicardium's surface map has {epi_run.attempt.folded_real} "
                     "folded triangles, carried onto the epicardium of the volume.")
    return VolumeUac(alpha=alpha, beta=beta, depth=depth, alpha_tet=alpha_tet,
                     beta_tet=beta_tet, half=half, atrium=atrium,
                     epicardium=epicardium, endo_run=endo_run, epi_run=epi_run,
                     seconds=time.time() - t0, notes=notes, folded=folded,
                     folded_mask=folded_mask,
                     owner=np.full(len(tets), SIGN[atrium], dtype=np.int32))


def _keep_held(alpha: np.ndarray, beta: np.ndarray, *sides) -> None:
    """Put back the surface values each half holds, in place; *sides* are
    each half's sources of node -> (α, β), the posterior's last.

    A surface node one half holds can also lie on a tetrahedron of the
    other half, whose solve leaves it free and writes its own value there;
    near the cut that value can be far from the held one and flip the
    node's triangles on the endocardium's flat map. All of its surface triangles are in the half that holds it, so it keeps
    that half's value; on the cut, held by both, the posterior's.

    A surface node no half holds (the repair dropped it) is free in both
    solves and can overshoot the map's edge by about 0.005: it is put back
    on the edge, so α and β stay in [0, 1]."""
    for sources in sides:
        for source in sources:
            if source:
                n = np.fromiter(source.keys(), dtype=np.int64, count=len(source))
                v = np.array(list(source.values()), dtype=float)
                alpha[n], beta[n] = v[:, 0], v[:, 1]
    np.clip(alpha, 0.0, 1.0, out=alpha)
    np.clip(beta, 0.0, 1.0, out=beta)


def _jacobians(X: np.ndarray, tets: np.ndarray, *fields: np.ndarray) -> np.ndarray:
    """Per tetrahedron, det of the gradient of the three *fields*."""
    e = X[tets[:, 1:]] - X[tets[:, :1]]                     # (n, 3, 3) edges
    grads = []
    for f in fields:
        df = f[tets[:, 1:]] - f[tets[:, :1]]                # (n, 3)
        grads.append(np.linalg.solve(e, df[..., None])[..., 0])
    return np.linalg.det(np.stack(grads, axis=1))


def write(grid, result: VolumeUac):
    """*grid* with the volume UAC fields added (in place, and returned)."""
    grid.point_data[ALPHA] = result.alpha
    grid.point_data[BETA] = result.beta
    grid.point_data[DEPTH] = result.depth
    grid.cell_data[ALPHA_TET] = result.alpha_tet
    grid.cell_data[BETA_TET] = result.beta_tet
    owner = result.owner
    if owner is None and result.atrium in SIGN:
        owner = np.full(grid.n_cells, SIGN[result.atrium], dtype=np.int32)
    if owner is not None:
        grid.cell_data[ATRIUM_TET] = owner
    return grid


def written_names() -> Tuple[str, ...]:
    return (ALPHA, BETA, DEPTH, ALPHA_TET, BETA_TET, ATRIUM_TET)


__all__ = ["ALPHA", "BETA", "DEPTH", "ALPHA_TET", "BETA_TET", "ATRIUM_TET",
           "atrium_volumes", "own_values",
           "FROM_ENDO", "OWN", "VolumeUacError", "VolumeUac", "availability",
           "compute", "write", "written_names"]
