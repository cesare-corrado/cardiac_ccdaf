"""
volume_fibres
=============
Fibres in the wall of an atrial volume, turning smoothly from the
endocardial atlas fibres to the epicardial ones through the wall.

Needs the volume UAC (:mod:`ccdaf.core.uac.volume`) and the labelled
surfaces.

The steps
---------
1. **Fibres on the two surfaces.** The endocardial atlas is mapped onto the
   volume's endocardium and the epicardial atlas onto its epicardium, by
   the surface mapping (:func:`ccdaf.core.uac.fibres.map_layer`),
   unchanged. Each surface reads its α and β from the volume's nodes,
   stored as the surface UAC store them (a node on the cut keeps its
   posterior value), so the flat map is built the same way.
2. **Into each tetrahedron:** the fibre of the endocardial triangle and of
   the epicardial triangle nearest its centre. This is what the published
   code of Roney et al. 2023 does.
3. **Through the wall:** instead of switching from the endocardial to the
   epicardial fibre at half depth, the fibre turns by an angle that grows
   linearly with the depth d (0 endocardium, 1 epicardium), in the plane
   of the wall. With n the unit gradient of the depth (the direction
   through the wall), both fibres are projected onto the plane normal to
   n, the epicardial one is flipped if needed (a fibre is a line, not an
   arrow), and the endocardial one is turned about n by d times the angle
   between them.
4. **Sheet:** n. The fibre is normal to it by construction. A tetrahedron
   whose four nodes lie on one surface has a flat depth and no n of its
   own: it takes its neighbours' sheet.

Fibres are written as ``fiber`` and ``sheet`` on the tetrahedra, the
names the ventricular fibres use, so the CARP export writes them as they
are.

Both atria, and Bachmann's bundle
---------------------------------
A volume holding both atria (see *Both atria* in
:mod:`ccdaf.core.uac.volume`) is done one atrium at a time, each on its
own tetrahedra with its own α, β and depth, exactly as that atrium alone.

Then Bachmann's bundle (BB), the band of muscle that carries activation
from the right atrium to the left, gets fibres of its own. The atlas
cannot give them: they cross from one atrium's coordinates to the
other's. Anatomically, BB runs from the right atrium at the superior vena
cava, across the groove between the atria, along the anterior wall of the
left atrium to the base of its appendage (Wachter et al. 2015, *Curr. Dir.
Biomed. Eng.* 1: 409-412; Labarthe et al. 2014, *Europace* 16: iv21-iv29).
Four-chamber segmentations tag a much larger sheet of wall "BB" and stop
short of the appendage, so the band is drawn from the anatomy instead:

1. **Its path**: the shortest path over the outer epicardium from the
   SVC's ring (where the SVC region meets the RA body) to the LAA's ring
   (where the LAA meets the LA body). Its ends are the anterior SVC
   junction and the base of the appendage.
2. **The band**: every tetrahedron whose nearest epicardial node lies
   within half the band's width (:data:`BAND_MM`, about the width
   Wachter et al. give) of the path, over the epicardium, and whose
   centre is within half the width of the path: a bundle under the
   epicardium, across the whole wall under the path. Without the second
   condition the band reached deep into the septum where it crosses the
   groove between the atria, and there its direction did not follow the
   path (on one heart, 13% of the band more than 45° off, 8% with it).
3. **Its fibres**: Laplace inside the band, held along the path at the
   share of its length travelled from the SVC end; the fibre is the
   gradient, turned into the plane of the wall (normal to the sheet). Held
   along the whole path rather than at its two ends only, the direction
   follows the path to its ends instead of fanning out there. The sheet
   stays the direction through the wall.

The band is written as the cell field ``bb_band`` (1 in it, 0 elsewhere);
``elemTag`` is not changed. The CARP export can write it as a region tag
of its own.

Septal insulation
-----------------
Where the atria touch they share nodes, and a simulation conducts through
any node its elements share: activation would cross the whole contact,
not only Bachmann's bundle. The LA's tetrahedra that touch a shared node,
outside the band, are marked in the cell field ``septal_insulation``; the
CARP export can tag them, and a near-zero conductivity there leaves the
band as the only bridge. One layer on one side is enough: no other LA
tetrahedron holds a shared node, so outside the band no conducting LA
element shares a node with an RA one. The LA side is chosen because its
wall is usually the thicker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pyvista as pv
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ccdaf.core.carp_export import BAND_FIELD, INSULATION_FIELD
from ccdaf.core.chamber_extract import _shared_faces
from ccdaf.core.surface_labels import (
    EPI, LA_ENDO, LABEL_MASK_FIELD, RA_ENDO, face_labels_from_mask,
)
from ccdaf.core.uac import fibres as surface_fibres
from ccdaf.core.uac import volume as vuac
from ccdaf.core.volume_mesh import boundary_surface, is_volume, tetrahedra

FIBRE, SHEET = "fiber", "sheet"
#: Cell field: 1 in Bachmann's bundle, 0 elsewhere.
BB_BAND = BAND_FIELD
#: Cell field: 1 in the layer insulating the atria outside the band.
INSULATION = INSULATION_FIELD
#: The band's width, mm.
BAND_MM: float = 8.6


@dataclass
class VolumeFibres:
    """What :func:`compute` produced."""

    fibre: np.ndarray            # (n_tets, 3) unit
    sheet: np.ndarray            # (n_tets, 3) unit
    reports: List[object] = field(default_factory=list)   # FibreReport per surface
    turn_deg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Tetrahedra with a flat depth that took their neighbours' sheet.
    filled: int = 0
    #: Per tetrahedron, 1 in Bachmann's bundle (both atria only).
    band: Optional[np.ndarray] = None
    #: Per tetrahedron, 1 in the septal insulation (both atria only).
    insulation: Optional[np.ndarray] = None
    notes: List[str] = field(default_factory=list)

    def lines(self) -> List[str]:
        out = list(self.notes)
        out += [ln for r in self.reports for ln in r.lines()]
        if len(self.turn_deg):
            q = np.percentile(self.turn_deg, [50, 90])
            out.append(f"Endocardial to epicardial fibre turn through the wall: "
                       f"median {q[0]:.0f}°, 90% {q[1]:.0f}°.")
        if self.filled:
            out.append(f"{self.filled} tetrahedra lying flat on one surface took "
                       "their neighbours' sheet.")
        return out


#: Why a volume holding both atria gets no fibres yet.
BOTH_ATRIA = ("This volume holds both atria: compute their volume UAC first "
              "(Actions > Compute UAC…), which says which atrium each "
              "tetrahedron is in.")


def availability(dataset) -> Tuple[bool, str]:
    """Whether volume fibres can be computed on *dataset*, and if not, why."""
    if dataset is None or not is_volume(pv.wrap(dataset)):
        return False, "Load an atrial volume first."
    grid = pv.wrap(dataset)
    if vuac.DEPTH not in grid.point_data or vuac.ALPHA not in grid.point_data:
        return False, "Compute the volume UAC first (Actions > Compute UAC…)."
    if LABEL_MASK_FIELD not in grid.point_data:
        return False, "Label the atrial surfaces first."
    from ccdaf.core.volume_tags import endocardium_present
    if len(endocardium_present(grid)) > 1 and vuac.ATRIUM_TET not in grid.cell_data:
        return False, BOTH_ATRIA
    return True, ""


def _surface_with_uac(grid, surface, labels, key) -> Tuple[pv.PolyData, np.ndarray]:
    """The boundary faces labelled *key* as a surface carrying the volume's
    α and β on its points and the tetrahedra's labels on its faces; and
    the face centres."""
    origin = np.asarray(surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
    tri = np.asarray(surface.faces).reshape(-1, 4)[:, 1:]
    faces = np.where(labels == key)[0]
    nodes, local = np.unique(tri[faces], return_inverse=True)
    local = local.reshape(-1, 3)
    out = pv.PolyData(np.asarray(surface.points, dtype=float)[nodes],
                      np.hstack([np.full((len(local), 1), 3), local]).ravel())
    out.point_data[vuac.ALPHA] = np.asarray(grid.point_data[vuac.ALPHA])[origin[nodes]]
    out.point_data[vuac.BETA] = np.asarray(grid.point_data[vuac.BETA])[origin[nodes]]
    out.cell_data["elemTag"] = np.asarray(surface.cell_data["elemTag"])[faces]
    return out, np.asarray(out.points)[local].mean(1)


def _depth_gradient(points: np.ndarray, tets: np.ndarray, depth: np.ndarray
                    ) -> np.ndarray:
    """Per tetrahedron, the gradient of the (linear) depth."""
    e = points[tets[:, 1:]] - points[tets[:, :1]]
    dd = depth[tets[:, 1:]] - depth[tets[:, :1]]
    return np.linalg.solve(e, dd[..., None])[..., 0]


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-12, v / n, np.nan)


def blend(f_endo: np.ndarray, f_epi: np.ndarray, normal: np.ndarray,
          depth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The fibre at *depth*: *f_endo* turned about *normal* towards *f_epi*
    by *depth* times the angle between them, both first projected onto the
    plane normal to *normal*. Returns the fibres and the full angles (deg).
    """
    n = _unit(normal)
    a = _unit(f_endo - np.sum(f_endo * n, 1, keepdims=True) * n)
    b = _unit(f_epi - np.sum(f_epi * n, 1, keepdims=True) * n)
    # A fibre is a line: take the epicardial direction nearer the endocardial.
    flip = np.sum(a * b, 1) < 0
    b[flip] *= -1
    angle = np.arctan2(np.sum(n * np.cross(a, b), 1), np.sum(a * b, 1))
    t = np.clip(depth, 0.0, 1.0) * angle
    f = (np.cos(t)[:, None] * a + np.sin(t)[:, None] * np.cross(n, a))
    return _unit(f), np.degrees(np.abs(angle))


def compute(grid, band_mm: float = BAND_MM) -> VolumeFibres:
    """Fibres and sheets of an atrial volume with volume UAC; on a volume
    holding both atria, each atrium's and Bachmann's bundle (*band_mm*
    wide).

    Raises ``ValueError`` (or the atlas' ``AtlasError``) saying why not."""
    grid = pv.wrap(grid)
    ok, why = availability(grid)
    if not ok:
        raise ValueError(why)
    surface = boundary_surface(grid)
    origin = np.asarray(surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
    labels = face_labels_from_mask(
        surface, np.asarray(grid.point_data[LABEL_MASK_FIELD])[origin])
    if np.any(labels == LA_ENDO) and np.any(labels == RA_ENDO):
        return _compute_both(grid, surface, labels, band_mm)
    return _compute_one(grid, surface, labels)


def _compute_both(grid, surface, labels, band_mm: float) -> VolumeFibres:
    """Each atrium on its own tetrahedra, then the band."""
    n = grid.n_cells
    fibre = np.zeros((n, 3))
    sheet = np.zeros((n, 3))
    reports, turns, filled, notes = [], [], 0, []
    owner, volumes = vuac.atrium_volumes(grid)
    for atrium in ("LA", "RA"):
        sub, pid, cells = volumes[atrium]
        a, b, d = vuac.own_values(grid, atrium, sub, pid, cells)
        sub.point_data[vuac.ALPHA], sub.point_data[vuac.BETA] = a, b
        sub.point_data[vuac.DEPTH] = d
        sub_surface = boundary_surface(sub)
        o = np.asarray(sub_surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
        part = _compute_one(sub, sub_surface, face_labels_from_mask(
            sub_surface, np.asarray(sub.point_data[LABEL_MASK_FIELD])[o]),
            endo_key=LA_ENDO if atrium == "LA" else RA_ENDO)
        fibre[cells], sheet[cells] = part.fibre, part.sheet
        reports += part.reports
        turns.append(part.turn_deg)
        filled += part.filled
    bb = bachmann_band(grid, surface, labels, band_mm)
    band = bb.band
    notes += bb.notes
    if band.any():
        with np.errstate(all="ignore"):
            along = _band_direction(grid, bb)
            n_ = sheet[band]
            f = _unit(along - np.sum(along * n_, 1, keepdims=True) * n_)
        fibre[band] = f
        # A nearly flat tetrahedron has no gradient of its own: it takes
        # its neighbours' direction along the band.
        if not np.isfinite(fibre).all():
            _faces, a, b = _shared_faces(tetrahedra(grid))
            _fill_from_neighbours(fibre, a, b)
            n_ = sheet[band]
            with np.errstate(all="ignore"):
                f = _unit(fibre[band] - np.sum(fibre[band] * n_, 1, keepdims=True) * n_)
            fibre[band] = np.where(np.isfinite(f).all(1, keepdims=True), f, fibre[band])
            fibre[~np.isfinite(fibre).all(1)] = 0.0
    insulation, why = septal_insulation(grid, owner, band)
    notes += why
    return VolumeFibres(fibre=fibre, sheet=sheet, reports=reports,
                        turn_deg=np.concatenate(turns) if turns else np.zeros(0),
                        filled=filled, band=band.astype(np.int32),
                        insulation=insulation.astype(np.int32), notes=notes)


def septal_insulation(grid, owner: np.ndarray, band: np.ndarray
                      ) -> Tuple[np.ndarray, List[str]]:
    """The LA tetrahedra (*owner* -1) holding a node the RA (+1) also
    holds, outside *band*; and notes saying what it leaves connected.

    See the module notes for why one layer on the LA side is enough."""
    tets = tetrahedra(grid)
    owner = np.asarray(owner)
    band = np.asarray(band, dtype=bool)
    la, ra = owner < 0, owner > 0
    shared = np.intersect1d(np.unique(tets[la]), np.unique(tets[ra]))
    if not len(shared):
        return np.zeros(len(tets), dtype=bool), []
    touch = np.zeros(grid.n_points, dtype=bool)
    touch[shared] = True
    insulation = la & touch[tets].any(1) & ~band
    count = int(insulation.sum())
    notes = [f"Septal insulation: {count:,} LA tetrahedra "
             f"({100 * count / max(int(la.sum()), 1):.1f}% of the LA) at the "
             f"{len(shared):,} nodes the atria share, outside the band."]
    if bridged(tets, owner, ~insulation, grid.n_points):
        if band.any() and bridged(tets, owner, ~insulation & ~band, grid.n_points):
            notes.append("The atria still meet outside Bachmann's bundle.")
    else:
        notes.append("With the insulation the atria do not meet at all: "
                     "there is no Bachmann's bundle to join them.")
    return insulation, notes


def bridged(tets: np.ndarray, owner: np.ndarray, conducting: np.ndarray,
            n_points: int) -> bool:
    """Whether the *conducting* tetrahedra join an LA one to an RA one
    through nodes they share."""
    idx = np.where(conducting)[0]
    if not len(idx):
        return False
    rows = np.repeat(np.arange(len(idx)), 4)
    incidence = sp.csr_matrix((np.ones(rows.size), (rows, tets[idx].ravel())),
                              shape=(len(idx), n_points))
    adjacency = sp.bmat([[None, incidence], [incidence.T, None]]).tocsr()
    _n, label = connected_components(adjacency, directed=False)
    label = label[:len(idx)]
    return bool(np.intersect1d(label[owner[idx] < 0], label[owner[idx] > 0]).size)


def _epicardium_graph(grid, surface, labels):
    """The outer epicardium's nodes (ids in *grid*) and its edge graph."""
    import scipy.sparse as sp
    origin = np.asarray(surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
    tri = origin[np.asarray(surface.faces).reshape(-1, 4)[:, 1:]][labels == EPI]
    nodes, local = np.unique(tri, return_inverse=True)
    local = local.reshape(-1, 3)
    e = np.concatenate([local[:, [0, 1]], local[:, [1, 2]], local[:, [2, 0]]])
    X = np.asarray(grid.points, dtype=float)[nodes]
    w = np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 1e-12)
    g = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(nodes),) * 2).tocsr()
    return nodes, g.maximum(g.T)


def _ring(grid, region: int, body: int) -> np.ndarray:
    """Nodes shared by tetrahedra labelled *region* and *body*."""
    tets = tetrahedra(grid)
    elem = np.asarray(grid.cell_data["elemTag"]).astype(int)
    return np.intersect1d(np.unique(tets[elem == region]), np.unique(tets[elem == body]))


@dataclass
class Band:
    """Bachmann's bundle, as :func:`bachmann_band` found it."""

    band: np.ndarray                 # per tetrahedron, bool
    path: np.ndarray                 # node ids, SVC end first
    half_width: float                # mesh units
    notes: List[str] = field(default_factory=list)


def bachmann_band(grid, surface, labels, band_mm: float = BAND_MM) -> Band:
    """Bachmann's bundle in a volume holding both atria (see the module
    notes). Empty, with the reason in its notes, when it cannot be drawn."""
    from scipy.sparse.csgraph import dijkstra
    from ccdaf.core import atrial_labels as al
    from ccdaf.core.orifice_labels import UNITS, guess_unit

    band = np.zeros(grid.n_cells, dtype=bool)
    none = np.zeros(0, dtype=np.int64)
    nodes, g = _epicardium_graph(grid, surface, labels)
    pos = np.full(grid.n_points, -1)
    pos[nodes] = np.arange(len(nodes))
    svc = pos[_ring(grid, al.RA.regions["SVC"], al.RA.body)]
    laa = pos[_ring(grid, al.LA.regions["LAA"], al.LA.body)]
    svc, laa = svc[svc >= 0], laa[laa >= 0]
    if not len(svc) or not len(laa):
        missing = " and ".join(n for n, r in (("SVC", svc), ("LAA", laa)) if not len(r))
        return Band(band, none, 0.0, [f"No Bachmann's bundle: the {missing} ring "
                                      "is not on the epicardium (tag the regions first)."])
    dist, pred, _src = dijkstra(g, indices=svc, min_only=True,
                                return_predecessors=True)
    end = laa[np.argmin(dist[laa])]
    if not np.isfinite(dist[end]):
        return Band(band, none, 0.0, ["No Bachmann's bundle: no path over the "
                                      "epicardium joins the SVC and the LAA."])
    path = [end]
    while pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    path = np.asarray(path[::-1])
    mm = UNITS[guess_unit(grid)]
    half = 0.5 * band_mm / mm
    near = dijkstra(g, indices=path, min_only=True, limit=half) <= half
    X = np.asarray(grid.points, dtype=float)
    centres = X[tetrahedra(grid)].mean(1)
    _d, j = cKDTree(X[nodes]).query(centres)
    # Under the strip, and no deeper than half the width from the path: a
    # bundle under the epicardium, not the septum beneath it where the
    # band crosses the groove between the atria.
    dense = _resample(X[nodes[path]], 0.25 * half)
    reach, _k = cKDTree(dense).query(centres, distance_upper_bound=half)
    band = near[j] & np.isfinite(reach)
    # One piece: the one holding the path's ends.
    if band.any():
        from scipy.sparse.csgraph import connected_components
        import scipy.sparse as sp
        _f, a, b = _shared_faces(tetrahedra(grid))
        both = band[a] & band[b]
        cg = sp.coo_matrix((np.ones(int(both.sum())), (a[both], b[both])),
                           shape=(grid.n_cells,) * 2)
        _k, comp = connected_components(cg, directed=False)
        keep = np.unique(comp[band & np.isin(j, path[[0, -1]])])
        band &= np.isin(comp, keep)
    length = float(dist[end]) * mm
    notes = [f"Bachmann's bundle: a {band_mm:g} mm band along {length:.0f} mm "
             f"of epicardium from the SVC to the LAA, {int(band.sum()):,} "
             f"tetrahedra ({100 * band.mean():.1f}% of the volume)."]
    share = _share_in_tag(grid, band, "BB")
    if share is not None:
        notes.append(f"{100 * share:.0f}% of the band lies in the tissue tagged "
                     "BB, the rest beyond it.")
    return Band(band, nodes[path], half, notes)


def _resample(P: np.ndarray, step: float) -> np.ndarray:
    """Points along the polyline *P* no more than *step* apart."""
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / max(step, 1e-12))))
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.concatenate(out)


def _band_direction(grid, bb: Band) -> np.ndarray:
    """Per tetrahedron of the band, the gradient of Laplace solved inside
    it, held along the path at the distance travelled from its SVC end (as
    a share of its length): the band's direction follows the path all the
    way, with no fan at its ends."""
    from ccdaf.core.laplace import DirichletSystem, stiffness_matrix
    X = np.asarray(grid.points, dtype=float)
    tets = tetrahedra(grid)[bb.band]
    nodes, loc = np.unique(tets, return_inverse=True)
    loc = loc.reshape(-1, 4)
    step = np.linalg.norm(np.diff(X[bb.path], axis=0), axis=1)
    along = np.r_[0.0, np.cumsum(step)] / max(step.sum(), 1e-12)
    pos = np.searchsorted(nodes, bb.path)
    on = (pos < len(nodes)) & (nodes[np.minimum(pos, len(nodes) - 1)] == bb.path)
    held, order = np.unique(pos[on], return_index=True)
    u, _ = DirichletSystem(stiffness_matrix(X[nodes], loc), held).solve(
        along[on][order], rtol=1e-10)
    return _depth_gradient(X[nodes], loc, u)


def _share_in_tag(grid, band: np.ndarray, name: str) -> Optional[float]:
    """The share of *band* in tissue the volume came tagged *name*."""
    from ccdaf.core import tag_map
    from ccdaf.core.chamber_extract import _SOURCE_TAG_MAP
    if "sourceTag" not in grid.cell_data or _SOURCE_TAG_MAP not in grid.field_data \
            or not band.any():
        return None
    named = tag_map.decode(str(np.asarray(grid.field_data[_SOURCE_TAG_MAP])[0]))
    tags = [t for t, e in named.items() if e.name == name]
    if not tags:
        return None
    src = np.asarray(grid.cell_data["sourceTag"]).astype(int)
    return float(np.isin(src[band], tags).mean())


def _compute_one(grid, surface, labels, endo_key: Optional[int] = None
                 ) -> VolumeFibres:
    """One atrium: see the module notes. *endo_key* names its endocardium:
    an atrium cut from a volume holding both may have a few faces of the
    other's (where shared tissue went to it by nearness)."""
    if endo_key is None:
        endo_key = LA_ENDO if np.any(labels == LA_ENDO) else RA_ENDO

    reports = []
    picked = []
    tets = tetrahedra(grid)
    X = np.asarray(grid.points, dtype=float)
    centres = X[tets].mean(1)
    for key, layer in ((endo_key, "endo"), (EPI, "epi")):
        surf, face_centres = _surface_with_uac(grid, surface, labels, key)
        f, report = surface_fibres.map_layer(surf, layer)
        reports.append(report)
        _d, nearest = cKDTree(face_centres).query(centres)
        picked.append(f[nearest])

    depth = np.asarray(grid.point_data[vuac.DEPTH], dtype=float)
    normal = _depth_gradient(X, tets, depth)
    fibre, turn = blend(picked[0], picked[1], normal, depth[tets].mean(1))
    sheet = _unit(normal)
    # A tetrahedron whose four nodes lie on one surface has a flat depth and
    # so no direction through the wall (913 of 223,067 on one atrium): it
    # takes its neighbours' sheet, and its fibre is blended about that.
    flat = ~np.isfinite(sheet).all(1)
    filled = 0
    if flat.any():
        _faces, a, b = _shared_faces(tets)
        filled = _fill_from_neighbours(sheet, a, b)
        left = ~np.isfinite(sheet).all(1)
        if left.any() and (~left).any():
            # No face neighbour with a sheet: the nearest tetrahedron's.
            _d, j = cKDTree(centres[~left]).query(centres[left])
            sheet[left] = sheet[np.where(~left)[0][j]]
            filled += int(left.sum())
        redo = flat & np.isfinite(sheet).all(1)
        fibre[redo], _t = blend(picked[0][redo], picked[1][redo], sheet[redo],
                                depth[tets[redo]].mean(1))
    bad = ~np.isfinite(fibre).all(1)
    if bad.any():
        near_epi = depth[tets].mean(1) > 0.5
        fallback = np.where(near_epi[:, None], picked[1], picked[0])
        fibre[bad] = _unit(fallback[bad])
    sheet[~np.isfinite(sheet).all(1)] = 0.0
    fibre[~np.isfinite(fibre).all(1)] = 0.0
    return VolumeFibres(fibre=fibre, sheet=sheet, reports=reports,
                        turn_deg=turn[np.isfinite(turn)], filled=filled)


def _fill_from_neighbours(v: np.ndarray, a: np.ndarray, b: np.ndarray,
                          passes: int = 20) -> int:
    """Give each row of *v* that is not finite the mean of its finite
    face neighbours' (signs aligned: an axis, not an arrow), from the edge
    of each gap inwards. In place; returns how many were filled."""
    bad = ~np.isfinite(v).all(1)
    n0 = int(bad.sum())
    for _ in range(passes):
        if not bad.any():
            break
        pairs = np.concatenate([np.stack([a, b], 1), np.stack([b, a], 1)])
        pairs = pairs[bad[pairs[:, 0]] & ~bad[pairs[:, 1]]]
        if len(pairs) == 0:
            break
        acc = np.zeros_like(v)
        ref = np.full_like(v, np.nan)
        order = np.argsort(pairs[:, 0], kind="stable")
        pairs = pairs[order]
        first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
        ref[pairs[first, 0]] = v[pairs[first, 1]]
        w = v[pairs[:, 1]]
        sign = np.sign(np.sum(w * ref[pairs[:, 0]], 1))
        sign[sign == 0] = 1
        np.add.at(acc, pairs[:, 0], w * sign[:, None])
        rows = np.unique(pairs[:, 0])
        v[rows] = _unit(acc[rows])
        bad = ~np.isfinite(v).all(1)
    return n0 - int(bad.sum())


def write(grid, result: VolumeFibres):
    """*grid* with ``fiber`` and ``sheet`` on its tetrahedra (in place), and
    ``bb_band`` when the volume holds both atria."""
    grid.cell_data[FIBRE] = result.fibre
    grid.cell_data[SHEET] = result.sheet
    if result.band is not None:
        grid.cell_data[BB_BAND] = result.band
    if result.insulation is not None:
        grid.cell_data[INSULATION] = result.insulation
    return grid


__all__ = ["FIBRE", "SHEET", "BB_BAND", "BAND_MM", "INSULATION", "Band",
           "VolumeFibres", "availability", "bachmann_band", "blend", "bridged",
           "compute", "septal_insulation", "write"]
