"""
surface_band.py
===============
Bachmann's bundle on a left atrium given as a surface alone, for the third
layer of a CARP bilayer (see :mod:`ccdaf.core.carp_export`).

On a volume holding both atria the band runs from the SVC's ring to the
LAA's (see :mod:`ccdaf.core.uac.volume_fibres`). A left atrium alone has no
SVC, so the band starts where it enters the LA instead, at a fixed point
in the LA's universal atrial coordinates, :data:`ENTRY`. That point is the
median of where the band from the SVC entered the LA on 11 hearts whose
volume held both atria; on 9 of them it lay within α 0.05 to 0.18 and
β 0.62 to 0.74.

1. **Its path**: the shortest path over the surface from the node nearest
   :data:`ENTRY` (on the flat map) to the LAA's ring, where the LAA meets
   the body. So the LAA must be tagged.
2. **The band**: the triangles within half the band's width (8.6 mm, as
   on the volume) of the path, over the surface and in 3D.
3. **Its fibres**: one Laplace problem on the band, held along the path at
   the share of its length travelled from the entry; the fibre is the
   gradient, which lies in each triangle's plane.

The band is written as the cell fields ``bb`` (1 in the band) and
``fibre_bb`` (its fibre; NaN elsewhere), which the bilayer export writes
as a third layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pyvista as pv
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from ccdaf.core import atrial_labels as al
from ccdaf.core.carp_export import BUNDLE_FIELDS
from ccdaf.core.uac.fibres import ALPHA, BETA, LABEL, _side

#: The cell fields the band is written to (see :mod:`ccdaf.core.carp_export`).
BUNDLE, BUNDLE_FIBRE = BUNDLE_FIELDS
#: Where the band enters the LA, as (α, β) of the LA's UAC.
ENTRY: Tuple[float, float] = (0.14, 0.65)
#: The band's width, mm (as on a volume holding both atria).
BAND_MM: float = 8.6


@dataclass
class SurfaceBand:
    """What :func:`la_band` drew."""

    band: np.ndarray                    # bool per triangle
    fibre: np.ndarray                   # (n_cells, 3), NaN outside the band
    path: np.ndarray                    # node ids, entry first
    notes: List[str] = field(default_factory=list)


def availability(mesh) -> Tuple[bool, str]:
    """Whether a band can be drawn on *mesh*, and if not, why."""
    if mesh is None or not isinstance(mesh, pv.PolyData) or mesh.n_cells == 0:
        return False, "Bachmann's bundle needs an atrium surface."
    if ALPHA not in mesh.point_data or BETA not in mesh.point_data:
        return False, "Bachmann's bundle needs the UAC: compute UAC first."
    if _side(mesh) != "LA":
        return False, "Bachmann's bundle is drawn on a left atrium alone."
    tags = np.asarray(mesh.cell_data[LABEL]).astype(int)
    if not np.any(tags == al.LA.regions["LAA"]):
        return False, "Bachmann's bundle runs to the LAA: tag the LAA first."
    return True, "Draw Bachmann's bundle from where it enters the LA to the LAA."


def _triangles(mesh: pv.PolyData) -> np.ndarray:
    return np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]


def _edge_graph(X: np.ndarray, tri: np.ndarray) -> sp.csr_matrix:
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    w = np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 1e-12)
    g = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(X),) * 2).tocsr()
    return g.maximum(g.T)


def _gradients(X: np.ndarray, tri: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(G, area)``: per triangle the gradients of its three linear basis
    functions, ``(n, 3, 3)`` with one row per node, and its area."""
    p = X[tri]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    n = np.cross(e1, e2)
    area2 = np.linalg.norm(n, axis=1)
    with np.errstate(all="ignore"):
        nn = n / area2[:, None] ** 2
        # grad of the basis of node k is (n x opposite edge) / |n|^2
        g0 = np.cross(nn, p[:, 2] - p[:, 1])
        g1 = np.cross(nn, p[:, 0] - p[:, 2])
        g2 = np.cross(nn, p[:, 1] - p[:, 0])
    return np.stack([g0, g1, g2], axis=1), 0.5 * area2


def _stiffness(X: np.ndarray, tri: np.ndarray) -> sp.csr_matrix:
    G, area = _gradients(X, tri)
    ok = area > 0
    G, area, t = G[ok], area[ok], tri[ok]
    local = area[:, None, None] * np.einsum("nik,njk->nij", G, G)
    rows = np.repeat(t, 3, axis=1).ravel()
    cols = np.tile(t, (1, 3)).ravel()
    return sp.csr_matrix((local.ravel(), (rows, cols)), shape=(len(X),) * 2)


def _resample(P: np.ndarray, step: float) -> np.ndarray:
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        k = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.concatenate(out)


def _fill(fibre: np.ndarray, tri: np.ndarray, band: np.ndarray) -> None:
    """Band triangles with no direction take their band neighbours' mean."""
    from ccdaf.core.uac.fibres import _fill as fill
    sub = np.where(band)[0]
    f = fibre[sub]
    if not np.isfinite(f).all():
        fill(tri[sub], f)
        fibre[sub] = f


def _body_nodes(mesh: pv.PolyData) -> np.ndarray:
    tags = np.asarray(mesh.cell_data[LABEL]).astype(int)
    return np.unique(_triangles(mesh)[tags == al.LA.body])


def entry_node(mesh: pv.PolyData, entry: Tuple[float, float] = ENTRY) -> int:
    """The LA body node nearest *entry* on the flat map: where the band
    starts unless one is picked."""
    body = _body_nodes(mesh)
    uv = np.c_[np.asarray(mesh.point_data[ALPHA])[body],
               np.asarray(mesh.point_data[BETA])[body]]
    return int(body[np.argmin(np.linalg.norm(uv - np.asarray(entry), axis=1))])


def node_at(mesh: pv.PolyData, position) -> int:
    """The LA body node nearest *position* (a picked point)."""
    body = _body_nodes(mesh)
    X = np.asarray(mesh.points, dtype=float)[body]
    return int(body[np.argmin(np.linalg.norm(X - np.asarray(position, float), axis=1))])


def la_band(mesh: pv.PolyData, band_mm: float = BAND_MM,
            entry: Tuple[float, float] = ENTRY,
            start: Optional[int] = None) -> SurfaceBand:
    """Bachmann's bundle on the left atrium *mesh* (see the module notes),
    from node *start* if given (a picked entry), else from the node nearest
    *entry* on the flat map.

    Raises ``ValueError`` saying why when it cannot be drawn."""
    from ccdaf.core.orifice_labels import UNITS, guess_unit

    ok, why = availability(mesh)
    if not ok:
        raise ValueError(why)
    X = np.asarray(mesh.points, dtype=float)
    tri = _triangles(mesh)
    tags = np.asarray(mesh.cell_data[LABEL]).astype(int)
    graph = _edge_graph(X, tri)
    laa = np.intersect1d(np.unique(tri[tags == al.LA.regions["LAA"]]),
                         np.unique(tri[tags == al.LA.body]))
    if not len(laa):
        raise ValueError("Bachmann's bundle runs to the LAA's ring, where the LAA "
                         "meets the body; this surface has none.")
    picked = start is not None
    if start is None:
        start = entry_node(mesh, entry)
    start = int(start)
    dist, pred = dijkstra(graph, indices=start, return_predecessors=True)
    end = int(laa[np.argmin(dist[laa])])
    if not np.isfinite(dist[end]):
        raise ValueError("No path over the surface joins the band's entry and the LAA.")
    path = [end]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    path = np.asarray(path[::-1])

    mm = UNITS[guess_unit(mesh)]
    half = 0.5 * band_mm / mm
    near = dijkstra(graph, indices=path, min_only=True, limit=half) <= half
    centres = X[tri].mean(1)
    reach, _k = cKDTree(_resample(X[path], 0.25 * half)).query(
        centres, distance_upper_bound=half)
    band = near[tri].any(1) & np.isfinite(reach)
    # One piece: the one holding the path.
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    owner = np.tile(np.arange(len(tri)), 3)
    key = np.sort(e, axis=1)
    _u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    same = inv[order][1:] == inv[order][:-1]
    a, b = owner[order][:-1][same], owner[order][1:][same]
    both = band[a] & band[b]
    cg = sp.coo_matrix((np.ones(int(both.sum())), (a[both], b[both])),
                       shape=(len(tri),) * 2)
    _n, comp = connected_components(cg, directed=False)
    on_path = band & np.isin(tri, path).any(1)
    band &= np.isin(comp, np.unique(comp[on_path]))

    fibre = np.full((len(tri), 3), np.nan)
    if band.any():
        from ccdaf.core.laplace import DirichletSystem
        t = tri[band]
        nodes, loc = np.unique(t, return_inverse=True)
        loc = loc.reshape(-1, 3)
        step = np.linalg.norm(np.diff(X[path], axis=0), axis=1)
        along = np.r_[0.0, np.cumsum(step)] / max(step.sum(), 1e-12)
        pos = np.searchsorted(nodes, path)
        held_on = (pos < len(nodes)) & (nodes[np.minimum(pos, len(nodes) - 1)] == path)
        held, first = np.unique(pos[held_on], return_index=True)
        u, _ = DirichletSystem(_stiffness(X[nodes], loc), held).solve(
            along[held_on][first], rtol=1e-10)
        G, _area = _gradients(X[nodes], loc)
        with np.errstate(all="ignore"):
            g = np.einsum("nk,nkj->nj", u[loc], G)
            g /= np.linalg.norm(g, axis=1, keepdims=True)
        fibre[band] = g
        _fill(fibre, tri, band)

    area = mesh.compute_cell_sizes(length=False, volume=False).cell_data["Area"]
    length = float(dist[end]) * mm
    notes = [f"Bachmann's bundle: a {band_mm:g} mm band along {length:.0f} mm "
             f"from where it enters the LA ("
             + ("picked" if picked else f"α {entry[0]:g}, β {entry[1]:g}")
             + f") to the LAA, {int(band.sum()):,} triangles "
             f"({100 * float(area[band].sum() / area.sum()):.1f}% of the area)."]
    return SurfaceBand(band, fibre, path, notes)


def write(mesh: pv.PolyData, result: SurfaceBand) -> pv.PolyData:
    """*mesh* with ``bb`` and ``fibre_bb`` (in place)."""
    mesh.cell_data[BUNDLE] = result.band.astype(np.int32)
    mesh.cell_data[BUNDLE_FIBRE] = result.fibre
    return mesh


__all__ = ["BUNDLE", "BUNDLE_FIBRE", "ENTRY", "BAND_MM", "SurfaceBand",
           "availability", "entry_node", "la_band", "node_at", "write"]
