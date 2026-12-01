"""
rim_refine
==========
Split the long edges where the tissue of some chambers meets their caps
and valves, in the four-chamber mesh, before the chambers are extracted.

Why
---
Extraction (:mod:`ccdaf.core.chamber_extract`) keeps the tissue and drops
the caps and valves. A remesh of the extracted chamber with the interface
fixed (:mod:`ccdaf.core.volume_postprocessor`) then cannot change the
faces it shared with them, so the rim of each opening keeps the edges of
the four-chamber mesh. Where two openings are close (the left veins can be
1.5 mm apart), those edges are too long for a row of faces of each vein to
fit between the two openings, however fine the rest of the remesh. The
rim needs more nodes, not moved ones: moving the nodes along the rim keeps
the number of edges, so it cannot make all of them shorter.

How
---
Every edge of a face shared by a tissue tetrahedron of the chambers and a
cap or valve tetrahedron (the roles of the tag map,
:mod:`ccdaf.core.tag_map`) that is longer than the target is split at its
midpoint. Each tetrahedron on that edge, tissue and cap alike, is cut in
two, so the mesh stays conforming and every surface keeps its exact
shape: the new node lies on the straight edge. A pass splits a set of
edges no two of which share a tetrahedron, the longest first; passes
repeat until no such edge is longer than the target.

The halves keep every cell array of their tetrahedron. A new node takes
the mean of its edge's two nodes for a decimal point array, and for an
integer one the value both nodes share, or 0 when they differ. Field data
(the tag map among it) is kept.

The result is a new four-chamber mesh: save it, extract the chambers from
it, and merge back into it, since the ids the extraction records point at
the mesh it was given.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple

import numpy as np
import pyvista as pv

from ccdaf.core import tag_map
from ccdaf.core.chamber_extract import CHAMBER_ORDER, _shared_faces
from ccdaf.core.volume_mesh import tetrahedra

#: The six edges of a tetrahedron, as pairs of its corners.
_EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])

#: Passes after which the split stops even if edges are still too long.
MAX_PASSES: int = 12


@dataclass
class RimRefine:
    """A refined mesh and what was done to it."""

    grid: pv.UnstructuredGrid
    chambers: Tuple[str, ...]
    target: float                 # mesh units
    split: int                    # edges split
    passes: int
    longest_before: float         # mesh units
    longest_after: float
    n_cells_before: int
    n_points_before: int

    def summary(self, unit_mm: float = 1.0) -> str:
        mm = float(unit_mm)
        return (f"Split {self.split:,} rim edges of {', '.join(self.chambers)} "
                f"in {self.passes} passes: the longest rim edge went from "
                f"{self.longest_before * mm:.2f} to {self.longest_after * mm:.2f} mm "
                f"(target {self.target * mm:.2f} mm). Elements "
                f"{self.n_cells_before:,} -> {self.grid.n_cells:,}, nodes "
                f"{self.n_points_before:,} -> {self.grid.n_points:,}.")


def _rim_edges(tets: np.ndarray, tags: np.ndarray, tissue: Sequence[int],
               openings: Sequence[int]) -> np.ndarray:
    """``(k, 2)`` sorted node pairs: the edges of every face a tissue
    tetrahedron shares with a cap or valve one."""
    faces, a, b = _shared_faces(tets)
    is_tissue, is_open = np.isin(tags, tissue), np.isin(tags, openings)
    hit = (is_tissue[a] & is_open[b]) | (is_open[a] & is_tissue[b])
    f = faces[hit]
    if not len(f):
        return np.zeros((0, 2), dtype=np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [0, 2]], f[:, [1, 2]]])
    return np.unique(np.sort(e, 1), axis=0)


def _tags_for(mapping: Mapping[int, object], chambers: Sequence[str]):
    named = tag_map.normalise(mapping)
    chambers = tuple(c for c in CHAMBER_ORDER if c in set(chambers))
    if not chambers:
        raise ValueError("no chamber was chosen")
    tissue = sorted({t for c in chambers for t in tag_map.tags_of(named, c)})
    openings = sorted({t for c in chambers for t in
                       tag_map.tags_of(named, c, (tag_map.CAP, tag_map.VALVE))}
                      - set(tissue))
    return chambers, tissue, openings


def rim_edge_lengths(grid, mapping: Mapping[int, object],
                     chambers: Sequence[str]) -> np.ndarray:
    """The length of every rim edge of *chambers* (mesh units)."""
    grid = pv.wrap(grid)
    _, tissue, openings = _tags_for(mapping, chambers)
    tets = tetrahedra(grid)
    tags = np.asarray(grid.cell_data["elemTag"]).astype(int)
    e = _rim_edges(tets, tags, tissue, openings)
    P = np.asarray(grid.points, dtype=float)
    return np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)


def _independent(edges: np.ndarray, lengths: np.ndarray,
                 tets: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The longest-first set of *edges* no two of which share a
    tetrahedron: ``(chosen edge index, tet, which edge of the tet)`` for
    every tetrahedron on a chosen edge."""
    n = int(tets.max()) + 1
    te = np.sort(tets[:, _EDGES], axis=2)                  # (m, 6, 2)
    keys = (te[..., 0] * n + te[..., 1]).ravel()
    ekeys = edges[:, 0] * n + edges[:, 1]
    order = np.argsort(ekeys)
    pos = np.searchsorted(ekeys[order], keys)
    pos = np.minimum(pos, len(order) - 1)
    on = ekeys[order][pos] == keys
    flat = np.where(on)[0]
    edge_of = order[pos[on]]                               # candidate per hit
    tet_of, slot = flat // 6, flat % 6
    # group the tetrahedra of each candidate edge
    by_edge = np.argsort(edge_of, kind="stable")
    edge_sorted = edge_of[by_edge]
    starts = np.searchsorted(edge_sorted, np.arange(len(edges)))
    ends = np.searchsorted(edge_sorted, np.arange(len(edges)), side="right")
    used = np.zeros(len(tets), dtype=bool)
    chosen = []
    for e in np.argsort(-lengths, kind="stable"):
        ts = tet_of[by_edge[starts[e]:ends[e]]]
        if len(ts) and not used[ts].any():
            used[ts] = True
            chosen.append(e)
    chosen = np.asarray(chosen, dtype=np.int64)
    pick = np.isin(edge_of, chosen)
    return edge_of[pick], tet_of[pick], slot[pick]


def _split_pass(grid: pv.UnstructuredGrid, edges: np.ndarray,
                lengths: np.ndarray) -> Tuple[pv.UnstructuredGrid, int]:
    tets = tetrahedra(grid)
    edge_of, tet_of, slot = _independent(edges, lengths, tets)
    chosen = np.unique(edge_of)
    n0 = grid.n_points
    new_id = np.full(len(edges), -1, dtype=np.int64)
    new_id[chosen] = n0 + np.arange(len(chosen))
    pair = edges[chosen]

    P = np.asarray(grid.points, dtype=float)
    points = np.vstack([P, 0.5 * (P[pair[:, 0]] + P[pair[:, 1]])])
    first = tets.copy()
    corners = _EDGES[slot]                                 # (h, 2) corner slots
    m = new_id[edge_of]
    rows = np.arange(len(tet_of))
    second = tets[tet_of].copy()
    first[tet_of, corners[:, 1]] = m                       # keeps a, takes m for b
    second[rows, corners[:, 0]] = m                        # keeps b, takes m for a
    cells = np.vstack([first, second])
    parent = np.r_[np.arange(len(tets)), tet_of]

    out = pv.UnstructuredGrid({pv.CellType.TETRA: cells}, points)
    for name in grid.cell_data.keys():
        out.cell_data[name] = np.asarray(grid.cell_data[name])[parent]
    for name in grid.point_data.keys():
        v = np.asarray(grid.point_data[name])
        a, b = v[pair[:, 0]], v[pair[:, 1]]
        if np.issubdtype(v.dtype, np.floating):
            mid = 0.5 * (a + b)
        else:
            same = a == b
            if same.ndim > 1:
                same = same.all(axis=tuple(range(1, same.ndim)))
            mid = np.where(same.reshape((-1,) + (1,) * (v.ndim - 1)), a, 0).astype(v.dtype)
        out.point_data[name] = np.concatenate([v, mid])
    for name in grid.field_data.keys():
        out.field_data[name] = grid.field_data[name]
    return out, len(chosen)


def refine_rims(grid, mapping: Mapping[int, object], chambers: Sequence[str],
                target: float) -> RimRefine:
    """*grid* with every rim edge of *chambers* longer than *target* (mesh
    units) split (see the module notes). *grid* is not modified. Raises
    ``ValueError`` when the mesh or the choice cannot be refined."""
    grid = pv.wrap(grid)
    if "elemTag" not in grid.cell_data:
        raise ValueError("the mesh has no element tags (elemTag)")
    if not np.isfinite(target) or target <= 0:
        raise ValueError("the target edge length must be greater than 0")
    tets = tetrahedra(grid)
    if len(tets) != grid.n_cells:
        raise ValueError("the mesh has elements that are not tetrahedra")
    chambers, tissue, openings = _tags_for(mapping, chambers)
    if not openings:
        raise ValueError(f"{', '.join(chambers)} has no cap or valve tags "
                         "(set their role in Actions > Tag names…)")
    lengths = rim_edge_lengths(grid, mapping, chambers)
    if not len(lengths):
        raise ValueError(f"the tissue of {', '.join(chambers)} touches none "
                         "of its caps or valves")
    before = float(lengths.max())
    n_cells, n_points = grid.n_cells, grid.n_points
    out = grid.copy()
    split = passes = 0
    while passes < MAX_PASSES:
        tags = np.asarray(out.cell_data["elemTag"]).astype(int)
        edges = _rim_edges(tetrahedra(out), tags, tissue, openings)
        P = np.asarray(out.points, dtype=float)
        lengths = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
        long = lengths > target
        if not long.any():
            break
        out, n = _split_pass(out, edges[long], lengths[long])
        split += n
        passes += 1
    after = float(rim_edge_lengths(out, mapping, chambers).max())
    return RimRefine(grid=out, chambers=chambers, target=float(target),
                     split=split, passes=passes, longest_before=before,
                     longest_after=after, n_cells_before=n_cells,
                     n_points_before=n_points)


__all__ = ["RimRefine", "refine_rims", "rim_edge_lengths", "MAX_PASSES"]
