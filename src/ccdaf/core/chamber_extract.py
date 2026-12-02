"""
chamber_extract
===============
Keep the tissue of some chambers of a tagged volume, and remember where
its openings were.

A four-chamber mesh holds the walls of all four chambers, the valve
planes, the discs that close the veins and the appendage, and the great
vessels, each under its own tag. An atrial workflow needs the atrial wall
alone. The tag map (:mod:`ccdaf.core.tag_map`) says which tags are tissue
of which chamber, so the wall is every tag whose chamber is one of those
asked for and whose role is tissue (wall, layer, vein, appendage). Tissue
on two chambers (the interatrial bundle, "LA+RA") comes with either.

Tissue on two chambers
----------------------
A tag on two chambers (the interatrial bundle, "LA+RA") is split when only
one of them is asked for. In the four-chamber cohort that tag is
full-thickness wall over the roof, the septum and round the right veins,
and lines about a quarter of the left atrial endocardium, so each of its
tetrahedra goes to the atrium **whose blood it lines**: both atria are
labelled together first (:func:`ccdaf.core.atrial_surfaces.label_atria`),
the tag's tetrahedra on each endocardium are the seeds, and every other
one goes to the seed nearer along the tag (shortest path between
tetrahedron centres). The cut then runs inside the wall, like the septum
between the two bodies, and is epicardium of each atrium. Measured on one
four-chamber mesh: each atrium's endocardium is the same, face for face,
extracted alone or with the other.

When the chambers cannot be labelled together (they are not atria, or the
labelling fails), the seeds are the tag's tetrahedra touching tissue of one
chamber alone. A tetrahedron no path reaches stays with the chamber asked
for.

Remembering the openings
------------------------
The caps and valves are dropped, but where they sat is exactly where the
endocardium meets the epicardium: the rim of each opening. That is lost
once they are gone, so each node of a face the kept tissue shared with a
dropped cap or valve gets that cap's tag in the node field
:data:`OPENING_FIELD` (0 elsewhere). A boundary face whose three nodes
carry it is a rim face, and the rims then split the boundary into
endocardium and epicardium without any geometry (see
:mod:`ccdaf.core.atrial_surfaces`). Measured on a four-chamber mesh of each
of two cohorts, for each atrium alone and for both: the rims leave exactly
one epicardium and one endocardium per atrium, plus at most three stray
pieces of 4 faces.

Remembering the neighbours
--------------------------
Each node the kept tissue shares with anything left behind but a cap or a
valve (tissue, a great vessel, a plane) gets, in the node field
:data:`CONTACT_FIELD`, that neighbour's tag (0 elsewhere; caps and valves
are openings, recorded above, not neighbours). A node on tissue of
two tags takes the one with more tetrahedra at the node. The field says
which wall of an extracted chamber faces which other chamber: the right
atrium's nodes on the aorta and on left-atrial tissue lie on its septal
wall, which sides the right atrium when it has no coronary sinus
(:mod:`ccdaf.core.uac.cut_ra`).

Finding the way back
--------------------
Each node and element keeps its id in the source mesh (:data:`SOURCE_POINT`,
:data:`SOURCE_CELL`), each node shared with the tissue left behind is
flagged (:data:`INTERFACE`), and the ids of all extracted elements are kept
as field data (:data:`SOURCE_CELLS`). :func:`ccdaf.core.chamber_merge.merge_into`
uses them to write results back, or, after a remesh that kept the
interface, to put the remeshed tissue in place of the old.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pyvista as pv
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from ccdaf.core import tag_map
from ccdaf.core.volume_mesh import tetrahedra

#: Node field holding, for each node on a dropped cap or valve, its tag.
OPENING_FIELD: str = "openingTag"
#: Each point's and element's id in the mesh it was extracted from.
SOURCE_POINT: str = "sourcePoint"
SOURCE_CELL: str = "sourceCell"
#: Point field: 1 on a node the kept tissue shares with tissue left in the
#: source mesh (the interface), 0 elsewhere.
INTERFACE: str = "sourceInterface"
#: Point field: on an interface node, the tag of what it touches left
#: behind (caps and valves aside); 0 elsewhere.
CONTACT_FIELD: str = "contactTag"
#: Field data: the ids, in the source mesh, of every element extracted.
#: Kept through a remesh, which renumbers the elements, so that the merge
#: knows which elements the remeshed tissue replaces.
SOURCE_CELLS: str = "sourceCells"

#: Chambers in the order the dialog lists them.
CHAMBER_ORDER: Tuple[str, ...] = ("LV", "RV", "LA", "RA")

#: Arrays that describe the old mesh's boundary and stop being true once
#: tissue is removed.
_STALE_POINT_FIELDS: Tuple[str, ...] = ("surfaceLabelMask", "surfaceLabel",
                                        OPENING_FIELD, CONTACT_FIELD)


@dataclass
class Extraction:
    """What :func:`extract_chambers` kept."""

    grid: pv.UnstructuredGrid
    chambers: Tuple[str, ...]
    #: Tags kept as tissue, ascending.
    tissue_tags: List[int]
    #: Dropped cap and valve tags that left a rim on the kept tissue.
    opening_tags: List[int]
    #: How many tetrahedra were kept, and how many the input had.
    kept: int
    total: int
    #: For each tag shared with a chamber not kept: (kept, dropped) tets.
    split: Dict[int, Tuple[int, int]] = None
    #: Each kept element's id in the input mesh.
    cell_ids: np.ndarray = None

    def __post_init__(self) -> None:
        if self.split is None:
            self.split = {}

    def summary(self) -> str:
        text = (f"Kept {', '.join(self.chambers)}: tags "
                f"{', '.join(map(str, self.tissue_tags))}, {self.kept:,} of "
                f"{self.total:,} tetrahedra. Rims recorded at tags "
                f"{', '.join(map(str, self.opening_tags)) or 'none'}.")
        for tag, (kept, dropped) in sorted(self.split.items()):
            text += (f" Shared tag {tag} split: {kept:,} tetrahedra kept, "
                     f"{dropped:,} left to the other chamber.")
        return text


def available_chambers(mapping: Mapping[int, object] | None,
                       tags: Iterable[int]) -> List[str]:
    """The chambers with tissue among *tags*, in :data:`CHAMBER_ORDER`."""
    present = {int(t) for t in tags}
    named = {t: v for t, v in tag_map.normalise(mapping).items() if t in present}
    return [c for c in CHAMBER_ORDER if tag_map.tags_of(named, c)]


def _shared_faces(tets: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every face two tetrahedra share: ``(face nodes, tet a, tet b)``."""
    faces = np.sort(np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]],
                                    tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]), 1)
    owner = np.tile(np.arange(len(tets)), 4)
    order = np.lexsort(faces.T[::-1])
    faces, owner = faces[order], owner[order]
    same = np.all(faces[1:] == faces[:-1], axis=1)
    return faces[:-1][same], owner[:-1][same], owner[1:][same]


def extract_chambers(grid, mapping: Mapping[int, object],
                     chambers: Sequence[str]) -> Extraction:
    """The tissue of *chambers* in *grid*, with its rims recorded.

    *grid* is a tetrahedral volume with ``elemTag``; it is not modified.
    The result keeps every cell and point array of the kept tissue, and
    the tag map, and stores each point's and element's id in *grid*
    (``sourcePoint``, ``sourceCell``), which
    :func:`ccdaf.core.chamber_merge.merge_into` uses to put results back.
    Raises ``ValueError`` when nothing would be kept.
    """
    grid = pv.wrap(grid)
    if "elemTag" not in grid.cell_data:
        raise ValueError("the mesh has no element tags (elemTag)")
    named = tag_map.normalise(mapping)
    chambers = tuple(c for c in CHAMBER_ORDER if c in set(chambers))
    if not chambers:
        raise ValueError("no chamber was chosen")
    tissue = sorted({t for c in chambers for t in tag_map.tags_of(named, c)})
    openings = sorted({t for c in chambers for t in
                       tag_map.tags_of(named, c, (tag_map.CAP, tag_map.VALVE))}
                      - set(tissue))
    tags = np.asarray(grid.cell_data["elemTag"]).astype(int)
    keep = np.isin(tags, tissue)
    if not keep.any():
        raise ValueError(f"no tetrahedra carry the tissue tags of "
                         f"{', '.join(chambers)}")

    tets = tetrahedra(grid)
    faces, a, b = _shared_faces(tets)
    split: Dict[int, Tuple[int, int]] = {}
    shared = [t for t in tissue
              if set(named[t].chambers) - set(chambers)]
    if shared:
        centres = np.asarray(grid.cell_centers().points, dtype=float)
        lining = _lining(grid, named, chambers, shared)
        for t in shared:
            owner = _split_shared(t, named, tags, a, b, centres, lining)
            mine = tags == t
            drop = mine & ~np.isin(owner, chambers + ("",))
            keep &= ~drop
            split[t] = (int((mine & keep).sum()), int(drop.sum()))

    node_opening = np.zeros(grid.n_points, dtype=np.int32)
    left: List[int] = []
    if openings:
        is_open = np.isin(tags, openings)
        for x, y in ((a, b), (b, a)):
            hit = keep[x] & is_open[y]
            if hit.any():
                node_opening[faces[hit].ravel()] = np.repeat(tags[y[hit]], 3)
        left = sorted({int(v) for v in np.unique(node_opening) if v})

    openings_all = [t for t, e in named.items()
                    if e.role in (tag_map.CAP, tag_map.VALVE)]
    node_contact = _contact(tets, tags, ~keep & ~np.isin(tags, openings_all),
                            grid.n_points)
    if CONTACT_FIELD in grid.point_data:
        # Extracted from an extraction: the first mesh's neighbours stay.
        before = np.asarray(grid.point_data[CONTACT_FIELD]).astype(np.int32)
        node_contact = np.where(before != 0, before, node_contact)

    sub = grid.extract_cells(np.where(keep)[0])
    origin = np.asarray(sub.point_data["vtkOriginalPointIds"], dtype=np.int64)
    del sub.point_data["vtkOriginalPointIds"]
    local = np.asarray(sub.cell_data["vtkOriginalCellIds"], dtype=np.int64)
    del sub.cell_data["vtkOriginalCellIds"]
    cells = local
    # Ids in *grid*, or, when *grid* was itself extracted, in the mesh it
    # came from: the ids always point at the first mesh.
    shared = np.zeros(grid.n_points, dtype=bool)
    shared[tets[~keep].ravel()] = True
    interface = shared[origin]
    if SOURCE_POINT in grid.point_data and SOURCE_CELL in grid.cell_data:
        point_ids = np.asarray(grid.point_data[SOURCE_POINT], dtype=np.int64)[origin]
        cells = np.asarray(sub.cell_data[SOURCE_CELL], dtype=np.int64)
        if INTERFACE in grid.point_data:
            interface |= np.asarray(grid.point_data[INTERFACE])[origin] > 0
    else:
        point_ids = origin
    sub.point_data[SOURCE_POINT] = point_ids
    sub.cell_data[SOURCE_CELL] = cells
    sub.point_data[INTERFACE] = interface.astype(np.int8)
    sub.field_data[SOURCE_CELLS] = np.sort(cells)
    for name in _STALE_POINT_FIELDS:
        if name in sub.point_data:
            del sub.point_data[name]
    sub.point_data[OPENING_FIELD] = node_opening[origin]
    sub.point_data[CONTACT_FIELD] = node_contact[origin]
    tag_map.write(sub, named)
    return Extraction(grid=sub, chambers=chambers, tissue_tags=tissue,
                      opening_tags=left, kept=int(keep.sum()),
                      total=int(len(tags)), split=split, cell_ids=local)


def _contact(tets: np.ndarray, tags: np.ndarray, gone: np.ndarray,
             n_points: int) -> np.ndarray:
    """Per node, the tag of the *gone* tetrahedra at it (the tag with the
    most of them), 0 where there are none."""
    out = np.zeros(n_points, dtype=np.int32)
    if not gone.any():
        return out
    nodes = tets[gone].ravel()
    values = np.repeat(tags[gone], 4)
    kinds, which = np.unique(values, return_inverse=True)
    pair, count = np.unique(nodes * len(kinds) + which, return_counts=True)
    node, kind = pair // len(kinds), pair % len(kinds)
    # Ascending count, so the tag with the most tetrahedra is written last.
    order = np.argsort(count, kind="stable")
    out[node[order]] = kinds[kind[order]]
    return out


#: Field data holding the tag map of the tags a region-tagged volume came
#: with (``chamber_merge.SOURCE_TAG_MAP``).
_SOURCE_TAG_MAP: str = "sourceTagMap"


def contact_nodes(grid, chamber: str = "", *, name: str = "") -> np.ndarray:
    """The nodes of an extracted *grid* that touch tissue of *chamber* left
    behind, or a neighbour called *name* ("Ao"): :data:`CONTACT_FIELD`,
    read with the mesh's tag map, or, once its regions are tagged, the map
    of the tags it came with. Empty when the mesh has no such record."""
    grid = pv.wrap(grid)
    named = tag_map.read(grid)
    if not named and _SOURCE_TAG_MAP in grid.field_data:
        # Region tagging replaced the tags and kept the old map beside them.
        named = tag_map.decode(str(np.asarray(grid.field_data[_SOURCE_TAG_MAP])[0]))
    if CONTACT_FIELD not in grid.point_data or not named:
        return np.zeros(0, dtype=np.int64)
    contact = np.asarray(grid.point_data[CONTACT_FIELD]).astype(int)
    wanted = (tag_map.tags_meaning(named, name) if name
              else tag_map.tags_of(named, chamber))
    return np.where(np.isin(contact, wanted))[0]


def _lining(grid, named: tag_map.TagMap, chambers: Sequence[str],
            shared: Sequence[int]) -> Dict[str, np.ndarray]:
    """For atria, the tets (ids in *grid*) lining each atrium's
    endocardium; empty when that cannot be told.

    Found by labelling every chamber the shared tags touch at once, which
    needs no split. A tet whose face lines an atrium's blood is that
    atrium's, whatever its tag.
    """
    from ccdaf.core.atrial_surfaces import ENDO_OF, label_atria
    from ccdaf.core.surface_labels import _as_boundary

    union = sorted(set(chambers) | {c for t in shared
                                    for c in named[t].chambers})
    if not set(union) <= set(ENDO_OF):
        return {}
    try:
        whole = extract_chambers(grid, named, union)
        labels = label_atria(whole.grid, named)
    except ValueError:
        return {}
    surface = _as_boundary(whole.grid)
    source = whole.cell_ids
    owner = source[np.asarray(surface.cell_data["vtkOriginalCellIds"],
                              dtype=np.int64)]
    return {c: np.unique(owner[labels.face_labels == key])
            for c, key in ENDO_OF.items()
            if np.any(labels.face_labels == key)}


def _split_shared(tag: int, named: tag_map.TagMap, tags: np.ndarray,
                  a: np.ndarray, b: np.ndarray, centres: np.ndarray,
                  lining: Mapping[str, np.ndarray] | None = None
                  ) -> np.ndarray:
    """Per tetrahedron, the chamber each tet of *tag* belongs to ("" for
    the others, and for a tet of *tag* no path reaches).

    Seeds are the tets of *tag* lining a chamber's endocardium, when
    *lining* gives them for every chamber of *tag*; otherwise the tets of
    *tag* touching tissue of one chamber alone. The distance is the
    shortest path between tet centres inside *tag*.
    """
    options = named[tag].chambers
    own = {c: [t for t in tag_map.tags_of(named, c)
               if named[t].chambers == (c,)] for c in options}
    index = np.where(tags == tag)[0]
    pos = np.full(len(tags), -1)
    pos[index] = np.arange(len(index))
    inner = (tags[a] == tag) & (tags[b] == tag)
    w = np.linalg.norm(centres[a[inner]] - centres[b[inner]], axis=1)
    w = np.maximum(w, 1e-12)
    graph = sp.coo_matrix((w, (pos[a[inner]], pos[b[inner]])),
                          shape=(len(index),) * 2).tocsr()
    dist = np.full((len(options), len(index)), np.inf)
    use_lining = bool(lining) and all(
        c in lining and np.any(tags[lining[c]] == tag) for c in options)
    for i, c in enumerate(options):
        if use_lining:
            ids = lining[c]
            seeds = np.unique(pos[ids[tags[ids] == tag]])
        else:
            seeds = np.unique(np.concatenate(
                [pos[x[(tags[x] == tag) & np.isin(tags[y], own[c])]]
                 for x, y in ((a, b), (b, a))]))
        if len(seeds):
            dist[i] = dijkstra(graph, directed=False, indices=seeds,
                               min_only=True)
    out = np.full(len(tags), "", dtype=object)
    reached = np.isfinite(dist).any(0)
    out[index[reached]] = np.asarray(options, dtype=object)[
        dist[:, reached].argmin(0)]
    return out


__all__ = ["CONTACT_FIELD", "contact_nodes", "OPENING_FIELD", "SOURCE_POINT", "SOURCE_CELL", "INTERFACE",
           "SOURCE_CELLS", "CHAMBER_ORDER", "Extraction",
           "available_chambers", "extract_chambers"]
