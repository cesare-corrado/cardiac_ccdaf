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

#: Field data naming the shared tissue an extraction split by nearness
#: (see :func:`leak_hint`).
NEAREST_SPLIT_FIELD = "splitByNearness"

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
    #: Defects of the segmentation that later steps trip on, in words
    #: (see :func:`merged_openings`).
    warnings: List[str] = None

    def __post_init__(self) -> None:
        if self.split is None:
            self.split = {}
        if self.warnings is None:
            self.warnings = []

    def summary(self) -> str:
        text = (f"Kept {', '.join(self.chambers)}: tags "
                f"{', '.join(map(str, self.tissue_tags))}, {self.kept:,} of "
                f"{self.total:,} tetrahedra. Rims recorded at tags "
                f"{', '.join(map(str, self.opening_tags)) or 'none'}.")
        for tag, (kept, dropped) in sorted(self.split.items()):
            text += (f" Shared tag {tag} split: {kept:,} tetrahedra kept, "
                     f"{dropped:,} left to the other chamber.")
        for warning in self.warnings:
            text += " Warning: " + warning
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
    warnings: List[str] = []
    blind: List[int] = []
    shared = [t for t in tissue
              if set(named[t].chambers) - set(chambers)]
    if shared:
        centres = np.asarray(grid.cell_centers().points, dtype=float)
        lining = _lining(grid, named, chambers, shared)
        blind = [t for t in shared if not _lines_every(t, named, tags, lining)]
        if blind:
            # The shared tissue does not line the endocardium of each of its
            # chambers, so the split cannot follow the endocardia: it falls
            # back to nearness (see _split_shared). In 1 of 37 four-chamber
            # hearts, once valve-rim gaps are closed in labelling; there,
            # the LA extracted alone then did not label.
            chambers_of = sorted({c for t in blind for c in named[t].chambers})
            warnings.append(
                f"labelled together, {' and '.join(chambers_of)} do not each "
                f"have an endocardium lined by the shared tissue "
                f"({', '.join(named[t].name for t in blind)}), so it was split "
                f"by nearness, not by which endocardium it lines. Where the "
                f"split leaves a hole in the wall, labelling an atrium "
                f"extracted alone fails (the LA, in 1 heart like this of 37).")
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
    if blind:
        sub.field_data[NEAREST_SPLIT_FIELD] = np.array(
            [", ".join(named[t].name for t in blind)])
    elif NEAREST_SPLIT_FIELD in sub.field_data:
        del sub.field_data[NEAREST_SPLIT_FIELD]
    tag_map.write(sub, named)
    return Extraction(grid=sub, chambers=chambers, tissue_tags=tissue,
                      opening_tags=left, kept=int(keep.sum()),
                      total=int(len(tags)), split=split, cell_ids=local,
                      warnings=warnings + merged_openings(
                          tets, tags, keep, named, openings, grid.n_points))


def merged_openings(tets: np.ndarray, tags: np.ndarray, keep: np.ndarray,
                    named: Mapping[int, object], openings: Sequence[int],
                    n_points: int) -> List[str]:
    """Pairs of openings that touch on the kept tissue, in words.

    Two caps or valves that share nodes of the tissue leave one hole where
    there should be two: the IVC cap touching the tricuspid valve, say.
    The hole then carries one opening's name, so the other gets no band,
    and the atrial coordinates, which need each opening apart, fail. In
    37 four-chamber hearts this happened in 2 (at 1 to 20 nodes); the fix
    belongs in the segmentation.
    """
    named = tag_map.normalise(named)
    tissue = np.zeros(n_points, dtype=bool)
    tissue[tets[keep].ravel()] = True
    nodes = {}
    for t in openings:
        mask = np.zeros(n_points, dtype=bool)
        mask[tets[tags == t].ravel()] = True
        nodes[t] = mask & tissue
    out = []
    for i, a in enumerate(openings):
        for b in openings[i + 1:]:
            n = int((nodes[a] & nodes[b]).sum())
            if n:
                out.append(
                    f"the {named[a].name} and the {named[b].name} touch at {n} "
                    f"node(s) of the tissue, so they leave one opening instead "
                    f"of two; tagging and the atrial coordinates need them "
                    f"apart. Fix the segmentation there.")
    return out


def leak_hint(dataset, mapping: Mapping[int, object] | None = None) -> str:
    """Where an extracted atrium touched ventricular tissue, in words, or "".

    When the boundary of an atrium cannot be split into epicardium and
    endocardium, the wall leaks somewhere. Next to a valve, ventricular
    tissue in place of the valve leaves a gap in the valve's rim, which
    labelling closes itself (see :func:`valve_plane_tags`); the contact is
    still a place to look, given once labelling failed.
    It also repeats when the extraction split shared tissue by nearness
    (:data:`NEAREST_SPLIT_FIELD`), which extraction warned about.
    """
    dataset = pv.wrap(dataset)
    split = ""
    if NEAREST_SPLIT_FIELD in dataset.field_data:
        split = (f"The shared tissue ({np.asarray(dataset.field_data[NEAREST_SPLIT_FIELD])[0]}) "
                 f"was split by nearness at extraction: the wall may have a "
                 f"hole where it was the only layer.")
    named = _named_of(dataset, mapping)
    if CONTACT_FIELD not in dataset.point_data or not named:
        return split
    ventricle = _ventricular(named)
    contact = np.asarray(dataset.point_data[CONTACT_FIELD]).astype(int)
    hit = np.isin(contact, ventricle)
    if not hit.any():
        return split
    names = sorted({named[int(t)].name for t in np.unique(contact[hit])})
    centre = np.asarray(dataset.points, dtype=float)[hit].mean(0)
    return (f"A likely place: the atrium touches ventricular tissue "
            f"({', '.join(names)}) at {int(hit.sum())} node(s), around "
            f"({centre[0]:.4g}, {centre[1]:.4g}, {centre[2]:.4g}). A valve's "
            f"rim may not go all the way round there."
            + (f" Also: {split[0].lower()}{split[1:]}" if split else ""))


def _named_of(dataset, mapping) -> Dict[int, "tag_map.TagEntry"]:
    """The tag map of an extracted *dataset*: its own, *mapping*, or the
    map of the tags it came with before region tagging."""
    named = tag_map.read(dataset) or tag_map.normalise(mapping)
    if not named and _SOURCE_TAG_MAP in dataset.field_data:
        named = tag_map.decode(str(np.asarray(dataset.field_data[_SOURCE_TAG_MAP])[0]))
    return named


def _ventricular(named) -> List[int]:
    """Tags of ventricular tissue (caps and valves aside)."""
    return [t for t, e in named.items() if e.chambers
            and set(e.chambers) <= {"LV", "RV"}
            and e.role not in (tag_map.CAP, tag_map.VALVE)]


def valve_plane_tags(dataset, mapping: Mapping[int, object] | None = None
                     ) -> Dict[int, str]:
    """Tags, with their names, of the tissue round a valve that is not the
    valve: the AV plane (role "other", no chamber) and ventricular tissue.

    At the mitral or tricuspid valve, a few faces of an atrium's boundary
    can touch this tissue instead of the valve. The valve's recorded rim
    then has a gap, and the endocardium joins the epicardium through it.
    :func:`ccdaf.core.atrial_surfaces.label_atria` closes such a gap with
    these tags. Empty without a tag map.
    """
    named = _named_of(pv.wrap(dataset), mapping)
    tags = [t for t, e in named.items()
            if e.role == tag_map.OTHER and not e.chambers]
    tags += _ventricular(named)
    return {int(t): named[t].name for t in sorted(set(tags))}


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


def atrium_owner(grid, mapping: Mapping[int, object] | None = None
                 ) -> np.ndarray:
    """Per element of an atrial volume, the atrium it belongs to: "LA",
    "RA", or "" for an element of neither.

    Tissue of one atrium belongs to it. Tissue shared by both (the
    interatrial bundle) is split as extraction splits it: each element goes
    to the atrium whose endocardium it lines, or reaches first along the
    shared tissue (see :func:`_split_shared`). The endocardia are read from
    the volume's surface labels when it has them.

    The tags read are the ones the volume came with: ``sourceTag`` and its
    map once its regions are tagged, otherwise ``elemTag`` with the volume's
    tag map or *mapping*. Without names, every element is "".
    """
    from ccdaf.core.chamber_merge import SOURCE_TAG
    from ccdaf.core.surface_labels import LABEL_MASK_FIELD

    grid = pv.wrap(grid)
    out = np.full(grid.n_cells, "", dtype=object)
    if SOURCE_TAG in grid.cell_data and _SOURCE_TAG_MAP in grid.field_data:
        tags = np.asarray(grid.cell_data[SOURCE_TAG]).astype(int)
        named = tag_map.decode(str(np.asarray(grid.field_data[_SOURCE_TAG_MAP])[0]))
    else:
        tags = np.asarray(grid.cell_data["elemTag"]).astype(int)
        named = tag_map.read(grid) or tag_map.normalise(mapping)
    if not named:
        return out
    present = set(np.unique(tags).tolist())
    shared = []
    for t in present:
        e = named.get(int(t))
        if e is None or e.role in (tag_map.CAP, tag_map.VALVE):
            continue
        atria = [c for c in e.chambers if c in ("LA", "RA")]
        if len(atria) == 1 and len(e.chambers) == 1:
            out[tags == t] = atria[0]
        elif set(e.chambers) == {"LA", "RA"}:
            shared.append(int(t))
    if not shared:
        return out
    lining: Dict[str, np.ndarray] = {}
    if LABEL_MASK_FIELD in grid.point_data:
        from ccdaf.core.atrial_surfaces import ENDO_OF
        from ccdaf.core.surface_labels import face_labels_from_mask
        from ccdaf.core.volume_mesh import boundary_surface
        surface = boundary_surface(grid)
        origin = np.asarray(surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
        cells = np.asarray(surface.cell_data["vtkOriginalCellIds"], dtype=np.int64)
        labels = face_labels_from_mask(
            surface, np.asarray(grid.point_data[LABEL_MASK_FIELD])[origin])
        lining = {c: np.unique(cells[labels == key]) for c, key in ENDO_OF.items()
                  if np.any(labels == key)}
    _faces, a, b = _shared_faces(tetrahedra(grid))
    centres = np.asarray(grid.cell_centers().points, dtype=float)
    for t in shared:
        owner = _split_shared(t, named, tags, a, b, centres, lining)
        mine = tags == t
        out[mine] = owner[mine]
    return out


def _lines_every(tag: int, named: tag_map.TagMap, tags: np.ndarray,
                 lining: Mapping[str, np.ndarray] | None) -> bool:
    """Whether *lining* has tets of *tag* for every chamber of *tag*: the
    condition for :func:`_split_shared` to follow the endocardia."""
    return bool(lining) and all(
        c in lining and np.any(tags[lining[c]] == tag) for c in named[tag].chambers)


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
    use_lining = _lines_every(tag, named, tags, lining)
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
           "available_chambers", "atrium_owner", "extract_chambers", "leak_hint",
           "valve_plane_tags"]
