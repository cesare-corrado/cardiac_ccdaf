"""
volume_postprocessor
====================
Adapt a tetrahedral volume: change element size, improve quality, keep
the anatomy.

The surface post-processor rebuilds a surface and hands it back. That is
the wrong shape for a volume — the tetrahedra are the mesh, not a
by-product of it — so this is a separate module rather than a mode of
that one. It drives MMG3D, which adapts the mesh it is given rather than
meshing from scratch, so an element in the result is a subdivision or a
merge of elements that were there before. That is what makes carrying a
fibre field across defensible at all.

Indices
-------
``mmgpy`` takes and returns **0-based** connectivity and converts to
MMG's own 1-based storage itself. Passing 1-based indices does not raise
where the mistake is made: MMG accepts the array and then reports
``tetrahedron N has volume null`` from deep inside its analysis phase,
which reads as a complaint about the mesh rather than about the caller.
That cost a feature once — this module was first built around temporary
files to avoid an in-memory API that had never actually failed — so the
convention is stated here and asserted in :func:`_from_mmg` rather than
trusted.

The vertex array that comes back is not compacted for the tetrahedra
alone either: MMG can return a vertex no element references, and one that
reaches a solver aborts the run, because a solver numbers its nodes from
the element list and the count then comes up short. They are dropped on
the way out, in :func:`_drop_unused_vertices`.

Labels ride as references
-------------------------
MMG carries an integer *reference* per element through the adaptation, so
``elemTag`` goes across as one and comes back exact. That is better than
re-deriving it afterwards by proximity, which is what the other fields
have to settle for. References are positive integers and a labelling is
not required to be, so tags are encoded to a dense ``1..n`` range on the
way in and decoded on the way out; a labelling that starts at 0, or skips
values, survives unchanged.

Everything else is ours to carry: MMG returns geometry and references,
not fibres and not point fields. Every call here therefore ends in
:func:`field_transfer.transfer_volume_fields`, and a caller cannot forget
it because it is not a separate step.

Boundary
--------
``freeze_boundary`` (MMG's ``nosurf``) is the default and is exact: on a
66,819-vertex ventricle every one of the 38,823 boundary vertices came
back at machine zero and the surface area was unchanged. Letting the
surface adapt is a genuinely different operation — the same mesh moved by
up to 1.5 mm, half a millimetre on average, and lost a third of its
boundary vertices — so it is opt-in, and the caller is expected to say so.

Interface with a source mesh
----------------------------
Tissue extracted from a larger mesh (:mod:`ccdaf.core.chamber_extract`)
touches the tissue left behind at its *interface*, recorded on its nodes.
``fix_interface`` keeps that interface exactly: its nodes and the boundary
faces on it are passed to MMG as required, and the rest of the boundary
and the interior adapt. The remeshed tissue then fits back into the source
mesh (:func:`ccdaf.core.chamber_merge.merge_into` replaces the old
elements). Measured on the left atrium of a four-chamber mesh: all 7,275
interface nodes came back at machine zero.

The ids into the source mesh survive where they still mean something: a
node that comes back where it was keeps its id, its interface flag and its
rim tag; a new node has none. The element ids do not survive (every
element is new), but the list of extracted elements does, so the merge
knows what to replace. The source tags of a region-tagged volume ride with
``elemTag`` as part of the MMG reference, so they come back exact too.

Size at the interface
---------------------
A fixed interface keeps its edges, so its faces cannot grow, but MMG
asked for one size (``hsiz``) makes the faces next to it that size at
once. Where two openings are close, as the left veins can be (1.5 mm),
two rows of 0.9 mm faces then fill the gap, and the vein bands of
:func:`ccdaf.core.volume_tags.band_openings` cannot keep a corridor
between them without giving away rim faces. So with ``fix_interface``
and a size, MMG is given a size per node instead (its metric): each
interface node takes the mean length of its interface edges, capped at
the requested size, and every other node the requested size. MMG's
gradation (``hgrad``) then grows the size away from the interface. After
:mod:`ccdaf.core.rim_refine`, the rims are fine (0.45 mm by default) and
the faces next to them stay close to that.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
import pyvista as pv

from ccdaf.core import tag_map
from ccdaf.core.chamber_extract import (
    CONTACT_FIELD, INTERFACE, OPENING_FIELD, SOURCE_CELL, SOURCE_CELLS, SOURCE_POINT,
)
from ccdaf.core.field_transfer import transfer_volume_fields
from ccdaf.core.volume_mesh import (
    TETRA, boundary_surface, orient_positive, tetrahedra, validate_tetrahedral,
)

#: The cell array carried across as MMG element references.
TAG_FIELD = "elemTag"
#: The previous tags of a region-tagged volume; carried with TAG_FIELD.
SOURCE_TAG = "sourceTag"

#: Field data that describes where the tissue came from, not its elements,
#: and so stays true through a remesh.
_KEPT_FIELD_DATA = (SOURCE_CELLS, tag_map.FIELD, "sourceTagMap")

#: Point fields carried between coincident nodes only, with the value a
#: new node takes.
_ID_POINT_FIELDS = {SOURCE_POINT: -1, INTERFACE: 0, OPENING_FIELD: 0,
                    CONTACT_FIELD: 0}

#: Boundary tolerance, as a fraction of the element size, used when the
#: caller adapts the boundary without naming one.
#:
#: Not left to MMG. Its own default is 0.01 *mesh units* — a sensible
#: figure for unit-scale geometry and absurd for a heart in millimetres,
#: where it demands the surface be approximated to 10 um. Measured on a
#: 290,000-element ventricle at a 1.5 mm target, the cost roughly doubles
#: each time the tolerance halves: 23 s at 0.3, 27 s at 0.1, 56 s at
#: 0.05. MMG's default is five times tighter again and does not finish in
#: any usable time — it simply looks like the application has hung.
#:
#: A fifth of the element size keeps the surface well inside the
#: discretisation it is being meshed at, and is what every validated run
#: used.
HAUSDORFF_FRACTION: float = 0.2

#: Gradation from the fixed interface (MMG's ``hgradreq``), used with
#: ``fix_interface`` when the caller gives no gradation: MMG's own
#: gradation default. MMG's default for this one is looser (2.3), which
#: lets the faces next to a fine rim be twice its edges at once.
INTERFACE_GRADATION: float = 1.3


@dataclass
class RemeshOptions:
    """What to ask MMG3D for.

    All lengths are in mesh units. Zero means "do not pass this to MMG",
    which leaves its own default — deliberately not a number of ours,
    because a guess baked in here would be wrong on a mesh in centimetres.

    ``target_edge`` (MMG's ``hsiz``) asks for one uniform size and is the
    simple case. ``min_edge`` / ``max_edge`` (``hmin`` / ``hmax``) give a
    band instead; MMG rejects being given both, so :meth:`validate` says
    so before the call rather than letting it fail deep inside.
    """

    target_edge: float = 0.0
    min_edge: float = 0.0
    max_edge: float = 0.0
    #: Hausdorff distance: how far the adapted boundary may stray from
    #: the original. Ignored while the boundary is frozen.
    hausdorff: float = 0.0
    #: Gradation: the largest ratio allowed between two adjacent edges'
    #: lengths. It limits how fast size may change, not what the size is,
    #: so it only bites where the size varies — which on this path means
    #: while the boundary is adapting and MMG is deriving a size from
    #: surface curvature. With a frozen boundary it is measurably inert.
    gradation: float = 0.0
    #: Freeze the boundary, adapting only the interior. See the module
    #: docstring for why this is the default.
    freeze_boundary: bool = True
    #: Keep the interface with the source mesh exactly (needs the
    #: ``sourceInterface`` field extraction writes); the rest of the
    #: boundary adapts unless ``freeze_boundary``.
    fix_interface: bool = False

    def validate(self) -> None:
        if any(v < 0.0 for v in (self.target_edge, self.min_edge,
                                 self.max_edge, self.hausdorff,
                                 self.gradation)):
            raise ValueError("remesh sizes must not be negative")
        if self.target_edge > 0.0 and (self.min_edge > 0.0
                                       or self.max_edge > 0.0):
            raise ValueError(
                "give either a target edge length or a min/max band, "
                "not both")
        if (self.min_edge > 0.0 and self.max_edge > 0.0
                and self.min_edge > self.max_edge):
            raise ValueError("min edge length exceeds max")

    def as_mmg_options(self) -> dict:
        """The subset MMG is actually told about."""
        options = {"verbose": -1}
        for key, value in (("hsiz", self.target_edge),
                           ("hmin", self.min_edge),
                           ("hmax", self.max_edge),
                           ("hausd", self.hausdorff),
                           ("hgrad", self.gradation)):
            if value > 0.0:
                options[key] = float(value)
        if self.freeze_boundary:
            options["nosurf"] = True
        return options


# ---------------------------------------------------------------------
# References
# ---------------------------------------------------------------------
def encode_tags(tags: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Tags as dense ``1..n`` references, plus the values to decode with.

    MMG's references are positive integers; a labelling need not be. A
    mesh tagged 0 and 7 is perfectly ordinary and would lose its 0
    outright, so the values are encoded rather than passed through.
    """
    values = np.unique(np.asarray(tags))
    codes = (np.searchsorted(values, tags) + 1).astype(np.int32)
    return codes, values


def decode_tags(refs: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Invert :func:`encode_tags`, keeping the original values and dtype.

    A reference outside the encoded range would mean MMG invented one,
    which would silently mislabel elements of a mesh someone is about to
    simulate. Raised rather than clamped.
    """
    refs = np.asarray(refs, dtype=np.int64)
    if refs.size and (refs.min() < 1 or refs.max() > len(values)):
        raise RuntimeError(
            f"MMG returned element references outside the range it was "
            f"given (1..{len(values)}); the labelling cannot be restored.")
    return values[refs - 1]


# ---------------------------------------------------------------------
# To and from MMG
# ---------------------------------------------------------------------
def _mean_edge(grid) -> float:
    """Mean tetrahedron edge length of *grid*, in mesh units."""
    tets = tetrahedra(grid)
    if tets.size == 0:
        return 0.0
    points = np.asarray(grid.points, dtype=float)
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    lengths = np.concatenate([
        np.linalg.norm(points[tets[:, j]] - points[tets[:, i]], axis=1)
        for i, j in pairs])
    return float(lengths.mean())


def _to_mmg(grid, fix_interface: bool = False):
    """Build an ``MmgMesh3D`` from *grid*; return it and the tag values.

    The boundary triangles are supplied explicitly. MMG needs them to
    know which faces are the surface, which is what ``nosurf`` freezes;
    without them a frozen boundary has nothing to freeze.

    Orientation is normalised here rather than at load, so what is read
    from disk is what is written back. MMG refuses a tetrahedron whose
    signed volume is not positive.
    """
    import mmgpy

    validate_tetrahedral(grid)
    points = np.asarray(grid.points, dtype=float)
    tets, _flipped = orient_positive(points, tetrahedra(grid))

    surface = boundary_surface(grid)
    origin_ids = np.asarray(surface.point_data["vtkOriginalPointIds"],
                            dtype=np.int64)
    faces = np.asarray(surface.faces).reshape(-1, 4)[:, 1:]
    triangles = origin_ids[faces].astype(np.int32)

    if TAG_FIELD in grid.cell_data:
        tags = np.asarray(grid.cell_data[TAG_FIELD])
        if SOURCE_TAG in grid.cell_data:
            # Both labellings in one reference: each (tag, source tag) pair
            # is one code, so both come back exact.
            pairs = np.stack([tags, np.asarray(grid.cell_data[SOURCE_TAG])
                              .astype(tags.dtype)], axis=1)
            values, codes = np.unique(pairs, axis=0, return_inverse=True)
            refs = (codes.ravel() + 1).astype(np.int32)
        else:
            refs, values = encode_tags(tags)
    else:
        refs = np.ones(len(tets), dtype=np.int32)
        values = None

    mesh = mmgpy.MmgMesh3D()
    mesh.set_mesh_size(len(points), len(tets), 0, len(triangles), 0, 0)
    mesh.set_vertices(points, np.zeros(len(points), dtype=np.int32))
    mesh.set_tetrahedra(tets.astype(np.int32), refs)
    mesh.set_triangles(triangles, np.ones(len(triangles), dtype=np.int32))
    if fix_interface:
        if INTERFACE not in grid.point_data:
            raise ValueError("this volume has no recorded interface: extract "
                             "it from its source mesh first")
        on = np.asarray(grid.point_data[INTERFACE]) > 0
        mesh.set_required_vertices(np.where(on)[0].astype(np.int32))
        mesh.set_required_triangles(
            np.where(on[triangles].all(1))[0].astype(np.int32))
    return mesh, values


def _from_mmg(mesh, values: Optional[np.ndarray],
              on_status: Optional[Callable[[str], None]] = None
              ) -> pv.UnstructuredGrid:
    """Read an ``MmgMesh3D`` back as a grid, restoring the tags."""
    points = np.asarray(mesh.get_vertices_with_refs()[0], dtype=float)
    tets, refs = mesh.get_tetrahedra_with_refs()
    tets = np.asarray(tets, dtype=np.int64)

    # The 0-based convention, asserted rather than trusted: a silent
    # off-by-one here produces a mesh that looks plausible and encloses
    # the wrong volume. See the module docstring.
    if tets.size and (tets.min() < 0 or tets.max() >= len(points)):
        raise RuntimeError(
            "MMG returned connectivity outside the vertex range — the "
            "0-based index convention no longer holds.")

    points, tets = _drop_unused_vertices(points, tets, on_status)

    out = pv.UnstructuredGrid({TETRA: tets}, points)
    if values is not None:
        decoded = decode_tags(np.asarray(refs), values)
        if decoded.ndim == 2:
            out.cell_data[TAG_FIELD] = decoded[:, 0]
            out.cell_data[SOURCE_TAG] = decoded[:, 1]
        else:
            out.cell_data[TAG_FIELD] = decoded
    return out


def _drop_unused_vertices(points: np.ndarray, tets: np.ndarray,
                          on_status: Optional[Callable[[str], None]] = None
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """Return *points* and *tets* with vertices no tetrahedron uses removed.

    MMG's vertex array is not compacted for the tetrahedra alone. A vertex
    it kept for a boundary triangle, or for bookkeeping of its own, can
    come back referenced by no element at all. Such a vertex is invisible
    in the viewer and fatal much later: a solver indexes its nodes from the
    element list, so a node no element mentions makes the count come up
    short and the run abort before it starts. The mesh is still ours here,
    so this is the place to drop them rather than the export's.

    This cannot paper over a 1-based array. Under that misreading every
    index is one too high, vertex 0 is unused *and* the last index is one
    past the end, so the range check above fires first and this is never
    reached.
    """
    if not len(points):
        return points, tets
    used = np.unique(tets) if tets.size else np.zeros(0, dtype=np.int64)
    if len(used) == len(points):
        return points, tets

    remap = np.empty(len(points), dtype=np.int64)
    remap[used] = np.arange(len(used))
    dropped = len(points) - len(used)
    if on_status is not None:
        noun = "vertex" if dropped == 1 else "vertices"
        on_status(f"Dropped {dropped} {noun} MMG left behind that no "
                  f"tetrahedron uses.")
    return points[used], remap[tets] if tets.size else tets


def interface_sizes(grid, size: float) -> np.ndarray:
    """The size MMG is asked for at each node of *grid* (mesh units):
    *size*, or at a node of the recorded interface the mean length of its
    interface edges when that is shorter (see the module notes)."""
    grid = pv.wrap(grid)
    out = np.full(grid.n_points, float(size))
    if INTERFACE not in grid.point_data:
        return out
    on = np.asarray(grid.point_data[INTERFACE]) > 0
    surface = boundary_surface(grid)
    origin = np.asarray(surface.point_data["vtkOriginalPointIds"], dtype=np.int64)
    tri = origin[np.asarray(surface.faces).reshape(-1, 4)[:, 1:]]
    tri = tri[on[tri].all(1)]
    if not len(tri):
        return out
    edges = np.unique(np.sort(np.concatenate(
        [tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), axis=1), axis=0)
    P = np.asarray(grid.points, dtype=float)
    length = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
    total = np.bincount(edges.ravel(), np.repeat(length, 2), grid.n_points)
    count = np.bincount(edges.ravel(), minlength=grid.n_points)
    has = count > 0
    out[has] = np.minimum(out[has], total[has] / count[has])
    return out


def remesh(grid,
           options: Optional[RemeshOptions] = None,
           on_status: Optional[Callable[[str], None]] = None):
    """Adapt ``grid`` with MMG3D and return the result, fields and all.

    ``grid`` is not modified.

    Raises ``RuntimeError`` if MMG cannot remesh the mesh, and
    ``ValueError`` for options it would reject.
    """
    options = options or RemeshOptions()
    options.validate()

    source = pv.wrap(grid)
    if on_status is not None:
        on_status(f"Remeshing {source.n_cells} tetrahedra…")

    mesh, values = _to_mmg(source, options.fix_interface)
    sent = options.as_mmg_options()
    if not options.freeze_boundary and "hausd" not in sent:
        # Never left to MMG — see HAUSDORFF_FRACTION.
        size = options.target_edge or options.max_edge or _mean_edge(source)
        if size > 0.0:
            sent["hausd"] = HAUSDORFF_FRACTION * size
            if on_status is not None:
                on_status(f"Boundary tolerance not set; using "
                          f"{sent['hausd']:.3g} (a fifth of the element "
                          f"size).")
    size = options.target_edge or options.max_edge
    if options.fix_interface and size > 0.0:
        # A size per node instead of one: fine next to the interface.
        sizes = interface_sizes(source, size)
        mesh.set_field("metric", sizes.reshape(-1, 1))
        sent.pop("hsiz", None)
        if INTERFACE_GRADATION:
            sent["hgradreq"] = float(options.gradation or INTERFACE_GRADATION)
        if on_status is not None:
            fine = sizes < size
            if fine.any():
                on_status(f"Size at {int(fine.sum())} interface nodes taken "
                          f"from their edges ({sizes[fine].min():.3g} to "
                          f"{sizes[fine].max():.3g}).")
    try:
        report = mesh.remesh(**sent)
    except Exception as exc:
        raise RuntimeError(
            f"MMG3D could not remesh this volume: {exc}") from exc

    result = _from_mmg(mesh, values, on_status)
    if result.n_cells == 0:
        raise RuntimeError("MMG3D returned a mesh with no tetrahedra.")

    # elemTag came back exactly, as references. Everything else has to be
    # carried, and re-deriving the labels by proximity would only make
    # them worse.
    carried = {TAG_FIELD, SOURCE_TAG, SOURCE_CELL, *_ID_POINT_FIELDS}
    transfer_volume_fields(source, result, exclude=carried,
                           on_status=on_status)
    _carry_ids(source, result, on_status)

    if on_status is not None:
        quality = ""
        if isinstance(report, dict) and "quality_mean_after" in report:
            quality = (f", mean quality "
                       f"{report['quality_mean_before']:.3f} → "
                       f"{report['quality_mean_after']:.3f}")
        on_status(f"Remeshed {source.n_cells} → {result.n_cells} "
                  f"tetrahedra{quality}.")
    return result


def _carry_ids(source, result, on_status=None) -> None:
    """The source-mesh ids and flags of the nodes that stayed put, and the
    field data that stays true; see the module docstring. In place."""
    for name in _KEPT_FIELD_DATA:
        if name in source.field_data:
            result.field_data[name] = source.field_data[name]
    names = [n for n in _ID_POINT_FIELDS if n in source.point_data]
    if not names and SOURCE_CELL not in source.cell_data:
        return
    from scipy.spatial import cKDTree

    src_points = np.asarray(source.points, dtype=float)
    tol = 1e-9 * max(float(np.linalg.norm(np.ptp(src_points, axis=0))), 1e-300)
    distance, near = cKDTree(src_points).query(np.asarray(result.points),
                                               k=1, workers=-1)
    same = distance <= tol
    for name in names:
        values = np.asarray(source.point_data[name])
        out = np.full(result.n_points, _ID_POINT_FIELDS[name], dtype=values.dtype)
        out[same] = values[near[same]]
        result.point_data[name] = out
    if SOURCE_CELL in source.cell_data:
        # Every element is new; the list of extracted ones is field data.
        result.cell_data[SOURCE_CELL] = np.full(result.n_cells, -1, dtype=np.int64)
    if INTERFACE in source.point_data and on_status is not None:
        lost = (int(np.sum(np.asarray(source.point_data[INTERFACE]) > 0))
                - int(np.sum(np.asarray(result.point_data[INTERFACE]) > 0)))
        if lost:
            on_status(f"{lost} interface nodes moved: this volume no longer "
                      "fits its source mesh.")


__all__ = ["RemeshOptions", "remesh", "interface_sizes", "encode_tags", "decode_tags",
           "TAG_FIELD", "HAUSDORFF_FRACTION"]
