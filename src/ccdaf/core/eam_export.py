"""
EAM export
==========

Write a loaded (and possibly repaired / smoothed) EAM mapping out again:

* ``EXPORT_BINARY`` — a pickled ``{'surface': ..., 'electrodes': ...}``
  dictionary, in the shape the reference Carto pipeline dumps, so its
  downstream steps can read ours.
* ``EXPORT_VTK`` — the surface with every field, for ParaView and the like.
* ``EXPORT_OPENEP`` — an OpenEP case (``.mat``), written by
  :func:`ccdaf.io.openep_functions.export_openep_mat`.

Both reflect the mesh as it currently stands, not as it was read: repairs,
smoothing and the electrode displacement that follows it are all included.

Two deliberate differences from what the reference Carto pipeline writes,
recorded here because they look like omissions and are not:

* **No-data is NaN**, where a raw Carto export carries ``+/-10000``. The
  sentinel is masked at load. Nothing downstream is worse off: the pickled
  electrodes — the only part read back — keep the raw sentinel, so the
  ``LAT > -1000`` artifact filter still works, and a binary vtk carries NaN
  natively for anything that reads the surface. A magic number that
  interpolates to a plausible wrong answer is the worse of the two.
  The one exception is *ASCII* vtk, whose legacy reader cannot parse a ``nan``
  token at all: there no-data is written back as ``CARTO_NODATA`` and folded
  to NaN on read (see :func:`mesh_loader.nodata_to_sentinel`). That is a
  transport encoding, not a change of decision — in memory, and in binary,
  no-data stays NaN.
* **LAT is not zero-based.** ``generate_polydata`` subtracts the smallest
  valid LAT so its exported field starts at 0; ours stays in Carto's own
  frame. That shift has no numerical consumer — the Gaussian-process step
  is fed the *unshifted* electrode LAT from the pickle, and ``gpmi``
  centres and standardises its data anyway, so a constant offset is a
  no-op to it. Zero-basing would only make the file disagree with what the
  app shows, and lose the absolute reference. ``LAT - np.nanmin(LAT)``
  restores it if a downstream reader ever wants it.
"""
from __future__ import annotations

import pickle
from typing import Mapping, Optional

import numpy as np
import pyvista as pv

from ccdaf.core import tag_map as tag_names
from ccdaf.io.carto_egm import pack_egm


EXPORT_BINARY = "binary"
EXPORT_VTK = "vtk"
EXPORT_OPENEP = "openep"

# Suffix each format is written with.
EXPORT_SUFFIX = {
    EXPORT_BINARY: ".pkl",
    EXPORT_VTK: ".vtk",
    EXPORT_OPENEP: ".mat",
}


def polydata_to_carto_dict(mesh: pv.PolyData) -> dict:
    """Rebuild the reader's mesh dictionary from a surface.

    Inverse of :func:`eam_loader.carto_mesh_to_polydata`: point fields go
    back into a ``VertexColors`` matrix, named by ``ColorsNames`` and indexed
    by ``ColorsIDs``, so the result has the same shape as
    ``read_carto_mesh_file`` returns.
    """
    X = np.asarray(mesh.points, dtype=float)
    faces = np.asarray(mesh.faces).reshape(-1, 4)
    if faces.size and np.any(faces[:, 0] != 3):
        raise ValueError("mesh must contain triangles only")
    tri = faces[:, 1:].astype(int) if faces.size else np.zeros((0, 3), dtype=int)

    # One column per name is the format's whole premise, so a multi-component
    # field cannot go in: it would contribute three columns under one name and
    # silently shift every later field's ColorsID onto the wrong column. Only
    # scalars are Carto "colours" anyway — a surface rebuilt from a
    # segmentation arrives carrying marching cubes' own point Normals, which
    # are derived geometry, not a measured quantity.
    names = [n for n in mesh.point_data.keys()
             if np.asarray(mesh.point_data[n]).ndim == 1]
    if names:
        colors = np.column_stack(
            [np.asarray(mesh.point_data[n], dtype=float) for n in names])
    else:
        colors = np.zeros((X.shape[0], 0), dtype=float)

    return {
        "X": X,
        "Tri": tri,
        "VertexColors": colors,
        "ColorsIDs": np.arange(len(names), dtype=int),
        "ColorsNames": np.array(names),
    }


def electrodes_at(electrodes: Optional[dict],
                  points: Optional[np.ndarray]) -> Optional[dict]:
    """Copy the electrode record with its coordinates set to ``points``.

    The stored record keeps Carto's own columns; only x/y/z are rewritten,
    so a displaced electrode still carries its voltages, LAT and catheter id.
    Mismatched lengths leave the record untouched — better to export the
    original coordinates than to pair measurements with the wrong points.
    """
    if electrodes is None:
        return None
    out = dict(electrodes)
    data = np.array(electrodes.get("data"), dtype=float, copy=True)
    pts = None if points is None else np.asarray(points, dtype=float)
    if (pts is not None and data.ndim == 2 and data.shape[1] >= 4
            and data.shape[0] == pts.shape[0]):
        data[:, 1:4] = pts
    out["data"] = data
    return out


#: Payload keys ``export_binary`` writes itself. A point set may not
#: claim one of them: the collision would silently replace the surface
#: or the electrodes with a name → xyz mapping.
_RESERVED_KEYS = frozenset(("surface", "electrodes", "elemTag", "cell_fields", "egm",
                            "tag_map"))


def _plain_seeds(seeds) -> dict:
    """Seeds as ``{name: [x, y, z]}`` of plain finite floats."""
    out = {}
    for name, xyz in seeds.items():
        arr = np.asarray(xyz, dtype=float).reshape(-1)
        if arr.shape != (3,) or not np.isfinite(arr).all():
            raise ValueError(f"seed '{name}' is not a finite 3-vector: {xyz}")
        out[str(name)] = [float(v) for v in arr]
    return out


def export_binary(path: str, mesh: pv.PolyData,
                  electrodes: Optional[dict] = None,
                  electrode_points: Optional[np.ndarray] = None,
                  point_sets: Optional[Mapping[str, dict]] = None,
                  include_elem_tag: bool = False,
                  cell_fields: Optional[Mapping[str, np.ndarray]] = None,
                  egm: Optional[dict] = None,
                  tag_map: Optional[Mapping[int, object]] = None) -> None:
    """Pickle ``{'surface': <reader dict>, 'electrodes': <record>}``.

    ``cell_fields`` maps a cell field's name to its values — ``tissueTag``
    and any other per-triangle array the Carto surface dict has no room
    for — and is written under one ``"cell_fields"`` key only when non-empty.
    ``elemTag`` is never taken from it: it keeps its own key, so a bundle
    stays readable by a version that knows nothing of ``cell_fields``.

    ``point_sets`` and ``include_elem_tag`` extend the payload for the
    File → Save bundle. ``point_sets`` maps a seed profile's ``export_key``
    to its ``{name: xyz}`` mapping — ``"seed_LA"``, ``"seed_RA"``,
    and whatever anatomy is added next — and only non-empty sets are
    written, so a bundle never claims a set the session does not hold. An
    ``"elemTag"`` key (the cell tags, which the Carto surface dict cannot
    carry) appears only when asked for, so the EAM export's own output is
    unchanged. The reference downstream reads
    ``['surface']``/``['electrodes']`` and ignores the rest, so the extra
    keys stay compatible.

    ``egm`` is the electrogram dictionary of :mod:`ccdaf.io.carto_egm`. It
    is written under an ``"egm"`` key, traces zlib-compressed, only when
    given, so a bundle without electrograms is exactly as before.

    ``tag_map`` is what each ``elemTag`` number means (see
    :mod:`ccdaf.core.tag_map`). It is written under a ``"tag_map"`` key,
    as ``{tag: {"name", "chamber", "role"}}`` (plain dictionaries, so the
    bundle does not depend on ccdaf's classes), only when given and
    non-empty.

    A key colliding with the payload's own (``surface``, ``electrodes``,
    ``elemTag``, ``cell_fields``, ``egm``, ``tag_map``) is rejected rather than allowed
    to overwrite it.
    """
    payload = {
        "surface": polydata_to_carto_dict(mesh),
        "electrodes": electrodes_at(electrodes, electrode_points),
    }
    for key, points in (point_sets or {}).items():
        if not points:
            continue
        if key in _RESERVED_KEYS:
            raise ValueError(f"point-set key '{key}' is reserved")
        payload[str(key)] = _plain_seeds(points)
    if include_elem_tag and "elemTag" in mesh.cell_data:
        payload["elemTag"] = np.asarray(mesh.cell_data["elemTag"]).astype(int)
    extra = {}
    for name, values in (cell_fields or {}).items():
        if str(name) == "elemTag":
            continue
        values = np.asarray(values)
        if values.ndim < 1 or values.shape[0] != mesh.n_cells:
            raise ValueError(
                f"cell field '{name}' has {values.shape[0] if values.ndim else 0} "
                f"values for {mesh.n_cells} cells")
        extra[str(name)] = values
    if extra:
        payload["cell_fields"] = extra
    if egm is not None:
        payload["egm"] = pack_egm(egm)
    if tag_map:
        payload["tag_map"] = {k: dict(e._asdict()) for k, e in
                              tag_names.normalise(tag_map).items()}
    with open(path, "wb") as fh:
        pickle.dump(payload, fh)


def export_vtk(path: str, mesh: pv.PolyData, binary: bool = True) -> None:
    """Write the surface with all of its fields, for ParaView.

    Unlike :meth:`MeshLoader.save` — which strips to the project format —
    nothing is dropped. Electrodes are not part of this file; they are
    separate geometry.

    ``binary`` is the default because this file carries every field and a
    text copy of it is large; pass ``False`` where a reader needs ASCII.

    Binary carries Carto's NaN no-data natively. ASCII cannot — VTK's own
    ASCII reader mis-parses ``nan`` and drops every field after the first
    no-data one — so no-data is encoded as the Carto sentinel, which
    :meth:`MeshLoader.load` folds back to NaN. See
    :func:`mesh_loader.nodata_to_sentinel`.
    """
    if binary:
        mesh.save(str(path), binary=True)
        return
    from ccdaf.core.mesh_loader import nodata_to_sentinel
    out = mesh.copy(deep=True)             # never mutate the live mesh's NaN
    nodata_to_sentinel(out)
    out.save(str(path), binary=False)


__all__ = [
    "EXPORT_BINARY",
    "EXPORT_VTK",
    "EXPORT_SUFFIX",
    "polydata_to_carto_dict",
    "electrodes_at",
    "export_binary",
    "export_vtk",
]
