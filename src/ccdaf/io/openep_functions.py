"""
OpenEP files
============

Read an OpenEP case (a MATLAB ``.mat`` file holding one ``userdata`` struct)
into the objects ccdaf works with, and write those objects back as one.

* :func:`read_openep_mat` — the raw ``userdata`` struct as nested dicts.
* :func:`openep_to_eam` — a ``userdata`` dict becomes an :class:`EAMData`:
  surface + point fields, the mapping points as ``electrodes`` (same layout
  as ``load_carto_electrodes``), and the electrograms as an ``egm`` dict
  (same layout as ``carto_egm.load_carto_egm``).
* :func:`load_openep_case` — the two above in one call.
* :func:`eam_to_openep` / :func:`export_openep_mat` — the way back.

What the file holds
-------------------
``userdata.surface``:

* ``triRep.X`` (n, 3) vertices and ``triRep.Triangulation`` (m, 3),
  **1-based** (MATLAB);
* ``act_bip`` (n, 2): local activation time, bipolar voltage;
* ``uni_imp_frc`` (n, 3): unipolar voltage, impedance, contact force;
* optional ``thickness`` (n,) and ``cell_region`` (m,).

``userdata.electric``, one row per mapping point:

* ``egm`` (p, s) bipolar, ``egmUni`` (p, s, 2) its two unipoles,
  ``egmRef`` (p, s) reference, ``ecg`` (p, s) surface ECG, all in mV;
* ``egmX`` (p, 3) point position, ``egmUniX`` (p, 3, 2) unipole positions,
  ``egmSurfX`` (p, 3) position projected on the surface;
* ``annotations``: ``referenceAnnot`` and ``mapAnnot`` (p,) as sample
  indices, ``woi`` (p, 2) relative to the reference, in ms;
* ``voltages.bipolar`` / ``voltages.unipolar`` (p,);
* ``names`` / ``tags`` (p,) strings.

A sample is 1 ms (OpenEP's ``sampleFrequency`` defaults to 1 kHz, and a
file may carry another value). The local activation time of a point is
``mapAnnot - referenceAnnot``.

How electrograms are stored in ccdaf
------------------------------------
The ccdaf ``egm`` dict is organised by catheter *placement*. OpenEP keeps no
placement, so on import each point is one placement holding one bipole:
trace columns are ``[reference, bipolar, unipole 1, unipole 2, *ecg]`` and
``point_link[i, 0] == i``. ``ecg`` holds every extra channel the case was
built with (``ecgNames``): one is stored as (p, s), several as (p, s, k).

Traces are stored as int16 counts times a gain. OpenEP files exported from
Carto hold values on Carto's 0.003 mV grid; when the data sit on such a grid
that step is the gain and nothing is lost, otherwise the gain is the
smallest step that fits the largest amplitude.

On export the placements are turned back into points through
``point_link``, whichever system the map came from, so a Carto map exports
with its electrograms. ``egmSurfX`` / ``barDirection`` are the mesh vertex
nearest each point and the surface normal there, as OpenEP computes them.

"""
from __future__ import annotations

import os
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pyvista as pv
import scipy.io as sio
from scipy.spatial import cKDTree

from ccdaf.core.eam_loader import EAMData
from ccdaf.io.carto_egm import EGM_FORMAT_VERSION

OPENEP_SUFFIX = ".mat"

# Default sampling frequency (Hz) of an OpenEP file without ``sampleFrequency``.
OPENEP_SAMPLE_FREQUENCY: float = 1000.0

# Point-field names, chosen to match the Carto vertex-colour names so the
# same field reads the same whichever system the map came from.
FIELD_LAT = "LAT"
FIELD_BIPOLAR = "Bipolar"
FIELD_UNIPOLAR = "Unipolar"
FIELD_IMPEDANCE = "Impedance"
FIELD_FORCE = "Force"
FIELD_THICKNESS = "Thickness"
CELL_REGION = "cell_region"

# Electrode-table columns, the layout load_carto_electrodes returns.
ELECTRODE_NAMES = ['node_id', 'x_coord', 'y_coord', 'z_coord',
                   'unipolar_voltage', 'bipolar_voltage', 'LAT', 'cathID']

# Trace columns of an egm dict built from an OpenEP file:
# [reference, bipolar, unipole 1, unipole 2, *ecgNames].
CH_BIP, CH_UNI1, CH_UNI2 = "bipolar", "unipole 1", "unipole 2"
OPENEP_CATHETER = "openep"

# Largest |count| a trace may use. Carto saturates at 32768 counts (98.304 mV
# at 0.003 mV), so the full int16 range is allowed; +32768 is clipped to
# +32767, one count, and only on an already saturated sample.
_INT16_MAX = 32768
# Candidate quantisation steps (mV); the first one the data sit on is used.
_GAIN_CANDIDATES = (0.003, 0.001, 0.0001)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _to_python(obj: Any) -> Any:
    """``mat_struct`` trees (scipy, squeezed) → nested dicts / arrays."""
    if isinstance(obj, sio.matlab.mat_struct):
        return {k: _to_python(getattr(obj, k)) for k in obj._fieldnames}
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        # Filled element by element: np.array() on a list of equal-length
        # arrays would build a 2D array instead of keeping one cell each.
        out = np.empty(obj.size, dtype=object)
        for i, o in enumerate(obj.ravel()):
            out[i] = _to_python(o)
        return out.reshape(obj.shape)
    return obj


def _is_v73(path: str) -> bool:
    with open(path, "rb") as fh:
        return fh.read(19).startswith(b"MATLAB 7.3")


def read_openep_mat(path: str) -> dict:
    """Read the ``userdata`` struct of an OpenEP ``.mat`` file.

    MATLAB v5/v7 files only. A v7.3 file (HDF5) raises ``ValueError``: it
    needs ``h5py``, which ccdaf does not depend on.
    """
    if _is_v73(path):
        raise ValueError(f"{os.path.basename(path)} is a MATLAB v7.3 (HDF5) "
                         "file; re-save it as v7 (save(..., '-v7')).")
    raw = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    if "userdata" not in raw:
        raise ValueError(f"{os.path.basename(path)} is not an OpenEP case "
                         "(no 'userdata' variable).")
    return _to_python(raw["userdata"])


def _arr(d: dict, key: str, dtype=float) -> np.ndarray:
    """``d[key]`` as an array, or an empty one when absent."""
    v = d.get(key) if isinstance(d, dict) else None
    if v is None:
        return np.empty(0, dtype=dtype)
    return np.asarray(v, dtype=dtype)


def _columns(a: np.ndarray, n_rows: int, n_cols: int) -> np.ndarray:
    """*a* as (n_rows, n_cols); all-NaN when missing or the wrong size."""
    a = np.asarray(a, dtype=float)
    if a.size == n_rows * n_cols:
        return a.reshape(n_rows, n_cols)
    return np.full((n_rows, n_cols), np.nan)


def openep_surface_to_polydata(surface: dict) -> pv.PolyData:
    """Build a ``pyvista.PolyData`` from ``userdata.surface``.

    Point fields: ``LAT``, ``Bipolar``, ``Unipolar``, ``Impedance``,
    ``Force`` and, when present, ``Thickness``. Cell fields: ``elemTag``
    (all 1, the body label, as for a Carto map) and ``cell_region`` when
    the file has one.
    """
    tri = surface.get("triRep", {})
    X = _arr(tri, "X").reshape(-1, 3)
    T = _arr(tri, "Triangulation", np.int64).reshape(-1, 3) - 1   # 1-based
    if X.size == 0 or T.size == 0:
        raise ValueError("OpenEP surface has no geometry (empty X or Triangulation).")
    if T.min() < 0 or T.max() >= len(X):
        raise ValueError("OpenEP triangulation indexes vertices that do not exist.")
    faces = np.hstack([np.full((len(T), 1), 3, dtype=np.int64), T]).ravel()
    poly = pv.PolyData(X, faces)

    n = len(X)
    act_bip = _columns(_arr(surface, "act_bip"), n, 2)
    uif = _columns(_arr(surface, "uni_imp_frc"), n, 3)
    poly.point_data[FIELD_LAT] = act_bip[:, 0]
    poly.point_data[FIELD_BIPOLAR] = act_bip[:, 1]
    poly.point_data[FIELD_UNIPOLAR] = uif[:, 0]
    poly.point_data[FIELD_IMPEDANCE] = uif[:, 1]
    poly.point_data[FIELD_FORCE] = uif[:, 2]
    thick = _arr(surface, "thickness")
    if thick.size == n:
        poly.point_data[FIELD_THICKNESS] = thick.ravel()

    poly.cell_data["elemTag"] = np.ones(poly.n_cells, dtype=np.int32)
    region = _arr(surface, "cell_region", np.int64)
    if region.size == poly.n_cells:
        poly.cell_data[CELL_REGION] = region.ravel().astype(np.int32)
    return poly


def _gain_for(traces: np.ndarray) -> float:
    """mV per int16 count for *traces* (float mV, NaN allowed)."""
    finite = traces[np.isfinite(traces)]
    if finite.size == 0:
        return 0.003
    peak = float(np.abs(finite).max())
    sample = finite[:: max(1, finite.size // 200000)]
    for g in _GAIN_CANDIDATES:
        if peak / g <= _INT16_MAX and \
                np.allclose(sample / g, np.round(sample / g), atol=1e-3):
            return g
    return max(peak / _INT16_MAX, 1e-9)


def _names(value: Any, n: int, default: str) -> List[str]:
    """A MATLAB string / cell of strings as *n* names (``default`` fills)."""
    if value is None:
        return [default] * n if n == 1 else [f"{default} {i + 1}" for i in range(n)]
    items = [value] if isinstance(value, str) else \
        [_text(v) for v in np.asarray(value, dtype=object).ravel()]
    if len(items) != n:
        return _names(None, n, default)
    return [s or (default if n == 1 else f"{default} {i + 1}")
            for i, s in enumerate(items)]


def _openep_egm(electric: dict, n_points: int) -> Optional[dict]:
    """``userdata.electric`` traces → a ccdaf ``egm`` dict, or ``None``."""
    bip = _arr(electric, "egm")
    if bip.size == 0 or n_points == 0:
        return None
    n_s = bip.size // n_points
    bip = bip.reshape(n_points, n_s)
    uni = _arr(electric, "egmUni")
    uni = uni.reshape(n_points, n_s, 2) if uni.size == n_points * n_s * 2 \
        else np.full((n_points, n_s, 2), np.nan)
    ref = _columns(_arr(electric, "egmRef"), n_points, n_s)
    # ecg is (p, s) for one channel, (p, s, k) for k: MATLAB squeezes it.
    ecg = _arr(electric, "ecg")
    n_ecg = ecg.size // (n_points * n_s) if ecg.size % (n_points * n_s) == 0 else 0
    ecg = ecg.reshape(n_points, n_s, n_ecg) if n_ecg else np.empty((n_points, n_s, 0))
    ecg_names = _names(electric.get("ecgNames"), n_ecg, "ECG")
    ref_names = _names(electric.get("egmRefNames"), 1, "reference")

    stack = np.concatenate([ref[:, None], bip[:, None],
                            np.moveaxis(uni, 2, 1), np.moveaxis(ecg, 2, 1)], axis=1)
    missing = ~np.isfinite(stack).any(axis=2)
    gain = _gain_for(stack)
    traces = np.round(np.nan_to_num(stack, nan=0.0) / gain)
    traces = np.clip(traces, -32768, 32767).astype(np.int16)

    ann = electric.get("annotations", {})
    ref_ann = _arr(ann, "referenceAnnot").ravel()
    ref_ann = np.where(np.isfinite(ref_ann), ref_ann, 0).astype(np.int32) \
        if ref_ann.size == n_points else np.zeros(n_points, dtype=np.int32)
    warnings = []
    woi_raw = _arr(ann, "woi")
    if woi_raw.size == 2 * n_points:
        rows = [tuple(r) for r in woi_raw.reshape(-1, 2).tolist()
                if np.all(np.isfinite(r))]
        counts = Counter(rows)
        woi = tuple(int(v) for v in counts.most_common(1)[0][0]) if counts \
            else (None, None)
        if len(counts) > 1:
            warnings.append(f"the window of interest varies within the map; {woi} is stored")
    else:
        woi = (None, None)

    uni_x = _arr(electric, "egmUniX")
    if uni_x.size == n_points * 6:
        positions = np.transpose(uni_x.reshape(n_points, 3, 2), (0, 2, 1))
    else:
        positions = np.full((n_points, 2, 3), np.nan)
        warnings.append("the file has no unipole positions")

    catheter = {
        "electrode_channels": [CH_UNI1, CH_UNI2],
        "positions": positions.astype(np.float32),
        "electrode_column": np.array([2, 3], dtype=np.int32),
        "bipole_electrodes": np.array([[0, 1]], dtype=np.int32),
        "bipole_column": np.array([1], dtype=np.int32),
        "point_link": np.arange(n_points, dtype=np.int32).reshape(-1, 1),
        "point_electrode": np.zeros((n_points, 1), dtype=np.int8),
    }
    return {
        "version": EGM_FORMAT_VERSION,
        "map_name": "",
        "gain": float(gain),
        "woi": woi,
        "channel_names": [ref_names[0], CH_BIP, CH_UNI1, CH_UNI2, *ecg_names],
        "traces": traces,
        "channel_missing": missing,
        "reference_annotation": ref_ann,
        "catheters": {OPENEP_CATHETER: catheter},
        "warnings": warnings,
        "sample_frequency": float(electric.get("sampleFrequency",
                                               OPENEP_SAMPLE_FREQUENCY)),
    }


def _text(item: Any) -> str:
    """A MATLAB string cell as text; an empty cell loads as ``[]``, read ''."""
    if isinstance(item, np.ndarray):
        return "" if item.size == 0 else str(item.ravel()[0])
    return str(item)


def _openep_electrodes(electric: dict) -> Optional[dict]:
    """``userdata.electric`` points → the ``load_carto_electrodes`` layout.

    Besides ``Names`` / ``data``, keeps what only an OpenEP export uses: the
    point names and tags, the per-point electrode names and the impedance
    traces, so a case written back loses none of them.
    """
    xyz = _arr(electric, "egmX")
    if xyz.size == 0:
        return None
    xyz = xyz.reshape(-1, 3)
    n = len(xyz)
    volt = electric.get("voltages", {})
    ann = electric.get("annotations", {})

    def col(d, key):
        a = _arr(d, key).ravel()
        return a if a.size == n else np.full(n, np.nan)

    lat = col(ann, "mapAnnot") - col(ann, "referenceAnnot")
    data = np.column_stack([np.arange(n, dtype=float), xyz,
                            col(volt, "unipolar"), col(volt, "bipolar"),
                            lat, np.zeros(n)])
    out = {"Names": list(ELECTRODE_NAMES), "data": data}
    for key in ("names", "tags"):
        v = electric.get(key)
        if v is not None and np.size(v) == n:
            out[key] = [_text(s) for s in np.asarray(v, dtype=object).ravel()]
    bip_names = electric.get("electrodeNames_bip")
    if bip_names is not None and np.size(bip_names) == n:
        out["electrode_names_bip"] = [_text(s) for s in
                                      np.asarray(bip_names, dtype=object).ravel()]
    uni_names = electric.get("electrodeNames_uni")
    if uni_names is not None and np.size(uni_names) == 2 * n:
        u = np.asarray(uni_names, dtype=object).reshape(n, 2)
        out["electrode_names_uni"] = [[_text(a), _text(b)] for a, b in u]
    imp = electric.get("impedances")
    if isinstance(imp, dict) and np.size(imp.get("time")) == n \
            and np.size(imp.get("value")) == n:
        out["impedances"] = {"time": imp["time"], "value": imp["value"]}
    return out


def openep_to_eam(userdata: dict, map_name: str = "openep") -> EAMData:
    """Turn an OpenEP ``userdata`` dict into an :class:`EAMData`.

    ``electrode_points`` are the mapping-point positions (``egmX``).
    """
    mesh = openep_surface_to_polydata(userdata.get("surface", {}))
    electric = userdata.get("electric") or {}
    electrodes = _openep_electrodes(electric)
    elec_points = electrodes["data"][:, 1:4] if electrodes is not None \
        else np.empty((0, 3))
    egm = _openep_egm(electric, len(elec_points))
    if egm is not None:
        egm["map_name"] = map_name
    return EAMData(
        mesh=mesh,
        field_names=list(mesh.point_data.keys()),
        electrode_points=np.asarray(elec_points, dtype=float),
        map_name=map_name,
        electrodes=electrodes,
        egm=egm,
    )


def load_openep_case(path: str, with_egm: bool = True) -> EAMData:
    """Read an OpenEP ``.mat`` file into an :class:`EAMData`.

    The map name is the file stem. With ``with_egm=False`` the electrograms
    are dropped (they are most of the memory of a large case).
    """
    eam = openep_to_eam(read_openep_mat(path),
                        map_name=os.path.splitext(os.path.basename(path))[0])
    if not with_egm:
        eam.egm = None
    return eam


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def egm_extra_channels(egm: Optional[dict]) -> List[str]:
    """Names of the channels of *egm* that are neither the reference nor a
    mapping-catheter bipole / unipole: the ones an export may leave out."""
    if not egm:
        return []
    used = {0}
    for cat in egm.get("catheters", {}).values():
        used.update(int(c) for c in cat["bipole_column"])
        used.update(int(c) for c in cat["electrode_column"])
    return [str(n) for i, n in enumerate(egm["channel_names"]) if i not in used]


def _field(mesh: pv.PolyData, name: str) -> np.ndarray:
    if name in mesh.point_data:
        return np.asarray(mesh.point_data[name], dtype=float).ravel()
    return np.full(mesh.n_points, np.nan)


def _surface_dict(mesh: pv.PolyData) -> dict:
    faces = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
    out = {
        "triRep": {"X": np.asarray(mesh.points, dtype=float),
                   "Triangulation": (faces + 1).astype(float)},
        "isVertexAtRim": np.zeros(mesh.n_points, dtype=np.uint8),
        "act_bip": np.column_stack([_field(mesh, FIELD_LAT),
                                    _field(mesh, FIELD_BIPOLAR)]),
        "uni_imp_frc": np.column_stack([_field(mesh, FIELD_UNIPOLAR),
                                        _field(mesh, FIELD_IMPEDANCE),
                                        _field(mesh, FIELD_FORCE)]),
    }
    if FIELD_THICKNESS in mesh.point_data:
        out["thickness"] = _field(mesh, FIELD_THICKNESS)
    for name in (CELL_REGION, "elemTag"):
        if name in mesh.cell_data:
            out["cell_region"] = np.asarray(mesh.cell_data[name], dtype=float).ravel()
            break
    return out


def _surface_projection(mesh: pv.PolyData, xyz: np.ndarray):
    """Nearest mesh vertex to each point, and the surface normal there.

    This is how OpenEP fills ``egmSurfX`` and ``barDirection``.
    """
    if len(xyz) == 0:
        return np.empty((0, 3)), np.empty((0, 3))
    normals = mesh.compute_normals(point_normals=True, cell_normals=False,
                                   split_vertices=False)["Normals"]
    ok = np.isfinite(xyz).all(axis=1)
    surf = np.full((len(xyz), 3), np.nan)
    bar = np.full((len(xyz), 3), np.nan)
    if ok.any():
        _, idx = cKDTree(mesh.points).query(xyz[ok])
        surf[ok] = mesh.points[idx]
        bar[ok] = normals[idx]
    return surf, bar


def _per_point_egm(egm: dict, n: int, extra: Optional[Sequence[str]]) -> dict:
    """Rearrange a ccdaf ``egm`` dict (rows = catheter placements) into
    OpenEP's layout (rows = mapping points), in mV.

    Point ``r`` is the bipole ``b`` of placement ``p`` with
    ``point_link[p, b] == r``. Its first unipole is the electrode the point
    sits on (``point_electrode`` says when that is the bipole's second
    electrode), as OpenEP orders them. A point no placement links to keeps
    NaN traces.
    """
    cat = next(iter(egm["catheters"].values()))
    names = [str(c) for c in egm["channel_names"]]
    all_extra = egm_extra_channels(egm)
    chosen = all_extra if extra is None else [c for c in all_extra if c in set(extra)]
    extra_cols = np.array([names.index(c) for c in chosen], dtype=np.int64)

    traces = egm["traces"]
    missing = np.asarray(egm["channel_missing"], dtype=bool)
    gain = float(egm["gain"])
    n_s = traces.shape[2]

    link = np.asarray(cat["point_link"])
    P, B = np.nonzero((link >= 0) & (link < n))
    R = link[P, B]
    pairs = np.asarray(cat["bipole_electrodes"], dtype=np.int64).reshape(-1, 2)
    E = pairs[B].copy()
    swap = np.asarray(cat["point_electrode"])[P, B].astype(bool)
    E[swap] = E[swap][:, ::-1]
    ecol = np.asarray(cat["electrode_column"], dtype=np.int64)
    bcol = np.asarray(cat["bipole_column"], dtype=np.int64)

    def take(cols):                      # (k,) placements × their columns → mV
        v = traces[P, cols].astype(float) * gain
        v[missing[P, cols]] = np.nan
        return v

    out = {
        "egmRef": np.full((n, n_s), np.nan),
        "egm": np.full((n, n_s), np.nan),
        "egmUni": np.full((n, n_s, 2), np.nan),
        "ecg": np.full((n, n_s, len(chosen)), np.nan),
        "egmUniX": np.full((n, 3, 2), np.nan),
        "referenceAnnot": np.full(n, np.nan),
        "electrodeNames_bip": [""] * n,
        "electrodeNames_uni": [["", ""] for _ in range(n)],
        "egmRefNames": [""] * n,
        "ecgNames": chosen,
    }
    if len(R) == 0:
        return out
    out["egmRef"][R] = take(np.zeros(len(P), dtype=np.int64))
    out["egm"][R] = take(bcol[B])
    out["egmUni"][R, :, 0] = take(ecol[E[:, 0]])
    out["egmUni"][R, :, 1] = take(ecol[E[:, 1]])
    for k, c in enumerate(extra_cols):
        out["ecg"][R, :, k] = take(np.full(len(P), c))
    pos = np.asarray(cat["positions"], dtype=float)
    out["egmUniX"][R, :, 0] = pos[P, E[:, 0]]
    out["egmUniX"][R, :, 1] = pos[P, E[:, 1]]
    out["referenceAnnot"][R] = np.asarray(egm["reference_annotation"], dtype=float)[P]
    refs = egm.get("reference_channels")
    for r, p, b, e in zip(R, P, B, E):
        out["electrodeNames_bip"][r] = names[bcol[b]]
        out["electrodeNames_uni"][r] = [names[ecol[e[0]]], names[ecol[e[1]]]]
        out["egmRefNames"][r] = str(refs[p]) if refs is not None else names[0]
    return out


def _cells(items: Sequence[Any]) -> np.ndarray:
    """A Python list as a MATLAB cell array (one element per item)."""
    out = np.empty(len(items), dtype=object)
    for i, v in enumerate(items):
        out[i] = np.array(v, dtype=object) if isinstance(v, (list, tuple)) else v
    return out


def _electric_dict(mesh: pv.PolyData, electrodes: Optional[dict],
                   egm: Optional[dict],
                   extra_channels: Optional[Sequence[str]]) -> dict:
    """ccdaf electrodes (+ egm) → ``userdata.electric``.

    Works for electrograms from either source: an OpenEP import holds one
    point per placement, a Carto import many; both are rearranged per point
    by :func:`_per_point_egm`. Without electrograms the trace arrays are
    written empty, which OpenEP reads as a case without electric data.
    """
    empty = np.empty((0, 0))
    out: Dict[str, Any] = {
        "egm": empty, "egmUni": empty, "egmRef": empty, "ecg": empty,
        "egmX": np.empty((0, 3)), "egmUniX": empty, "egmSurfX": np.empty((0, 3)),
        "barDirection": np.empty((0, 3)),
        "names": np.empty(0, dtype=object), "tags": np.empty(0, dtype=object),
        "impedances": {"time": np.empty(0, dtype=object),
                       "value": np.empty(0, dtype=object)},
        "voltages": {"bipolar": np.empty(0), "unipolar": np.empty(0)},
        "annotations": {"referenceAnnot": np.empty(0), "mapAnnot": np.empty(0),
                        "woi": np.empty((0, 2))},
        "sampleFrequency": OPENEP_SAMPLE_FREQUENCY,
    }
    if electrodes is None:
        return out
    data = np.asarray(electrodes.get("data"), dtype=float)
    names = list(electrodes.get("Names", ELECTRODE_NAMES))
    if data.ndim != 2 or data.shape[0] == 0:
        return out
    n = data.shape[0]

    def col(key):
        return data[:, names.index(key)] if key in names else np.full(n, np.nan)

    xyz = np.column_stack([col("x_coord"), col("y_coord"), col("z_coord")])
    out["egmX"] = xyz
    out["egmSurfX"], out["barDirection"] = _surface_projection(mesh, xyz)
    out["voltages"] = {"bipolar": col("bipolar_voltage"),
                       "unipolar": col("unipolar_voltage")}
    for key in ("names", "tags"):
        v = electrodes.get(key)
        default = [f"P{i + 1}" for i in range(n)] if key == "names" else [""] * n
        out[key] = _cells(list(v) if v is not None and len(v) == n else default)
    imp = electrodes.get("impedances")
    if imp is None:
        imp = {"time": _cells([np.nan] * n), "value": _cells([np.nan] * n)}
    out["impedances"] = imp

    lat = col("LAT")      # Carto's -10000 no-LAT flag is written as found
    ref = np.zeros(n)
    woi = np.full((n, 2), np.nan)
    if egm and egm.get("catheters"):
        pp = _per_point_egm(egm, n, extra_channels)
        out["egmRef"], out["egm"], out["egmUni"] = pp["egmRef"], pp["egm"], pp["egmUni"]
        out["ecg"] = pp["ecg"]
        out["ecgNames"] = _cells(pp["ecgNames"])
        out["egmUniX"] = pp["egmUniX"]
        bip_names = electrodes.get("electrode_names_bip", pp["electrodeNames_bip"])
        uni_names = electrodes.get("electrode_names_uni", pp["electrodeNames_uni"])
        out["electrodeNames_bip"] = _cells(bip_names)
        uni = np.empty((n, 2), dtype=object)
        for i, (a, b) in enumerate(uni_names):
            uni[i] = (str(a), str(b))
        out["electrodeNames_uni"] = uni
        # One string per map, as OpenEP writes it; per point only when the
        # reference channel changed during the map.
        refs = sorted({r for r in pp["egmRefNames"] if r})
        out["egmRefNames"] = refs[0] if len(refs) == 1 else _cells(pp["egmRefNames"])
        # A point without a trace has no reference of its own: give it the
        # map's usual one, so mapAnnot - referenceAnnot still gives its LAT.
        r = pp["referenceAnnot"]
        r[~np.isfinite(r)] = np.nanmedian(r) if np.isfinite(r).any() else 0.0
        ref = r
        if None not in (egm.get("woi") or (None, None)):
            woi[:] = egm["woi"]
        out["sampleFrequency"] = float(egm.get("sample_frequency",
                                               OPENEP_SAMPLE_FREQUENCY))
    out["annotations"] = {"referenceAnnot": ref, "mapAnnot": ref + lat, "woi": woi}
    return out


def eam_to_openep(mesh: pv.PolyData, electrodes: Optional[dict] = None,
                  egm: Optional[dict] = None, notes: str = "",
                  extra_channels: Optional[Sequence[str]] = None) -> dict:
    """Build an OpenEP ``userdata`` dict from ccdaf objects.

    The surface fields are taken by name (``LAT``, ``Bipolar``,
    ``Unipolar``, ``Impedance``, ``Force``, ``Thickness``); a missing one is
    written as NaN. ``elemTag`` goes to ``cell_region`` when the mesh has no
    ``cell_region`` of its own, so region labels survive the trip.

    *extra_channels* names the extra channels (see
    :func:`egm_extra_channels`) written to ``ecg``; ``None`` writes them
    all, ``[]`` none. Each one adds a full trace per point to the file.
    """
    mesh = mesh if mesh.is_all_triangles else mesh.triangulate()
    return {
        "cartoFolder": "",
        "surface": _surface_dict(mesh),
        "electric": _electric_dict(mesh, electrodes, egm, extra_channels),
        "notes": np.array([notes or "exported by ccdaf"], dtype=object),
    }


def export_openep_mat(path: str, mesh: pv.PolyData,
                      electrodes: Optional[dict] = None,
                      egm: Optional[dict] = None, notes: str = "",
                      extra_channels: Optional[Sequence[str]] = None) -> None:
    """Write an OpenEP case (MATLAB v5, compressed) to *path*."""
    userdata = eam_to_openep(mesh, electrodes, egm, notes, extra_channels)
    sio.savemat(path, {"userdata": userdata}, do_compression=True,
                oned_as="column")
