"""OpenEP .mat import / export (ccdaf.io.openep_functions).

Synthetic cases only, so the suite needs no patient data. The real-data
check (123 cases, cross-read with openep-py) is a manual validation step.
"""
import numpy as np
import pytest
import pyvista as pv
import scipy.io as sio

from ccdaf.io.carto_egm import pack_egm, unpack_egm
from ccdaf.io.openep_functions import (
    egm_extra_channels, export_openep_mat, load_openep_case, read_openep_mat,
)

N_PTS, N_S = 4, 50


def _userdata(rng):
    """A tetrahedron surface and four mapping points, as OpenEP writes them."""
    X = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], float)
    tri = np.array([[1, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4]], float)  # 1-based
    q = 0.003
    egm = np.round(rng.normal(0, 1, (N_PTS, N_S)) / q) * q
    uni = np.round(rng.normal(0, 3, (N_PTS, N_S, 2)) / q) * q
    ref = np.round(rng.normal(0, 1, (N_PTS, N_S)) / q) * q
    ref[0, 0] = 98.304                                   # Carto saturation
    ecg = np.round(rng.normal(0, 1, (N_PTS, N_S)) / q) * q
    egm[3] = np.nan                                     # a point without bipolar
    imp = np.empty(N_PTS, dtype=object)
    imp[:] = [np.array([1.0, 2.0]) for _ in range(N_PTS)]
    return {
        "cartoFolder": "",
        "surface": {
            "triRep": {"X": X, "Triangulation": tri},
            "isVertexAtRim": np.zeros(4, np.uint8),
            "act_bip": np.array([[10, 1.0], [20, 2.0], [np.nan, 0.5], [40, 4.0]]),
            "uni_imp_frc": np.array([[1, 100, 5], [2, 110, np.nan],
                                     [3, 120, 7], [4, 130, 8]], float),
        },
        "electric": {
            "egm": egm, "egmUni": uni, "egmRef": ref, "ecg": ecg,
            "egmX": rng.uniform(0, 10, (N_PTS, 3)),
            "egmSurfX": rng.uniform(0, 10, (N_PTS, 3)),
            "egmUniX": rng.uniform(0, 10, (N_PTS, 3, 2)),
            "barDirection": rng.normal(size=(N_PTS, 3)),
            "names": np.array([f"P{i}" for i in range(N_PTS)], dtype=object),
            "tags": np.array(["", "a", "", "b"], dtype=object),
            "impedances": {"time": imp, "value": imp.copy()},
            "voltages": {"bipolar": np.array([1.0, 2, 3, 4]),
                         "unipolar": np.array([5.0, 6, 7, 8])},
            "annotations": {"referenceAnnot": np.array([20, 20, 21, 20]),
                            "mapAnnot": np.array([25, 30, 21 - 10000, 22]),
                            "woi": np.array([[-10, 10]] * 3 + [[-5, 5]])},
        },
        "notes": np.array(["synthetic"], dtype=object),
    }


@pytest.fixture
def case_path(tmp_path):
    path = tmp_path / "case.mat"
    sio.savemat(path, {"userdata": _userdata(np.random.default_rng(0))})
    return str(path)


def test_surface_and_fields(case_path):
    eam = load_openep_case(case_path)
    assert eam.map_name == "case"
    assert eam.mesh.n_points == 4 and eam.mesh.n_cells == 4
    faces = np.asarray(eam.mesh.faces).reshape(-1, 4)[:, 1:]
    assert faces.min() == 0 and faces.max() == 3          # 1-based → 0-based
    assert eam.field_names[:5] == ["LAT", "Bipolar", "Unipolar", "Impedance", "Force"]
    np.testing.assert_array_equal(eam.mesh["Impedance"], [100, 110, 120, 130])
    assert np.isnan(eam.mesh["LAT"][2])
    assert (eam.mesh.cell_data["elemTag"] == 1).all()


def test_points_and_lat(case_path):
    eam = load_openep_case(case_path)
    data = eam.electrodes["data"]
    assert data.shape == (N_PTS, 8)
    np.testing.assert_array_equal(data[:, 6], [5, 10, -10000, 2])   # flag kept
    np.testing.assert_array_equal(eam.electrode_points, data[:, 1:4])
    assert eam.electrodes["tags"] == ["", "a", "", "b"]


def test_egm_layout_is_lossless(case_path):
    ud = read_openep_mat(case_path)["electric"]
    egm = load_openep_case(case_path).egm
    assert egm["channel_names"] == ["reference", "bipolar", "unipole 1",
                                    "unipole 2", "ECG"]
    assert egm_extra_channels(egm) == ["ECG"]
    assert egm["gain"] == pytest.approx(0.003)
    assert egm["traces"].shape == (N_PTS, 5, N_S)
    mv = egm["traces"].astype(float) * egm["gain"]
    np.testing.assert_allclose(mv[:3, 1], ud["egm"][:3], atol=1e-12)
    np.testing.assert_allclose(mv[:, 2], ud["egmUni"][:, :, 0], atol=1e-12)
    assert mv[0, 0, 0] == pytest.approx(98.301)      # +32768 counts clipped by one
    assert egm["channel_missing"][3, 1] and not egm["channel_missing"][3, 0]
    assert egm["woi"] == (-10, 10) and egm["warnings"]
    cat = egm["catheters"]["openep"]
    assert cat["positions"].shape == (N_PTS, 2, 3)
    np.testing.assert_array_equal(cat["point_link"][:, 0], np.arange(N_PTS))
    # survives the bundle's compression
    np.testing.assert_array_equal(unpack_egm(pack_egm(egm))["traces"], egm["traces"])


def test_without_egm(case_path):
    assert load_openep_case(case_path, with_egm=False).egm is None


def test_round_trip(case_path, tmp_path):
    eam = load_openep_case(case_path)
    out = str(tmp_path / "out.mat")
    export_openep_mat(out, eam.mesh, eam.electrodes, eam.egm)
    back = load_openep_case(out)
    np.testing.assert_allclose(back.mesh.points, eam.mesh.points)
    for name in eam.field_names:
        np.testing.assert_allclose(back.mesh[name], eam.mesh[name], equal_nan=True)
    np.testing.assert_allclose(back.electrodes["data"], eam.electrodes["data"],
                               equal_nan=True)
    np.testing.assert_array_equal(back.egm["traces"], eam.egm["traces"])
    np.testing.assert_array_equal(back.egm["channel_missing"],
                                  eam.egm["channel_missing"])
    ud = read_openep_mat(out)["electric"]
    assert "impedances" in ud and np.shape(ud["barDirection"]) == (N_PTS, 3)
    # egmSurfX is the nearest mesh vertex, as OpenEP computes it
    for xyz, surf in zip(ud["egmX"], ud["egmSurfX"]):
        d = np.linalg.norm(eam.mesh.points - xyz, axis=1)
        np.testing.assert_allclose(surf, eam.mesh.points[np.argmin(d)])


def test_several_ecg_channels(tmp_path):
    """MATLAB squeezes ecg: (p, s) for one channel, (p, s, k) for several."""
    ud = _userdata(np.random.default_rng(1))
    ud["electric"]["ecg"] = np.round(np.random.default_rng(2).normal(
        0, 1, (N_PTS, N_S, 3)) / 0.003) * 0.003
    ud["electric"]["ecgNames"] = np.array(["V1", "II", "CS1-2"], dtype=object)
    ud["electric"]["egmRefNames"] = "CS9-CS10"
    path = tmp_path / "multi.mat"
    sio.savemat(path, {"userdata": ud})
    egm = load_openep_case(str(path)).egm
    assert egm["channel_names"][0] == "CS9-CS10"
    assert egm_extra_channels(egm) == ["V1", "II", "CS1-2"]
    np.testing.assert_allclose(egm["traces"][:, 5].astype(float) * egm["gain"],
                               ud["electric"]["ecg"][:, :, 1], atol=1e-12)
    # export keeps only the ticked ones
    eam = load_openep_case(str(path))
    out = str(tmp_path / "two.mat")
    export_openep_mat(out, eam.mesh, eam.electrodes, eam.egm,
                      extra_channels=["V1", "CS1-2"])
    back = load_openep_case(out).egm
    assert egm_extra_channels(back) == ["V1", "CS1-2"]
    np.testing.assert_array_equal(back["traces"][:, 5], egm["traces"][:, 6])
    export_openep_mat(out, eam.mesh, eam.electrodes, eam.egm, extra_channels=[])
    assert egm_extra_channels(load_openep_case(out).egm) == []


def _carto_like(rng):
    """Two placements of a 3-electrode catheter (bipoles 1-2, 2-3) and three
    points, the ccdaf layout a Carto import builds."""
    n_s = 20
    names = ["CS9-CS10", "M1-M2", "M2-M3", "M1", "M2", "M3", "V1", "II"]
    traces = rng.integers(-1000, 1000, (2, len(names), n_s)).astype(np.int16)
    missing = np.zeros((2, len(names)), bool)
    missing[1, 7] = True                           # II not recorded there
    link = np.array([[0, -1], [2, 1]], np.int32)   # (placement, bipole) -> point
    on_second = np.array([[0, 0], [1, 0]], np.int8)
    positions = rng.uniform(0, 10, (2, 3, 3)).astype(np.float32)
    egm = {"version": 1, "map_name": "m", "gain": 0.003, "woi": (-50, 60),
           "channel_names": names, "traces": traces, "channel_missing": missing,
           "reference_annotation": np.array([10, 11], np.int32),
           "catheters": {"MAP": {
               "electrode_channels": ["M1", "M2", "M3"], "positions": positions,
               "electrode_column": np.array([3, 4, 5], np.int32),
               "bipole_electrodes": np.array([[0, 1], [1, 2]], np.int32),
               "bipole_column": np.array([1, 2], np.int32),
               "point_link": link, "point_electrode": on_second}},
           "warnings": []}
    data = np.zeros((4, 8))
    data[:, 0] = np.arange(4)
    data[:, 1:4] = rng.uniform(0, 10, (4, 3))
    data[:, 6] = [5, 7, -10000, 9]                 # point 3 has no trace
    electrodes = {"Names": ["node_id", "x_coord", "y_coord", "z_coord",
                            "unipolar_voltage", "bipolar_voltage", "LAT",
                            "cathID"], "data": data}
    return egm, electrodes


def test_carto_layout_export(tmp_path):
    egm, electrodes = _carto_like(np.random.default_rng(3))
    mesh = pv.Sphere(radius=20)
    out = str(tmp_path / "carto.mat")
    export_openep_mat(out, mesh, electrodes, egm, extra_channels=["II"])
    ud = read_openep_mat(out)["electric"]
    mv = egm["traces"].astype(float) * egm["gain"]
    # point 2 = placement 1, bipole 0 (M1-M2), sitting on its second electrode
    np.testing.assert_allclose(ud["egm"][2], mv[1, 1])
    np.testing.assert_allclose(ud["egmUni"][2, :, 0], mv[1, 4])   # M2 first
    np.testing.assert_allclose(ud["egmUni"][2, :, 1], mv[1, 3])
    np.testing.assert_allclose(ud["egmUniX"][2, :, 0], egm["catheters"]["MAP"]["positions"][1, 1])
    np.testing.assert_allclose(ud["egmRef"][1], mv[1, 0])
    assert list(ud["electrodeNames_uni"][2]) == ["M2", "M1"]
    assert ud["electrodeNames_bip"][1] == "M2-M3"
    assert ud["egmRefNames"] == "CS9-CS10"
    # only II exported; missing in placement 1 -> NaN
    assert ud["ecgNames"] == "II"
    np.testing.assert_allclose(ud["ecg"][0], mv[0, 7])
    assert np.isnan(ud["ecg"][2]).all()
    assert np.isnan(ud["egm"][3]).all()            # point with no trace
    lat = ud["annotations"]["mapAnnot"] - ud["annotations"]["referenceAnnot"]
    np.testing.assert_allclose(lat, electrodes["data"][:, 6])
    np.testing.assert_array_equal(ud["annotations"]["woi"][0], [-50, 60])
    # and it reads back as an OpenEP case
    back = load_openep_case(out)
    assert egm_extra_channels(back.egm) == ["II"]


def test_export_plain_mesh(tmp_path):
    """A mesh with no fields and no points still writes a readable case."""
    mesh = pv.Sphere(theta_resolution=8, phi_resolution=8)
    mesh.cell_data["elemTag"] = np.arange(mesh.n_cells) % 3
    out = str(tmp_path / "plain.mat")
    export_openep_mat(out, mesh)
    back = load_openep_case(out)
    assert back.mesh.n_points == mesh.n_points
    assert back.egm is None and back.electrodes is None
    assert np.isnan(back.mesh["LAT"]).all()
    np.testing.assert_array_equal(back.mesh.cell_data["cell_region"],
                                  mesh.cell_data["elemTag"])


def test_rejects_non_openep(tmp_path):
    path = tmp_path / "other.mat"
    sio.savemat(path, {"x": np.zeros(3)})
    with pytest.raises(ValueError, match="not an OpenEP case"):
        read_openep_mat(str(path))


# --- GUI ------------------------------------------------------------------
@pytest.fixture
def qapp():
    from PyQt5 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_export_channel_dialog(qapp):
    from PyQt5 import QtCore
    from ccdaf.gui.export_channel_dialog import ExportChannelDialog
    dlg = ExportChannelDialog(["V1", "II", "CS1"], n_points=1000, n_samples=2500)
    assert dlg.selected_channels() == ["V1", "II", "CS1"]       # all ticked
    dlg.list.item(1).setCheckState(QtCore.Qt.Unchecked)
    assert dlg.selected_channels() == ["V1", "CS1"]
    assert "40 MB" in dlg.lbl_size.text()                       # 2 x 20 MB
    dlg._set_all(False)
    assert dlg.selected_channels() == []


def test_load_dialog_openep_filter(qapp, tmp_path):
    from ccdaf.gui.eam_load_dialog import EAMLoadDialog, FORMAT_OPENEP
    dlg = EAMLoadDialog(start_dir=str(tmp_path))
    dlg._cmb_format.setCurrentIndex(dlg._cmb_format.findData(FORMAT_OPENEP))
    assert dlg._proxy.accepts_file(str(tmp_path), "1.MAT")
    assert not dlg._proxy.accepts_file(str(tmp_path), "map.mesh")


def test_export_dialog_offers_openep(qapp):
    from ccdaf.core.eam_export import EXPORT_OPENEP
    from ccdaf.gui.eam_export_dialog import EAMExportDialog
    dlg = EAMExportDialog(start_dir="/tmp", default_name="case")
    dlg.cmb_format.setCurrentIndex(dlg.cmb_format.findData(EXPORT_OPENEP))
    assert dlg.selected_path().endswith("case.mat")
    assert not dlg.chk_ascii.isEnabled()
