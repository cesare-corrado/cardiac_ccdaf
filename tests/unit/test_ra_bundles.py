"""
test_ra_bundles.py
==================
The right atrium's crista terminalis (CT) and pectinate muscles (PM), as
tags read off its UAC; and their tags in the CARP export.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pytest
import pyvista as pv

from ccdaf.core import atrial_labels as al
from ccdaf.core import carp_export as ce
from ccdaf.core.uac import ra_bundles as rb


def _ra_sheet():
    """A flat lateral RA, 100 x 100 mm: α = x / 200 (0 to 0.5), β = y / 100;
    so one unit of α spans 200 mm and one of β 100 mm."""
    mesh = pv.Plane(center=(50, 50, 0), i_size=100, j_size=100,
                    i_resolution=200, j_resolution=200).triangulate()
    mesh.cell_data["elemTag"] = np.full(mesh.n_cells, al.RA.body, dtype=np.int32)
    mesh.point_data["uac_alpha"] = mesh.points[:, 0] / 200.0
    mesh.point_data["uac_beta"] = mesh.points[:, 1] / 100.0
    return mesh


def test_the_ct_is_a_band_of_its_width_in_mm():
    mesh = _ra_sheet()
    r = rb.compute(mesh)
    c = mesh.cell_centers().points
    ct = r.labels == rb.CT
    # centred on α 0.25 (x = 50 mm), 6.6 mm wide, over β 0.10 to 0.90
    assert np.abs(c[ct, 0] - 50.0).max() <= 0.5 * rb.CT_MM + 0.5
    assert ct[(np.abs(c[:, 0] - 50.0) < 3.0) & (c[:, 1] > 15) & (c[:, 1] < 85)].all()
    assert c[ct, 1].min() >= 9.5 and c[ct, 1].max() <= 90.5


def test_the_pms_are_stripes_from_the_vestibule_to_the_ct():
    mesh = _ra_sheet()
    r = rb.compute(mesh)
    c = mesh.cell_centers().points
    pm = r.labels == rb.PM
    assert c[pm, 0].min() >= 200 * rb.PM_ALPHA_START - 0.5
    assert c[pm, 0].max() <= 50.0 - 0.5 * rb.CT_MM + 0.5
    # 15 stripes, each about 1.32 mm wide, between β 0.15 and 0.77
    y = np.round(c[pm, 1], 6)
    centres = rb.PM_BETA[0] + (np.arange(rb.PM_COUNT) + 0.5) * (
        (rb.PM_BETA[1] - rb.PM_BETA[0]) / rb.PM_COUNT)
    nearest = np.abs(y[:, None] / 100 - centres[None, :]).argmin(1)
    assert len(np.unique(nearest)) == rb.PM_COUNT
    assert np.abs(y / 100 - centres[nearest]).max() * 100 <= 0.5 * rb.PM_MM + 0.25
    assert "15 stripes" in r.notes[0]


def test_only_the_ra_body_is_tagged():
    mesh = _ra_sheet()
    c = mesh.cell_centers().points
    mesh.cell_data["elemTag"] = np.where(c[:, 1] > 80, al.RA.regions["SVC"],
                                         al.RA.body).astype(np.int32)
    r = rb.compute(mesh)
    assert not r.labels[c[:, 1] > 80].any()


@pytest.mark.parametrize("change, message", [
    (lambda m: m.point_data.remove("uac_alpha"), "compute UAC"),
    (lambda m: m.cell_data.__setitem__("elemTag", np.full(m.n_cells, al.LA.body)), "right atrium"),
])
def test_what_the_tags_need(change, message):
    mesh = _ra_sheet()
    change(mesh)
    ok, why = rb.availability(mesh)
    assert not ok and message in why
    with pytest.raises(ValueError):
        rb.compute(mesh)


def test_the_export_writes_ct_and_pm_with_their_tags(tmp_path):
    mesh = _ra_sheet()
    rb.write(mesh, rb.compute(mesh))
    assert rb.FIELD == ce.RA_BUNDLE_FIELD and ce.has_ra_bundles(mesh)
    options = ce.CarpExportOptions(directory=str(tmp_path), name="ra",
                                   region_field="elemTag", ct_tag=52, pm_tag=53)
    tags = ce._tags(mesh, options, mesh.n_cells, [])
    labels = np.asarray(mesh.cell_data[rb.FIELD])
    assert np.all(tags[labels == rb.CT] == 52) and np.all(tags[labels == rb.PM] == 53)
    assert np.all(tags[labels == 0] == al.RA.body)
    # a combined tag never takes theirs
    mesh.cell_data["tissueTag"] = np.zeros(mesh.n_cells, np.int32)
    options.combine_field = "tissueTag"
    _t, key = ce.combined_tags(mesh, options, mesh.n_cells)
    assert not {52, 53} & {k[0] for k in key}
    options.ct_tag = -1
    with pytest.raises(ValueError):
        options.validate()
