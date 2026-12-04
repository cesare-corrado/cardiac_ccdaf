"""
ra_bundles.py
=============
The crista terminalis (CT) and the pectinate muscles (PM) of a right atrium
as element tags, read off its universal atrial coordinates (UAC). Tags
only: the fibres stay the atlas' (see :mod:`ccdaf.core.uac.fibres`).

The right atrium's UAC run from the lateral tricuspid valve (α 0) over the
roof (α 0.5) to the septal valve (α 1), and from the IVC (β 0) to the SVC
(β 1). Both structures lie on the lateral half:

* **The CT** runs from the SVC to the IVC down the lateral wall, centred
  on α :data:`CT_CENTRE` over β :data:`CT_BETA` of the RA body, and
  :data:`CT_MM` wide. Where: on the average atlas the endocardial fibres
  run along β (IVC to SVC), as the CT's do, in the band α 0.20 to 0.31
  (65 to 81% of them within 30° of β on the lateral body between β 0.3 and
  0.7). How wide: the atlas is an average, which widens the band, so the
  width is the CT's in Wachter et al. (2015), 7.92 mm at the SVC narrowing
  to 5.28 mm, taken as their mean.
* **The PMs** fan out from the CT to the vestibule of the tricuspid valve:
  :data:`PM_COUNT` stripes along lines of constant β, evenly spaced over
  :data:`PM_BETA` (below the appendage), each :data:`PM_MM` wide, from α
  :data:`PM_ALPHA_START` (the vestibule's edge) to the CT. On the atlas,
  fibres across β (more than 60° off) are most common for α 0.075 to
  0.175, beside the CT, and for α under 0.05 they run round the valve. Single
  muscles are blurred out of the average, so their number and width are
  Wachter et al.'s: 15 muscles, 1.32 mm.

A width in mm is turned into one in α or β by the local gradient of that
coordinate, so it does not depend on the size of the atrium.

Only the RA body is tagged; the venae cavae, the appendage and the coronary
sinus keep their regions. In a volume the CT runs through the wall and the
PMs through its inner half (depth up to :data:`PM_DEPTH`), since they are
ridges on the endocardium.

The result is the cell field ``ra_bundle``: 0 elsewhere, :data:`CT` on the
crista terminalis, :data:`PM` on the pectinate muscles. The CARP export can
write each with a tag of its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pyvista as pv

from ccdaf.core import atrial_labels as al
from ccdaf.core.carp_export import RA_BUNDLE_FIELD

#: The cell field written: 0 elsewhere, :data:`CT` or :data:`PM`.
FIELD = RA_BUNDLE_FIELD
CT, PM = 1, 2
#: Where the CT lies, in the RA's UAC, and its width in mm.
CT_CENTRE: float = 0.25
CT_BETA: Tuple[float, float] = (0.10, 0.90)
CT_MM: float = 6.6
#: Where the PMs lie: from the vestibule's edge to the CT, below the RAA.
PM_ALPHA_START: float = 0.05
PM_BETA: Tuple[float, float] = (0.15, 0.77)
PM_COUNT: int = 15
PM_MM: float = 1.32
#: Share of the wall, from the endocardium, the PMs take in a volume.
PM_DEPTH: float = 0.5


@dataclass
class Bundles:
    """What :func:`compute` found."""

    labels: np.ndarray                       # per element: 0, CT or PM
    notes: List[str] = field(default_factory=list)


def classify(alpha: np.ndarray, beta: np.ndarray, mm_per_alpha: np.ndarray,
             mm_per_beta: np.ndarray) -> np.ndarray:
    """Per element, CT, PM or 0 from its RA UAC (α, β) and how many mm one
    unit of α and of β spans there (one over the gradient's length)."""
    alpha, beta = np.asarray(alpha, float), np.asarray(beta, float)
    out = np.zeros(len(alpha), dtype=np.int32)
    ct_half = 0.5 * CT_MM / np.asarray(mm_per_alpha, float)
    ct = ((np.abs(alpha - CT_CENTRE) <= ct_half)
          & (beta >= CT_BETA[0]) & (beta <= CT_BETA[1]))
    centres = PM_BETA[0] + (np.arange(PM_COUNT) + 0.5) * (
        (PM_BETA[1] - PM_BETA[0]) / PM_COUNT)
    off = np.abs(beta[:, None] - centres[None, :]).min(1) if len(beta) else beta
    pm = ((off <= 0.5 * PM_MM / np.asarray(mm_per_beta, float))
          & (alpha >= PM_ALPHA_START) & (alpha < CT_CENTRE - ct_half))
    out[pm] = PM
    out[ct] = CT
    return out


def _span(grad: np.ndarray) -> np.ndarray:
    """mm per unit of a coordinate from its gradient (per mm)."""
    with np.errstate(divide="ignore"):
        return 1.0 / np.maximum(np.linalg.norm(grad, axis=1), 1e-12)


def availability(dataset) -> Tuple[bool, str]:
    """Whether CT and PM can be tagged on *dataset*, and if not, why."""
    from ccdaf.core.uac import volume as vu
    if dataset is None or dataset.n_cells == 0:
        return False, "Load a right atrium first."
    if "elemTag" not in dataset.cell_data:
        return False, "The crista terminalis and pectinate muscles need the region tags."
    tags = np.asarray(dataset.cell_data["elemTag"]).astype(int)
    if not np.any(tags == al.RA.body):
        return False, "The crista terminalis and pectinate muscles lie on a right atrium."
    if isinstance(dataset, pv.PolyData):
        ok = vu.ALPHA in dataset.point_data and vu.BETA in dataset.point_data
    else:
        ok = vu.ALPHA_TET in dataset.cell_data and vu.BETA_TET in dataset.cell_data
    if not ok:
        return False, "The crista terminalis and pectinate muscles need the UAC: compute UAC first."
    return True, "Tag the crista terminalis and the pectinate muscles from the UAC."


def _surface_uac(mesh: pv.PolyData) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per triangle, (α, β) at its centre, and whether it straddles a seam
    of the flat map (its corners far apart there), which it then is not
    placed by."""
    from ccdaf.core.uac import volume as vu
    tri = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
    a = np.asarray(mesh.point_data[vu.ALPHA], float)[tri]
    b = np.asarray(mesh.point_data[vu.BETA], float)[tri]
    seam = (np.ptp(a, axis=1) > 0.25) | (np.ptp(b, axis=1) > 0.25)
    return a.mean(1), b.mean(1), seam


def compute(dataset) -> Bundles:
    """The CT and PMs of the right atrium in *dataset* (a surface or a
    volume with UAC, alone or with the LA). Raises ``ValueError`` saying
    why when it cannot."""
    from ccdaf.core.uac import volume as vu
    ok, why = availability(dataset)
    if not ok:
        raise ValueError(why)
    tags = np.asarray(dataset.cell_data["elemTag"]).astype(int)
    body = tags == al.RA.body
    from ccdaf.core.orifice_labels import UNITS, guess_unit
    mm = UNITS[guess_unit(dataset)]
    X = np.asarray(dataset.points, float) * mm
    A = np.asarray(dataset.point_data[vu.ALPHA], float)
    B = np.asarray(dataset.point_data[vu.BETA], float)
    if isinstance(dataset, pv.PolyData):
        from ccdaf.core.uac.surface_band import _gradients
        alpha, beta, seam = _surface_uac(dataset)
        body &= ~seam
        size = dataset.compute_cell_sizes(length=False, volume=False).cell_data["Area"]
        tri = np.asarray(dataset.faces).reshape(-1, 4)[:, 1:]
        G, _area = _gradients(X, tri)
        ga = np.einsum("nk,nkj->nj", A[tri], G)
        gb = np.einsum("nk,nkj->nj", B[tri], G)
    else:
        from ccdaf.core.laplace import element_gradients
        from ccdaf.core.volume_mesh import tetrahedra
        alpha = np.asarray(dataset.cell_data[vu.ALPHA_TET], float)
        beta = np.asarray(dataset.cell_data[vu.BETA_TET], float)
        size = dataset.compute_cell_sizes(length=False, area=False).cell_data["Volume"]
        tets = tetrahedra(dataset)
        if vu.ATRIUM_TET in dataset.cell_data and np.any(
                np.asarray(dataset.cell_data[vu.ATRIUM_TET]) < 0):
            # Both atria: a node they share holds the LA's α and β, which
            # would give the RA's wall there a meaningless gradient.
            _owner, volumes = vu.atrium_volumes(dataset)
            sub, pid, cells = volumes["RA"]
            a_ra, b_ra, _d = vu.own_values(dataset, "RA", sub, pid, cells)
            A, B = A.copy(), B.copy()
            A[pid], B[pid] = a_ra, b_ra
        ga = element_gradients(X, tets, A)
        gb = element_gradients(X, tets, B)
    with np.errstate(all="ignore"):
        labels = np.where(body, classify(alpha, beta, _span(ga), _span(gb)), 0)
    labels = labels.astype(np.int32)
    if not isinstance(dataset, pv.PolyData) and vu.DEPTH in dataset.point_data:
        from ccdaf.core.volume_mesh import tetrahedra
        depth = np.asarray(dataset.point_data[vu.DEPTH], float)[tetrahedra(dataset)].mean(1)
        labels[(labels == PM) & (depth > PM_DEPTH)] = 0
    ra = np.isin(tags, al.RA.values)
    total = float(size[ra].sum()) or 1.0
    what = "area" if isinstance(dataset, pv.PolyData) else "volume"
    notes = [f"Crista terminalis: {int((labels == CT).sum()):,} elements "
             f"({100 * float(size[labels == CT].sum()) / total:.1f}% of the RA's {what}); "
             f"pectinate muscles: {int((labels == PM).sum()):,} elements in "
             f"{PM_COUNT} stripes ({100 * float(size[labels == PM].sum()) / total:.1f}%)."]
    if not (labels == CT).any():
        notes.append("No element fell on the crista terminalis: check the RA's UAC.")
    return Bundles(labels, notes)


def write(dataset, result: Bundles):
    """*dataset* with ``ra_bundle`` (in place)."""
    dataset.cell_data[FIELD] = result.labels
    return dataset


__all__ = ["FIELD", "CT", "PM", "CT_CENTRE", "CT_BETA", "CT_MM",
           "PM_ALPHA_START", "PM_BETA", "PM_COUNT", "PM_MM", "PM_DEPTH", "Bundles", "availability", "classify",
           "compute", "write"]
