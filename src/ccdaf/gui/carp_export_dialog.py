"""
CarpExportDialog
================
**Export → Carp…**: where the three files go, the scale factor that takes the
mesh to micrometres, and which of the mesh's arrays ride in them.

Like the tissue-property dialog, this one holds no method of its own. It
assembles a :class:`~ccdaf.core.carp_export.CarpExportOptions`, checks it
against the mesh without writing anything, puts any warnings to the user, and
only then writes. The result is read back with :meth:`result`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5 import QtCore, QtWidgets

from ccdaf.core.carp_export import (
    BAND_FIELD, CarpExportOptions, CarpExportResult, DEFAULT_BAND_TAG,
    DEFAULT_CT_TAG, DEFAULT_INSULATION_TAG, DEFAULT_PM_TAG, RA_BUNDLE_FIELD,
    has_ra_bundles, default_scale, DEFAULT_TAG, INSULATION_FIELD, has_insulation,
    FIBRE_FIELDS, PLACEHOLDER_FIBRE, SHEET_FIELDS, SUFFIXES,
    bilayer_availability, bundle_availability, direction_fields, has_band,
    region_fields, write_carp,
)
from ccdaf.core.orifice_labels import UNITS, guess_unit
from ccdaf.core.tissue_property import TISSUE_TAG

#: What the "no array" entry of a drop-down carries.
NONE_ENTRY = None
#: What the fibre box's bilayer entry carries.
BILAYER_ENTRY = "__bilayer__"
#: The bilayer with Bachmann's bundle as a third layer.
BUNDLE_ENTRY = "__bilayer_bb__"
#: The point field a bilayer takes its layer distance from.
THICKNESS_FIELD = "thickness"


class _ScaleSpin(QtWidgets.QDoubleSpinBox):
    """A scale factor shown as people write it: ``1000``, not ``1000.0000``.

    The precision stays available for a fractional factor; only the trailing
    zeros go.
    """

    def textFromValue(self, value: float) -> str:      # noqa: N802 (Qt's name)
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        return text or "0"


class CarpExportDialog(QtWidgets.QDialog):

    def __init__(self, dataset, start_dir: str = "", default_name: str = "",
                 parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export to CARP")
        self.setSizeGripEnabled(True)
        self._dataset = dataset
        self._result: Optional[CarpExportResult] = None

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QGridLayout()
        row = 0

        form.addWidget(QtWidgets.QLabel("directory"), row, 0)
        self.txt_dir = QtWidgets.QLineEdit(start_dir)
        self.txt_dir.setToolTip("Where the three files are written.")
        form.addWidget(self.txt_dir, row, 1)
        self.btn_browse = QtWidgets.QPushButton("Browse…")
        self.btn_browse.setToolTip("Choose the destination directory.")
        self.btn_browse.clicked.connect(self._browse)
        form.addWidget(self.btn_browse, row, 2)
        row += 1

        form.addWidget(QtWidgets.QLabel("file name"), row, 0)
        self.txt_name = QtWidgets.QLineEdit(default_name)
        self.txt_name.setToolTip(
            "Without a suffix: it is the prefix of all three files.")
        form.addWidget(self.txt_name, row, 1, 1, 2)
        row += 1

        form.addWidget(QtWidgets.QLabel("scale factor"), row, 0)
        scale_row = QtWidgets.QHBoxLayout()
        self.spn_scale = _ScaleSpin()
        self.spn_scale.setDecimals(6)
        self.spn_scale.setRange(1e-6, 1e9)
        scale, unit = default_scale(dataset)
        self.spn_scale.setValue(scale)
        self.spn_scale.setMaximumWidth(140)
        self.spn_scale.setToolTip(
            "Point coordinates are multiplied by this. CARP works in "
            "micrometres, so a mesh in millimetres needs 1000. The default "
            "comes from the mesh's size.")
        scale_row.addWidget(self.spn_scale)
        scale_row.addWidget(QtWidgets.QLabel(
            f"(CARP reads micrometres; the mesh looks like {unit})"))
        scale_row.addStretch(1)
        form.addLayout(scale_row, row, 1, 1, 2)
        row += 1

        form.addWidget(QtWidgets.QLabel("region tag"), row, 0)
        self.cmb_region = QtWidgets.QComboBox()
        self.cmb_region.addItem(f"(none — every element {DEFAULT_TAG})", NONE_ENTRY)
        for name in region_fields(dataset):
            self.cmb_region.addItem(name, name)
        # Start on the material regions when the mesh carries them: writing
        # them into the element tag column is what this export is for.
        preferred = self.cmb_region.findData(TISSUE_TAG)
        if preferred >= 0:
            self.cmb_region.setCurrentIndex(preferred)
        self.cmb_region.setToolTip(
            "Cell array written as the .elem region column, which is what a "
            "simulation assigns conductivities and cell models by. Only whole-"
            f"numbered arrays are offered; with none, every element is written "
            f"as {DEFAULT_TAG}.")
        form.addWidget(self.cmb_region, row, 1, 1, 2)
        row += 1

        # A second array combined with the region array: a tag per pair,
        # with a key file saying what each stands for.
        form.addWidget(QtWidgets.QLabel("combined with"), row, 0)
        self.cmb_combine = QtWidgets.QComboBox()
        self.cmb_combine.addItem("(nothing)", NONE_ENTRY)
        for name in region_fields(dataset):
            self.cmb_combine.addItem(name, name)
        self.cmb_combine.setToolTip(
            "Combine the region array with a second one, for example elemTag "
            "with tissueTag: each pair of values present gets its own tag "
            "(1, 2, …), and a key file (.tags) beside the mesh says which "
            "region and which class each tag stands for.")
        form.addWidget(self.cmb_combine, row, 1, 1, 2)
        row += 1
        self.cmb_region.currentIndexChanged.connect(self._sync_combine)
        self._sync_combine()

        # Bachmann's bundle, when the atrial fibres drew one: its elements
        # can be written with a tag of their own, over the region tag.
        self.chk_band = QtWidgets.QCheckBox("Bachmann's bundle as tag")
        self.spn_band = QtWidgets.QSpinBox()
        self.spn_band.setRange(0, 9999)
        self.spn_band.setValue(DEFAULT_BAND_TAG)
        self.spn_band.setMaximumWidth(90)
        tip = ("Write the elements of Bachmann's bundle (the cell field "
               f"{BAND_FIELD}) with this tag, over the region tag, so a "
               "simulation can give the bundle its own conductivity.")
        self.chk_band.setToolTip(tip)
        self.spn_band.setToolTip(tip)
        if has_band(dataset):
            self.chk_band.setChecked(True)
            form.addWidget(self.chk_band, row, 0, 1, 2)
            form.addWidget(self.spn_band, row, 2)
            row += 1
            self.chk_band.toggled.connect(self.spn_band.setEnabled)
        else:
            self.chk_band.hide()
            self.spn_band.hide()

        # The septal insulation: the elements that keep the atria apart
        # outside Bachmann's bundle, with a tag of their own.
        self.chk_insulation = QtWidgets.QCheckBox("Septal insulation as tag")
        self.spn_insulation = QtWidgets.QSpinBox()
        self.spn_insulation.setRange(0, 9999)
        self.spn_insulation.setValue(DEFAULT_INSULATION_TAG)
        self.spn_insulation.setMaximumWidth(90)
        tip = ("Write the layer that insulates the atria from each other "
               f"outside Bachmann's bundle (the cell field {INSULATION_FIELD}) "
               "with this tag, over the region tag. Give it a near-zero "
               "conductivity in the simulation.")
        self.chk_insulation.setToolTip(tip)
        self.spn_insulation.setToolTip(tip)
        if has_insulation(dataset):
            self.chk_insulation.setChecked(True)
            form.addWidget(self.chk_insulation, row, 0, 1, 2)
            form.addWidget(self.spn_insulation, row, 2)
            row += 1
            self.chk_insulation.toggled.connect(self.spn_insulation.setEnabled)
        else:
            self.chk_insulation.hide()
            self.spn_insulation.hide()

        # The right atrium's crista terminalis and pectinate muscles, each
        # with a tag of its own over the region tag.
        self.chk_ct, self.spn_ct = self._tag_row(
            "Crista terminalis as tag", DEFAULT_CT_TAG,
            f"Write the crista terminalis ({RA_BUNDLE_FIELD} 1) with this tag, "
            "over the region tag.")
        self.chk_pm, self.spn_pm = self._tag_row(
            "Pectinate muscles as tag", DEFAULT_PM_TAG,
            f"Write the pectinate muscles ({RA_BUNDLE_FIELD} 2) with this tag, "
            "over the region tag.")
        for chk, spn, value in ((self.chk_ct, self.spn_ct, 1),
                                (self.chk_pm, self.spn_pm, 2)):
            present = has_ra_bundles(dataset) and bool(np.any(
                np.asarray(dataset.cell_data[RA_BUNDLE_FIELD]) == value))
            if present:
                chk.setChecked(True)
                form.addWidget(chk, row, 0, 1, 2)
                form.addWidget(spn, row, 2)
                row += 1
                chk.toggled.connect(spn.setEnabled)
            else:
                chk.hide()
                spn.hide()

        form.addWidget(QtWidgets.QLabel("fibres"), row, 0)
        self.cmb_fibre = QtWidgets.QComboBox()
        self.cmb_fibre.addItem(f"placeholder {PLACEHOLDER_FIBRE}", NONE_ENTRY)
        for name in direction_fields(dataset, FIBRE_FIELDS):
            self.cmb_fibre.addItem(name, name)
        self.cmb_fibre.setToolTip(
            "Direction written to .lon. With no field the placeholder is "
            "written for every element, which is only valid where "
            "conductivity is isotropic.")
        form.addWidget(self.cmb_fibre, row, 1, 1, 2)
        row += 1

        form.addWidget(QtWidgets.QLabel("sheets"), row, 0)
        self.cmb_sheet = QtWidgets.QComboBox()
        self.cmb_sheet.addItem("(none)", NONE_ENTRY)
        for name in direction_fields(dataset, SHEET_FIELDS):
            self.cmb_sheet.addItem(name, name)
        self.cmb_sheet.setToolTip(
            "A second direction per element, making the .lon header 2. Needs "
            "a fibre direction as well.")
        form.addWidget(self.cmb_sheet, row, 1, 1, 2)
        form.setColumnStretch(1, 1)
        layout.addLayout(form)

        # --- bilayer ----------------------------------------------------
        # A choice of the fibre box: the bilayer writes fibre_endo on the
        # endocardial layer and fibre_epi on the epicardial one, so it is a
        # way of writing fibres, not a separate switch. Its two tags show
        # only when it is chosen.
        can_bilayer, bilayer_why = bilayer_availability(dataset)
        if can_bilayer:
            self.cmb_fibre.addItem("fibre_bilayer (fibre_endo + fibre_epi)",
                                   BILAYER_ENTRY)
        can_bundle, bundle_why = bundle_availability(dataset)
        if can_bundle:
            self.cmb_fibre.addItem("fibre_bilayer + Bachmann's bundle (fibre_bb)",
                                   BUNDLE_ENTRY)
        self.cmb_fibre.setToolTip(
            self.cmb_fibre.toolTip() + "\n\nfibre_bilayer writes the surface as "
            "an endocardial layer (fibre_endo) and a copy moved outwards by the "
            "point field 'thickness' (or 0.1 mm without it) as the epicardial "
            "layer (fibre_epi), with a line element joining each node to its "
            "copy." + ("" if can_bilayer else f"\n({bilayer_why})")
            + "\n\nWith Bachmann's bundle, a third layer further out carries "
            "the bundle (fibre_bb) and is joined to the epicardium by lines."
            + ("" if can_bundle or not can_bilayer else f"\n({bundle_why})"))
        self.box_bilayer = QtWidgets.QWidget()
        bl = QtWidgets.QGridLayout(self.box_bilayer)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(QtWidgets.QLabel("epicardial tag offset"), 0, 0)
        self.spn_epi_offset = QtWidgets.QSpinBox()
        self.spn_epi_offset.setRange(0, 255)
        self.spn_epi_offset.setValue(100)
        self.spn_epi_offset.setToolTip(
            "An epicardial triangle's tag is its endocardial tag plus this, "
            "so each layer can take its own properties.")
        bl.addWidget(self.spn_epi_offset, 0, 1)
        bl.addWidget(QtWidgets.QLabel("line tag"), 1, 0)
        self.spn_line_tag = QtWidgets.QSpinBox()
        self.spn_line_tag.setRange(0, 255)
        self.spn_line_tag.setValue(32)
        self.spn_line_tag.setToolTip(
            "Tag of every line element: its conductivity sets the coupling "
            "between the layers.")
        bl.addWidget(self.spn_line_tag, 1, 1)
        bl.setColumnStretch(2, 1)
        self.lbl_thickness = QtWidgets.QLabel()
        self.lbl_thickness.setWordWrap(True)
        has_field = (dataset is not None and THICKNESS_FIELD in dataset.point_data)
        self.lbl_thickness.setText(
            "Layers apart by the point field 'thickness'." if has_field else
            "No 'thickness' point field: layers 0.1 mm apart.")
        bl.addWidget(self.lbl_thickness, 2, 0, 1, 3)

        self.box_bundle = QtWidgets.QWidget()
        bb = QtWidgets.QGridLayout(self.box_bundle)
        bb.setContentsMargins(0, 0, 0, 0)
        bb.addWidget(QtWidgets.QLabel("bundle tag"), 0, 0)
        self.spn_bundle_tag = QtWidgets.QSpinBox()
        self.spn_bundle_tag.setRange(0, 255)
        self.spn_bundle_tag.setValue(10)
        self.spn_bundle_tag.setToolTip("Tag of the third-layer triangles on Bachmann's bundle.")
        bb.addWidget(self.spn_bundle_tag, 0, 1)
        bb.addWidget(QtWidgets.QLabel("rest of the bundle layer tag"), 1, 0)
        self.spn_bundle_rest = QtWidgets.QSpinBox()
        self.spn_bundle_rest.setRange(0, 255)
        self.spn_bundle_rest.setValue(0)
        self.spn_bundle_rest.setToolTip(
            "Tag of the third-layer triangles off the bundle. The layer is a "
            "full copy of the surface; give this region its own properties.")
        bb.addWidget(self.spn_bundle_rest, 1, 1)
        bb.addWidget(QtWidgets.QLabel("distance beyond the epicardium"), 2, 0)
        self.spn_bundle_gap = QtWidgets.QDoubleSpinBox()
        self.spn_bundle_gap.setRange(0.01, 20.0)
        self.spn_bundle_gap.setDecimals(2)
        self.spn_bundle_gap.setSingleStep(0.05)
        self.spn_bundle_gap.setSuffix(" mm")
        self.spn_bundle_gap.setValue(0.1)
        self.spn_bundle_gap.setToolTip(
            "The third layer is the epicardium moved out by this along the "
            "same normals, so it follows the wall thickness.")
        bb.addWidget(self.spn_bundle_gap, 2, 1)
        bb.setColumnStretch(2, 1)
        bl.addWidget(self.box_bundle, 3, 0, 1, 3)
        layout.addWidget(self.box_bilayer)

        self.lbl_preview = QtWidgets.QLabel()
        self.lbl_preview.setWordWrap(True)
        self.lbl_preview.setToolTip("The files this writes.")
        layout.addWidget(self.lbl_preview)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.btn_export = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        self.btn_export.setText("Export")
        self.btn_export.setToolTip("Write the three files.")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.txt_dir.textChanged.connect(self._refresh_preview)
        self.txt_name.textChanged.connect(self._refresh_preview)
        self.cmb_fibre.currentIndexChanged.connect(self._sync_sheets)
        self._sync_sheets()
        self.cmb_fibre.currentIndexChanged.connect(self._sync_bilayer)
        self._sync_bilayer()
        self._refresh_preview()

    # -- internals --------------------------------------------------------
    def _browse(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Export directory", self.txt_dir.text())
        if chosen:
            self.txt_dir.setText(chosen)

    def _bilayer(self) -> bool:
        # Qt hands back a copy of the string, so compare by value.
        return self.cmb_fibre.currentData() in (BILAYER_ENTRY, BUNDLE_ENTRY)

    def _bundle(self) -> bool:
        return self.cmb_fibre.currentData() == BUNDLE_ENTRY

    def _sync_bilayer(self, *_args) -> None:
        """The bilayer's tags show only when it is the fibre choice, the
        bundle's only with the bundle."""
        self.box_bilayer.setVisible(self._bilayer())
        self.box_bundle.setVisible(self._bundle())
        self.adjustSize()

    @staticmethod
    def _tag_row(text: str, value: int, tip: str):
        chk = QtWidgets.QCheckBox(text)
        spn = QtWidgets.QSpinBox()
        spn.setRange(0, 9999)
        spn.setValue(value)
        spn.setMaximumWidth(90)
        chk.setToolTip(tip)
        spn.setToolTip(tip)
        return chk, spn

    def _sync_combine(self, *_args) -> None:
        """Combining needs a region array, and a different one to pair it with."""
        region = self.cmb_region.currentData()
        self.cmb_combine.setEnabled(region is not None and self.cmb_combine.count() > 2)
        if self.cmb_combine.currentData() in (region,) and region is not None:
            self.cmb_combine.setCurrentIndex(0)
        model = self.cmb_combine.model()
        for i in range(1, self.cmb_combine.count()):
            model.item(i).setEnabled(self.cmb_combine.itemData(i) != region)

    def _sync_sheets(self, *_args) -> None:
        """A sheet direction means nothing without a fibre to go with it,
        and a bilayer's surfaces carry none."""
        has_fibre = self.cmb_fibre.currentData() not in (NONE_ENTRY, BILAYER_ENTRY,
                                                         BUNDLE_ENTRY)
        self.cmb_sheet.setEnabled(has_fibre and self.cmb_sheet.count() > 1)
        if not has_fibre:
            self.cmb_sheet.setCurrentIndex(0)

    def _refresh_preview(self, *_args) -> None:
        name = self.txt_name.text().strip()
        if not name:
            self.lbl_preview.setText("writes: give the files a name")
            return
        # One line, not three paths: a long directory would otherwise wrap
        # into a block that pushes the whole dialog taller.
        prefix = Path(self.txt_dir.text().strip()) / name
        joined = "|".join(suffix.lstrip(".") for suffix in SUFFIXES)
        self.lbl_preview.setText(f"writes: {prefix}.[{joined}]")

    # -- queries ----------------------------------------------------------
    def options(self) -> CarpExportOptions:
        """The dialog's current inputs."""
        bilayer = self._bilayer()
        mm = (UNITS[guess_unit(self._dataset)]
              if bilayer and self._dataset is not None else 1.0)
        thickness = (THICKNESS_FIELD if bilayer and self._dataset is not None
                     and THICKNESS_FIELD in self._dataset.point_data else None)
        return CarpExportOptions(
            directory=self.txt_dir.text().strip(),
            name=self.txt_name.text().strip(),
            scale=self.spn_scale.value(),
            region_field=self.cmb_region.currentData(),
            combine_field=(self.cmb_combine.currentData()
                           if self.cmb_combine.isEnabled() else None),
            fibre_field=None if bilayer else self.cmb_fibre.currentData(),
            sheet_field=(self.cmb_sheet.currentData()
                         if self.cmb_sheet.isEnabled() and not bilayer else None),
            bilayer=bilayer,
            thickness_field=thickness,
            mm_per_unit=mm,
            epi_tag_offset=self.spn_epi_offset.value(),
            line_tag=self.spn_line_tag.value(),
            band_tag=(self.spn_band.value() if has_band(self._dataset)
                      and self.chk_band.isChecked() else None),
            ct_tag=(self.spn_ct.value() if self.chk_ct.isChecked()
                    and not self.chk_ct.isHidden() else None),
            pm_tag=(self.spn_pm.value() if self.chk_pm.isChecked()
                    and not self.chk_pm.isHidden() else None),
            insulation_tag=(self.spn_insulation.value()
                            if has_insulation(self._dataset)
                            and self.chk_insulation.isChecked() else None),
            bundle=self._bundle(),
            bundle_gap_mm=self.spn_bundle_gap.value(),
            bundle_tag=self.spn_bundle_tag.value(),
            bundle_rest_tag=self.spn_bundle_rest.value(),
        )

    def result(self) -> Optional[CarpExportResult]:
        """What the export wrote, or ``None`` if it was cancelled."""
        return self._result

    def _run(self, options: CarpExportOptions, *, dry_run: bool) -> CarpExportResult:
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            return write_carp(self._dataset, options, dry_run=dry_run)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def accept(self) -> None:  # type: ignore[override]
        options = self.options()
        try:
            options.validate()
            planned = self._run(options, dry_run=True)      # nothing written yet
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot export", str(exc))
            return

        existing = options.existing()
        if existing:
            listed = "\n".join(str(path) for path in existing)
            reply = QtWidgets.QMessageBox.question(
                self, "Overwrite files",
                f"These already exist:\n\n{listed}\n\nOverwrite them?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No)
            if reply != QtWidgets.QMessageBox.Yes:
                return

        if planned.warnings:
            text = "\n\n".join(f"• {note}" for note in planned.warnings)
            reply = QtWidgets.QMessageBox.question(
                self, "Check before writing", f"{text}\n\nWrite the files anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No)
            if reply != QtWidgets.QMessageBox.Yes:
                return

        try:
            self._result = self._run(options, dry_run=False)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))
            return
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, "Export failed", str(exc))
            return
        super().accept()


__all__ = ["CarpExportDialog"]
