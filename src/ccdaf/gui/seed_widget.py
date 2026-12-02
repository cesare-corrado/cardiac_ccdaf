"""
SeedWidget
==========
Side-panel widget for seed selection controls.

The **Seed type** dropdown here is the workflow's one anatomy switch:
Tagging, Manual correction and Clipping all follow whatever it shows,
each offering only what that seed type defines. A type with no points of
its own is a signpost — it says what the mesh is and leaves every tool
that acts on seeds switched off.

**Select seeds…** chooses the seeds to work on (all of them by default).
Start, Undo and Reset then act on those only, and the others stay where
they are: tick the appendage and one vein to re-pick just those two, or
tick a seed and press Reset to leave its region out.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

from PyQt5 import QtCore, QtWidgets


class SeedWidget(QtWidgets.QGroupBox):

    start_requested = QtCore.pyqtSignal()
    undo_requested  = QtCore.pyqtSignal()
    reset_requested = QtCore.pyqtSignal()
    save_requested  = QtCore.pyqtSignal()
    load_requested  = QtCore.pyqtSignal()
    select_requested = QtCore.pyqtSignal()
    guess_requested = QtCore.pyqtSignal()
    type_changed    = QtCore.pyqtSignal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        type_row = QtWidgets.QHBoxLayout()
        type_row.addWidget(QtWidgets.QLabel("Seed type:"))
        self.combo_type = QtWidgets.QComboBox()
        self.combo_type.setToolTip(
            "Choose which set of surface points to pick. This also decides "
            "what the Tagging, Manual correction and Clipping panels offer: "
            "each follows the seed type shown here."
        )
        self.combo_type.currentIndexChanged.connect(self._on_type_changed)
        type_row.addWidget(self.combo_type, 1)
        layout.addLayout(type_row)

        self.btn_select = QtWidgets.QPushButton("Select seeds…")
        self.btn_select.setToolTip(
            "Choose the seeds to work on. Start, Undo and Reset act on the "
            "ticked seeds only; the others stay where they are."
        )
        self.btn_select.clicked.connect(self.select_requested.emit)
        self.btn_select.setEnabled(False)
        layout.addWidget(self.btn_select)

        self.lbl_selected = QtWidgets.QLabel("")
        self.lbl_selected.setWordWrap(True)
        self.lbl_selected.setVisible(False)
        layout.addWidget(self.lbl_selected)

        self.btn_guess = QtWidgets.QPushButton("Guess RAA")
        self.btn_guess.setToolTip(
            "Place the RAA seed where the appendage probably is: the most "
            "bulging point near the appendage's place on a map made without "
            "it (about 30 s). Check it: it was inside the appendage on 12 of "
            "15 atria tested, and up to 34 mm away on the others.")
        self.btn_guess.clicked.connect(self.guess_requested.emit)
        self.btn_guess.setVisible(False)
        layout.addWidget(self.btn_guess)

        self.btn_start = QtWidgets.QPushButton("Start seed selection")
        self.btn_start.setToolTip(
            "Pick the ticked seeds again, in order, by clicking on the "
            "surface. Seeds not ticked stay where they are."
        )
        self.btn_start.clicked.connect(self.start_requested.emit)
        self.btn_start.setEnabled(False)
        layout.addWidget(self.btn_start)

        row = QtWidgets.QHBoxLayout()
        self.btn_undo = QtWidgets.QPushButton("Undo")
        self.btn_undo.setToolTip(
            "Remove the last placed ticked seed so you can re-pick it.")
        self.btn_undo.clicked.connect(self.undo_requested.emit)
        self.btn_undo.setEnabled(False)
        row.addWidget(self.btn_undo)
        self.btn_reset = QtWidgets.QPushButton("Reset")
        self.btn_reset.setToolTip(
            "Remove the ticked seeds. A seed left empty that the atrium can "
            "do without (CS, RAA) means its region is absent.")
        self.btn_reset.clicked.connect(self.reset_requested.emit)
        self.btn_reset.setEnabled(False)
        row.addWidget(self.btn_reset)
        layout.addLayout(row)

        row = QtWidgets.QHBoxLayout()
        self.btn_save = QtWidgets.QPushButton("Save seeds…")
        self.btn_save.setToolTip(
            "Save this seed type's points as names and coordinates — no "
            "vertex ids, so they reload onto a clipped or refined mesh."
        )
        self.btn_save.clicked.connect(self.save_requested.emit)
        self.btn_save.setEnabled(False)
        row.addWidget(self.btn_save)
        self.btn_load = QtWidgets.QPushButton("Load seeds…")
        self.btn_load.setToolTip(
            "Load a saved set of this seed type; each point is snapped to "
            "the current surface by nearest point."
        )
        self.btn_load.clicked.connect(self.load_requested.emit)
        self.btn_load.setEnabled(False)
        row.addWidget(self.btn_load)
        layout.addLayout(row)

        self.lbl_prompt = QtWidgets.QLabel("Load a mesh to begin.")
        self.lbl_prompt.setWordWrap(True)
        self.lbl_prompt.setStyleSheet("QLabel { padding: 6px; }")
        layout.addWidget(self.lbl_prompt)

        self.lbl_progress = QtWidgets.QLabel("Seeds: 0 / 6")
        layout.addWidget(self.lbl_progress)

    def set_seed_types(self, items: List[Tuple[str, str]]) -> None:
        """Populate the seed-type dropdown from ``(type_id, label)`` pairs.

        Signals are blocked while filling so populating does not emit a
        spurious ``type_changed`` before the caller is wired up.
        """
        self.combo_type.blockSignals(True)
        self.combo_type.clear()
        for type_id, label in items:
            self.combo_type.addItem(label, type_id)
        self.combo_type.blockSignals(False)

    def current_seed_type(self) -> Optional[str]:
        return self.combo_type.currentData()

    def set_type_enabled(self, enabled: bool) -> None:
        self.combo_type.setEnabled(enabled)

    def _on_type_changed(self) -> None:
        type_id = self.combo_type.currentData()
        if type_id is not None:
            self.type_changed.emit(str(type_id))

    def set_select_enabled(self, enabled: bool) -> None:
        self.btn_select.setEnabled(enabled)

    def set_selected(self, names: Sequence[str], every: Sequence[str]) -> None:
        """Say which seeds Start, Undo and Reset act on, when not all of them."""
        partial = bool(every) and tuple(names) != tuple(every)
        self.lbl_selected.setVisible(partial)
        self.lbl_selected.setText(
            "Working on: " + (", ".join(names) if names else "none")
            if partial else "")

    def set_guess(self, visible: bool, enabled: bool = False,
                  why: str = "") -> None:
        """Show Guess RAA (right atrium only), active or greyed with *why*."""
        self.btn_guess.setVisible(visible)
        self.btn_guess.setEnabled(visible and enabled)
        base = self.btn_guess.toolTip().split("\n\nNot now:")[0]
        self.btn_guess.setToolTip(base + (f"\n\nNot now: {why}" if why and not enabled else ""))

    def set_start_enabled(self, enabled: bool) -> None:
        self.btn_start.setEnabled(enabled)

    def set_undo_enabled(self, enabled: bool) -> None:
        self.btn_undo.setEnabled(enabled)

    def set_reset_enabled(self, enabled: bool) -> None:
        self.btn_reset.setEnabled(enabled)

    def set_save_enabled(self, enabled: bool) -> None:
        self.btn_save.setEnabled(enabled)

    def set_load_enabled(self, enabled: bool) -> None:
        self.btn_load.setEnabled(enabled)

    def set_prompt(self, text: str) -> None:
        self.lbl_prompt.setText(text)

    def set_progress(self, text: str) -> None:
        self.lbl_progress.setText(text)


class SeedSelectDialog(QtWidgets.QDialog):
    """A checkbox per seed: the ones Start, Undo and Reset act on.

    *required* names are marked, so the user sees which seeds tagging
    cannot do without; ticking is allowed for every seed.
    """

    def __init__(self, names: Sequence[str], ticked: Iterable[str],
                 optional: Iterable[str] = (),
                 parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select seeds")
        ticked, optional = set(ticked), set(optional)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(
            "Start, Undo and Reset act on the ticked seeds only."))
        self._boxes = {}
        for name in names:
            box = QtWidgets.QCheckBox(
                name + ("  (can be left empty)" if name in optional else ""))
            box.setChecked(name in ticked)
            self._boxes[name] = box
            layout.addWidget(box)
        row = QtWidgets.QHBoxLayout()
        for text, state in (("All", True), ("None", False)):
            btn = QtWidgets.QPushButton(text)
            btn.clicked.connect(lambda _=False, v=state: self._set_all(v))
            row.addWidget(btn)
        layout.addLayout(row)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _set_all(self, value: bool) -> None:
        for box in self._boxes.values():
            box.setChecked(value)

    def ticked(self) -> Tuple[str, ...]:
        return tuple(n for n, b in self._boxes.items() if b.isChecked())


__all__ = ["SeedWidget", "SeedSelectDialog"]
