"""
bundle_dialog.py
================
Actions > Bachmann's bundle: draw the bundle on a left atrium given as a
surface alone, for the third layer of a CARP bilayer (see
:mod:`ccdaf.core.uac.surface_band`).

The window is not modal, so the entry can be clicked in the 3D view. As in
the UVC window, it only asks for picking through a signal; the application
owns the picker and the marker.
"""
from __future__ import annotations

from typing import Optional

from PyQt5 import QtCore, QtWidgets

from ccdaf.core.uac import surface_band as sb


class BundleDialog(QtWidgets.QDialog):
    #: The entry node to mark (an int), or ``None`` to clear it.
    entry_changed = QtCore.pyqtSignal(object)
    #: Start picking the entry (True) or stop (False).
    pick_requested = QtCore.pyqtSignal(bool)
    #: Draw the band from this entry node.
    draw_requested = QtCore.pyqtSignal(int)

    def __init__(self, mesh, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Bachmann's bundle")
        self.setModal(False)
        self._mesh = mesh
        self._n_points = mesh.n_points
        self._automatic = sb.entry_node(mesh)
        self._entry = self._automatic
        v = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "Draw Bachmann's bundle on this left atrium: an "
            f"{sb.BAND_MM:g} mm band from where the bundle enters the LA to "
            "the LAA, with fibres along it (cell fields bb and fibre_bb). "
            "Export > Carp writes it as a third layer of the bilayer.\n\n"
            f"The entry is a fixed point of the UAC (α {sb.ENTRY[0]:g}, "
            f"β {sb.ENTRY[1]:g}), typical of where the bundle enters. Pick "
            "it in the view where you know better.")
        intro.setWordWrap(True)
        v.addWidget(intro)

        row = QtWidgets.QHBoxLayout()
        self.lbl_entry = QtWidgets.QLabel()
        row.addWidget(self.lbl_entry, 1)
        self.btn_pick = QtWidgets.QPushButton("Pick entry")
        self.btn_pick.setCheckable(True)
        self.btn_pick.setToolTip("Click the LA where the bundle enters it; the "
                                 "nearest node of the LA body is taken.\n"
                                 "Press again to stop picking.")
        self.btn_pick.toggled.connect(self.pick_requested.emit)
        row.addWidget(self.btn_pick)
        self.btn_auto = QtWidgets.QPushButton("Automatic")
        self.btn_auto.setToolTip("Go back to the fixed UAC point.")
        self.btn_auto.clicked.connect(self.use_automatic)
        row.addWidget(self.btn_auto)
        v.addLayout(row)

        self.lbl_status = QtWidgets.QLabel()
        self.lbl_status.setWordWrap(True)
        v.addWidget(self.lbl_status)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        self.btn_draw = buttons.addButton("Draw band",
                                          QtWidgets.QDialogButtonBox.ActionRole)
        self.btn_draw.clicked.connect(self._on_draw)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)
        self._refresh()

    # -- state ------------------------------------------------------------
    def entry(self) -> int:
        return self._entry

    def picked(self) -> bool:
        return self._entry != self._automatic

    def matches(self, mesh) -> bool:
        """Whether *mesh* is still the atrium the entry was chosen on."""
        return mesh is not None and mesh.n_points == self._n_points

    def set_mesh(self, mesh) -> None:
        """The same atrium, with the band written on it."""
        self._mesh = mesh

    def set_entry_at(self, position) -> None:
        self._entry = sb.node_at(self._mesh, position)
        self._refresh()

    def use_automatic(self) -> None:
        self.uncheck_pick()
        self.pick_requested.emit(False)
        self._entry = self._automatic
        self._refresh()

    def set_status(self, text: str) -> None:
        self.lbl_status.setText(text)

    def uncheck_pick(self) -> None:
        """Put the pick button back without emitting (the picker was taken)."""
        self.btn_pick.blockSignals(True)
        self.btn_pick.setChecked(False)
        self.btn_pick.blockSignals(False)

    # -- internals --------------------------------------------------------
    def _refresh(self) -> None:
        how = "picked" if self.picked() else "automatic"
        self.lbl_entry.setText(f"Entry: {how} (node {self._entry})")
        self.btn_auto.setEnabled(self.picked())
        self.entry_changed.emit(self._entry)

    def _on_draw(self) -> None:
        self.draw_requested.emit(self._entry)

    def reject(self) -> None:
        if self.btn_pick.isChecked():
            self.uncheck_pick()
            self.pick_requested.emit(False)
        self.entry_changed.emit(None)
        super().reject()


__all__ = ["BundleDialog"]
