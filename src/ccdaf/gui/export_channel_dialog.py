"""
ExportChannelDialog
===================
Shown by **EAM → Export** in the OpenEP format when the map has extra
channels (channels that are neither the reference nor a mapping-catheter
bipole or unipole, e.g. surface ECG or CS).

Every extra channel is listed and ticked; the user unticks the ones not to
export. OpenEP stores each exported channel as a full trace for every
point, so each one adds about as much to the file as the bipolar
electrograms do: the estimate under the list says how much.

The reference, bipolar and unipolar traces are always exported and are not
listed. Accepting returns the ticked names through
:meth:`selected_channels`; rejecting cancels the export.
"""
from __future__ import annotations

from typing import List, Optional

from PyQt5 import QtCore, QtWidgets

# Bytes per exported sample: OpenEP stores traces as MATLAB doubles.
_BYTES_PER_SAMPLE = 8


class ExportChannelDialog(QtWidgets.QDialog):

    def __init__(self, channels: List[str], n_points: int, n_samples: int,
                 parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export extra channels")
        self.setMinimumWidth(360)
        self._per_channel_mb = n_points * n_samples * _BYTES_PER_SAMPLE / 1e6

        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "Extra channels to write with each point. The reference, bipolar "
            "and unipolar electrograms are always written.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.list = QtWidgets.QListWidget()
        for name in channels:
            item = QtWidgets.QListWidgetItem(name)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked)
            self.list.addItem(item)
        self.list.itemChanged.connect(self._refresh)
        layout.addWidget(self.list)

        row = QtWidgets.QHBoxLayout()
        btn_all = QtWidgets.QPushButton("All")
        btn_all.setToolTip("Tick every channel.")
        btn_all.clicked.connect(lambda: self._set_all(True))
        btn_none = QtWidgets.QPushButton("None")
        btn_none.setToolTip("Untick every channel.")
        btn_none.clicked.connect(lambda: self._set_all(False))
        row.addWidget(btn_all)
        row.addWidget(btn_none)
        row.addStretch(1)
        layout.addLayout(row)

        self.lbl_size = QtWidgets.QLabel()
        self.lbl_size.setWordWrap(True)
        layout.addWidget(self.lbl_size)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()

    def _set_all(self, on: bool) -> None:
        state = QtCore.Qt.Checked if on else QtCore.Qt.Unchecked
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(state)

    def _refresh(self, *_args) -> None:
        n = len(self.selected_channels())
        self.lbl_size.setText(
            f"{n} of {self.list.count()} ticked: about "
            f"{n * self._per_channel_mb:.0f} MB of traces before compression.")

    def selected_channels(self) -> List[str]:
        return [self.list.item(i).text() for i in range(self.list.count())
                if self.list.item(i).checkState() == QtCore.Qt.Checked]


__all__ = ["ExportChannelDialog"]
