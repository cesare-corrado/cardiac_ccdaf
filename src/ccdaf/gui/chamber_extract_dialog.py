"""
ChamberExtractDialog
====================
Actions > Extract chambers…: choose which chambers' tissue to keep.
Actions > Refine opening rims…: choose the chambers and the longest rim
edge (:class:`RimRefineDialog`).

One check box per chamber that has tissue in the mesh, as the tag names
say (see :mod:`ccdaf.core.tag_map`), with the tags it would keep. See
:mod:`ccdaf.core.chamber_extract` for what is kept and what is recorded.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

from PyQt5 import QtWidgets

from ccdaf.core import tag_map

_FULL = {"LV": "Left ventricle", "RV": "Right ventricle",
         "LA": "Left atrium", "RA": "Right atrium"}


class ChamberExtractDialog(QtWidgets.QDialog):
    """Pick chambers; :meth:`chambers` is the choice."""

    def __init__(self, available: Sequence[str],
                 mapping: Mapping[int, object], tags: Sequence[int],
                 parent: Optional[QtWidgets.QWidget] = None, *,
                 title: str = "Extract chambers", text: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        named = {t: v for t, v in tag_map.normalise(mapping).items()
                 if t in {int(x) for x in tags}}
        intro = QtWidgets.QLabel(text or (
            "Keep the tissue (wall, layer, vein and appendage tags) of the "
            "chambers ticked. Caps, valves, vessels and the other chambers "
            "are removed; where the caps and valves met the tissue is "
            "remembered as the rims. The result replaces the working mesh."))
        intro.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(intro)
        self._boxes: Dict[str, QtWidgets.QCheckBox] = {}
        for chamber in available:
            kept = tag_map.tags_of(named, chamber)
            box = QtWidgets.QCheckBox(
                f"{_FULL.get(chamber, chamber)} (tags "
                f"{', '.join(map(str, kept))})")
            box.setChecked(chamber in ("LA", "RA"))
            box.toggled.connect(self._sync)
            layout.addWidget(box)
            self._boxes[chamber] = box
        self._extra = QtWidgets.QVBoxLayout()
        layout.addLayout(self._extra)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.btn_ok = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._sync()

    def _sync(self, *_args) -> None:
        self.btn_ok.setEnabled(bool(self.chambers()))

    def chambers(self) -> List[str]:
        """The chambers ticked, in the dialog's order."""
        return [c for c, box in self._boxes.items() if box.isChecked()]


class RimRefineDialog(ChamberExtractDialog):
    """Pick chambers and the longest rim edge; :meth:`target_mm` is the
    length."""

    def __init__(self, available: Sequence[str],
                 mapping: Mapping[int, object], tags: Sequence[int],
                 parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(
            available, mapping, tags, parent, title="Refine opening rims",
            text="Split every edge longer than the length below where the "
                 "tissue of the chambers ticked meets their caps and valves. "
                 "Each element on such an edge is cut in two, so the mesh "
                 "stays whole and keeps its shape. Do this on the "
                 "four-chamber mesh before Extract chambers, then save it: "
                 "the merge goes back into this refined mesh.")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Longest rim edge:"))
        self.spn_target = QtWidgets.QDoubleSpinBox()
        self.spn_target.setRange(0.05, 10.0)
        self.spn_target.setDecimals(2)
        self.spn_target.setSingleStep(0.05)
        self.spn_target.setSuffix(" mm")
        self.spn_target.setValue(DEFAULT_RIM_EDGE_MM)
        self.spn_target.setToolTip(
            "At most the remesh size you will use on the extracted chamber, "
            "so the remesh can place small elements along the rims.")
        row.addWidget(self.spn_target, 1)
        self._extra.addLayout(row)

    def target_mm(self) -> float:
        return float(self.spn_target.value())


#: Default longest rim edge, in mm.
DEFAULT_RIM_EDGE_MM = 0.45


__all__ = ["ChamberExtractDialog", "RimRefineDialog", "DEFAULT_RIM_EDGE_MM"]
