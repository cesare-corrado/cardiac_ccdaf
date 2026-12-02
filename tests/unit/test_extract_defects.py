"""
test_extract_defects.py
=======================
Defects of a segmentation that later steps trip on, said in words:

* two openings touching on the kept tissue leave one hole instead of two
  (the IVC cap touching the tricuspid valve): extraction warns;
* an atrium touching ventricular tissue is a likely place for a wall that
  leaks, said once surface labelling has failed;
* shared tissue split by nearness, because the endocardia were not all
  found: extraction warns.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from ccdaf.core import tag_map
from ccdaf.core import chamber_extract as ce


def _bar(ends):
    """RA body (4) for x < 10; beyond it, *ends(x, y)* gives the tag."""
    bar = pv.ImageData(dimensions=(21, 5, 3)).cast_to_unstructured_grid().triangulate()
    c = np.asarray(bar.cell_centers().points)
    bar.cell_data["elemTag"] = np.where(c[:, 0] < 10, 4, ends(c[:, 0], c[:, 1]))
    return bar


NAMES = {4: "RA body", 8: "TV", 17: "IVC cap", 28: "FEC_RV", 3: "LA body"}


def test_two_openings_touching_on_the_tissue_are_reported():
    bar = _bar(lambda x, y: np.where(y < 2, 17, 8))
    tag_map.write(bar, NAMES)
    result = ce.extract_chambers(bar, NAMES, ["RA"])
    assert len(result.warnings) == 1
    text = result.warnings[0]
    assert "TV" in text and "IVC cap" in text and "one opening instead of two" in text
    assert "Warning:" in result.summary()


def test_openings_apart_are_not_reported():
    bar = _bar(lambda x, y: np.where(x < 15, 17, 8))       # the cap between
    tag_map.write(bar, NAMES)
    assert ce.extract_chambers(bar, NAMES, ["RA"]).warnings == []


def test_contact_with_a_ventricle_is_a_hint_only():
    bar = _bar(lambda x, y: np.full(len(x), 28))
    tag_map.write(bar, NAMES)
    ra = ce.extract_chambers(bar, NAMES, ["RA"])
    assert ra.warnings == []                                # common, harmless
    hint = ce.leak_hint(ra.grid)
    assert "FEC_RV" in hint and "node(s)" in hint


def test_no_ventricle_no_hint():
    bar = _bar(lambda x, y: np.full(len(x), 3))
    tag_map.write(bar, NAMES)
    assert ce.leak_hint(ce.extract_chambers(bar, NAMES, ["RA"]).grid) == ""


def test_a_split_by_nearness_joins_the_hint():
    bar = _bar(lambda x, y: np.full(len(x), 3))
    tag_map.write(bar, NAMES)
    ra = ce.extract_chambers(bar, NAMES, ["RA"]).grid
    assert ce.leak_hint(ra) == ""
    ra.field_data[ce.NEAREST_SPLIT_FIELD] = np.array(["BB"])
    assert "BB" in ce.leak_hint(ra) and "nearness" in ce.leak_hint(ra)


def test_shared_tissue_needs_every_endocardium_to_follow_them():
    named = tag_map.normalise({26: "BB", 3: "LA body", 4: "RA body"})
    assert set(named[26].chambers) == {"LA", "RA"}
    tags = np.array([26, 26, 3, 4])
    both = {"LA": np.array([0, 2]), "RA": np.array([1, 3])}
    assert ce._lines_every(26, named, tags, both)
    assert not ce._lines_every(26, named, tags, {"LA": np.array([0, 2])})
    assert not ce._lines_every(26, named, tags, {})
