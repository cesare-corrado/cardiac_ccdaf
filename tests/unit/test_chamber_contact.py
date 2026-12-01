"""
test_chamber_contact.py
=======================
What an extracted chamber touched: ``contactTag``.

The test volume is a bar of tetrahedra along x: LA body (3), RA body (4),
the aorta (5) and a cap (7), in that order, so the right atrium touches
the left atrium on one side and the aorta on the other, and the aorta
touches the cap.

The contract:

* each interface node carries the tag of the neighbour it touches; a cap
  is an opening, never a neighbour; nodes off the interface carry 0;
* ``contact_nodes`` finds the nodes on a chamber's tissue, also once the
  region tagging has replaced the tags (the old map is then read from
  ``sourceTagMap``);
* a second extraction keeps the first mesh's neighbours;
* a remesh that keeps the interface carries the record exactly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pyvista as pv

from ccdaf.core import tag_map
from ccdaf.core.chamber_extract import CONTACT_FIELD, contact_nodes, extract_chambers

NAMES = {3: "LA body", 4: "RA body", 5: "Ao", 7: "Cap / valve"}


def _bar():
    bar = pv.ImageData(dimensions=(41, 3, 3)).cast_to_unstructured_grid().triangulate()
    x = np.asarray(bar.cell_centers().points)[:, 0]
    bar.cell_data["elemTag"] = np.select([x < 10, x < 20, x < 30], [3, 4, 5], 7)
    tag_map.write(bar, NAMES)
    return bar


def _x(grid):
    return np.asarray(grid.points)[:, 0]


def test_each_interface_node_names_its_neighbour():
    ra = extract_chambers(_bar(), NAMES, ["RA"]).grid
    contact = np.asarray(ra.point_data[CONTACT_FIELD])
    x = _x(ra)
    assert (contact[np.isclose(x, 10)] == 3).all()
    assert (contact[np.isclose(x, 20)] == 5).all()
    assert (contact[(x > 10.5) & (x < 19.5)] == 0).all()


def test_a_cap_is_no_neighbour():
    ra = extract_chambers(_bar(), {**NAMES, 5: "RA body"}, ["RA"]).grid
    contact = np.asarray(ra.point_data[CONTACT_FIELD])
    x = _x(ra)
    assert (contact[np.isclose(x, 30)] == 0).all()          # the cap
    assert (contact[np.isclose(x, 10)] == 3).all()


def test_contact_nodes_find_the_left_atrium_also_after_tagging():
    ra = extract_chambers(_bar(), NAMES, ["RA"]).grid
    nodes = contact_nodes(ra, "LA")
    assert len(nodes) and np.allclose(_x(ra)[nodes], 10)
    assert not len(contact_nodes(ra, "LV"))
    # region tagging: new tags, the old map kept beside them
    tagged = ra.copy()
    tagged.field_data["sourceTagMap"] = np.array([tag_map.encode(tag_map.read(ra))])
    tag_map.write(tagged, None)
    assert np.array_equal(contact_nodes(tagged, "LA"), nodes)
    del tagged.point_data[CONTACT_FIELD]
    assert not len(contact_nodes(tagged, "LA"))


def test_a_second_extraction_keeps_the_first_neighbours():
    both = extract_chambers(_bar(), NAMES, ["LA", "RA"]).grid
    ra = extract_chambers(both, NAMES, ["RA"]).grid
    contact = np.asarray(ra.point_data[CONTACT_FIELD])
    x = _x(ra)
    assert (contact[np.isclose(x, 20)] == 5).all()          # from the first mesh
    assert (contact[np.isclose(x, 10)] == 3).all()          # from the second


def test_a_remesh_carries_the_record():
    from ccdaf.core import volume_postprocessor as vp
    ra = extract_chambers(_bar(), NAMES, ["RA"]).grid
    out = vp.remesh(ra, vp.RemeshOptions(target_edge=0.6, freeze_boundary=False,
                                         fix_interface=True))
    contact = np.asarray(out.point_data[CONTACT_FIELD])
    x = _x(out)
    assert (contact[np.isclose(x, 10)] == 3).all()
    assert (contact[np.isclose(x, 20)] == 5).all()
    assert (contact[(x > 10.5) & (x < 19.5)] == 0).all()
