"""
test_regions_bar_colours.py
===========================
The Regions bar has one colour per legend entry.

The atrial legend lists every region of the atrium, tagged or not. The
colour table must have as many colours as the legend has entries: sized
by the values present instead, a right atrium tagged with body, SVC and
IVC only (one from a four-chamber mesh, with no CS) drew its five entries
over three colours, and the SVC in the body's colour.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from ccdaf.app.ccdaf import CCDAF
from ccdaf.core import atrial_labels as al
from test_dark_view_contrast import _RenderHost


def test_a_partial_right_atrial_tagging_keeps_one_colour_per_entry():
    host = _RenderHost()
    mesh = host.loader.mesh
    tags = np.full(mesh.n_cells, al.RA.body, dtype=np.int32)
    tags[:5] = al.RA.regions["SVC"]
    tags[5:10] = al.RA.regions["IVC"]
    mesh.cell_data["elemTag"] = tags
    CCDAF._render_mesh(host)

    kwargs = host.plotter.add_mesh.call_args.kwargs
    assert len(kwargs["annotations"]) == len(al.RA.values) == 5
    assert kwargs["n_colors"] == 5 and not kwargs.get("categories")
    # The SVC (index 1) is drawn in its own colour, not the body's.
    idx = np.asarray(kwargs["mesh"].cell_data["render_idx"]
                     if "mesh" in kwargs else mesh.cell_data["render_idx"])
    assert set(np.unique(idx)) == {0, 1, 2}
