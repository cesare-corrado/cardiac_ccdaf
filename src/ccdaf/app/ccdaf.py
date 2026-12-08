"""
CCDAF — Cardiac Clinical Data Analysis Framework
=================================================

Workflow

    LOAD  ->  SEEDS (6)  ->  AUTO TAG  ->  accept? ─no─► MANUAL EDIT
                                                │
                                              yes
                                                ▼
                          CLIP (contours, sphere/plane on any region)
                                                │
                                              yes
                                                ▼
                                              SAVE

Segmentation workflow (parallel)

    LOAD .nii / CREATE FROM MESH  ->  EDIT (morphology, brush)
                                                │
                                                ▼
                                EXPORT TO VTK / SAVE .nii

Run
---
    ccdaf [PATH]

``PATH`` is any file File → Load data accepts — a surface mesh, a ``.pkl``
bundle, or a ``.nii``/``.nii.gz`` segmentation — opened as the window comes up.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import warnings
import numpy as np

# Compat shim — VTK's vtk.util.numpy_support module references aliases
# (`numpy.bool`, `numpy.int`, etc.) that were removed in numpy ≥1.24.
# Restoring them as their builtin equivalents is safe (that's what they
# always meant) and unblocks numpy_to_vtk / vtk_to_numpy on older VTKs.
# `hasattr` itself raises FutureWarning on numpy 1.20–1.23 for some of
# these names, so the probe is wrapped in a warnings filter.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    warnings.simplefilter("ignore", DeprecationWarning)
    for _name, _builtin in (("bool", bool), ("int", int), ("float", float),
                            ("complex", complex), ("object", object),
                            ("str", str), ("long", int), ("unicode", str)):
        if not hasattr(np, _name):
            setattr(np, _name, _builtin)

import pyvista as pv
from pyvistaqt import QtInteractor

import SimpleITK as sitk
import vtk

from PyQt5 import QtCore, QtGui, QtWidgets

from ccdaf.core.mesh_loader import (
    MeshLoader, BODY_LABEL, INTERNAL_ARRAYS, UNASSIGNED,
)
from ccdaf.interaction.seed_selector import SeedSelector, Seed
from ccdaf.core.seed_profiles import (
    SeedProfile, SEED_PROFILES, SEED_PROFILE_ORDER, DEFAULT_PROFILE,
)
from ccdaf.core.region_tagger import RegionTagger
from ccdaf.core import atrial_labels
from ccdaf.core import tag_map
from ccdaf.interaction.manual_editor import ManualEditor, EditState
from ccdaf.interaction.clipping_tool import ClippingTool, ClipMode
from ccdaf.gui.postprocessing_widget import PostprocessingWidget
from ccdaf.gui.volume_postprocessing_widget import VolumePostprocessingWidget
from ccdaf.gui import help_dialogs
from ccdaf import __version__
from ccdaf.gui.segmentation_widget import SegmentationWidget
from ccdaf.gui.mesh_info_widget import MeshInfoWidget
from ccdaf.gui.seed_widget import SeedSelectDialog, SeedWidget
from ccdaf.gui.tagging_widget import TaggingWidget
from ccdaf.gui.manual_correction_widget import ManualCorrectionWidget
from ccdaf.gui.clipping_widget import (
    ClippingWidget, MODE_CONTOUR, MODE_SPHERE, MODE_PLANE,
)
from ccdaf.gui.eam_load_dialog import (
    EAMLoadDialog, FORMAT_CARTO_STUDY, FORMAT_CARTO_MAPPINGS, FORMAT_OPENEP,
)
from ccdaf.gui.export_channel_dialog import ExportChannelDialog
from ccdaf.io.openep_functions import (
    egm_extra_channels, export_openep_mat, load_openep_case,
)
from ccdaf.gui.visualisation_widget import VisualisationWidget
from ccdaf.gui.mapping_select_dialog import MappingSelectDialog
from ccdaf.gui.save_mesh_dialog import SaveMeshDialog, FORMAT_PICKLE
from ccdaf.gui.eam_export_dialog import EAMExportDialog
from ccdaf.core.eam_export import (
    EXPORT_BINARY, EXPORT_OPENEP, electrodes_at, export_binary, export_vtk,
)
from ccdaf.io.carto_egm import (
    egm_positions, load_carto_egm, nearest_bipole, placement_anchors,
    placement_bipoles,
    scan_carto_egm, set_egm_positions,
)
from ccdaf.gui.egm_channel_dialog import EGMChannelDialog
from ccdaf.gui.egm_panel import EGMPanel
from ccdaf.io.carto_functions import extract_map_list_names
from ccdaf.core.eam_loader import (
    EAMData, load_carto_mapping, displace_electrodes_for, read_bundle,
)
from ccdaf.core.field_transfer import guard_distance, transfer_fields
from ccdaf.core.segmentation import (
    LPS, binary_mask_image, is_axis_aligned, negate_xy_inplace,
    relabel_halfspace, reorient_to_lps, restore_orientation,
    drop_stray_shells, segmentation_to_polydata, StrayShells,
    sync_sitk_from_array, voxelise_polydata,
)
from ccdaf.core.seed_io import load_point_set, save_seeds
from ccdaf.core.volume_mesh import VOLUME, tetrahedra
from ccdaf.core.surface_labels import (
    BASE as SURFACE_BASE, EPI as SURFACE_EPI, LABEL_FIELD, LABEL_MASK_FIELD,
    LA_ENDO as SURFACE_LA_ENDO, RA_ENDO as SURFACE_RA_ENDO,
    LV_ENDO as SURFACE_LV_ENDO, is_atrial as surface_is_atrial,
    label_name as surface_label_name,
    RV_ENDO as SURFACE_RV_ENDO, UNLABELLED as SURFACE_UNLABELLED,
    Plane as SurfaceLabelPlane,
    face_labels_from_mask as surface_faces_from_mask,
    face_labels_from_nodes as surface_face_labels,
    node_label_mask as surface_node_mask,
)
from ccdaf.gui.surface_labels_dialog import SurfaceLabelsDialog
from ccdaf.gui.atrial_labels_dialog import AtrialLabelsDialog
from ccdaf.gui.chamber_extract_dialog import ChamberExtractDialog, RimRefineDialog
from ccdaf.core.chamber_extract import (
    INTERFACE, SOURCE_CELL, SOURCE_POINT, available_chambers, extract_chambers,
)
from ccdaf.core.chamber_merge import MergeError, merge_into
from ccdaf.core.rim_refine import refine_rims
from ccdaf.core import volume_tags
from ccdaf.core.uac import volume as volume_uac
from ccdaf.core.uac import volume_fibres
from ccdaf.gui.volume_uac_dialog import VolumeUacDialog
from ccdaf.core.orifice_labels import UNITS, guess_unit
from ccdaf.gui.tag_map_dialog import TagMapDialog
from ccdaf.core import ventricular_fibres as vfibres
from ccdaf.gui.fibre_dialog import FibreDialog, FibreWorker
from ccdaf.core import uvc as uvc_core
from ccdaf.gui.uvc_dialog import UvcDialog, UvcWorker
from ccdaf.core import uac as uac_core
from ccdaf.core.uac import fibres as uac_fibres
from ccdaf.gui.uac_dialog import UacDialog, UacWorker
from ccdaf.gui.atrial_fibre_dialog import AtrialFibreDialog
from ccdaf.gui.bundle_dialog import BundleDialog
from ccdaf.core.uac import surface_band
from ccdaf.core.uac import ra_bundles
from ccdaf.core.volume_clean import clean as clean_volume
from ccdaf.core.volume_quality import improve_grid as improve_volume_quality
from ccdaf.core.wall_report import check_wall
from ccdaf.core.volume_postprocessor import remesh as remesh_volume
from ccdaf.core.volume_from_segmentation import carve, growth_outside
from ccdaf.core.tissue_property import (
    TISSUE_TAG, availability as tissue_availability,
)
from ccdaf.gui.tissue_property_dialog import TissuePropertyDialog
from ccdaf.core.carp_export import availability as carp_availability
from ccdaf.gui.carp_export_dialog import CarpExportDialog
from ccdaf.app.views import VIEWS, ViewSpec, title_actor_name


# ---------------------------------------------------------------------------
#: Surface opacity while fibre segments are drawn: low enough to see the
#: segments inside the wall, high enough to keep the shape readable.
FIBRE_SURFACE_OPACITY: float = 0.25

#: Legend colour of every atrial label (both atria), from the one table
#: the tagging writes with, so the colours always match the exported tags.
LABEL_COLORS: Dict[int, str] = dict(atrial_labels.COLORS)


# Colours for tags the atrial table above does not know — a ventricular
# mesh labels the left ventricle 1 and the right ventricle 2, and a
# four-chamber model will carry more still.
# Assigned by position among the tags actually present, so two labels are
# always two colours. Deliberately not the atrial hues: a mesh that is not
# an atrium should not be coloured as though it were one.
FALLBACK_TAG_COLORS: Tuple[str, ...] = (
    "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3",
    "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#dbdb8d", "#9edae5", "#393b79",
    "#637939", "#8c6d31", "#843c39", "#7b4173", "#5254a3",
    "#8ca252", "#bd9e39", "#ad494a", "#a55194", "#e7cb94",
)


# Colors for segmentation labels 0–8.
# Label 0 is background; its 2D slice color is taken from viridis(0) = "#440154".
SEG_LABEL_COLORS: Dict[int, str] = {
    0: "#440154",   # background — viridis at 0
    1: "#e41a1c",   # red
    2: "#377eb8",   # blue
    3: "#4daf4a",   # green
    4: "#984ea3",   # purple
    5: "#ff7f00",   # orange
    6: "#a65628",   # brown
    7: "#f781bf",   # pink
    8: "#17becf",   # cyan
}
# Ordered list for building a 9-entry discrete colormap (index == label value).
_SEG_COLOR_LIST = [SEG_LABEL_COLORS[i] for i in range(9)]

# The non-body labels: their presence in ``elemTag`` is what distinguishes a
# mesh that carries a tagging from one the loader has only seeded with body.
_PV_LABELS = atrial_labels.REGION_LABELS

# Fields whose values are labels rather than measurements. A colour ramp
# over these would be meaningless, so the visualisation widget hands them
# to the region path (discrete colours + names) instead. Further label
# fields belong here rather than in a paradigm of their own.
#: Tags a volume had before Apply to volume, and their names (see
#: _action_apply_to_volume).
SOURCE_TAG = "sourceTag"
SOURCE_TAG_MAP = "sourceTagMap"
CATEGORICAL_FIELDS = ("elemTag", TISSUE_TAG, LABEL_FIELD, LABEL_MASK_FIELD,
                      SOURCE_TAG)

# Fields that are real data — saved, exported, read back — but not worth
# offering as something to colour by. The surface-label mask is the whole
# record of the labelling, yet every picture it can draw is drawn better
# by ``surfaceLabel``, which is derived from it. Offering both put two
# entries in the list that produced the same image.
#
# Deliberately not INTERNAL_ARRAYS: those are bookkeeping and are dropped
# on save, which for the mask would throw the labelling away.
# Bookkeeping, not something to look at: the surface-label mask, the links
# from an endocardium back to its volume, and the openings' cap tags (an
# integer per node, which draws as a meaningless smooth ramp).
HIDDEN_COLOUR_FIELDS = (LABEL_MASK_FIELD, "volumeNode", "volumeCell",
                        "openingTag", "contactTag", SOURCE_POINT, SOURCE_CELL,
                        INTERFACE)

# EAM scalar bar: horizontal, along the bottom. Sizes are fractions of the
# viewport, so the height giving a 20:1 bar on screen depends on the window's
# own aspect — see _eam_bar_default_geom().
EAM_BAR_WIDTH  = 0.6       # fraction of the viewport width
EAM_BAR_ASPECT = 20.0      # length : height, as seen on screen
EAM_BAR_POS_X  = 0.2
EAM_BAR_POS_Y  = 0.05
# Out-of-range colors: values past a manual min/max are flagged rather than
# clamped to the map's end colors. They only ever show where data actually
# falls outside the range, so an auto range makes them disappear by itself.
EAM_BELOW_COLOR = "brown"
EAM_ABOVE_COLOR = "magenta"
# EAM electrodes, drawn as Gaussian points.
EAM_ELECTRODE_COLOR = (100.0 / 255.0, 100.0 / 255.0, 100.0 / 255.0)
EAM_ELECTRODE_RADIUS_FRAC = 0.008     # of the mesh's bounding-box diagonal
# Electrogram view: the picked placement's bipoles, on their point's electrode
# (the first electrode when the bipole has no point).
# Blue = a _car.txt point, red = not a point. Both are bigger than the grey
# electrode blobs so they sit on top of them, and carry a thick black outline
# so they stay visible on the strong blues and reds of a colour map.
EGM_POINT_COLOR = "#1f5fd6"
EGM_NOPOINT_COLOR = "#d62728"
EGM_SPHERE_SCALE = 1.3       # x the electrode radius
EGM_PICKED_SCALE = 2.0       # x the electrode radius, for the picked bipole
EGM_OUTLINE_PX = 5           # outline width, pixels
EGM_ARROW_SCALE = 3.0        # direction arrow length, x the picked radius


#: Below this share of what it started with, a morphological operation is
#: confirmed before it is applied — per operation, because they promise
#: different things.
#:
#: **Erode** is a request to shrink, so removing a lot is the point and
#: only near-total loss is a surprise. **Opening** is a request to
#: *smooth* — take off small protrusions — and one that deletes most of
#: the object is not smoothing, whatever the arithmetic says. On a
#: myocardial wall at 1 mm an opening at radius 2 leaves 13.5%: correct,
#: and never what anyone meant by "smooth this".
#:
#: Dilation and closing can only grow a region, so neither can trip this.
SEG_SHRINK_WARN_FRACTION: Dict[str, float] = {
    "erode": 0.10,
    "morph_open": 0.50,
}


# The three slice orientations of a segmentation volume. Where each one is
# drawn is not decided here — that is the segmentation view's layout, in
# ccdaf.app.views.
ORIENTATIONS = ("axial", "sagittal", "coronal")


# ---------------------------------------------------------------------------
#: The window title with nothing open.
APP_TITLE = "CCDAF — Cardiac Clinical Data Analysis Framework"


def display_name(filename: str) -> str:
    """*filename* without its folder or extension, as the title shows it.

    ``.nii.gz`` counts as one extension: a segmentation would otherwise
    show as ``name.nii``.
    """
    name = Path(filename).name
    if name.lower().endswith(".nii.gz"):
        return name[:-len(".nii.gz")]
    return Path(name).stem


def window_title(name: Optional[str] = None) -> str:
    """The main window's title, naming the open file when there is one."""
    return f"{APP_TITLE} — {name}" if name else APP_TITLE


class CCDAF(QtWidgets.QMainWindow):
    """Qt main window hosting the PyVista view and the full workflow."""

    def __init__(self, initial_data: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle(window_title())
        screen = QtWidgets.QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        if avail is not None:
            w = min(1360, max(800, avail.width() - 80))
            h = min(860, max(600, avail.height() - 80))
            self.resize(w, h)
            self.setMinimumSize(640, 480)
        else:
            self.resize(1360, 860)

        # Unsaved-work flags, one per thing that can be written out: the
        # mesh (with its tagging and seeds) and the segmentation volume.
        # Set by every edit, cleared by a load, a save or a close — what
        # Close and Quit consult before throwing the work away. They are
        # separate because the two are saved separately: closing a
        # segmentation must not ask about an unrelated mesh edit.
        self._dirty: bool = False
        self._seg_dirty: bool = False

        # ---- mesh state -------------------------------------------------
        self.loader = MeshLoader()
        # One selector per seed type, keyed by profile.type_id; both sets can
        # be completed at once. ``self.selector`` is the currently active one
        # (the type shown in the dropdown), or None if that type is unstarted.
        self._selectors: Dict[str, SeedSelector] = {}
        self._seed_type: str = DEFAULT_PROFILE.type_id
        # Seed sets another tool took the picker from — "Start seed selection"
        # resumes these rather than wiping them; see _action_start_seeds.
        self._seed_paused: set = set()
        # The seeds Start, Undo and Reset act on, by seed type (absent:
        # every seed). Set by Select seeds…
        self._seed_ticks: Dict[str, Tuple[str, ...]] = {}
        self._guess_worker = None      # Guess RAA, while it runs
        self.selector: Optional[SeedSelector] = None
        self.tagger: Optional[RegionTagger] = None
        self.editor: Optional[ManualEditor] = None
        self.clipper: Optional[ClippingTool] = None
        self._mesh_actor = None

        # ---- EAM (electroanatomical mapping) state ---------------------
        self._eam_directory: Optional[str] = None
        self._eam_format: Optional[str] = None
        self._eam_selected_file: Optional[str] = None
        self._eam_data = None                              # EAMData once loaded
        self._eam_electrode_points: Optional[np.ndarray] = None
        self._eam_electrode_actor = None
        # Title of the scalar bar we last built, and where the user dragged it
        # to — a re-render rebuilds the bar, and would otherwise reset it.
        self._eam_bar_title: Optional[str] = None
        self._eam_bar_geom = None
        # Electrogram view: the selected (placement, bipole), whether the
        # electrode picker is live, and the widths the right panel and the
        # left control panel had when last hidden.
        self._egm_sel: Optional[Tuple[int, int]] = None
        self._egm_picking = False
        # Every actor the selection drew, outlines included: pyvista adds a
        # silhouette as its own unnamed actor, so removing by name alone
        # would leave the outlines behind.
        self._egm_actors: list = []
        self._egm_panel_width = 0
        self._control_width = 0

        # ---- segmentation state ----------------------------------------
        self._seg_sitk: Optional[sitk.Image] = None
        self._seg_array: Optional[np.ndarray] = None  # shape (Z, Y, X), sitk convention
        self._seg_origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._seg_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
        # Orientation the volume arrived in, so saving can write it back
        # that way; the view itself always works on the LPS re-indexing.
        self._seg_orientation: str = LPS
        self._seg_undo_stack: list = []  # up to 2 snapshots of _seg_array
        self._labels_dialog = None                          # surface labelling, non-modal
        self._labels_plane_widget = None                    # its draggable plane
        self._fibre_dialog = None                           # fibre generation, non-modal
        self._fibre_worker = None                           # its run, on a thread
        self._apex_picking = False                          # the dialog holds the picker
        self._uvc_dialog = None                             # UVC, non-modal
        self._uvc_worker = None                             # its run, on a thread
        self._bundle_dialog = None                          # Bachmann's bundle, non-modal
        self._bb_picking = False                            # it holds the picker
        self._uvc_picking = False                           # the UVC dialog holds the picker
        self._uac_dialog = None                             # UAC, non-modal
        # What each elemTag number means, as confirmed by the user (or read
        # from the file). None: no confirmed map; the legend then uses the
        # proposal (see _tag_map_in_use).
        # Tagging a volume's endocardium: the volume waits here while its
        # endocardium is the working surface (see _action_tag_endocardium).
        self._endo_session: Optional[dict] = None
        self._tag_map: "Optional[tag_map.TagMap]" = None
        self._tag_map_proposal_key = None
        self._tag_map_proposal: "tag_map.TagMap" = {}
        self._uac_worker = None                             # its run, on a thread
        self._seg_plane_widget = None                       # plane-relabel gizmo
        self._seg_plane_normal: Optional[tuple] = None
        self._seg_plane_point: Optional[tuple] = None
        # The mesh this segmentation was voxelised from, with the flip and
        # spacing used — what converting it back needs to carry the fields
        # and electrodes over. None ⇔ the segmentation came off disk.
        self._seg_source: Optional[dict] = None
        #: Growth the user chose to discard on the last conversion, so the
        #: closing message can say how much rather than staying silent
        #: about a loss they agreed to.
        self._growth_dropped = None
        #: Whether the thin-wall warning has been shown this session.
        self._perforation_warned = False
        self._transfer_note: Optional[str] = None
        self._seg_idx: Dict[str, int] = {"axial": 0, "sagittal": 0, "coronal": 0}
        self._slice_actors: Dict[str, object] = {}
        self._paint_active: bool = False
        # What the live plotter was built for — layout facts (multi-view?
        # where is each pane?) come from its structure, task identity from
        # its name. Written only by _build_plotter.
        self._view: ViewSpec = VIEWS["general"]
        self._splitter: Optional[QtWidgets.QSplitter] = None
        # Width the side panel needs for its widest section; measured in
        # _build_ui once every section exists.
        self._side_scroll: Optional[QtWidgets.QScrollArea] = None
        self._side_width: int = 0
        self.plotter: Optional[QtInteractor] = None
        self._seg_3d_actors: list = []
        self._seg_vtk_actor = None
        self._slice_observer_ids: list = []  # (event, observer_id) pairs
        self.btn_update3d_overlay: Optional[QtWidgets.QPushButton] = None

        # left-panel collapsible sections
        self._sections: Dict[str, QtWidgets.QWidget] = {}
        self._section_actions: Dict[str, QtWidgets.QAction] = {}

        if initial_data is not None:
            self.recent_folder: Path = Path(initial_data).resolve().parent
        else:
            self.recent_folder = Path.cwd()

        self._build_ui()

        if initial_data is not None:
            self._open_path(initial_data)

    # ==================================================================
    # UI
    # ==================================================================
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)

        # --- Menu bar ---------------------------------------------------
        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")

        self.act_load = QtWidgets.QAction("&Load data…", self)
        self.act_load.setShortcut(QtGui.QKeySequence.Open)
        self.act_load.triggered.connect(self._action_load)
        file_menu.addAction(self.act_load)

        self.act_save = QtWidgets.QAction("&Save data…", self)
        self.act_save.setShortcut(QtGui.QKeySequence.Save)
        self.act_save.setEnabled(False)
        self.act_save.triggered.connect(self._action_save)
        file_menu.addAction(self.act_save)

        self.act_close = QtWidgets.QAction("&Close", self)
        self.act_close.setShortcut(QtGui.QKeySequence.Close)
        self.act_close.setEnabled(False)
        self.act_close.triggered.connect(self._action_close)
        file_menu.addAction(self.act_close)

        file_menu.addSeparator()
        act_quit = QtWidgets.QAction("&Quit", self)
        act_quit.setShortcut(QtGui.QKeySequence.Quit)
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        # --- Segmentation menu -----------------------------------------
        seg_menu = menubar.addMenu("&Segmentation")

        self.act_seg_load = QtWidgets.QAction("&Load segmentation…", self)
        self.act_seg_load.triggered.connect(self._action_seg_load)
        seg_menu.addAction(self.act_seg_load)

        self.act_seg_save = QtWidgets.QAction("&Save segmentation…", self)
        self.act_seg_save.setEnabled(False)
        self.act_seg_save.triggered.connect(self._action_seg_save)
        seg_menu.addAction(self.act_seg_save)

        seg_menu.addSeparator()
        self.act_seg_from_mesh = QtWidgets.QAction("Create from polydata…", self)
        self.act_seg_from_mesh.setEnabled(False)
        self.act_seg_from_mesh.triggered.connect(self._action_seg_from_mesh)
        seg_menu.addAction(self.act_seg_from_mesh)

        self.act_seg_to_vtk = QtWidgets.QAction("Export to VTK…", self)
        self.act_seg_to_vtk.setEnabled(False)
        self.act_seg_to_vtk.triggered.connect(self._action_seg_to_vtk)
        seg_menu.addAction(self.act_seg_to_vtk)

        seg_menu.addSeparator()
        self.act_seg_close = QtWidgets.QAction("&Close segmentation", self)
        self.act_seg_close.setEnabled(False)
        self.act_seg_close.triggered.connect(self._action_seg_close)
        seg_menu.addAction(self.act_seg_close)

        # --- EAM menu (electroanatomical mapping) ----------------------
        eam_menu = menubar.addMenu("&EAM")
        self.act_eam_load = QtWidgets.QAction("&Import EAM…", self)
        self.act_eam_load.triggered.connect(self._action_load_eam)
        eam_menu.addAction(self.act_eam_load)
        self.act_eam_export = QtWidgets.QAction("&Export…", self)
        self.act_eam_export.setEnabled(False)
        self.act_eam_export.triggered.connect(self._action_export_eam)
        eam_menu.addAction(self.act_eam_export)

        # --- Actions menu: data derived on the working mesh -------------
        actions_menu = menubar.addMenu("&Actions")
        # Re-read what each action needs every time the menu opens: tagging,
        # a manual edit, an undo or a clip change the labels without loading
        # a new mesh, and an item must not stay enabled on labels that no
        # longer fit it (e.g. Compute UAC on a surface now holding both atria).
        actions_menu.aboutToShow.connect(self._sync_menu_actions)
        # A disabled item says why through its tooltip.
        actions_menu.setToolTipsVisible(True)
        self.act_tag_names = QtWidgets.QAction("Tag names…", self)
        self.act_tag_names.setStatusTip(
            "Say what each element tag means (LV, LA body, LSPV, …). Actions "
            "and the legend read these names instead of the numbers.")
        self.act_tag_names.triggered.connect(self._action_tag_names)
        actions_menu.addAction(self.act_tag_names)
        self.act_refine_rims = QtWidgets.QAction("Refine opening rims…", self)
        self.act_refine_rims.setStatusTip(
            "Split the long edges where chambers meet their caps and valves, "
            "so a remesh after extraction can refine the rims.")
        self.act_refine_rims.triggered.connect(self._action_refine_rims)
        actions_menu.addAction(self.act_refine_rims)
        self.act_extract_chambers = QtWidgets.QAction("Extract chambers…", self)
        self.act_extract_chambers.setStatusTip(
            "Keep the tissue of some chambers (for example both atria) and "
            "remember where their caps and valves were.")
        self.act_extract_chambers.triggered.connect(self._action_extract_chambers)
        actions_menu.addAction(self.act_extract_chambers)
        self.act_merge_chambers = QtWidgets.QAction("Merge into source mesh…", self)
        self.act_merge_chambers.setStatusTip(
            "Write the fields and regions computed on extracted chambers "
            "back onto the mesh they came from.")
        self.act_merge_chambers.triggered.connect(self._action_merge_chambers)
        actions_menu.addAction(self.act_merge_chambers)
        actions_menu.addSeparator()

        self.act_assign_tissue = QtWidgets.QAction("Assign tissue property…", self)
        self.act_assign_tissue.setStatusTip(
            "Mark elements with material regions (tissueTag) read off a scalar field.")
        self.act_assign_tissue.triggered.connect(self._action_assign_tissue_property)
        actions_menu.addAction(self.act_assign_tissue)

        self.act_label_surfaces = QtWidgets.QAction(
            "Label ventricular surfaces…", self)
        self.act_label_surfaces.setStatusTip(
            "Split a truncated volume's boundary into base, epicardium, LV "
            "endocardium and RV endocardium.")
        self.act_label_surfaces.triggered.connect(self._action_label_surfaces)
        actions_menu.addAction(self.act_label_surfaces)

        self.act_label_atria = QtWidgets.QAction("Label atrial surfaces…", self)
        self.act_label_atria.setStatusTip(
            "Split an atrial volume's boundary into rim, epicardium and the "
            "endocardium of each atrium.")
        self.act_label_atria.triggered.connect(self._action_label_atria)
        actions_menu.addAction(self.act_label_atria)

        self.act_tag_endo = QtWidgets.QAction("Tag the endocardium…", self)
        self.act_tag_endo.setStatusTip(
            "Make a labelled atrial volume's endocardium the working surface, "
            "to tag it with seeds and correct it as usual.")
        self.act_tag_endo.triggered.connect(self._action_tag_endocardium)
        actions_menu.addAction(self.act_tag_endo)

        self.act_apply_volume = QtWidgets.QAction("Apply to volume", self)
        self.act_apply_volume.setStatusTip(
            "Carry the endocardium's labels into the volume's tetrahedra "
            "(harmonic extension) and go back to the volume.")
        self.act_apply_volume.triggered.connect(self._action_apply_to_volume)
        actions_menu.addAction(self.act_apply_volume)

        self.act_generate_fibres = QtWidgets.QAction("Generate fibres…", self)
        self.act_generate_fibres.setStatusTip(
            "Set fibre and sheet directions in a labelled ventricular volume "
            "(rule-based, Bayer et al. 2012).")
        self.act_generate_fibres.triggered.connect(self._action_generate_fibres)
        actions_menu.addAction(self.act_generate_fibres)

        self.act_compute_uvc = QtWidgets.QAction("Compute UVC…", self)
        self.act_compute_uvc.setStatusTip(
            "Compute universal ventricular coordinates (nu, z, rho, phi) on a "
            "labelled ventricular volume with LV and RV element tags.")
        self.act_compute_uvc.triggered.connect(self._action_compute_uvc)
        actions_menu.addAction(self.act_compute_uvc)

        self.act_compute_uac = QtWidgets.QAction("Compute UAC…", self)
        self.act_compute_uac.setStatusTip(
            "Compute universal atrial coordinates (alpha, beta) on a labelled "
            "atrial surface, or (alpha, beta, depth) through the wall of a "
            "labelled and tagged atrial volume.")
        self.act_compute_uac.triggered.connect(self._action_compute_uac)
        actions_menu.addAction(self.act_compute_uac)

        self.act_atrial_fibres = QtWidgets.QAction("Atrial fibres…", self)
        self.act_atrial_fibres.setStatusTip(
            "Map the average atlas fibres onto a left atrium through its UAC "
            "(endocardium, epicardium or bilayer).")
        self.act_atrial_fibres.triggered.connect(self._action_atrial_fibres)
        actions_menu.addAction(self.act_atrial_fibres)

        self.act_bundle = QtWidgets.QAction("Bachmann's bundle…", self)
        self.act_bundle.setStatusTip(
            "Draw Bachmann's bundle on a left atrium surface with UAC, for the "
            "third layer of a CARP bilayer.")
        self.act_bundle.triggered.connect(self._action_bundle)
        actions_menu.addAction(self.act_bundle)

        self.act_ra_bundles = QtWidgets.QAction(
            "Crista terminalis and pectinate muscles", self)
        self.act_ra_bundles.setStatusTip(
            "Tag the right atrium's crista terminalis and pectinate muscles "
            "from its UAC (cell field ra_bundle).")
        self.act_ra_bundles.triggered.connect(self._action_ra_bundles)
        actions_menu.addAction(self.act_ra_bundles)

        # --- Export menu: the working mesh in another tool's format -----
        export_menu = menubar.addMenu("E&xport")
        export_menu.setToolTipsVisible(True)
        self.act_export_carp = QtWidgets.QAction("&Carp…", self)
        self.act_export_carp.setStatusTip(
            "Write the mesh as CARP .pts, .elem and .lon files for simulation.")
        self.act_export_carp.triggered.connect(self._action_export_carp)
        export_menu.addAction(self.act_export_carp)
        self._sync_menu_actions()

        # Visualise menu — toggles the left-panel sections.
        self.visualise_menu = menubar.addMenu("&Visualise")
        self.act_control_panel = QtWidgets.QAction("Control panel", self)
        self.act_control_panel.setCheckable(True)
        self.act_control_panel.setChecked(True)
        self.act_control_panel.setToolTip(
            "Show or hide the whole left panel, to give the views more room.")
        self.act_control_panel.toggled.connect(self._set_control_panel_visible)
        self.visualise_menu.addAction(self.act_control_panel)
        self.act_egm_view = QtWidgets.QAction("Electrograms", self)
        self.act_egm_view.setCheckable(True)
        self.act_egm_view.setEnabled(False)
        self.act_egm_view.setToolTip(
            "Show the electrogram panel beside the 3D view (needs a map loaded "
            "with electrograms).")
        self.act_egm_view.toggled.connect(self._set_egm_view)
        self.visualise_menu.addAction(self.act_egm_view)
        self.visualise_menu.addSeparator()

        # --- Help menu -------------------------------------------------
        help_menu = menubar.addMenu("&Help")

        self.act_help_getting_started = QtWidgets.QAction("&Getting started…", self)
        self.act_help_getting_started.setStatusTip(
            "A quick walkthrough of the CCDAF workflow.")
        self.act_help_getting_started.triggered.connect(
            self._action_help_getting_started)
        help_menu.addAction(self.act_help_getting_started)

        self.act_help_shortcuts = QtWidgets.QAction("&Keyboard && mouse…", self)
        self.act_help_shortcuts.setStatusTip("Keyboard and mouse shortcuts.")
        self.act_help_shortcuts.triggered.connect(self._action_help_shortcuts)
        help_menu.addAction(self.act_help_shortcuts)

        help_menu.addSeparator()
        self.act_help_docs = QtWidgets.QAction("&Documentation…", self)
        self.act_help_docs.setStatusTip(
            "Open the full documentation in your browser (local build if present).")
        self.act_help_docs.triggered.connect(self._action_help_docs)
        help_menu.addAction(self.act_help_docs)

        self.act_help_issue = QtWidgets.QAction("&Report an issue…", self)
        self.act_help_issue.setStatusTip("Open the issue tracker in your browser.")
        self.act_help_issue.triggered.connect(
            lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl(help_dialogs.ISSUES_URL)))
        help_menu.addAction(self.act_help_issue)

        help_menu.addSeparator()
        self.act_about = QtWidgets.QAction("&About CCDAF…", self)
        self.act_about.setStatusTip("Version and licence information.")
        self.act_about.triggered.connect(self._action_about)
        help_menu.addAction(self.act_about)

        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)

        self._splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, central)
        self._splitter.setChildrenCollapsible(False)
        root.addWidget(self._splitter, 1)

        side_scroll = QtWidgets.QScrollArea()
        side_scroll.setWidgetResizable(True)
        # As-needed rather than always-off: the panel is sized to its content
        # below, so the bar normally never appears — but on a display too
        # narrow for that width it is what keeps the right-hand column of
        # every section reachable instead of silently cut off.
        side_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        side_scroll.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self._side_scroll = side_scroll

        side = QtWidgets.QWidget()
        side_scroll.setWidget(side)
        self._splitter.addWidget(side_scroll)
        # The electrogram panel lives right of the plotter (which is inserted
        # between the two), shown only by a view that names it.
        self.egm_panel = EGMPanel()
        self.egm_panel.setMinimumWidth(320)
        self.egm_panel.pick_toggled.connect(self._on_egm_pick_toggled)
        self.egm_panel.bipole_clicked.connect(self._on_egm_bipole_clicked)
        self.egm_panel.direction_toggled.connect(self._on_egm_direction_toggled)
        self.egm_panel.hide()
        self._splitter.addWidget(self.egm_panel)
        v = QtWidgets.QVBoxLayout(side)
        v.setAlignment(QtCore.Qt.AlignTop)

        # --- Mesh info --------------------------------------------------
        self.mesh_info = MeshInfoWidget()
        body = self._register_section(v, "meshinfo", "Mesh info")
        body.addWidget(self.mesh_info)

        # --- Post-processing -------------------------------------------
        self.postproc = PostprocessingWidget(
            mesh_getter=lambda: self.loader.mesh,
            mesh_setter=self._replace_mesh,
            on_status=self.statusBar().showMessage,
            on_surface_moved=self._on_surface_moved,
        )
        self.postproc.mesh_changed.connect(self._on_postproc_applied)
        self.postproc.setTitle("")
        body = self._register_section(v, "postproc", "Mesh post-processing")
        body.addWidget(self.postproc)

        # The volumetric panel shares the section. Which one is visible
        # follows the mesh kind: the operations are different operations,
        # so showing both at once would mean half of them always dead.
        self.volume_postproc = VolumePostprocessingWidget()
        self.volume_postproc.setTitle("")
        self.volume_postproc.remesh_requested.connect(
            self._action_remesh_volume)
        self.volume_postproc.clean_requested.connect(
            self._action_clean_volume)
        self.volume_postproc.quality_requested.connect(
            self._action_improve_volume_quality)
        self.volume_postproc.wall_check_requested.connect(
            self._action_check_wall)
        self.volume_postproc.setVisible(False)
        body.addWidget(self.volume_postproc)

        # --- Seeds ------------------------------------------------------
        self.seed_widget = SeedWidget()
        self.seed_widget.set_seed_types(
            [(p.type_id, p.label) for p in SEED_PROFILE_ORDER])
        self.seed_widget.type_changed.connect(self._action_seed_type_changed)
        self.seed_widget.start_requested.connect(self._action_start_seeds)
        self.seed_widget.undo_requested.connect(self._action_undo_seed)
        self.seed_widget.reset_requested.connect(self._action_reset_seeds)
        self.seed_widget.save_requested.connect(self._action_save_seeds)
        self.seed_widget.load_requested.connect(self._action_load_seeds)
        self.seed_widget.select_requested.connect(self._action_select_seeds)
        self.seed_widget.guess_requested.connect(self._action_guess_raa)
        body = self._register_section(v, "seeds", "Seed selection")
        body.addWidget(self.seed_widget)

        # --- Tagging ----------------------------------------------------
        self.tagging_widget = TaggingWidget()
        self.tagging_widget.tagging_requested.connect(self._action_run_tagging)
        body = self._register_section(v, "tagging", "Tagging")
        body.addWidget(self.tagging_widget)

        # --- Manual edit (mesh) ----------------------------------------
        self.manual_widget = ManualCorrectionWidget(
            label_entries=self._label_entries(DEFAULT_PROFILE))
        self.manual_widget.label_changed.connect(self._action_label_changed)
        self.manual_widget.edit_toggled.connect(self._action_edit_toggle)
        self.manual_widget.fill_holes_requested.connect(self._action_fill_holes)
        self.manual_widget.smooth_requested.connect(self._action_smooth_boundary)
        self.manual_widget.snake_toggled.connect(self._action_snake_toggle)
        self.manual_widget.snake_undo_point_requested.connect(self._action_snake_undo_point)
        self.manual_widget.snake_clear_requested.connect(self._action_snake_clear)
        self.manual_widget.snake_commit_requested.connect(self._action_snake_commit)
        self.manual_widget.band_requested.connect(self._action_band_at_opening)
        self.manual_widget.accept_requested.connect(self._action_edit_accept)
        self.manual_widget.undo_requested.connect(self._action_undo_edit)
        body = self._register_section(v, "manual", "Manual correction")
        body.addWidget(self.manual_widget)

        # --- Clipping ---------------------------------------------------
        # The regions are the seed type's, not this panel's: the mitral
        # valve joins the veins there because a sphere or a plane is placed
        # on a seed, and MV is a seed like any other.
        self.clipping_widget = ClippingWidget(
            region_names=list(DEFAULT_PROFILE.clip_regions))
        self.clipping_widget.start_requested.connect(self._action_clip_start)
        self.clipping_widget.undo_reset_requested.connect(
            self._action_clip_undo_reset)
        self.clipping_widget.apply_requested.connect(self._action_clip_apply)
        self.clipping_widget.revert_requested.connect(self._action_clip_revert)
        self.clipping_widget.sphere_pose_edited.connect(
            self._action_sphere_pose_edited)
        self.clipping_widget.plane_pose_edited.connect(
            self._action_plane_pose_edited)
        self.clipping_widget.selection_changed.connect(
            self._action_clip_selection_changed)
        self.clipping_widget.clipping_toggled.connect(self._on_clipping_toggled)
        body = self._register_section(v, "clipping", "Clipping")
        body.addWidget(self.clipping_widget)

        # --- Segmentation widget (hidden until volume present) ---------
        self.seg_widget = SegmentationWidget()
        self.seg_widget.morphology_requested.connect(self._action_seg_morphology)
        self.seg_widget.fill_holes_requested.connect(self._action_seg_fill_holes)
        self.seg_widget.convert_all_requested.connect(self._action_seg_convert_all)
        self.seg_widget.plane_relabel_toggled.connect(self._action_seg_plane_toggle)
        self.seg_widget.plane_relabel_apply.connect(self._action_seg_plane_apply)
        self.seg_widget.paint_mode_changed.connect(self._action_seg_paint_toggled)
        self.seg_widget.undo_requested.connect(self._action_seg_undo)
        # update_3d_requested is wired by the overlay button instead — see
        # _create_update3d_overlay() / _enter_segmentation_mode().
        body = self._register_section(v, "segmentation", "Segmentation")
        body.addWidget(self.seg_widget)
        self._set_section_visible("segmentation", False)

        # --- EAM display (hidden until an EAM mapping is loaded) --------
        self.vis_widget = VisualisationWidget()
        self.vis_widget.settings_changed.connect(self._render_field)
        self.vis_widget.electrodes_toggled.connect(self._on_electrodes_toggled)
        self.vis_widget.opacity_changed.connect(self._on_surface_opacity_changed)
        self.vis_widget.fibres_changed.connect(self._render_fibres)
        body = self._register_section(v, "visualisation", "Visualisation")
        body.addWidget(self.vis_widget)
        self._set_section_visible("visualisation", False)

        v.addStretch(1)

        # Every dependent panel now exists, so the starting seed type can
        # be pushed into all three at once rather than each guessing.
        self._sync_profile_panels()

        # Every section exists now, so what the panel needs is measurable.
        self._side_width = self._measure_side_width(side_scroll, v)
        side_scroll.setMinimumWidth(self._side_width)

        # --- Plotter — start in the general (single 3D) view -----------
        self._build_plotter("general")

        # The window must be able to hold both panes: a minimum narrower
        # than panel + view is one Qt cannot honour, and the panel is what
        # loses the argument. Widen the default too if it no longer fits.
        self._apply_size_constraints()

        self.statusBar().showMessage("Ready.")

    # ------------------------------------------------------------------
    def _measure_side_width(self,
                            side_scroll: QtWidgets.QScrollArea,
                            side_layout: QtWidgets.QVBoxLayout) -> int:
        """Width the side panel needs to show every section in full.

        Measured, not hard-coded: a fixed number goes stale the moment a
        widget gains a column, and is wrong anyway on a different font or
        DPI. The widest section decides, because the panel is a single
        column; sections hidden at startup (segmentation, visualisation)
        are measured too, so appearing later never squeezes the panel.

        The result is capped at half the available screen so a small
        display keeps room for the 3D view — past that point the
        as-needed horizontal scroll bar takes over.
        """
        margins = side_layout.contentsMargins()
        content = max(
            (frame.minimumSizeHint().width() for frame in self._sections.values()),
            default=0,
        )
        chrome = (margins.left() + margins.right()
                  + 2 * side_scroll.frameWidth()
                  + side_scroll.verticalScrollBar().sizeHint().width())
        needed = content + chrome

        screen = QtWidgets.QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        if avail is not None:
            needed = min(needed, avail.width() // 2)
        return int(needed)

    # ------------------------------------------------------------------
    def _apply_size_constraints(self) -> None:
        """Reconcile the window's minimum and default size with the panes.

        Called once the side panel and the plotter both know their widths.
        Both are clamped to the available screen, so a display smaller than
        the sum still gets a usable window (the panel scrolls).
        """
        view_min = 480 if self.plotter is None else self.plotter.interactor.minimumWidth()
        # Splitter handle plus the central layout's 4 px margins.
        chrome = 8 + self._splitter.handleWidth()
        min_w = self._side_width + view_min + chrome

        screen = QtWidgets.QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        if avail is not None:
            min_w = min(min_w, avail.width())
        self.setMinimumSize(max(640, int(min_w)), self.minimumHeight())
        if self.width() < self.minimumWidth():
            self.resize(self.minimumWidth(), self.height())

    # ------------------------------------------------------------------
    # Plotter (re)construction
    # ------------------------------------------------------------------
    def _build_plotter(self, view: str) -> None:
        """Create or replace the plotter widget for the named view purpose.

        Tears down the previous QtInteractor (if any), inserts a fresh one
        into the splitter, and styles every pane the view defines. Stale
        actor refs are cleared so callers must re-render after switching.
        """
        spec = VIEWS[view]
        # Whatever the panel is currently at — the measured width on the
        # first build, or wherever the user dragged the handle since. A
        # view switch replaces the plotter, not the user's layout.
        sizes = self._splitter.sizes()
        side_w = sizes[0] if sizes else self._side_width
        # Tear down any previous plotter.
        if self.plotter is not None:
            try:
                self.plotter.close()
            except Exception:
                pass
            try:
                old = self.plotter.interactor
                old.setParent(None)
                old.deleteLater()
            except Exception:
                pass
            self.plotter = None

        kwargs = {} if spec.groups is None else {"groups": spec.groups}
        self.plotter = QtInteractor(self, shape=spec.shape, **kwargs)
        # From here the live plotter is the new view — the single write site.
        self._view = spec
        self.plotter.interactor.setMinimumSize(480, 360)
        self._splitter.insertWidget(1, self.plotter.interactor)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setStretchFactor(2, 0)
        rest = max(self._splitter.width() - side_w, self.plotter.interactor.minimumWidth())
        self._splitter.setSizes([side_w, rest, 0])
        self._sync_side_panel()

        # The X key has one owner: the app. PV clipping and manual correction
        # both want it, and when each bound it itself, whoever came last won —
        # or cleared the other's binding outright. Bound once per plotter
        # (bindings die with it); _on_x_key routes by state at press time.
        # C is the manual editor's alone: X picks, C commits what was picked,
        # so the two halves of an edit are never the same keystroke.
        #
        # PyVista ships its own binding on upper-case C — its rubber-band
        # enable_cell_picking — and add_key_event *appends*, so without
        # clearing it first Shift+C would commit the batch and then hand the
        # mouse to a picker none of our tools own. There is no default on X.
        for key in ("x", "X"):
            self.plotter.add_key_event(key, self._on_x_key)
        for key in ("c", "C"):
            self.plotter.clear_events_for_key(key)
            self.plotter.add_key_event(key, self._on_c_key)

        if not spec.is_multiview:
            self.plotter.set_background("black")
            self.plotter.add_axes()
        else:
            for role, loc in spec.roles.items():
                self.plotter.subplot(*loc)
                self.plotter.set_background("black")
                self.plotter.add_axes()
                title = spec.titles.get(role)
                if title:
                    self.plotter.add_text(title, font_size=9, color="white",
                                          name=title_actor_name(loc))
            self._focus_3d()

        # Stale references — old actors lived on the destroyed plotter.
        self._mesh_actor = None
        self._slice_actors = {}

    def _focus_3d(self) -> None:
        """Switch the active subplot to the 3D pane, when the view has one."""
        loc = self._view.roles.get("3d")
        if self._view.is_multiview and loc is not None and self.plotter is not None:
            self.plotter.subplot(*loc)

    def _on_x_key(self) -> None:
        """Route the X key to whichever tool it belongs to right now.

        An in-progress PV contour takes it — but only while the clipping
        panel's checkbox says clipping is active. Otherwise it goes to the
        manual editor: a geodesic point for the snake, or the triangle under
        the mouse for selection mode. Every tool that picks, picks with X.
        """
        if (self.clipper is not None
                and self.clipping_widget.is_clipping_enabled()
                and self.clipper.mode is ClipMode.PV_CONTOUR):
            self.clipper.pick_at_cursor()
            return
        if self.editor is not None:
            if self.editor.snake_active:
                code = self.editor.snake_pick_at_cursor()
                if code > 0:
                    self.statusBar().showMessage(
                        f"Snake: {code} point(s) — Commit snake when done.")
                elif code == -1:
                    self.statusBar().showMessage(
                        "Snake: that point isn't reachable from the current "
                        "line — pick closer.")
                return
            n = self.editor.pick_at_cursor()
            if n:
                self.statusBar().showMessage(
                    f"{n} triangle{'s' if n != 1 else ''} picked — "
                    "press C to commit.")

    def _on_c_key(self) -> None:
        """Commit the manual-correction batch — the C key belongs to it alone.

        Selection used to pick with the mouse and commit with X, which put the
        commit on the same key the snake and the PV contour use to *pick*: one
        key meaning two opposite things depending on a mode the user could not
        see. C now commits, so X is free to be the pick key everywhere.
        """
        if self.editor is None or self.editor.snake_active:
            return
        if not self.editor.pending_count:
            return
        n = self.editor.pending_count
        label = self.editor.active_label
        self.editor.commit_pending()
        self.statusBar().showMessage(
            f"Committed {n} triangle{'s' if n != 1 else ''} as label {label}.")

    def _accept_for_clipping(self) -> bool:
        """Accept the tagging so clipping can start. False if it must not.

        Clipping is gated on an accepted tagging, and that gate used to be
        invisible: ticking the box with tagging unaccepted left every control
        grey and said nothing, so the panel looked broken. The tick now does
        the accepting — silently when accepting changes no tag, and after
        asking when it would, because accept commits the pending batch and
        paints every unassigned triangle body, and that fill is not on the
        undo stack.
        """
        if self.loader.mesh is None or self.editor is None:
            self.statusBar().showMessage(
                "Load a mesh before activating clipping.")
            return False

        pending, unassigned = self._pending_accept_changes()
        if pending or unassigned:
            parts = []
            if pending:
                parts.append(f"commit {pending} pending triangle"
                             f"{'s' if pending != 1 else ''}")
            if unassigned:
                parts.append(f"give {unassigned} still-unassigned triangle"
                             f"{'s' if unassigned != 1 else ''} the body label")
            # The warning names the body fill only when there is one: a batch
            # of picks is on the undo stack, so saying it cannot be undone
            # would be false for the commit-only case.
            caveat = " That fill is not on the undo stack." if unassigned else ""
            answer = QtWidgets.QMessageBox.question(
                self, "Accept tagging first?",
                "Clipping works on an accepted tagging.\n\n"
                f"Accepting now would {' and '.join(parts)}.{caveat}"
                "\n\nAccept the tagging and start clipping?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                self.statusBar().showMessage(
                    "Clipping left inactive — accept the tagging when the "
                    "labels are right.")
                return False

        stray = self._accept_tagging()
        self.statusBar().showMessage(
            f"Tagging accepted{self._stray_note(stray)}. Clipping is active.")
        return True

    def _on_clipping_toggled(self, enabled: bool) -> None:
        """Deactivating the clipping panel abandons any clip in flight."""
        if enabled:
            # An unaccepted tagging is something to put right, not a reason to
            # hand back a dead panel. If it cannot be, the tick is withdrawn
            # rather than left standing over greyed-out controls.
            if not self.clipping_widget.is_accepted() and not self._accept_for_clipping():
                self.clipping_widget.set_active_checked(False)
            return
        if self.clipper is None:
            return
        if self.clipper.mode is not ClipMode.NONE:
            self.clipper.cancel()
            self.plotter.render()
            self.statusBar().showMessage(
                "Clipping deactivated — the clip in progress was cancelled.")

    # ------------------------------------------------------------------
    # "Update 3D" overlay button (anchored bottom-left of the QtInteractor)
    # ------------------------------------------------------------------
    def _create_update3d_overlay(self) -> None:
        """Make a Qt button that floats on top of the 3D quadrant."""
        if self.btn_update3d_overlay is not None:
            self._destroy_update3d_overlay()
        btn = QtWidgets.QPushButton("Update 3D", parent=self.plotter.interactor)
        btn.setToolTip(
            "Rebuild the 3D surface from the current segmentation and the "
            "image-smoothing parameters."
        )
        btn.setStyleSheet(
            "QPushButton {"
            " background-color: rgba(40, 40, 40, 200);"
            " color: white; border: 1px solid #888;"
            " border-radius: 3px; padding: 4px 10px; }"
            "QPushButton:hover { background-color: rgba(70, 70, 70, 220); }"
        )
        btn.clicked.connect(self._action_seg_update_3d)
        btn.adjustSize()
        btn.show()
        btn.raise_()
        self.btn_update3d_overlay = btn
        # Listen to plotter resize to keep the button anchored.
        self.plotter.interactor.installEventFilter(self)
        self._reposition_update3d_overlay()

    def _destroy_update3d_overlay(self) -> None:
        if self.btn_update3d_overlay is None:
            return
        try:
            self.plotter.interactor.removeEventFilter(self)
        except Exception:
            pass
        try:
            self.btn_update3d_overlay.setParent(None)
            self.btn_update3d_overlay.deleteLater()
        except Exception:
            pass
        self.btn_update3d_overlay = None

    def _reposition_update3d_overlay(self) -> None:
        """Anchor the overlay to the bottom-left of the 3D quadrant.

        With the segmentation view's 2×2 layout and its 3D pane at (1, 0),
        the bottom-left of that subplot coincides with the bottom-left of
        the QtInteractor widget. Only that view creates this overlay; a
        view placing 3D elsewhere would have to generalise this anchoring.
        """
        if self.btn_update3d_overlay is None or self.plotter is None:
            return
        host = self.plotter.interactor
        margin = 8
        b = self.btn_update3d_overlay
        b.move(margin, host.height() - b.height() - margin)
        b.raise_()

    def eventFilter(self, obj, event):  # type: ignore[override]
        if (self.btn_update3d_overlay is not None
                and self.plotter is not None
                and obj is self.plotter.interactor
                and event.type() == QtCore.QEvent.Resize):
            self._reposition_update3d_overlay()
        return super().eventFilter(obj, event)

    def _new_manual_editor(self, mesh: pv.PolyData) -> ManualEditor:
        """Build a ManualEditor already on the label the panel is showing.

        The panel pushes a label down only when the combo box *changes*, so an
        editor that picked its own default started out disagreeing with the
        control the user reads: every pick committed as LSPV until they cycled
        the combo box. Every rebuild goes through here so the two can't drift.
        """
        return ManualEditor(
            mesh=mesh,
            plotter=self.plotter,
            on_render=self._render_mesh,
            on_state=lambda s: None,
            on_commit=self._on_edit_committed,
            # The panel's label when it has one. A seed type offering none
            # leaves the combo empty, and the editor still needs a valid
            # starting label to exist: every control that would apply it is
            # disabled, so which one it is cannot be observed.
            active_label=(self.manual_widget.current_label()
                          if self.manual_widget.current_label() is not None
                          else BODY_LABEL),
        )

    def _sync_clipping_gate(self, *, announce: bool = False) -> bool:
        """Open clipping when the working mesh already carries a tagging.

        A mesh that arrives tagged — reloaded from an earlier session, or the
        same mesh coming back from a plotter rebuild that reset the panel —
        has nothing left for accept to do, so making the user press *Accept
        tagging* to reach clipping gates the step on a formality. A PV label
        with nothing unassigned is the evidence: every fresh mesh starts life
        as body everywhere (the loader seeds ``elemTag``), so body alone says
        untagged, not tagged.

        Accept's island guard runs here too. Opening the gate without it would
        let a reloaded mesh reach clipping and export with a label split across
        two patches, which is exactly what the guard exists to prevent — and
        the only route to it used to be the button this bypasses.
        """
        if self.loader.mesh is None or "elemTag" not in self.loader.mesh.cell_data:
            return False
        tags = np.asarray(self.loader.mesh.cell_data["elemTag"])
        tagged = bool(np.isin(tags, _PV_LABELS).any())
        if not tagged or bool((tags == UNASSIGNED).any()):
            return False

        stray = 0
        if self.tagger is not None:
            cleaned = self.tagger.reduce_to_single_components(tags)
            stray = int(np.count_nonzero(cleaned != tags))
            if stray:
                # Only a mesh that actually violated the invariant is changed,
                # so a clean load never arrives with unsaved changes pending.
                self.loader.mesh.cell_data["elemTag"] = cleaned
                self._mark_dirty()
                self._render_mesh()
        self.clipping_widget.set_enabled_after_accept()
        if announce or stray:
            self.statusBar().showMessage(
                f"Mesh already tagged{self._stray_note(stray)}. "
                "Clipping is available.")
        return True

    def _build_mesh_tools(self) -> None:
        """(Re)bind the mesh-side tools to whichever plotter is current.

        The clipper and the editor both hold the plotter they were built
        against, so both die with it and both have to be remade whenever it
        is rebuilt. Only the clipper was, which left manual correction bound
        to nothing after any trip through the segmentation: tagging re-enables
        the button regardless, so it looked live and swallowed every click.
        """
        if self.loader.mesh is None:
            return
        self.clipper = ClippingTool(
            mesh_getter=lambda: self.loader.mesh,
            mesh_setter=self._replace_mesh,
            plotter=self.plotter,
            on_status=self.statusBar().showMessage,
        )
        self.clipper.on_pose_changed = self._on_clip_pose_changed
        self.editor = self._new_manual_editor(self.loader.mesh)
        self.manual_widget.set_active(True)
        self.manual_widget.set_undo_enabled(False)
        # The panel was reset with the plotter, so an accepted tagging has to
        # be recognised again from the mesh — otherwise a trip through the
        # segmentation view silently closes clipping behind the user.
        self._sync_clipping_gate()

    def _enter_segmentation_mode(self) -> None:
        if self._view.name == "segmentation":
            return
        if self._view.name == "egm":
            self.act_egm_view.setChecked(False)      # back to general first
        self.act_egm_view.setEnabled(False)
        # Force-stop any active mesh-side picker — its callbacks are bound
        # to the plotter we're about to destroy.
        self._teardown_mesh_tools(rebuild_clipper=False)
        self._build_plotter("segmentation")
        if self.loader.mesh is not None:
            self._render_field()
            self._build_mesh_tools()
        self._create_update3d_overlay()

    def _exit_segmentation_mode(self) -> None:
        if self._view.name != "segmentation":
            return
        self._destroy_update3d_overlay()
        self._uninstall_slice_observers()
        self._teardown_mesh_tools(rebuild_clipper=False)
        self._paint_active = False
        self._seg_3d_actors = []
        self._build_plotter("general")
        if self.loader.mesh is not None:
            self._render_field()
            self.plotter.reset_camera()
            self._build_mesh_tools()
        self._sync_egm_action()

    def _teardown_mesh_tools(self, *, rebuild_clipper: bool) -> None:
        """Drop refs to selector/editor/clipper bound to the old plotter."""
        for sel in self._selectors.values():
            try:
                sel.stop()
            except Exception:
                pass
        self._selectors.clear()
        self._seed_paused.clear()   # the selectors those ids named are gone
        self.selector = None
        if self.editor is not None:
            try:
                self.editor.deactivate()
            except Exception:
                pass
            self.editor = None
        self.clipper = None
        # Reset UI controls that depended on those tools.
        self.seed_widget.set_undo_enabled(False)
        self.seed_widget.set_save_enabled(False)
        self.tagging_widget.set_seeds_complete(False)
        self.manual_widget.reset_state()
        self.clipping_widget.reset_state()

    # ------------------------------------------------------------------
    # The shared surface picker
    # ------------------------------------------------------------------
    #: Tools that drive the surface picker, by the name ``_release_picker``
    #: knows them under. PyVista keeps **one** picker per render window, so
    #: only one of these may hold it at a time.
    PICKER_TOOLS = ("seeds", "selection", "snake", "clip", "apex")

    def _release_picker(self, *, keep: Optional[str] = None) -> list:
        """Take the shared picker off whichever tool holds it.

        Seed selection, the two manual-correction modes and the PV contour
        clip all call ``enable_point_picking`` on the same plotter, and
        PyVista raises ``PyVistaPickingError`` when a second one grabs it —
        which aborted the app, because an exception out of a Qt slot does not
        unwind. Every route that takes the picker goes through here first.

        Stopping the losing tool is not enough: its panel would still show a
        live mode while another tool drove the mouse, so the controls are put
        back in step too. Nothing destructive happens — seeds and tags are
        kept, and the abandoned tool can simply be started again.

        *keep* names the tool about to take the picker, so a caller is never
        made to fight itself. Returns the names of the tools stopped, for the
        status line.
        """
        stopped = []

        if keep != "seeds":
            for type_id, sel in self._selectors.items():
                if not sel.is_active:
                    continue
                try:
                    sel.stop()          # keeps every seed already picked
                except Exception:
                    pass
                # Remember it was interrupted rather than finished, so
                # "Start seed selection" resumes it instead of starting over.
                self._seed_paused.add(type_id)
                stopped.append("seed selection")
            if stopped:
                self.seed_widget.set_prompt(
                    "Seed selection paused — click 'Start seed selection' to "
                    "carry on from the seeds already picked.")

        if self.editor is not None:
            if keep != "snake" and self.editor.snake_active:
                self.manual_widget.uncheck_snake()   # blocks the toggle signal
                try:
                    self.editor.stop_snake()
                except Exception:
                    pass
                stopped.append("snake tagging")
            if keep != "selection" and self.editor.state is EditState.SELECTING:
                self.manual_widget.uncheck_edit_toggle()
                try:
                    self.editor.deactivate()         # pending selection survives
                except Exception:
                    pass
                stopped.append("selection mode")

        if keep != "apex" and self._apex_picking:
            self._apex_picking = False
            if self._fibre_dialog is not None:
                self._fibre_dialog.uncheck_pick()
            stopped.append("apex picking")

        if keep != "egm" and self._egm_picking:
            self._egm_picking = False
            self.egm_panel.set_pick_checked(False)
            stopped.append("electrode picking")

        if keep != "bb_entry" and self._bb_picking:
            self._bb_picking = False
            if self._bundle_dialog is not None:
                self._bundle_dialog.uncheck_pick()
            stopped.append("bundle entry picking")

        if keep != "uvc_apex" and self._uvc_picking:
            self._uvc_picking = False
            if self._uvc_dialog is not None:
                self._uvc_dialog.uncheck_pick()
            stopped.append("UVC apex picking")

        if (keep != "clip" and self.clipper is not None
                and self.clipper.mode is not ClipMode.NONE):
            try:
                self.clipper.cancel()
            except Exception:
                pass
            self.clipping_widget.clear_in_flight()
            stopped.append("the clip in progress")

        # Whatever the tools believe, leave the render window with no picker:
        # a tool torn down by a plotter rebuild can still hold it.
        try:
            self.plotter.disable_picking()
        except Exception:
            pass
        return stopped

    def _take_picker(self, tool: str) -> None:
        """Release the picker for *tool* and say what that interrupted."""
        stopped = self._release_picker(keep=tool)
        if stopped:
            self.statusBar().showMessage(
                f"Stopped {', '.join(stopped)} — one tool drives the surface "
                "picker at a time.")

    @staticmethod
    def _section(text: str) -> QtWidgets.QLabel:
        return QtWidgets.QLabel(f"<b>{text}</b>")

    # ------------------------------------------------------------------
    def _register_section(self,
                          side_layout: QtWidgets.QVBoxLayout,
                          key: str,
                          title: str) -> QtWidgets.QVBoxLayout:
        frame = QtWidgets.QFrame()
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        outer = QtWidgets.QVBoxLayout(frame)
        outer.setContentsMargins(6, 4, 6, 6)
        outer.setSpacing(4)

        hdr = QtWidgets.QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.addWidget(QtWidgets.QLabel(f"<b>{title}</b>"), 1)
        btn_close = QtWidgets.QToolButton()
        btn_close.setText("✕")
        btn_close.setAutoRaise(True)
        btn_close.setToolTip(
            f'Hide \"{title}\" panel (toggle back via the Visualise menu)'
        )
        btn_close.clicked.connect(
            lambda _checked=False, k=key: self._set_section_visible(k, False)
        )
        hdr.addWidget(btn_close)
        outer.addLayout(hdr)

        body = QtWidgets.QVBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(body)

        side_layout.addWidget(frame)
        side_layout.addSpacing(4)
        self._sections[key] = frame

        act = QtWidgets.QAction(title, self)
        act.setCheckable(True)
        act.setChecked(True)
        act.toggled.connect(
            lambda on, k=key: self._set_section_visible(k, on)
        )
        self.visualise_menu.addAction(act)
        self._section_actions[key] = act

        return body

    #: Panels whose tools act on a surface, collapsed when a volume is
    #: loaded. Disabling them was not enough: they sat open and greyed
    #: out, four panels deep, above the ones a volume actually uses.
    SURFACE_SECTIONS = ("seeds", "tagging", "manual", "clipping")

    def _collapse_surface_sections(self) -> None:
        """Show the surface panels for a surface, hide them for a volume.

        Done on load rather than on every sync, so that reopening one
        from the Visualise menu sticks for as long as that mesh is open.
        """
        wanted = not self._volume_mode()
        for key in self.SURFACE_SECTIONS:
            self._set_section_visible(key, wanted)

    def _set_section_visible(self, key: str, visible: bool) -> None:
        frame = self._sections.get(key)
        if frame is None:
            return
        frame.setVisible(visible)
        act = self._section_actions.get(key)
        if act is not None and act.isChecked() != visible:
            act.blockSignals(True)
            act.setChecked(visible)
            act.blockSignals(False)

    # ==================================================================
    # File actions (mesh)
    # ==================================================================
    def _action_load(self) -> None:
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load data", str(self.recent_folder),
            "All files (*);;"
            "Meshes (*.vtk *.vtp *.ply *.stl *.obj);;"
            "Bundle (*.pkl *.pickle);;"
            "Segmentations (*.nii *.nii.gz)",
        )
        if not fn:
            return
        self._open_path(fn)

    def _open_path(self, filename: str) -> None:
        """Open *filename*, picking the reader from its extension.

        The single entry point for "open this file": File → Load data and the
        path given on the command line both come through here, so a bundle or
        a segmentation opens the same way whichever asked for it.
        """
        low = filename.lower()
        if low.endswith((".pkl", ".pickle")):
            self._load_bundle(filename)
        elif low.endswith((".nii", ".nii.gz")):
            self._load_segmentation(filename)
        else:
            self._load_mesh(filename)

    def _load_segmentation(self, filename: str) -> None:
        """Read a NIfTI volume from disk and make it the active segmentation."""
        try:
            img = sitk.ReadImage(filename)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Load failed", str(exc))
            return
        self.recent_folder = Path(filename).resolve().parent
        self._set_segmentation(img)
        self._clear_seg_dirty()
        self.setWindowTitle(window_title(display_name(filename)))
        self.statusBar().showMessage(
            f"Loaded segmentation {Path(filename).name}"
            f"{self._seg_orientation_note()}")

    def _adopt_mesh(self, source_name: str) -> None:
        """Common setup once the loader holds the working mesh.

        The loader's ``mesh``/``path`` must already be set. Rebuilds the
        mesh-side tools against the current plotter, refreshes the panels,
        and renders — everything a fresh mesh needs and nothing EAM- or
        seed-specific, which the callers add.

        The surface is read from the loader rather than passed in. Every
        tool built here — the tagger, the editor, the clipper — takes a
        ``PolyData``, and ``load`` returns the *volume* for a volumetric
        file, so a caller passing on what it got would hand them a grid.
        That is exactly what it did.
        """
        mesh = self.loader.mesh
        self._endo_session = None
        self.setWindowTitle(window_title(display_name(source_name)))
        # The tag map the file carried, if any (VTK field data, or a
        # bundle's key, which read_bundle puts on the surface).
        self._tag_map = (tag_map.read(self.loader.dataset)
                         or tag_map.read(self.loader.mesh))
        self._tag_map_proposal_key = None
        # A fibre window measured the mesh that was here before.
        self._close_fibre_dialog()
        self._close_uvc_dialog()
        self._close_uac_dialog()
        self._close_bundle_dialog()
        # Before anything asks what fields the mesh has: a labelling read
        # back from a file arrives as the node mask alone, and the faces
        # are rebuilt from it here. Done later — next to the editor setup,
        # where it first went — the field list and the first render have
        # already been decided, so the labelling is in memory and invisible.
        self._sync_surface_labels()
        self.tagger = RegionTagger(mesh)
        self.editor = None
        self.clipper = ClippingTool(
            mesh_getter=lambda: self.loader.mesh,
            mesh_setter=self._replace_mesh,
            plotter=self.plotter,
            on_status=self.statusBar().showMessage,
        )
        self.clipper.on_pose_changed = self._on_clip_pose_changed
        self._reset_view()
        # A plain mesh has fields too (elemTag, and whatever the file carried),
        # so the visualisation panel applies to it just as much as to a mapping.
        self._populate_fields()
        self._set_section_visible("visualisation", True)
        # Through _render_field, not _render_mesh: the panel has just chosen
        # a field, and drawing something else would leave the two disagreeing.
        self._render_field()
        self._focus_3d()
        self.plotter.reset_camera()
        self.mesh_info.update_info(mesh, volume=self.loader.grid)
        # The mesh kind is a gate on the surface panels just as the seed
        # type is, and it can only have changed here.
        self._sync_profile_panels()
        self._collapse_surface_sections()
        self.seed_widget.set_prompt("Mesh loaded. Click 'Start seed selection'.")
        self.statusBar().showMessage(f"Loaded {source_name}")

        # Manual editor live from the start (see the X-key routing).
        self.editor = self._new_manual_editor(self.loader.mesh)
        self.manual_widget.set_active(True)
        self.manual_widget.set_undo_enabled(False)
        # A mesh that comes in already tagged goes straight to clipping.
        self._sync_clipping_gate(announce=True)

        # Through the panel sync rather than button by button: a seed type
        # with no points must not come back to life just because a mesh
        # arrived under it.
        self._sync_seed_panel()
        self.act_save.setEnabled(True)
        self.act_seg_from_mesh.setEnabled(True)
        self._sync_close_action()

    def _load_mesh(self, filename: str) -> None:
        try:
            self.loader.load(filename)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Load failed", str(exc))
            return
        self.recent_folder = Path(filename).resolve().parent
        self._reset_eam_state()
        self._adopt_mesh(Path(filename).name)
        self._clear_dirty()

    def _load_bundle(self, filename: str) -> None:
        """Load a File → Save pickle bundle: mesh, tagging, seeds, electrodes."""
        try:
            mesh, point_sets, electrodes, egm = read_bundle(filename)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Load failed", str(exc))
            return
        self.recent_folder = Path(filename).resolve().parent
        self.loader.set_surface(mesh)
        self.loader.path = filename
        self._reset_eam_state()
        self._adopt_mesh(Path(filename).name)

        # Electrodes, if the bundle carried them: restore the state EAM
        # export needs and draw them.
        elec_points = self._electrode_points_from_record(electrodes)
        if elec_points is not None and len(elec_points):
            self._eam_data = EAMData(
                mesh=mesh,
                field_names=list(mesh.point_data.keys()),
                electrode_points=elec_points,
                map_name=Path(filename).stem,
                electrodes=electrodes,
                egm=egm,
            )
            self._eam_electrode_points = elec_points
            self._on_egm_available()
            self.vis_widget.set_electrodes_available(True)
            self.act_eam_export.setEnabled(True)
            self._render_field()

        # Point sets last, so their markers land on the final view. Each
        # loads into its own profile's set, whatever the dropdown currently
        # shows; only the active one touches the panel. A set stored under
        # a profile's older key arrives here already mapped onto that
        # profile, so the rename is invisible to this code.
        for type_id, points in point_sets.items():
            profile = SEED_PROFILES.get(type_id)
            if profile is not None and points:
                self._apply_loaded_seeds(points, Path(filename).name,
                                         profile=profile)

        # Everything the bundle carried is now exactly what is on disk.
        self._clear_dirty()

    @staticmethod
    def _electrode_points_from_record(electrodes):
        """The (N, 3) electrode coordinates from a raw Carto record, or None."""
        if not electrodes:
            return None
        data = np.asarray(electrodes.get("data"), dtype=float)
        if data.ndim == 2 and data.shape[0] > 0 and data.shape[1] >= 4:
            return data[:, 1:4]
        return None

    def _reset_eam_state(self) -> None:
        """Drop any loaded mapping's state — a fresh non-EAM mesh has none."""
        if self._view.name == "egm":
            self.act_egm_view.setChecked(False)
        self._egm_sel = None
        self.egm_panel.set_egm(None)
        self.act_egm_view.setEnabled(False)
        self._eam_data = None
        self._eam_electrode_points = None
        self._eam_electrode_actor = None
        self._eam_bar_title = None
        self._eam_bar_geom = None
        self.vis_widget.set_electrodes_available(False)
        self.act_eam_export.setEnabled(False)

    # ------------------------------------------------------------------
    # Unsaved work
    # ------------------------------------------------------------------
    def _mark_dirty(self) -> None:
        """Record that the mesh differs from what is on disk."""
        self._dirty = True

    def _clear_dirty(self) -> None:
        """Record that the mesh matches what is on disk (or is gone)."""
        self._dirty = False

    def _mark_seg_dirty(self) -> None:
        """Record that the segmentation differs from what is on disk."""
        self._seg_dirty = True

    def _clear_seg_dirty(self) -> None:
        """Record that the segmentation matches what is on disk (or is gone)."""
        self._seg_dirty = False

    def _unsaved(self) -> Tuple[bool, bool]:
        """``(mesh, segmentation)`` — which of the two is unsaved work.

        A flag only counts while the thing it describes is still loaded, so a
        stale one can never leave the user unable to close.
        """
        return (self._dirty and self.loader.mesh is not None,
                self._seg_dirty and self._seg_array is not None)

    def _confirm_discard(self, what: str) -> bool:
        """Ask about unsaved work; True when the caller may proceed.

        Offers Save / Discard / Cancel. Save writes whatever is unsaved — the
        segmentation through Save segmentation… first, then the mesh through
        File → Save data — and only lets the caller through once that actually
        wrote something: cancelling a save dialog cancels the close rather
        than silently discarding.
        """
        mesh_unsaved, seg_unsaved = self._unsaved()
        if not (mesh_unsaved or seg_unsaved):
            return True
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle("Unsaved changes")
        box.setText("The data has been modified.")
        box.setInformativeText(f"Do you want to save it before {what}?")
        box.setStandardButtons(QtWidgets.QMessageBox.Save
                               | QtWidgets.QMessageBox.Discard
                               | QtWidgets.QMessageBox.Cancel)
        box.setDefaultButton(QtWidgets.QMessageBox.Save)
        choice = box.exec_()
        if choice == QtWidgets.QMessageBox.Discard:
            return True
        if choice != QtWidgets.QMessageBox.Save:
            return False
        # The segmentation goes first: it is what the user is looking at when
        # both are open, so it is the one they are answering about.
        if seg_unsaved:
            self._action_seg_save()
        if mesh_unsaved:
            self._action_save()
        # A save that went through cleared its flag; one that was cancelled
        # (or failed) did not, and that cancels the close too.
        return not any(self._unsaved())

    def closeEvent(self, event) -> None:
        """Quit — via File → Quit or the window's close button — asks first."""
        if self._confirm_discard("quitting"):
            worker = getattr(self, "_uac_worker", None)
            if worker is not None:               # a thread must not outlive the window
                worker.stop()
                worker.wait(10000)
            event.accept()
        else:
            event.ignore()

    def _sync_close_action(self) -> None:
        """File → Close applies whenever a mesh or a segmentation is open."""
        self.act_close.setEnabled(self.loader.mesh is not None
                                  or self._seg_array is not None)

    def _action_close(self) -> None:
        """File → Close: unload everything, back to the startup state."""
        if not self._confirm_discard("closing"):
            return
        if self._seg_array is not None:
            self._close_segmentation()
        self._close_fibre_dialog()
        self._close_uvc_dialog()
        self._close_uac_dialog()
        self._close_bundle_dialog()
        self._endo_session = None

        # EAM state.
        self._eam_directory = None
        self._eam_format = None
        self._eam_selected_file = None
        self._eam_data = None
        self._eam_electrode_points = None
        self._eam_electrode_actor = None
        self._eam_bar_title = None
        self._eam_bar_geom = None
        self._eam_warp_note = None
        self.vis_widget.set_electrodes_available(False)
        self.act_eam_export.setEnabled(False)

        # Mesh state and the tools bound to it.
        self._teardown_mesh_tools(rebuild_clipper=False)
        self.tagger = None
        self._tag_map = None
        self._tag_map_proposal_key = None
        self.loader.set_surface(None)
        self.loader.path = None
        self.setWindowTitle(window_title())
        self._seg_source = None
        self._transfer_note = None

        # The view and the panels, as the app starts.
        self._reset_view()
        self.plotter.render()
        self.mesh_info.update_info(None)
        self.vis_widget.set_fields([], [])
        self._set_section_visible("visualisation", False)
        self.manual_widget.set_active(False)
        self.seed_widget.set_start_enabled(False)
        self.seed_widget.set_reset_enabled(False)
        self.seed_widget.set_load_enabled(False)
        self.seed_widget.set_prompt("Load a mesh to begin.")
        self.seed_widget.set_progress(
            f"Seeds: 0 / {self._current_profile().count}")
        self.act_save.setEnabled(False)
        self.act_seg_from_mesh.setEnabled(False)
        self._sync_close_action()
        self._sync_menu_actions()
        self._clear_dirty()
        self.statusBar().showMessage("Closed.")

    def _action_save(self) -> None:
        if self.loader.mesh is None:
            return
        # The volume is what gets written when there is one, so its fields
        # are the ones to offer — the boundary surface carries a copy of
        # them, but saving the surface's copy would write the wrong mesh.
        data = self.loader.dataset
        is_volume = self.loader.kind == VOLUME
        dlg = SaveMeshDialog(
            point_fields=[k for k in data.point_data.keys()
                          if k not in INTERNAL_ARRAYS],
            cell_fields=[k for k in data.cell_data.keys()
                         if k not in INTERNAL_ARRAYS],
            start_dir=str(self.recent_folder), parent=self,
            volume=is_volume,
        )
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        fn = dlg.selected_path()
        if not fn:
            return
        fields = dlg.selected_fields()
        self.recent_folder = Path(fn).resolve().parent
        if Path(fn).exists():
            reply = QtWidgets.QMessageBox.question(
                self,
                "Overwrite file",
                f"{fn} already exists. Overwrite?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if reply != QtWidgets.QMessageBox.Yes:
                return

        try:
            if dlg.selected_format() == FORMAT_PICKLE:
                self._save_bundle(fn, fields)
            else:
                binary = dlg.selected_binary()
                self._store_tag_map()
                self.loader.save(fn, fields=fields, binary=binary)
                written = ", ".join(fields) if fields else "no fields"
                self.statusBar().showMessage(
                    f"Saved to {fn} ({'binary' if binary else 'ASCII'}) "
                    f"— wrote {written}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Save failed", str(exc))
            return
        self._clear_dirty()

    def _seeds_for_key(self, type_id: str) -> "Optional[dict]":
        """Seeds of the *type_id* set as ``{name: xyz}`` when any is placed, else None.

        A set may leave out seeds its atrium does without (the CS, the RAA),
        so a partial set is still worth keeping."""
        sel = self._selectors.get(type_id)
        if sel is not None and sel.seeds:
            return {name: s.xyz for name, s in sel.seeds.items()}
        return None

    def _collect_point_sets(self) -> "dict":
        """Every complete point set, keyed by the profile's ``export_key``.

        Only sets that exist and are complete, and only from profiles that
        persist at all: a bundle that carried an empty key would claim the
        mesh has a set it does not, and the next reader would act on it.
        That is what keeps atrial keys off a ventricular mesh and the other
        way round — nothing declares which anatomy a file is, so what is
        absent has to mean absent.

        Shared by the pickle-bundle save and the EAM binary export, so both
        carry the same sets the same way.
        """
        out = {}
        for profile in SEED_PROFILE_ORDER:
            if not profile.persists:
                continue
            points = self._seeds_for_key(profile.type_id)
            if points:
                out[profile.export_key] = points
        return out

    def _save_bundle(self, fn: str, fields: "list[str]") -> None:
        """Write the pickle bundle: surface (chosen point fields), seeds,
        electrodes, elemTag and the other chosen cell fields (tissueTag, …),
        so the mesh reloads with all of them."""
        keep = set(fields)
        surface = self.loader.mesh.copy(deep=True)
        # polydata_to_carto_dict turns every 1-D point field into a colour
        # column, so honour the field selection by dropping the rest first.
        for name in list(surface.point_data.keys()):
            if name not in keep:
                surface.point_data.remove(name)

        point_sets = self._collect_point_sets()

        electrodes = self._eam_data.electrodes if self._eam_data else None
        egm = self._eam_data.egm if self._eam_data else None
        export_binary(
            fn, surface,
            electrodes=electrodes,
            electrode_points=self._eam_electrode_points,
            egm=egm,
            point_sets=point_sets,
            include_elem_tag=("elemTag" in keep),
            tag_map=self._tag_map,
            cell_fields={name: np.asarray(surface.cell_data[name])
                         for name in keep
                         if name in surface.cell_data and name != "elemTag"
                         and name not in INTERNAL_ARRAYS},
        )
        parts = [f"{len(points)} {key}" for key, points in point_sets.items()]
        if electrodes is not None:
            parts.append("electrodes")
        extra = f" (+ {', '.join(parts)})" if parts else ""
        self.statusBar().showMessage(f"Saved bundle to {fn}{extra}")

    # ==================================================================
    # EAM actions
    # ==================================================================
    def _action_load_eam(self) -> None:
        """Pick an EAM source, resolve the map name, and load the mapping.

        * ``Carto-Study``    — the picked study XML feeds
          ``extract_map_list_names``; the user then chooses one mapping from a
          radio-button pop-up.
        * ``Carto-mappings`` — the map name is the picked ``.mesh`` file's stem.
        """
        dlg = EAMLoadDialog(start_dir=str(self.recent_folder), parent=self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        path = dlg.selected_path()
        if not path:
            return
        self._eam_selected_file = path
        self._eam_directory = str(Path(path).parent)
        self._eam_format = dlg.selected_format()
        load_egm = dlg.load_electrograms()
        self.recent_folder = Path(self._eam_directory)

        if self._eam_format == FORMAT_CARTO_STUDY:
            try:
                map_names = extract_map_list_names(path)
            except Exception as exc:
                QtWidgets.QMessageBox.critical(
                    self, "EAM", f"Could not read the study file:\n{exc}")
                return
            if not map_names:
                QtWidgets.QMessageBox.warning(
                    self, "EAM", "This study lists no mappings.")
                return
            sel = MappingSelectDialog(map_names, parent=self)
            if sel.exec_() != QtWidgets.QDialog.Accepted:
                return
            map_name = sel.selected_mapping()
        elif self._eam_format == FORMAT_CARTO_MAPPINGS:
            map_name = Path(path).stem
        elif self._eam_format == FORMAT_OPENEP:
            self._load_openep_case(path, load_egm=load_egm)
            return
        else:
            QtWidgets.QMessageBox.information(
                self, "EAM",
                "Importing is supported for the Carto-Study, Carto-mappings "
                "and OpenEP formats. Pick one of those to import a mapping.")
            return

        if not map_name:
            QtWidgets.QMessageBox.warning(self, "EAM", "No mapping selected.")
            return
        self._load_eam_mapping(self._eam_directory, map_name, load_egm=load_egm)

    def _load_eam_mapping(self, directory: str, map_name: str,
                          load_egm: bool = False) -> None:
        """Read ``<map_name>.mesh`` + electrodes and adopt them as the working
        mesh, then show the EAM panel and render the first field + electrodes.

        With *load_egm*, the electrograms follow (see
        :meth:`_load_eam_electrograms`); the map stays loaded whatever
        happens to them."""
        self.statusBar().showMessage(f"Loading EAM mapping '{map_name}'…")
        QtWidgets.QApplication.processEvents()
        try:
            eam = load_carto_mapping(directory, map_name)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, "EAM load failed",
                f"Could not load mapping '{map_name}':\n{exc}")
            self.statusBar().showMessage("EAM load failed.")
            return
        self._adopt_eam(eam)
        if load_egm:
            self._load_eam_electrograms(directory, map_name)

    def _load_openep_case(self, path: str, load_egm: bool = False) -> None:
        """Read an OpenEP ``.mat`` case and adopt it like a Carto mapping.

        Its electrograms are in the same file, so *load_egm* only decides
        whether they are kept; there is no channel choice to make."""
        name = Path(path).stem
        self.statusBar().showMessage(f"Importing OpenEP case '{name}'…")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        QtWidgets.QApplication.processEvents()
        try:
            eam = load_openep_case(path, with_egm=load_egm)
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(
                self, "EAM load failed",
                f"Could not import OpenEP case '{name}':\n{exc}")
            self.statusBar().showMessage("EAM load failed.")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._adopt_eam(eam)
        if eam.egm is not None:
            self._on_egm_available()
            if eam.egm["warnings"]:
                QtWidgets.QMessageBox.information(
                    self, "Electrograms",
                    "Electrograms loaded, with these notes:\n\n• "
                    + "\n• ".join(eam.egm["warnings"]))

    def _adopt_eam(self, eam: EAMData) -> None:
        """Make *eam* the working mesh, show the EAM panel and render the
        first field + electrodes. Shared by every EAM import format."""
        map_name = eam.map_name
        mesh = eam.mesh
        self._eam_data = eam
        self._eam_electrode_points = eam.electrode_points
        self.vis_widget.set_electrodes_available(
            self._eam_electrode_points is not None
            and len(self._eam_electrode_points) > 0)

        # Adopt as the working mesh and (re)build the mesh-side tools.
        self.loader.set_surface(mesh)
        self.loader.path = None
        # An EAM comes from a study folder, not one file: the map is what
        # was chosen, so the map is what the title names.
        self.setWindowTitle(window_title(map_name))
        self.tagger = RegionTagger(mesh)
        self.clipper = ClippingTool(
            mesh_getter=lambda: self.loader.mesh,
            mesh_setter=self._replace_mesh,
            plotter=self.plotter,
            on_status=self.statusBar().showMessage,
        )
        self.clipper.on_pose_changed = self._on_clip_pose_changed
        self.editor = self._new_manual_editor(self.loader.mesh)
        self.manual_widget.set_active(True)
        self.manual_widget.set_undo_enabled(False)
        self._sync_clipping_gate()
        self._sync_seed_panel()
        self._sync_profile_panels()
        if self._current_profile().count:
            self.seed_widget.set_prompt(
                "EAM mapping loaded. Click 'Start seed selection'.")
        self.act_save.setEnabled(True)
        self.act_seg_from_mesh.setEnabled(True)
        self.mesh_info.update_info(mesh, volume=self.loader.grid)

        # EAM display panel: populate fields and reveal it.
        self._populate_fields()
        if eam.field_names:
            self.vis_widget.select_field(eam.field_names[0])
        self._set_section_visible("visualisation", True)
        self.act_eam_export.setEnabled(True)
        self._sync_close_action()

        # Render coloured by the first field, with electrode spheres.
        self._reset_view()
        self._render_field()
        self._focus_3d()
        self.plotter.reset_camera()
        self.plotter.render()
        self.statusBar().showMessage(
            f"Loaded EAM mapping '{map_name}': {mesh.n_points} points, "
            f"{len(self._eam_electrode_points)} electrodes.")

    def _load_eam_electrograms(self, directory: str, map_name: str) -> None:
        """Scan the map's point files, let the user pick channels and the
        mapping catheter, then read the electrograms into ``_eam_data.egm``.

        Every failure leaves the map loaded without electrograms and says so.
        """
        def progress(done: int, total: int, what: str) -> None:
            self.statusBar().showMessage(f"{what}… {done}/{total}")
            QtWidgets.QApplication.processEvents()

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            scan = scan_carto_egm(directory, map_name, progress=progress)
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(
                self, "Electrograms",
                f"The map is loaded, but its electrograms could not be read:\n{exc}")
            self.statusBar().showMessage("Loaded without electrograms.")
            return
        QtWidgets.QApplication.restoreOverrideCursor()

        dlg = EGMChannelDialog(scan, parent=self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            self.statusBar().showMessage("Loaded without electrograms.")
            return

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            egm = load_carto_egm(scan, dlg.selected_extra_channels(),
                                 connector=dlg.selected_connector(),
                                 progress=progress)
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(
                self, "Electrograms",
                f"The map is loaded, but its electrograms could not be read:\n{exc}")
            self.statusBar().showMessage("Loaded without electrograms.")
            return
        QtWidgets.QApplication.restoreOverrideCursor()

        self._eam_data.egm = egm
        self._on_egm_available()
        n_place, n_ch, _ = egm["traces"].shape
        self.statusBar().showMessage(
            f"Electrograms: {n_place} catheter placements, {n_ch} channels.")
        if egm["warnings"]:
            QtWidgets.QMessageBox.information(
                self, "Electrograms",
                "Electrograms loaded, with these notes:\n\n• "
                + "\n• ".join(egm["warnings"]))

    # ==================================================================
    # Electrogram view
    # ==================================================================
    def _egm(self) -> Optional[dict]:
        return self._eam_data.egm if self._eam_data is not None else None

    def _sync_egm_action(self) -> None:
        """Electrograms can be shown from the 3D views, once there are some."""
        self.act_egm_view.setEnabled(
            self._egm() is not None and self._view.name in ("general", "egm"))

    def _on_egm_available(self) -> None:
        """A map with electrograms is now loaded: hand them to the panel."""
        egm = self._egm()
        if egm is None:
            return
        self._egm_sel = None
        lat = None
        rec = self._eam_data.electrodes
        if rec is not None:
            data = np.asarray(rec.get("data"), dtype=float)
            names = list(rec.get("Names", []))
            if data.ndim == 2 and "LAT" in names:
                lat = data[:, names.index("LAT")]
        self.egm_panel.set_egm(egm, lat)
        self._sync_egm_action()

    def _sync_side_panel(self) -> None:
        """Show the side panel the current view names, at a sensible width.

        Hiding it remembers its width, so it comes back as the user left it.
        """
        sizes = self._splitter.sizes()
        want = self._view.side_panel == "egm"
        if not want:
            if self.egm_panel.isVisible() and len(sizes) > 2 and sizes[2] > 0:
                self._egm_panel_width = sizes[2]
            self.egm_panel.hide()
            return
        self.egm_panel.show()
        total = sum(sizes)
        ctrl = sizes[0] if self._side_scroll.isVisible() else 0
        width = self._egm_panel_width or max(420, int(0.45 * (total - ctrl)))
        width = min(width, max(total - ctrl - 300, 320))
        self._splitter.setSizes([ctrl, max(total - ctrl - width, 300), width])

    def _set_control_panel_visible(self, on: bool) -> None:
        """Visualise → Control panel: hide or show the whole left panel."""
        sizes = self._splitter.sizes()
        if not on:
            if self._side_scroll.isVisible() and sizes[0] > 0:
                self._control_width = sizes[0]
            self._side_scroll.hide()
            return
        self._side_scroll.show()
        width = self._control_width or self._side_width
        sizes = self._splitter.sizes()
        sizes[1] = max(sizes[1] - max(width - sizes[0], 0), 300)
        sizes[0] = width
        self._splitter.setSizes(sizes)

    def _set_egm_view(self, on: bool) -> None:
        """Visualise → Electrograms: switch between the general and egm views.

        Both views use the same plotter, so this swaps the side panel only:
        the camera, the field and the electrodes stay as they are.
        """
        target = VIEWS["egm" if on else "general"]
        if self._view.name == target.name:
            return
        if not self._view.same_plotter(target):
            # Only reachable from a view with another layout (segmentation),
            # where the action is disabled; refuse rather than half-switch.
            self.act_egm_view.blockSignals(True)
            self.act_egm_view.setChecked(self._view.name == "egm")
            self.act_egm_view.blockSignals(False)
            return
        if not on:
            self._stop_egm_picking()
        # The second write site of _view (after _build_plotter): legitimate
        # only because the plotter is unchanged.
        self._view = target
        self._sync_side_panel()
        self._draw_egm_selection()
        if self.plotter is not None:
            self.plotter.render()
        if on and self._egm_sel is None:
            self.statusBar().showMessage(
                "Electrograms: press 'Pick electrode', then click near an electrode.")

    def _on_egm_pick_toggled(self, on: bool) -> None:
        if not on:
            self._stop_egm_picking()
            return
        if self.plotter is None or self._egm() is None:
            self.egm_panel.set_pick_checked(False)
            return
        self._focus_3d()
        self._take_picker("egm")
        try:
            self.plotter.enable_point_picking(
                callback=self._on_egm_pick, picker="hardware",
                use_picker=True, show_message=False, show_point=False,
                pickable_window=False, left_clicking=True)
        except Exception as exc:
            self.egm_panel.set_pick_checked(False)
            QtWidgets.QMessageBox.warning(
                self, "Electrograms", f"Could not start picking:\n{exc}")
            return
        self._egm_picking = True
        self.statusBar().showMessage(
            "Click near an electrode; its placement's electrograms are shown.")

    def _stop_egm_picking(self) -> None:
        if self._egm_picking:
            self._egm_picking = False
            try:
                self.plotter.disable_picking()
            except Exception:
                pass
        self.egm_panel.set_pick_checked(False)

    def _on_egm_pick(self, point, *_args, **_kwargs) -> None:
        egm = self._egm()
        if egm is None or point is None:
            return
        target = nearest_bipole(
            egm, np.asarray(point, dtype=float), car_points=self._eam_electrode_points,
            placement=self._egm_sel[0] if self._egm_sel else None)
        if target is not None:
            self._egm_select(*target)

    def _on_egm_direction_toggled(self, _on: bool) -> None:
        """Show bipole (EGM panel): draw or drop the direction arrow."""
        self._draw_egm_selection()
        if self.plotter is not None:
            self.plotter.render()

    def _on_egm_bipole_clicked(self, bipole: int) -> None:
        """A trace group was clicked in the panel: select that bipole."""
        if self._egm_sel is not None:
            self._egm_select(self._egm_sel[0], bipole)

    def _egm_select(self, placement: int, bipole: int) -> None:
        self._egm_sel = (int(placement), int(bipole))
        self.egm_panel.show_bipole(*self._egm_sel)
        self._draw_egm_selection()
        if self.plotter is not None:
            self.plotter.render()

    def _draw_egm_selection(self) -> None:
        """Draw the selected placement's bipoles: blue (point) / red (not),
        the picked one larger with an arrow along its direction.

        Only the current placement is drawn; another placement replaces it.
        """
        if self.plotter is None:
            return
        for actor in self._egm_actors:
            try:
                self.plotter.remove_actor(actor, reset_camera=False)
            except Exception:
                pass
        self._egm_actors = []
        egm = self._egm()
        if (egm is None or self._egm_sel is None or self._view.name != "egm"
                or self.loader.mesh is None):
            return
        self._focus_3d()
        ip, sel = self._egm_sel
        first, second, has_point = placement_bipoles(egm, ip)
        anchors = placement_anchors(egm, ip)
        b = self.loader.mesh.bounds
        diag = float(np.linalg.norm([b[1]-b[0], b[3]-b[2], b[5]-b[4]]))
        r = max(EAM_ELECTRODE_RADIUS_FRAC * diag, 1e-6)
        known = np.isfinite(anchors).all(axis=1)

        def outlined(mesh, color):
            self._egm_actors.append(self.plotter.add_mesh(
                mesh, color=color, pickable=False, reset_camera=False))
            self._egm_actors.append(self.plotter.add_silhouette(
                mesh, color="black", line_width=EGM_OUTLINE_PX))

        def spheres(mask, radius, color):
            idx = np.nonzero(mask)[0]
            if len(idx):
                outlined(pv.PolyData(anchors[idx]).glyph(
                    geom=pv.Sphere(radius=radius), scale=False, orient=False), color)

        others = known.copy()
        if 0 <= sel < len(others):
            others[sel] = False
        spheres(others & has_point, EGM_SPHERE_SCALE * r, EGM_POINT_COLOR)
        spheres(others & ~has_point, EGM_SPHERE_SCALE * r, EGM_NOPOINT_COLOR)
        if 0 <= sel < len(known) and known[sel]:
            picked = np.zeros(len(known), dtype=bool)
            picked[sel] = True
            spheres(picked, EGM_PICKED_SCALE * r,
                    EGM_POINT_COLOR if has_point[sel] else EGM_NOPOINT_COLOR)
            d = second[sel] - first[sel]
            n = float(np.linalg.norm(d))
            if self.egm_panel.show_direction() and np.isfinite(n) and n > 0:
                # Always electrode 1 -> 2: out of a sphere on electrode 1, or
                # ending on the surface of a sphere on electrode 2 (the point
                # sits there), so the tip is not hidden inside it.
                length = EGM_ARROW_SCALE * EGM_PICKED_SCALE * r
                on_second = not np.array_equal(anchors[sel], first[sel])
                back = length + EGM_PICKED_SCALE * r
                start = anchors[sel] - d / n * back if on_second else anchors[sel]
                outlined(pv.Arrow(start=start, direction=d / n, scale=length), "white")

    def _clear_scalar_bars(self) -> None:
        """Drop every scalar bar on the plotter.

        The mesh is always the single 'atrium' actor, so at most one bar is
        ever meant to be on screen. Bars are keyed by title, so without this
        each new title (another EAM field, or Regions) stacks a further bar.

        An interactive bar is two props: the actor pyvista tracks by title,
        and the widget's representation, which is what actually draws it.
        Taking the mesh actor away makes pyvista forget the bar its mapper
        fed — it drops the actor and the title, and leaves the representation
        on screen with nothing left that names it. So the widgets are
        disabled from their own dict rather than through the titles pyvista
        still admits to; going by title alone leaves the old bar painted
        beside the new one.
        """
        widgets = getattr(self.plotter.scalar_bars, "_scalar_bar_widgets", {})
        for widget in list(widgets.values()):
            try:
                widget.SetEnabled(0)
            except Exception:
                pass
        for title in list(self.plotter.scalar_bars.keys()):
            try:
                self.plotter.remove_scalar_bar(title, render=False)
            except Exception:
                pass
        widgets.clear()

    def _eam_bar_widget(self, title: Optional[str]):
        """The interactive widget behind a scalar bar, or None.

        pyvista keeps these in a private dict on the ScalarBars collection;
        there is no public accessor.
        """
        if title is None:
            return None
        widgets = getattr(self.plotter.scalar_bars, "_scalar_bar_widgets", {})
        return widgets.get(title)

    def _remember_eam_bar_geom(self) -> None:
        """Note where the user dragged/resized the EAM bar, so the next render
        restores it instead of snapping back to the default corner."""
        widget = self._eam_bar_widget(self._eam_bar_title)
        if widget is None:
            return
        try:
            rep = widget.GetRepresentation()
            self._eam_bar_geom = (tuple(rep.GetPosition()),
                                  tuple(rep.GetPosition2()))
        except Exception:
            pass

    def _eam_bar_default_geom(self):
        """Where a fresh EAM bar goes: horizontal, EAM_BAR_ASPECT:1 on screen.

        VTK sizes the bar in viewport fractions, so the height fraction that
        reads as 20:1 depends on the window's aspect. A 2x2 segmentation grid
        halves both sides and so leaves the ratio — and this formula — intact.
        """
        try:
            win_w, win_h = (float(v) for v in self.plotter.window_size)
        except Exception:
            win_w = win_h = 0.0
        if win_w <= 0.0 or win_h <= 0.0:
            win_w = win_h = 1.0
        height = EAM_BAR_WIDTH * (win_w / win_h) / EAM_BAR_ASPECT
        return (EAM_BAR_POS_X, EAM_BAR_POS_Y), (EAM_BAR_WIDTH, height)

    def _enable_bar_interaction(self, title: str, geometry=None) -> None:
        """Let the mouse move and freely resize an interactive scalar bar.

        The widget's representation is what interaction drives, and it starts
        out disagreeing with the actor pyvista placed — until
        ``BuildRepresentation`` copies the representation onto the actor,
        resize drags are swallowed. ``geometry`` (``(px, py), (w, h)``) sets
        the representation explicitly; without it the representation adopts
        the actor's current position, so the bar does not jump. Orientation
        is left to the representation's AutoOrient, which follows the bar's
        aspect — so a bar dragged tall turns vertical.
        """
        widget = self._eam_bar_widget(title)
        if widget is None:      # non-interactive bar: add_mesh's size stands
            return
        try:
            widget.SetResizable(True)
            widget.SetRepositionable(True)
            rep = widget.GetRepresentation()
            rep.ProportionalResizeOff()    # width and height move independently
            rep.SetShowBorderToActive()    # handles appear on hover, to grab
            if geometry is None:
                actor = self.plotter.scalar_bars[title]
                rep.SetPosition(actor.GetPosition())
                rep.SetPosition2(actor.GetPosition2())
            else:
                (px, py), (w, h) = geometry
                rep.SetPosition(px, py)
                rep.SetPosition2(w, h)
            rep.BuildRepresentation()
        except Exception:
            pass

    def _place_eam_scalar_bar(self, title: str) -> None:
        """Give the field's scalar bar our geometry and mouse interaction.

        The geometry passed to ``add_mesh`` is ignored once the widget's
        representation takes over, so it is set on the representation —
        the user's dragged position when there is one, the default corner
        otherwise.
        """
        self._eam_bar_title = title
        try:
            # pyvista draws an 'above'/'below' swatch whenever the lookup table
            # carries an out-of-range colour, and offers no kwarg to stop it —
            # the swatch would show even where no data is out of range.
            bar = self.plotter.scalar_bars[title]
            bar.DrawAboveRangeSwatchOff()
            bar.DrawBelowRangeSwatchOff()
        except Exception:
            pass
        self._enable_bar_interaction(
            title, geometry=self._eam_bar_geom or self._eam_bar_default_geom())

    def _populate_fields(self, keep_selection: bool = False) -> None:
        """Offer every field the current mesh carries, point and cell alike."""
        mesh = self.loader.mesh
        if mesh is None:
            return
        previous = self.vis_widget.current_field() if keep_selection else None

        def offered(attr):
            # Scalars only. A vector — a per-element fibre direction, say —
            # is a field of the mesh and is saved like any other, but there
            # is no one number per cell to put on a colour ramp, so it is
            # not something to colour by.
            return [k for k in attr.keys()
                    if k not in INTERNAL_ARRAYS
                    and k not in HIDDEN_COLOUR_FIELDS
                    and np.asarray(attr[k]).ndim == 1]

        self.vis_widget.set_fields(
            point_fields=offered(mesh.point_data),
            cell_fields=offered(mesh.cell_data),
            categorical=CATEGORICAL_FIELDS,
        )
        # Start on the mesh's own labelling when it has one. Otherwise the
        # panel names whichever field sorts first while the view draws the
        # regions, and the two disagree from the moment the mesh opens.
        if previous is None:
            previous = "elemTag" if "elemTag" in mesh.cell_data else None
        if previous is not None:
            self.vis_widget.select_field(previous)
        # A mesh arriving or changing is what makes a field to read a
        # tissue property from appear or disappear.
        self._sync_menu_actions()
        self.vis_widget.set_fibre_directions(self._fibre_fields())
        self._render_fibres()

    def _render_field(self, *_args) -> None:
        """Draw whichever field the visualisation widget has selected.

        Label fields go through the region path — discrete colours and names —
        because a continuous ramp over labels says nothing. Everything else is
        a measurement and gets the colour map.
        """
        if self.loader.mesh is None:
            return
        if self.vis_widget.current_field() is None:
            self._render_mesh()
            return
        if self.vis_widget.is_categorical():
            self._render_mesh(self.vis_widget.current_field())
        else:
            self._render_scalar_field()
        self._apply_fibre_see_through()

    def _render_scalar_field(self, *_args) -> None:
        """Colour the working mesh by the selected measured field and (re)draw
        the EAM electrodes. Falls back to a plain surface when the field is
        absent or all no-data.

        Works for a field on either association: point values are interpolated
        across each triangle by the mapper, cell values are flat over it.

        The range is the field's own when *auto* is ticked, otherwise the
        widget's; values outside a manual range are flagged brown (below) and
        magenta (above).
        """
        mesh = self.loader.mesh
        if mesh is None:
            return
        self._focus_3d()
        # Bars first: removing the mesh actor makes pyvista forget the bar it
        # fed, and a forgotten bar can no longer be cleared by title.
        self._remember_eam_bar_geom()
        self._clear_scalar_bars()
        try:
            self.plotter.remove_actor("atrium", reset_camera=False)
        except Exception:
            pass
        self._mesh_actor = None

        field = self.vis_widget.current_field()
        arr = None
        if field and field in mesh.point_data:
            arr = np.asarray(mesh.point_data[field], dtype=float)
        elif field and field in mesh.cell_data:
            arr = np.asarray(mesh.cell_data[field], dtype=float)
        if arr is not None and np.isfinite(arr).any():
            finite = arr[np.isfinite(arr)]
            if self.vis_widget.is_auto():
                lo, hi = float(finite.min()), float(finite.max())
                self.vis_widget.set_range_display(lo, hi)
            else:
                lo, hi = self.vis_widget.clim()
            if hi <= lo:   # constant field, or min/max typed the wrong way round
                lo, hi = min(lo, hi) - 0.5, max(lo, hi) + 0.5
            n_bands = self.vis_widget.n_isolines()
            # The bar spans the data as well as the chosen range, so data left
            # outside the range stays visible on it as a flat brown/magenta run.
            bar_lo = min(lo, float(finite.min()))
            bar_hi = max(hi, float(finite.max()))
            lut = _eam_lookup_table(self.vis_widget.current_cmap(),
                                    lo, hi, bar_lo, bar_hi, n_bands)
            # Interactive scalar bars are unsupported on multi-renderer
            # plotters — disable them on any multi-view layout.
            interactive = not self._view.is_multiview
            (px, py), (bw, bh) = self._eam_bar_geom or self._eam_bar_default_geom()
            self._mesh_actor = self.plotter.add_mesh(
                mesh, scalars=field, cmap=lut, clim=(bar_lo, bar_hi),
                nan_color="lightgrey", show_edges=False, name="atrium",
                reset_camera=False,
                scalar_bar_args={
                    "title": str(field),
                    "n_labels": 3,        # min, mid, max
                    # n_colors is left out on purpose: the bar then takes the
                    # table's own entry count, so the brown/magenta runs land
                    # on the boundaries rather than being resampled across them.
                    # 'vertical' must be explicit: pyvista only sets it from a
                    # vertical theme, and its None branches misplace the bar.
                    "vertical": False,
                    "width": bw,
                    "height": bh,
                    "position_x": px,
                    "position_y": py,
                    # The theme's font is black and the 3D view is black.
                    "color": "white",
                    "interactive": interactive,
                },
            )
            self._place_eam_scalar_bar(str(field))
        else:
            self._mesh_actor = self.plotter.add_mesh(
                mesh, color="lightgrey", show_edges=False, name="atrium",
                reset_camera=False,
            )
        self._draw_electrodes()
        self.plotter.render()

    def _draw_electrodes(self) -> None:
        """(Re)draw the EAM electrode positions as Gaussian points.

        Also redraws the electrogram view's picked placement, so a field
        change, which rebuilds the scene, keeps it.

        ``points_gaussian`` is pyvista's equivalent of ParaView's Point
        Gaussian representation; spheres are its sphere shader preset. The
        default gaussian-blur preset washes the electrodes out against the
        surface, leaving them visible only where they overhang the background.
        """
        self._apply_surface_opacity()
        self._draw_egm_selection()
        try:
            self.plotter.remove_actor("eam_electrodes", reset_camera=False)
        except Exception:
            pass
        self._eam_electrode_actor = None
        pts = self._eam_electrode_points
        if pts is None or len(pts) == 0 or self.loader.mesh is None:
            return
        if not self.vis_widget.show_electrodes():
            return   # the actor is already removed above; stay hidden
        self._focus_3d()
        b = self.loader.mesh.bounds
        diag = float(np.linalg.norm([b[1]-b[0], b[3]-b[2], b[5]-b[4]]))
        radius = max(EAM_ELECTRODE_RADIUS_FRAC * diag, 1e-6)
        cloud = pv.PolyData(np.asarray(pts, dtype=float))
        # The Gaussian mapper scales by point_size * dataset.length / 1300;
        # invert that so the blobs keep a fixed size in world units.
        length = float(cloud.length) or 1.0
        point_size = radius * 1300.0 / length
        self._eam_electrode_actor = self.plotter.add_mesh(
            cloud, style="points_gaussian", color=EAM_ELECTRODE_COLOR,
            point_size=point_size, emissive=False,
            render_points_as_spheres=True, name="eam_electrodes",
            reset_camera=False, pickable=False,
        )

    def _apply_surface_opacity(self) -> None:
        """Make the surface see-through by the Visualisation panel's Opacity,
        so electrodes inside the chamber show; capped at
        ``FIBRE_SURFACE_OPACITY`` while fibres are shown.

        Depth peeling is what sorts translucent layers correctly; it costs
        frame time, so it is on only while the surface is translucent.
        """
        if self.plotter is None or self._mesh_actor is None:
            return
        alpha = self.vis_widget.surface_opacity()
        # Depth peeling only when the slider asks for see-through. The fibre
        # fade alone does without it: the fibres are opaque, so one
        # translucent layer over them blends correctly, and on some displays
        # peeling inside the Qt view drops the translucent surface entirely.
        peel = alpha < 1.0
        # Shown fibres need the wall faded at least this much; a lower slider
        # setting still wins.
        if self.loader.kind == VOLUME and self.vis_widget.show_fibres():
            alpha = min(alpha, FIBRE_SURFACE_OPACITY)
        try:
            self._mesh_actor.prop.opacity = alpha
            if peel:
                self.plotter.enable_depth_peeling()
            else:
                self.plotter.disable_depth_peeling()
        except Exception:
            pass

    def _on_surface_opacity_changed(self, _alpha: float) -> None:
        self._apply_surface_opacity()
        if self.plotter is not None:
            self.plotter.render()

    def _on_electrodes_toggled(self, _on: bool) -> None:
        """Show/hide the electrode actor without re-rendering the field.

        A direct redraw works in every view — the actor otherwise lingers
        across the region view, which never calls _draw_electrodes."""
        self._draw_electrodes()
        self.plotter.render()

    # ==================================================================
    # Seed actions
    # ==================================================================
    def _current_profile(self) -> SeedProfile:
        return SEED_PROFILES[self._seed_type]

    @staticmethod
    def _label_entries(profile: SeedProfile) -> "list[tuple[int, str]]":
        """``(value, name)`` pairs for *profile*'s manual-correction labels."""
        return [(int(lbl), _label_name(int(lbl)))
                for lbl in profile.label_values]

    def _volume_mode(self) -> bool:
        """Whether the working mesh is a tetrahedral volume.

        Tagging, manual correction and clipping all act on a surface: they
        pick triangles, walk geodesics and cut cuffs. A volume's boundary
        is a view of it, so labelling that boundary would edit a copy the
        volume never sees. They stay off until there is a volumetric
        answer to what each of them means.
        """
        return self.loader is not None and self.loader.kind == VOLUME

    #: Why the surface panels are switched off on a volume.
    VOLUME_NOTE = ("This is a volumetric mesh. These tools act on a "
                   "surface, so they are unavailable here.")

    def _sync_profile_panels(self) -> None:
        """Point Tagging, Manual correction and Clipping at the active type.

        One dropdown decides the anatomy, and the three panels that act on
        a tagging follow it: each is handed what this seed type defines and
        switches itself off when that is nothing. Called on every seed-type
        change and once at start-up, so the panels can never be describing
        a set other than the one the seed panel shows.

        A volume overrides all three. It is a second, independent gate:
        the seed type says what the anatomy offers, the mesh kind says
        whether these tools apply at all.
        """
        profile = self._current_profile()
        volume = self._volume_mode()
        reason = self.VOLUME_NOTE if volume else ""

        # One post-processing panel or the other, never both.
        self.postproc.setVisible(not volume)
        self.volume_postproc.setVisible(volume)
        self.tagging_widget.set_profile(
            profile, reason=reason, enabled=not volume)
        self.manual_widget.set_label_entries(
            [] if volume else self._label_entries(profile),
            follows=profile.label, reason=reason)
        self.clipping_widget.set_regions(
            [] if volume else list(profile.clip_regions),
            follows=profile.label, reason=reason)

        # A set already complete keeps tagging live across the switch; one
        # that is not (or a type that does not tag at all) must not.
        self.tagging_widget.set_seeds_complete(
            bool(not volume and self._tag_ready()))

        # The editor takes its label from the panel, so a switch that
        # changed the offered set must reach it too, or the next pick is
        # tagged with a label this seed type does not have.
        if self.editor is not None:
            label = self.manual_widget.current_label()
            if label is not None:
                self.editor.set_active_label(int(label))

    def _new_selector(self, profile: SeedProfile) -> SeedSelector:
        """Build a selector for *profile*, routing its callbacks with the
        profile bound so a background (non-active) set does not touch the
        active set's panel."""
        return SeedSelector(
            mesh=self.loader.mesh,
            plotter=self.plotter,
            on_progress=(lambda n, d, t, p=profile:
                         self._on_seed_progress(p, n, d, t)),
            on_complete=lambda s, p=profile: self._on_seeds_complete(p, s),
            profile=profile,
        )

    def _action_seed_type_changed(self, type_id: str) -> None:
        """Switch the active seed set: hide the old one's markers, show the
        new one's, and sync the panel to whatever that set already holds."""
        if type_id not in SEED_PROFILES or type_id == self._seed_type:
            return
        if self.selector is not None:
            self.selector.hide()
        self._seed_type = type_id
        self.selector = self._selectors.get(type_id)
        if self.selector is not None:
            self.selector.show()
            # Resume picking on a set that was left unfinished, so switching
            # back to it continues rather than stranding the placed points.
            if not self.selector.is_complete and self.loader.mesh is not None:
                self._take_picker("seeds")
                self.selector.resume()
        self._sync_seed_panel()
        self._sync_profile_panels()

    def _sync_seed_panel(self) -> None:
        """Reflect the active set's state on the seed panel (progress,
        prompt, button enablement). Called after a type switch."""
        profile = self._current_profile()
        sel = self.selector
        mesh_ready = self.loader.mesh is not None
        done = len(sel.seeds) if sel is not None else 0
        total = profile.count
        self._sync_guess()

        # A volume has no surface to pick on that means anything: its
        # boundary is a derived view, and a seed placed there would name a
        # vertex of a mesh that is rebuilt every time the volume changes.
        if self._volume_mode():
            self.seed_widget.set_progress("No seeds on a volume")
            for setter in (self.seed_widget.set_select_enabled,
                           self.seed_widget.set_start_enabled,
                           self.seed_widget.set_undo_enabled,
                           self.seed_widget.set_reset_enabled,
                           self.seed_widget.set_save_enabled,
                           self.seed_widget.set_load_enabled):
                setter(False)
            self.seed_widget.set_prompt(
                "This is a <b>volumetric mesh</b>. Seed selection acts on a "
                "surface, so it is unavailable here.")
            return

        # A seed type with no points defined is a signpost: it says what the
        # mesh is and has nothing to pick, undo, reset, save or load. Every
        # button has to be told, because an empty order reads as *complete*
        # to the state machine — all() over nothing is True — and Save would
        # otherwise offer to write a set with no points in it.
        if total == 0:
            self.seed_widget.set_progress("No seeds for this type")
            for setter in (self.seed_widget.set_select_enabled,
                           self.seed_widget.set_start_enabled,
                           self.seed_widget.set_undo_enabled,
                           self.seed_widget.set_reset_enabled,
                           self.seed_widget.set_save_enabled,
                           self.seed_widget.set_load_enabled):
                setter(False)
            self.seed_widget.set_prompt(
                f"<b>{profile.label}</b> has no seeds defined yet. It selects "
                f"the anatomy; the panels below follow it.")
            return

        self.seed_widget.set_progress(f"Seeds: {done} / {total}")
        self.seed_widget.set_select_enabled(mesh_ready)
        self.seed_widget.set_selected(self._ticks(profile), profile.order)
        self.seed_widget.set_start_enabled(mesh_ready)
        self.seed_widget.set_load_enabled(mesh_ready)
        self.seed_widget.set_undo_enabled(mesh_ready and done > 0)
        self.seed_widget.set_save_enabled(done > 0)
        self.seed_widget.set_reset_enabled(mesh_ready and sel is not None)
        if sel is not None and sel.is_active and not sel.selection_done:
            self._set_seed_prompt(profile, sel.next_name(), done, total)
        elif sel is not None:
            self.seed_widget.set_prompt(self._seed_summary(profile, sel))
        elif mesh_ready:
            self.seed_widget.set_prompt("Click 'Start seed selection'.")
        else:
            self.seed_widget.set_prompt("Load a mesh to begin.")

    def _set_seed_prompt(self, profile: SeedProfile, next_name: Optional[str],
                         done: int, total: int) -> None:
        if done < total and next_name:
            color = profile.colors.get(next_name, "#ffffff")
            self.seed_widget.set_prompt(
                f"<span style='color:{color};font-weight:bold'>Next: {next_name}"
                f"</span><br>{profile.prompts[next_name]}"
            )
        else:
            self.seed_widget.set_prompt("All seeds collected.")

    def _action_start_seeds(self) -> None:
        if self.loader.mesh is None or self._current_profile().count == 0:
            return
        if self.selector is not None:
            self.selector.stop()

        profile = self._current_profile()
        self._focus_3d()
        self._take_picker("seeds")

        # A set another tool interrupted carries on where it stopped —
        # ``stop()`` kept its seeds, and losing them to a tool switch the user
        # never asked for would be its own bug. Starting over is what **Reset
        # seeds** is for. Anything else (no set, a finished one, one the user
        # reset) begins from a clean selector, as it always has.
        resumed = self._selectors.get(profile.type_id)
        if (profile.type_id in self._seed_paused
                and resumed is not None and not resumed.selection_done):
            self._seed_paused.discard(profile.type_id)
            self.selector = resumed
            self.selector.resume()
            self._sync_seed_panel()
            done = len(self.selector.seeds)
            self.statusBar().showMessage(
                f"{profile.label} selection resumed — {done} seed(s) kept, "
                f"next is {self.selector.next_name()}.")
            return

        self._seed_paused.discard(profile.type_id)
        ticks = self._ticks(profile)
        if not ticks:
            self.statusBar().showMessage(
                "No seed is ticked: choose some with Select seeds…")
            return
        # All ticked: a fresh set, as it always was. Some: the set in hand
        # keeps its other seeds and only the ticked ones are picked again.
        if resumed is None or ticks == profile.order:
            self.selector = self._new_selector(profile)
            self._selectors[profile.type_id] = self.selector
        else:
            self.selector = resumed
        self.selector.start(ticks)
        self.seed_widget.set_undo_enabled(True)
        if profile.tags:
            self.tagging_widget.set_seeds_complete(False)
        self.statusBar().showMessage(
            f"{profile.label} selection active ({', '.join(ticks)}) — click "
            f"on the mesh.")

    def _action_undo_seed(self) -> None:
        if self.selector is None:
            return
        removed = self.selector.undo_last()
        if removed is not None and not self.selector.is_active:
            self._take_picker("seeds")
            self.selector.resume()
        if self._current_profile().tags:
            self.tagging_widget.set_seeds_complete(self._tag_ready())

    def _action_reset_seeds(self) -> None:
        if self.selector is None:
            return
        profile = self._current_profile()
        # An explicit reset is the user asking to start over — a pause noted
        # earlier must not resurrect the seeds they just discarded.
        self._seed_paused.discard(profile.type_id)
        # Only the ticked seeds go, and picking does not restart: an empty
        # seed is a choice (its region is absent, or a band is kept), and
        # Start is the way to pick it again.
        self.selector.select(self._ticks(profile))
        gone = self.selector.clear_selected()
        self._sync_seed_panel()
        if profile.tags:
            self.tagging_widget.set_seeds_complete(self._tag_ready())
        self.statusBar().showMessage(
            f"Removed {', '.join(gone)}." if gone else "No ticked seed was placed.")

    def _on_seed_progress(self, profile: SeedProfile, next_name: str,
                          done: int, total: int) -> None:
        self._mark_dirty()
        # Only the active set drives the panel; a background load stays quiet.
        if profile.type_id != self._seed_type:
            return
        self.seed_widget.set_progress(f"Seeds: {done} / {total}")
        # A set may leave out the seeds its atrium does without, so any
        # placed seed is worth saving; progress is emitted on every
        # transition, so this tracks undo and reset too.
        self.seed_widget.set_save_enabled(done > 0)
        sel = self._selectors.get(profile.type_id)
        if sel is not None and sel.is_active:
            self._set_seed_prompt(profile, next_name, done, total)
        elif sel is not None:
            self.seed_widget.set_prompt(self._seed_summary(profile, sel))

    def _on_seeds_complete(self, profile: SeedProfile,
                           seeds: Dict[str, Seed]) -> None:
        if profile.tags and profile.type_id == self._seed_type:
            self.tagging_widget.set_seeds_complete(self._tag_ready())
        if profile.type_id == self._seed_type:
            sel = self._selectors.get(profile.type_id)
            if sel is not None:
                self.seed_widget.set_prompt(self._seed_summary(profile, sel))
            msg = ("Seeds collected. Ready to tag." if profile.tags
                   and self._tag_ready()
                   else f"{profile.label}: the ticked seeds are placed.")
            self.statusBar().showMessage(msg)

    def _action_save_seeds(self) -> None:
        if self.selector is None or not self.selector.seeds:
            return
        profile = self._current_profile()
        # Belt and braces against the empty-order case: the panel already
        # disables Save for a signpost type, but is_complete is True for an
        # empty order, so anything that reached here with no points would
        # write a key claiming a set that does not exist.
        if profile.count == 0 or not self.selector.seeds:
            return
        stem = Path(self.loader.path).stem if self.loader.path else "mesh"
        default = str(Path(self.recent_folder)
                      / f"{stem}.{profile.export_key}.json")
        fn, filt = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Save {profile.label}", default,
            "Seeds JSON (*.json);;Surface + seeds pickle (*.pkl)",
        )
        if not fn:
            return
        if not fn.lower().endswith((".json", ".pkl", ".pickle")):
            fn += ".pkl" if "pickle" in filt else ".json"
        self.recent_folder = Path(fn).resolve().parent
        seeds = {name: s.xyz for name, s in self.selector.seeds.items()}
        try:
            save_seeds(fn, seeds, mesh=self.loader.mesh, key=profile.export_key)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Save seeds failed", str(exc))
            return
        self.statusBar().showMessage(f"Saved {len(seeds)} {profile.label} to {fn}")

    def _action_load_seeds(self) -> None:
        if self.loader.mesh is None or self._current_profile().count == 0:
            return
        profile = self._current_profile()
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Load {profile.label}", str(self.recent_folder),
            "Seed files (*.json *.pkl *.pickle);;All files (*)",
        )
        if not fn:
            return
        self.recent_folder = Path(fn).resolve().parent
        try:
            key, positions = load_point_set(fn, profile.read_keys)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Load seeds failed", str(exc))
            return
        self._apply_loaded_seeds(positions, Path(fn).name, profile=profile)
        if key != profile.export_key:
            # Read under an older spelling. Say so rather than converting
            # quietly: the next save writes the current key, and the user
            # should know which file is about to stop matching the old one.
            self.statusBar().showMessage(
                f"Loaded {len(positions)} {profile.label} from "
                f"{Path(fn).name} under the legacy key '{key}' — saving "
                f"writes '{profile.export_key}'.", 15000)

    def _apply_loaded_seeds(self, positions: Dict[str, np.ndarray],
                            source_name: str,
                            profile: Optional[SeedProfile] = None) -> None:
        """Rebuild a seed set from saved coordinates on the live mesh.

        Each coordinate is snapped to the current surface; a validation
        failure stops there, keeps the earlier seeds and resumes picking.
        Shared by the seed panel's Load and the pickle-bundle load. When
        *profile* is not the active set (a bundle carrying the other set),
        the selector is built and its markers placed but it stays in the
        background — the active panel is untouched.
        """
        if profile is None:
            profile = self._current_profile()
        is_active = profile.type_id == self._seed_type

        existing = self._selectors.get(profile.type_id)
        if existing is not None:
            existing.stop()
            existing.hide()
        if is_active and self.selector is not None and self.selector is not existing:
            self.selector.stop()

        self._focus_3d()
        if profile.tags:
            self.tagging_widget.set_seeds_complete(False)

        sel = self._new_selector(profile)
        self._selectors[profile.type_id] = sel
        problems = sel.apply_positions(positions)

        if not is_active:
            # Background set: keep its markers off-screen until selected.
            sel.stop()
            sel.hide()
            return

        self.selector = sel
        self.seed_widget.set_undo_enabled(True)
        if profile.tags:
            self.tagging_widget.set_seeds_complete(self._tag_ready())
        if problems:
            self._take_picker("seeds")
            self.selector.resume()
            QtWidgets.QMessageBox.warning(
                self, "Seeds partially loaded",
                "\n".join(problems)
                + "\n\nThe seeds before the failure are placed — pick the "
                  "remaining ones in the 3D view.",
            )
        else:
            self.statusBar().showMessage(
                f"Loaded {len(sel.seeds)} {profile.label} from "
                f"{source_name} (snapped to the current surface).")

    # ==================================================================
    # Tagging
    # ==================================================================
    def _ticks(self, profile: SeedProfile) -> Tuple[str, ...]:
        """The seeds of *profile* that Start, Undo and Reset act on."""
        return self._seed_ticks.get(profile.type_id, profile.order)

    def _action_select_seeds(self) -> None:
        """Select seeds…: choose the seeds to work on."""
        profile = self._current_profile()
        if profile.count == 0:
            return
        dlg = SeedSelectDialog(profile.order, self._ticks(profile),
                               optional=profile.optional_names, parent=self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        ticks = dlg.ticked()
        self._seed_ticks[profile.type_id] = ticks
        # Picking under way follows the new choice: stop it, and Start
        # picks the ticked seeds again.
        if self.selector is not None and self.selector.is_active:
            self.selector.stop()
        if self.selector is not None:
            self.selector.select(ticks)
        self._sync_seed_panel()
        if profile.tags:
            self.tagging_widget.set_seeds_complete(self._tag_ready())

    def _guess_inputs(self):
        """What Guess RAA runs on: ``(surface, contact)``, or ``(None, why not)``."""
        mesh = self.loader.mesh
        if mesh is None or self._volume_mode() or not isinstance(mesh, pv.PolyData):
            return None, "load a right-atrial surface"
        if self._guess_worker is not None:
            return None, "a guess is running"
        if "elemTag" not in mesh.cell_data:
            return None, "tag the SVC and IVC first"
        present = set(np.unique(np.asarray(mesh.cell_data["elemTag"])).tolist())
        ra = atrial_labels.RA.regions
        if not {ra["SVC"], ra["IVC"]} <= present:
            return None, "tag the SVC and IVC first (a band at each is enough)"
        source = self._endo_session["grid"] if self._on_endocardium() else mesh
        contact = uac_core.contact_points(source)
        if ra["CS"] not in present and all(v is None for v in contact.values()):
            return None, ("nothing tells the septal side: tag the CS, or use an "
                          "atrium extracted from a four-chamber mesh")
        return mesh, contact

    def _sync_guess(self) -> None:
        """Guess RAA: shown for the right-atrial seeds only."""
        if self._current_profile().type_id != "seed_RA":
            self.seed_widget.set_guess(False)
            return
        mesh, why = self._guess_inputs()
        self.seed_widget.set_guess(True, mesh is not None,
                                   "" if mesh is not None else why)

    def _action_guess_raa(self) -> None:
        """Guess RAA: place the RAA seed where the appendage probably is."""
        from ccdaf.gui.uac_dialog import RaaGuessWorker
        mesh, contact = self._guess_inputs()
        if mesh is None:
            return
        P, T, tags = uac_core.inputs(mesh)
        worker = RaaGuessWorker(P, T, tags, parent=self,
                                mm=UNITS[guess_unit(mesh)], **contact)
        self._guess_worker = worker
        n_points = mesh.n_points
        worker.status.connect(lambda m: self.statusBar().showMessage(f"Guess RAA: {m}"))
        worker.done.connect(lambda v: self._on_raa_guessed(v, mesh, n_points))
        worker.failed.connect(self._on_raa_guess_failed)
        worker.finished.connect(self._on_raa_guess_finished)
        self.statusBar().showMessage("Guess RAA: mapping the atrium without "
                                     "its appendage (about 30 s)…")
        self._sync_guess()
        worker.start()

    def _on_raa_guess_finished(self) -> None:
        self._guess_worker = None
        self._sync_guess()

    def _on_raa_guess_failed(self, message: str) -> None:
        QtWidgets.QMessageBox.warning(self, "Guess RAA", message)

    def _on_raa_guessed(self, vertex: int, mesh, n_points: int) -> None:
        from ccdaf.core.uac.right import GUESS_NOTE
        # The surface may have changed while the guess ran: then it is stale.
        if self.loader.mesh is not mesh or mesh.n_points != n_points:
            self.statusBar().showMessage(
                "Guess RAA: the surface changed while it ran; nothing placed.")
            return
        profile = SEED_PROFILES["seed_RA"]
        sel = self._selectors.get(profile.type_id)
        if sel is None:
            sel = self._new_selector(profile)
            self._selectors[profile.type_id] = sel
            if profile.type_id != self._seed_type:
                sel.hide()
        if profile.type_id == self._seed_type:
            self.selector = sel
        try:
            sel.place("RAA", vertex, guess=True)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Guess RAA", str(exc))
            return
        self._mark_dirty()
        if profile.type_id == self._seed_type:
            self._sync_seed_panel()
            self.seed_widget.set_prompt(GUESS_NOTE)
            self.tagging_widget.set_seeds_complete(self._tag_ready())
            self.plotter.render()
        self.statusBar().showMessage("RAA seed placed by a guess: check it.", 15000)

    def _seed_summary(self, profile: SeedProfile, sel: SeedSelector) -> str:
        """The prompt when nothing is being picked: what is placed, what is not."""
        empty = [n for n in profile.order if n not in sel.seeds]
        if not empty:
            return "All seeds collected."
        return ("Seeds placed. Empty: " + ", ".join(empty)
                + ". Tick a seed in Select seeds… and press Start to pick it.")

    def _tag_plan(self) -> "Optional[dict]":
        """What Run tagging does with each region of the chosen seed type.

        A placed seed grows its region. A region with no seed is *kept*
        when its seed is not ticked and its cells are already on the mesh
        (a band at an opening); otherwise it is *absent* when the atrium
        does without it (``profile.optional_names``), and *missing* if
        not. ``None`` when the type does not tag or has no seeds.
        """
        profile = self._current_profile()
        sel = self._seed_selector()
        if sel is None or self.tagger is None:
            return None
        atrium = self._atrium()
        tags = self.tagger.mesh.cell_data.get("elemTag")
        on_mesh = set(np.unique(np.asarray(tags)).tolist()) if tags is not None else set()
        ticks = set(self._ticks(profile))
        placed = sel.seeds_for_tagging()
        keep, absent, missing = [], [], []
        for name in profile.order:
            if name in profile.no_tag_names or name not in atrium.regions:
                continue
            if name in placed:
                continue
            if name not in ticks and atrium.regions[name] in on_mesh:
                keep.append(name)
            elif name in profile.optional_names:
                absent.append(name)
            else:
                missing.append(name)
        return {"seeds": placed, "keep": keep, "absent": absent,
                "missing": missing}

    def _tag_ready(self) -> bool:
        plan = self._tag_plan()
        return bool(plan is not None and not plan["missing"]
                    and (plan["seeds"] or plan["keep"]))

    def _atrium(self) -> "atrial_labels.Atrium":
        """The atrium the chosen seed type works on."""
        return atrial_labels.RA if self._current_profile().atrium == "RA" else atrial_labels.LA

    def _seed_selector(self) -> Optional[SeedSelector]:
        """The selector tagging and clipping act on: the chosen seed type's.

        Tagging runs on the set the seed-type dropdown shows and on no
        other, so choosing a different anatomy never re-runs the atrium's
        tagging behind the user's back. A type that does not tag has no
        selector to offer here.
        """
        profile = self._current_profile()
        if not profile.tags:
            return None
        return self._selectors.get(profile.type_id)

    def _action_run_tagging(self) -> None:
        profile = self._current_profile()
        seed_sel = self._seed_selector()
        if self.tagger is None or seed_sel is None:
            return
        plan = self._tag_plan()
        if plan is None or plan["missing"]:
            missing = ", ".join(plan["missing"]) if plan else ""
            QtWidgets.QMessageBox.warning(
                self, "Seeds incomplete",
                f"These seeds are needed before tagging: {missing}.\n\n"
                "A seed the atrium cannot do without must be placed, unless "
                "its region is already tagged (a band at an opening) and the "
                "seed is not ticked in Select seeds…",
            )
            return
        try:
            cfg = self.tagger.config
            factors = self.tagging_widget.radius_factors()
            # By name, from the profile's own radius list: the config field
            # is <seed>_radius_factor, so a seed type that adds a region
            # brings its factor with it instead of needing a line here.
            missing = [n for n in profile.radius_names if n not in factors]
            if missing:
                raise ValueError(
                    f"no radius factor for {', '.join(missing)}")
            for name, value in factors.items():
                attr = f"{name.lower()}_radius_factor"
                if not hasattr(cfg, attr):
                    raise ValueError(
                        f"the tagger has no radius factor for {name}")
                setattr(cfg, attr, value)
            cfg._validate()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid radius factor", str(exc))
            return

        self.statusBar().showMessage("Running geodesic tagging…")
        QtWidgets.QApplication.processEvents()
        try:
            sources = (self._endo_session["loops"] if self._on_endocardium()
                       else None)
            self.tagger.tag(plan["seeds"], atrium=self._atrium(),
                            sources=sources, keep=plan["keep"],
                            absent=plan["absent"])
            self._mark_dirty()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Tagging failed", str(exc))
            return
        self._render_mesh()
        self._sync_guess()
        self.statusBar().showMessage("Tagging complete — review & correct if needed.")

        # Auto-tagging overwrites the mesh — clear any stale undo history.
        if self.editor is not None:
            self.editor.reset_undo()
        self.manual_widget.set_undo_enabled(False)

        self.manual_widget.set_active(True)
        self.manual_widget.set_label_index(0)
        label = self.manual_widget.current_label()
        if self.editor and label is not None:
            self.editor.set_active_label(int(label))

    # ==================================================================
    # Manual editor (mesh)
    # ==================================================================
    def _action_label_changed(self, label: int) -> None:
        if self.editor is None:
            return
        self.editor.set_active_label(label)

    def _action_edit_toggle(self, on: bool) -> None:
        if self.editor is None:
            return
        self._focus_3d()
        if on:
            # Adopt whatever the combo box shows before the first pick lands:
            # a backstop against the editor and the panel disagreeing on the
            # label, which the user can only see once triangles come back the
            # wrong colour.
            label = self.manual_widget.current_label()
            if label is not None:
                self.editor.set_active_label(int(label))
            # Selection shares the surface picker with the snake, seed
            # selection and the clip — only one may hold it.
            self._take_picker("selection")
            self.editor.activate()
        else:
            self.editor.deactivate()

    def _action_snake_toggle(self, on: bool) -> None:
        if self.editor is None or self.tagger is None:
            return
        self._focus_3d()
        if on:
            # Same backstop as selection mode — the snake tags with the
            # active label too.
            label = self.manual_widget.current_label()
            if label is not None:
                self.editor.set_active_label(int(label))
            # Mutually exclusive with selection mode, seed selection and the
            # clip — all four drive the one shared picker.
            self._take_picker("snake")
            self.editor.start_snake(self.tagger)
            self.statusBar().showMessage(
                "Snake: press X to drop geodesic points, then Commit snake.")
        else:
            self.editor.stop_snake()
            self.plotter.render()

    def _action_band_at_opening(self, width_mm: float) -> None:
        """Tag the band round the opening nearest the picked triangles."""
        if self.editor is None or self.loader.mesh is None:
            return
        if not self.editor.pending_count:
            self.statusBar().showMessage(
                "Band at opening: in selection mode, pick (X) a triangle near "
                "the opening first.")
            return
        label = self.manual_widget.current_label()
        if label is not None:
            self.editor.set_active_label(int(label))
        scale = UNITS[guess_unit(self.loader.mesh)]
        try:
            n = self.editor.band_at_pending(width_mm / scale)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Band at opening", str(exc))
            return
        self._mark_dirty()
        self.manual_widget.set_undo_enabled(self.editor.can_undo)
        self.statusBar().showMessage(
            f"Band at opening: {n} triangle(s) tagged {label}.")

    def _action_snake_undo_point(self) -> None:
        if self.editor is None:
            return
        n = self.editor.undo_last_point()
        if n < 0:
            self.statusBar().showMessage("Snake: no points to undo.")
        elif n == 0:
            self.statusBar().showMessage("Snake: removed last point — snake is empty.")
        else:
            self.statusBar().showMessage(
                f"Snake: removed last point — {n} point(s) left.")

    def _action_snake_clear(self) -> None:
        if self.editor is None:
            return
        self.editor.clear_snake()
        self.statusBar().showMessage("Snake cleared.")

    def _action_snake_commit(self) -> None:
        if self.editor is None or self.tagger is None:
            return
        # Report the label the commit actually applies, not the one the combo
        # box shows — they agree, and the message is what proves it.
        label = self.editor.active_label
        if self.editor.snake_point_count < 2:
            self.statusBar().showMessage(
                "Snake: drop at least two points (press X) first.")
            return
        n = self.editor.commit_snake(self.tagger)
        self.manual_widget.set_undo_enabled(self.editor.can_undo)
        if n == 0:
            self.statusBar().showMessage(
                f"Snake: those triangles were already label {label}.")
            return
        self.statusBar().showMessage(
            f"Snake tagged {n} triangle{'s' if n != 1 else ''} as label {label}.")

    def _pending_accept_changes(self) -> tuple:
        """What "Accept tagging" would consume: (pending picks, unassigned).

        Both numbers are what makes accept more than a formality — the batch
        would be committed and every still-unassigned triangle would become
        body. Zero on both means accepting changes no tag at all, which is
        what lets the clipping panel accept on the user's behalf in silence.
        """
        pending = self.editor.pending_count if self.editor is not None else 0
        unassigned = 0
        if self.loader.mesh is not None:
            tags = np.asarray(self.loader.mesh.cell_data["elemTag"])
            unassigned = int(np.count_nonzero(tags == UNASSIGNED))
        return int(pending), unassigned

    def _accept_tagging(self) -> int:
        """Finish tagging and open clipping. Returns the stray cells reassigned.

        The body of "Accept tagging", with no message of its own: the clipping
        panel runs the same steps when it accepts on the user's behalf, and
        two copies of this would be two things to keep in step.
        """
        if self.editor.snake_active:
            self.manual_widget.uncheck_snake()
            self.editor.stop_snake()
        self.editor.accept()
        self.editor.deactivate()
        # Guard the export: reduce each PV label to a single connected patch.
        # tag() enforces this, but a manual edit or a segmentation round trip
        # can strand a stray cell that tag() never re-checks, and CemrgApp's
        # label check rejects a label split across two regions. Runs on accept
        # so no accepted tagging carries an island; re-runs on every re-accept.
        stray = 0
        if self.tagger is not None and self.loader.mesh is not None:
            tags = np.asarray(self.loader.mesh.cell_data["elemTag"])
            cleaned = self.tagger.reduce_to_single_components(tags)
            stray = int(np.count_nonzero(cleaned != tags))
            if stray:
                self.loader.mesh.cell_data["elemTag"] = cleaned
        self._mark_dirty()
        self.manual_widget.on_accepted()
        self._render_mesh()
        self.clipping_widget.set_enabled_after_accept()
        return stray

    @staticmethod
    def _stray_note(stray: int) -> str:
        if not stray:
            return ""
        return (f" — reassigned {stray} stray label cell{'s' if stray != 1 else ''} "
                "to keep each region connected")

    def _action_edit_accept(self) -> None:
        if self.editor is None:
            return
        stray = self._accept_tagging()
        self.statusBar().showMessage(
            f"Tagging accepted{self._stray_note(stray)}. Proceed to clipping.")

    def _on_edit_committed(self) -> None:
        self._mark_dirty()
        if self.editor is not None:
            self.manual_widget.set_undo_enabled(self.editor.can_undo)

    def _action_undo_edit(self) -> None:
        if self.editor is None:
            return
        self.editor.undo()
        self.manual_widget.set_undo_enabled(self.editor.can_undo)

    def _action_fill_holes(self) -> None:
        if self.editor and self.tagger:
            self.editor.fill_holes(self.tagger)
            self.statusBar().showMessage("Holes filled while preserving boundaries.")

    def _action_smooth_boundary(self, dilate: bool, erode: bool) -> None:
        """Smooth the active label's boundary — one dilate/erode pass per click.

        Body is a target like any other: it has no boundary of its own, so
        growing it erodes every PV label at once and shrinking it dilates
        them. The message names the label so the effect is legible either way.
        """
        if self.editor is None or self.tagger is None:
            return
        label = self.manual_widget.current_label()
        if label is None:
            return
        name = f"{_label_name(label)} ({label})"
        ops = "+".join(w for w, on in (("dilate", dilate), ("erode", erode)) if on)
        if not ops:
            self.statusBar().showMessage("Tick Dilate and/or Erode first.")
            return
        n = self.editor.smooth_label(self.tagger, label, dilate, erode)
        self.manual_widget.set_undo_enabled(self.editor.can_undo)
        self.statusBar().showMessage(
            f"Smoothed {name} ({ops}): {n} cell{'s' if n != 1 else ''} changed"
            if n else f"{name} ({ops}): nothing to smooth.")

    # ==================================================================
    # Clipping
    # ==================================================================
    def _seed_xyz(self, name: str) -> Optional[np.ndarray]:
        """The picked coordinate of seed ``name``, or None if unpicked."""
        seed_sel = self._seed_selector()
        if seed_sel is None or name not in seed_sel.seeds:
            return None
        return seed_sel.seeds[name].xyz

    def _require_seed(self, name: str) -> Optional[np.ndarray]:
        """``_seed_xyz`` with the complaint attached.

        A sphere or plane has to be placed *somewhere*; the region's seed is
        that somewhere, so an unpicked seed is a stop, not a fallback."""
        seed = self._seed_xyz(name)
        if seed is None:
            QtWidgets.QMessageBox.warning(
                self, "No seed",
                f"Select the {name} seed during seed selection first.",
            )
        return seed

    def _default_sphere_pose(self, seed: np.ndarray) -> dict:
        """First-placement sphere: on the seed, 5 % of the bounding diagonal.

        Scaling to the mesh rather than a fixed length keeps the sphere
        usable whatever units the mesh arrived in."""
        b = self.loader.mesh.bounds
        diag = float(np.linalg.norm([b[1]-b[0], b[3]-b[2], b[5]-b[4]]))
        return {"cx": float(seed[0]), "cy": float(seed[1]),
                "cz": float(seed[2]), "radius": 0.05 * diag}

    def _default_plane_pose(self, seed: np.ndarray) -> dict:
        """First-placement plane: through the seed, facing out of the mesh.

        The centre→seed direction is the outward one at every seed, so the
        same construction serves a vein and the mitral valve alike."""
        c = np.asarray(self.loader.mesh.center, dtype=float)
        normal = np.asarray(seed, dtype=float) - c
        n = float(np.linalg.norm(normal))
        if n < 1e-9:
            normal = np.array([0.0, 0.0, 1.0])
        else:
            normal = normal / n
        return {"ox": float(seed[0]), "oy": float(seed[1]),
                "oz": float(seed[2]), "nx": float(normal[0]),
                "ny": float(normal[1]), "nz": float(normal[2])}

    def _on_clip_pose_changed(self, mode: ClipMode, pose: dict) -> None:
        """Mirror the 3D widget's geometry into the panel's boxes."""
        if mode is ClipMode.SPHERE:
            self.clipping_widget.set_sphere_pose(pose)
        elif mode is ClipMode.PLANE:
            self.clipping_widget.set_plane_pose(pose)

    # ------------------------------------------------------------------
    def _action_clip_start(self, region: str, mode: str) -> None:
        if self.clipper is None:
            return
        if mode == MODE_CONTOUR:
            self._start_contour_clip(region)
        elif mode == MODE_SPHERE:
            self._start_sphere_clip(region)
        elif mode == MODE_PLANE:
            self._start_plane_clip(region)

    def _start_contour_clip(self, region: str) -> None:
        tag = atrial_labels.region_tag(region)
        # a valve has no surface region of its own to run a contour on
        pv_label = tag if tag in atrial_labels.REGION_LABELS else None
        if pv_label is None:
            QtWidgets.QMessageBox.warning(
                self, "No contour for this region",
                f"{region} carries no tagged surface region — clip it with a "
                f"sphere or a plane instead.",
            )
            return
        if pv_label not in np.unique(self.loader.mesh.cell_data["elemTag"]):
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid region selection",
                f"{region} region is not present in the current tagging."
            )
            return
        self._focus_3d()
        self._take_picker("clip")
        self.clipper.start_pv_contour(pv_label=pv_label)
        self.clipping_widget.set_undo_reset_enabled(True)
        self.clipping_widget.set_apply_enabled(True)
        self.clipping_widget.set_revert_enabled(True)

    def _clip_tag_for(self, region: str) -> Optional[int]:
        """The ``elemTag`` a geometric clip on ``region`` may remove.

        The four veins carry their tagging label; MV has none of its own — it
        sits on the untagged body — so it clips the body label. Either way the
        cut is confined to one region, which is what stops a sphere placed on
        one vein from taking the body or its neighbour with it.

        Returns ``None`` (having said why) when that tag is nowhere in the
        mesh: a region that is not in the tagging has nothing to clip, and
        cutting geometrically instead would be the very over-clip this
        guards against."""
        tag = atrial_labels.region_tag(region)
        if tag is None:
            tag = BODY_LABEL
        mesh = self.loader.mesh if self.loader is not None else None
        tags = (None if mesh is None or "elemTag" not in mesh.cell_data
                else np.unique(mesh.cell_data["elemTag"]))
        if tags is not None and tag not in tags:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid region selection",
                f"{region} region is not present in the current tagging."
            )
            return None
        return int(tag)

    def _start_sphere_clip(self, region: str, *, reset: bool = False) -> None:
        """Raise the sphere on ``region``'s seed.

        Where it appears is the whole point of ``reset``: normally the sphere
        comes back exactly where this region last left it, so reverting a clip
        costs nothing but the clip. ``reset=True`` is the user asking for the
        seed default back."""
        seed = self._require_seed(region)
        if seed is None:
            return
        clip_tag = self._clip_tag_for(region)
        if clip_tag is None:
            return
        # A sphere needs no picker, but leaving one on another tool would let
        # X keep tagging triangles behind a panel that says clipping is
        # driving. One tool owns the surface at a time, widget or not.
        self._take_picker("clip")
        if reset:
            self.clipper.forget_pose(region, ClipMode.SPHERE)
        pose = (None if reset
                else self.clipper.pose_for(region, ClipMode.SPHERE))
        if pose is None:
            pose = self._default_sphere_pose(seed)
        self._focus_3d()
        self.clipper.start_sphere(
            center=(pose["cx"], pose["cy"], pose["cz"]),
            radius=pose["radius"],
            seed_key=region,
            clip_tag=clip_tag,
        )
        self._after_geometric_start()

    def _start_plane_clip(self, region: str, *, reset: bool = False) -> None:
        seed = self._require_seed(region)
        if seed is None:
            return
        clip_tag = self._clip_tag_for(region)
        if clip_tag is None:
            return
        self._take_picker("clip")
        if reset:
            self.clipper.forget_pose(region, ClipMode.PLANE)
        pose = (None if reset
                else self.clipper.pose_for(region, ClipMode.PLANE))
        if pose is None:
            pose = self._default_plane_pose(seed)
        self._focus_3d()
        self.clipper.start_plane(
            origin=(pose["ox"], pose["oy"], pose["oz"]),
            normal=(pose["nx"], pose["ny"], pose["nz"]),
            # The seed, not the resumed origin, says which half to discard:
            # the origin lies in the plane and so answers nothing.
            seed=seed,
            seed_key=region,
            clip_tag=clip_tag,
        )
        self._after_geometric_start()

    def _after_geometric_start(self) -> None:
        self.clipping_widget.set_undo_reset_enabled(True)
        self.clipping_widget.set_apply_enabled(True)
        self.clipping_widget.set_revert_enabled(True)

    def _action_clip_selection_changed(self, region: str, mode: str) -> None:
        """Keep the 3D view honest about what the panel now says.

        A clip in flight belongs to the region and mode that started it, so
        once those change it is describing something else — a sphere left on
        screen under a panel reading "plane" looks like two live widgets. The
        pending clip is dropped, and a geometric one is raised again on the new
        selection so the switch is the single action it looks like. A contour
        is not restarted: it needs picks, and starting one silently would take
        the X key without being asked.

        Nothing is lost either way — the pose memory is per region and mode, so
        switching away and back returns the widget as it was.
        """
        if self.clipper is None or self.clipper.mode is ClipMode.NONE:
            return
        self.clipper.cancel()
        # The abandoned clip never touched the mesh; its snapshot would be a
        # revert rung that restores what is already on screen.
        self.clipper.drop_snapshot()
        if mode == MODE_SPHERE:
            self._start_sphere_clip(region)
        elif mode == MODE_PLANE:
            self._start_plane_clip(region)
        else:
            self.clipping_widget.clear_in_flight()
            self.clipping_widget.set_revert_enabled(self.clipper.can_undo)
            self.statusBar().showMessage(
                "Clip in progress dropped — the selection changed. "
                "Press Start when ready.")
        self.plotter.render()

    # ------------------------------------------------------------------
    def _action_clip_undo_reset(self) -> None:
        """One button, read through the live mode: undo a point, or reset."""
        if self.clipper is None:
            return
        mode = self.clipper.mode
        if mode is ClipMode.PV_CONTOUR:
            n = self.clipper.undo_last_point()
            self.plotter.render()
            if n < 0:
                self.statusBar().showMessage("Contour clip: no point to undo.")
            elif n == 0:
                self.statusBar().showMessage(
                    "Contour clip: removed last point — snake is empty.")
            else:
                self.statusBar().showMessage(
                    f"Contour clip: removed last point — {n} point(s) left.")
        elif mode is ClipMode.SPHERE:
            region = self.clipping_widget.selected_region()
            # Restarting drops a fresh mesh snapshot, so pop the one the
            # sphere being replaced pushed — a reset moves a widget, it is
            # not a second clip to undo.
            self.clipper.drop_snapshot()
            self._start_sphere_clip(region, reset=True)
            self.statusBar().showMessage(
                f"Sphere reset to the {region} seed default.")
        elif mode is ClipMode.PLANE:
            region = self.clipping_widget.selected_region()
            self.clipper.drop_snapshot()
            self._start_plane_clip(region, reset=True)
            self.statusBar().showMessage(
                f"Plane reset to the {region} seed default.")

    def _action_clip_apply(self) -> None:
        if self.clipper is None:
            return
        # No confirmation dialog: every clip is revertible from the mesh
        # history (the "Revert clip" button stays live afterwards).
        mode = self.clipper.mode
        if mode is ClipMode.PV_CONTOUR:
            self._apply_contour_clip()
            return
        if mode is ClipMode.SPHERE:
            res = self.clipper.apply_sphere()
        elif mode is ClipMode.PLANE:
            seed = self._seed_xyz(self.clipping_widget.selected_region())
            if seed is None:
                return
            res = self.clipper.apply_plane(side_seed=seed)
        else:
            return
        if res is None:
            # The clip was refused, not committed — a plane sitting on its own
            # seed cannot say which half to drop. The widget is still up and
            # still draggable, so the buttons that drive it must stay live:
            # greying them out would strand the user on a plane they can move
            # but no longer apply. The tool has said why in the status bar.
            return
        self._render_mesh()
        self._after_clip_settled()

    def _apply_contour_clip(self) -> None:
        region = self.clipping_widget.selected_region()
        seed = self._require_seed(region)
        if seed is None:
            return
        res = self.clipper.finish_pv_contour(pv_seed_xyz=seed)
        if res is None:
            return
        self._render_mesh()
        self._after_clip_settled()

    def _action_clip_revert(self) -> None:
        if self.clipper is None:
            return
        # cancel() before restore(): it is what files the live sphere or plane
        # away, so Start can bring it back where the user had it.
        self.clipper.cancel()
        self.clipper.restore()
        self._render_mesh()
        self._after_clip_settled()

    def _after_clip_settled(self) -> None:
        """No clip is in flight any more; only revert may still apply."""
        self.clipping_widget.set_apply_enabled(False)
        self.clipping_widget.set_undo_reset_enabled(False)
        # Multi-level undo: stay enabled while earlier clips remain to revert.
        self.clipping_widget.set_revert_enabled(self.clipper.can_undo)

    # ------------------------------------------------------------------
    def _action_sphere_pose_edited(self, cx: float, cy: float, cz: float,
                                   radius: float) -> None:
        if self.clipper is None or self.clipper.mode is not ClipMode.SPHERE:
            return
        self.clipper.set_sphere_pose(
            {"cx": cx, "cy": cy, "cz": cz, "radius": radius})
        self.plotter.render()

    def _action_plane_pose_edited(self, ox: float, oy: float, oz: float,
                                  nx: float, ny: float, nz: float) -> None:
        if self.clipper is None or self.clipper.mode is not ClipMode.PLANE:
            return
        self.clipper.set_plane_pose(
            {"ox": ox, "oy": oy, "oz": oz, "nx": nx, "ny": ny, "nz": nz})
        self.plotter.render()

    # ==================================================================
    # Mesh rendering (3D quadrant)
    # ==================================================================
    def _replace_mesh(self, new_mesh: pv.PolyData) -> None:
        # Everything that lands here hands back a surface: post-processing,
        # a clip, a segmentation converted back to polydata. Going through
        # set_surface rather than assigning ``mesh`` is what drops a volume
        # that is no longer the working mesh — leaving it would make
        # ``kind`` say volume while the surface says otherwise, and saving
        # would then write the stale tetrahedra.
        self.loader.set_surface(new_mesh)
        self._mark_dirty()
        uac_dlg = getattr(self, "_uac_dialog", None)
        if uac_dlg is not None and not uac_dlg.matches(new_mesh):
            uac_dlg.reject()
        bb_dlg = getattr(self, "_bundle_dialog", None)
        if bb_dlg is not None:
            if bb_dlg.matches(new_mesh):
                bb_dlg.set_mesh(new_mesh)
            else:
                bb_dlg.reject()
        # Post-processing can add or drop arrays, so re-offer what the new
        # mesh actually has — keeping the user on their field if it survived.
        self._populate_fields(keep_selection=True)
        self.tagger = RegionTagger(new_mesh)
        # The editor holds the mesh it edits, so it is remade for the new one —
        # unconditionally. When the working mesh is *born* here (a segmentation
        # converted to a surface with no mesh loaded before it) there was no
        # editor to refresh, and refreshing only an existing one left manual
        # correction bound to nothing: tagging enables its buttons regardless,
        # so the panel looked live and swallowed every click.
        had_editor = self.editor is not None
        self.editor = self._new_manual_editor(new_mesh)
        if not had_editor:
            self.manual_widget.set_active(True)
        self.manual_widget.set_undo_enabled(False)
        # The clipper has the same gap — but never replace a live one: it owns
        # the clip undo stack, and this runs from its own mesh_setter.
        if self.clipper is None:
            self.clipper = ClippingTool(
                mesh_getter=lambda: self.loader.mesh,
                mesh_setter=self._replace_mesh,
                plotter=self.plotter,
                on_status=self.statusBar().showMessage,
            )
            self.clipper.on_pose_changed = self._on_clip_pose_changed
        self.mesh_info.update_info(new_mesh, volume=self.loader.grid)

    def _replace_volume(self, new_grid, *, fibre_note: bool = True) -> None:
        """Adopt ``new_grid`` as the working volume and rebuild around it.

        The volume counterpart of :meth:`_replace_mesh`. The boundary
        surface is re-derived by the loader, so every tool that reads
        ``loader.mesh`` — the renderer, the picker, mesh info — follows
        without knowing a remesh happened.
        """
        # A labelling window open over the old volume measured a mesh that
        # is about to stop existing, so it goes rather than being left to
        # write face labels against a boundary of a different length.
        self._close_labels_dialog()
        # Fibres describe one mesh with one labelling: see
        # ventricular_fibres.reconcile for what each change does to them.
        # The old grid's stamp is passed because a remesh or a clean builds
        # a new grid that keeps the arrays but not the field data saying
        # whose they are.
        previous = (vfibres.stamp(self.loader.grid)
                    if self.loader.grid is not None else None)
        outcome = vfibres.reconcile(new_grid, previous)
        if self._fibre_dialog is not None and not self._fibre_dialog.matches(new_grid):
            self._close_fibre_dialog()
        if self._uvc_dialog is not None and not self._uvc_dialog.matches(new_grid):
            self._close_uvc_dialog()
        if outcome is not None and fibre_note:
            self._report_fibres(outcome)
        self.loader.set_volume(new_grid)
        self._sync_surface_labels()
        self._mark_dirty()
        self._populate_fields(keep_selection=True)
        # The tools take a surface, and the surface is a new object.
        mesh = self.loader.mesh
        self.tagger = RegionTagger(mesh)
        self.editor = self._new_manual_editor(mesh)
        self.manual_widget.set_undo_enabled(False)
        self._render_field()
        self.plotter.render()
        self.mesh_info.update_info(mesh, volume=self.loader.grid)

    def _action_remesh_volume(self) -> None:
        """Adapt the working volume with MMG3D."""
        if self.loader.kind != VOLUME or self.loader.grid is None:
            return
        options = self.volume_postproc.options()
        try:
            options.validate()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid remesh options",
                                          str(exc))
            return

        # A remesh on a real ventricle is tens of seconds, and MMG is a C
        # library with no way to report progress, so the least the panel
        # can do is stop looking idle.
        self.volume_postproc.set_busy(True)
        self.volume_postproc.set_status("Remeshing…")
        self.statusBar().showMessage("Remeshing volume…")
        QtWidgets.QApplication.processEvents()
        before = self.loader.grid.n_cells
        had_labels = LABEL_MASK_FIELD in self.loader.grid.point_data
        try:
            new_grid = remesh_volume(
                self.loader.grid, options,
                on_status=self.statusBar().showMessage)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Remesh failed", str(exc))
            self.volume_postproc.set_status("")
            return
        finally:
            self.volume_postproc.set_busy(False)

        self._replace_volume(new_grid)
        note = (f"{before} → {new_grid.n_cells} tetrahedra"
                + ("" if options.freeze_boundary
                   else "; the boundary was adapted and has moved"))
        # A moved boundary cannot keep its surface labels (see
        # field_transfer.BOUNDARY_POINT_FIELDS). The transfer says so, but
        # its line is overwritten by the remesh's own a moment later, and a
        # labelling that vanishes unannounced looks like a bug.
        if had_labels and LABEL_MASK_FIELD not in new_grid.point_data:
            note += ("; the surface labels could not follow the moved "
                     "boundary and were dropped: label the surfaces again")
        self.volume_postproc.set_status(note)
        self.statusBar().showMessage(f"Remesh complete — {note}.")

    def _action_clean_volume(self) -> None:
        """Repair the working volume's connectivity, and report its shape."""
        if self.loader.kind != VOLUME or self.loader.grid is None:
            return
        options = self.volume_postproc.clean_options()
        try:
            options.validate()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid clean options",
                                          str(exc))
            return

        self.volume_postproc.set_busy(True, cleaning=True)
        self.volume_postproc.set_status("Cleaning…")
        self.statusBar().showMessage("Cleaning volume…")
        QtWidgets.QApplication.processEvents()
        try:
            new_grid, report = clean_volume(
                self.loader.grid, options,
                on_status=self.statusBar().showMessage)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Clean failed", str(exc))
            self.volume_postproc.set_status("")
            return
        finally:
            self.volume_postproc.set_busy(False)

        # A clean that changed nothing must not mark the session dirty:
        # looking at a sound mesh is not an edit.
        if report.changed:
            self._replace_volume(new_grid)
        self.volume_postproc.set_status(report.summary())
        self.statusBar().showMessage(report.summary())

        # The dialog is the report, so it appears when there is something
        # to report: work done, or a defect this pass cannot repair.
        if report.changed or not report.after.boundary_is_manifold \
                or bool(report.after.tunnels):
            QtWidgets.QMessageBox.information(self, "Clean volume",
                                              report.details())


    def _action_improve_volume_quality(self) -> None:
        """Repair the shape of the worst elements, leaving the rest alone."""
        if self.loader.kind != VOLUME or self.loader.grid is None:
            return
        options = self.volume_postproc.quality_options()
        try:
            options.validate()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid quality options",
                                          str(exc))
            return

        self.volume_postproc.set_busy(True)
        self.volume_postproc.set_status("Improving quality…")
        self.statusBar().showMessage("Improving element quality…")
        QtWidgets.QApplication.processEvents()
        try:
            new_grid, report = improve_volume_quality(
                self.loader.grid, options,
                on_status=self.statusBar().showMessage)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Quality repair failed",
                                           str(exc))
            self.volume_postproc.set_status("")
            return
        finally:
            self.volume_postproc.set_busy(False)

        # Nothing to repair is not an edit: the same rule the clean
        # follows, for the same reason.
        if report.changed:
            self._replace_volume(new_grid)
        self.volume_postproc.set_status(report.summary())
        self.statusBar().showMessage(report.summary())
        QtWidgets.QMessageBox.information(self, "Improve quality",
                                          report.summary())


    def _action_check_wall(self) -> None:
        """Report what is wrong with the wall, changing nothing.

        Measured on a repaired copy: the handle count and the join
        finder are both undefined on a boundary that is not manifold,
        and the clean leaves one deliberately so that the ventricular
        labelling keeps working. The working mesh is never replaced
        here, so this cannot mark the session dirty.
        """
        if self.loader.kind != VOLUME or self.loader.grid is None:
            return
        self.volume_postproc.set_busy(True)
        self.volume_postproc.set_status("Checking the wall…")
        QtWidgets.QApplication.processEvents()
        try:
            report = check_wall(self.loader.grid,
                                on_status=self.statusBar().showMessage)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Check the wall", str(exc))
            self.volume_postproc.set_status("")
            return
        finally:
            self.volume_postproc.set_busy(False)

        self.volume_postproc.set_status(report.summary())
        self.statusBar().showMessage(report.summary())
        QtWidgets.QMessageBox.information(self, "Check the wall",
                                          report.details())

    # ==================================================================
    # Actions menu
    # ==================================================================
    def _sync_menu_actions(self) -> None:
        """Actions → Assign tissue property applies to a loaded mesh with a
        scalar field to read, outside the segmentation view. Disabled, its
        tooltip says which of those is missing."""
        if self._seg_array is not None:
            enabled, why = False, "Close the segmentation first."
        else:
            enabled, why = tissue_availability(self.loader.dataset)
        self.act_assign_tissue.setEnabled(enabled)
        self.act_assign_tissue.setToolTip(why)

        tags = self._element_tag_values()
        if self._seg_array is not None:
            can_name, name_why = False, "Close the segmentation first."
        elif tags is None:
            can_name, name_why = False, "Load a mesh with element tags (elemTag) first."
        else:
            can_name, name_why = True, ""
        self.act_tag_names.setEnabled(can_name)
        self.act_tag_names.setToolTip(name_why)

        # Labelling splits a boundary, so it needs a volume to have one.
        if self._seg_array is not None:
            can_label, label_why = False, "Close the segmentation first."
        elif self.loader.kind != VOLUME or self.loader.grid is None:
            can_label, label_why = False, "Load a tetrahedral volume first."
        else:
            can_label, label_why = True, ""
        self.act_label_surfaces.setEnabled(can_label)
        self.act_label_surfaces.setToolTip(label_why)
        self.act_label_atria.setEnabled(can_label)
        self.act_label_atria.setToolTip(label_why)

        if self._seg_array is not None:
            can_endo, endo_why = False, "Close the segmentation first."
        elif self.loader.kind != VOLUME or self.loader.grid is None:
            can_endo, endo_why = False, "Load a labelled atrial volume first."
        elif not volume_tags.endocardium_present(self.loader.grid):
            can_endo, endo_why = False, (
                "Label the atrial surfaces first (Actions > Label atrial "
                "surfaces…).")
        else:
            can_endo, endo_why = True, ""
        self.act_tag_endo.setEnabled(can_endo)
        self.act_tag_endo.setToolTip(endo_why)
        on_endo = self._on_endocardium()
        self.act_apply_volume.setEnabled(on_endo)
        self.act_apply_volume.setToolTip(
            "" if on_endo else "Start with Actions > Tag the endocardium…")

        # Extraction needs a tagged volume whose tags name chambers.
        if self._seg_array is not None:
            can_extract, extract_why = False, "Close the segmentation first."
        elif self.loader.kind != VOLUME or self.loader.grid is None:
            can_extract, extract_why = False, "Load a tetrahedral volume first."
        elif tags is None or not available_chambers(
                self._tag_map_in_use(), np.unique(tags)):
            can_extract, extract_why = False, (
                "Give the tags a chamber first (Actions > Tag names…).")
        else:
            can_extract, extract_why = True, ""
        self.act_extract_chambers.setEnabled(can_extract)
        self.act_extract_chambers.setToolTip(extract_why)
        self.act_refine_rims.setEnabled(can_extract)
        self.act_refine_rims.setToolTip(extract_why)
        if self._seg_array is not None:
            can_merge, merge_why = False, "Close the segmentation first."
        elif self.loader.kind != VOLUME or self.loader.grid is None:
            can_merge, merge_why = False, "Load the extracted chambers first."
        else:
            can_merge, merge_why = True, ""
        self.act_merge_chambers.setEnabled(can_merge)
        self.act_merge_chambers.setToolTip(merge_why)
        if getattr(self, "volume_postproc", None) is not None:
            self.volume_postproc.set_interface_available(
                self.loader.kind == VOLUME and self.loader.grid is not None
                and INTERFACE in self.loader.grid.point_data)

        # Fibres need the labels as well as the volume.
        if self._seg_array is not None:
            can_fibre, fibre_why = False, "Close the segmentation first."
        elif self._fibre_worker is not None:
            can_fibre, fibre_why = False, "Fibres are being generated."
        elif self.loader.kind != VOLUME:
            can_fibre, fibre_why = False, "Load a tetrahedral volume first."
        else:
            can_fibre, fibre_why = vfibres.availability(self.loader.grid)
        self.act_generate_fibres.setEnabled(can_fibre)
        self.act_generate_fibres.setToolTip(fibre_why)

        # UVC need the labels and the LV/RV element tags.
        if self._seg_array is not None:
            can_uvc, uvc_why = False, "Close the segmentation first."
        elif self._uvc_worker is not None:
            can_uvc, uvc_why = False, "UVC are being computed."
        elif self.loader.kind != VOLUME:
            can_uvc, uvc_why = False, "Load a tetrahedral volume first."
        else:
            can_uvc, uvc_why = uvc_core.availability(self.loader.grid)
        self.act_compute_uvc.setEnabled(can_uvc)
        self.act_compute_uvc.setToolTip(uvc_why)

        # UAC need a labelled atrial surface.
        if self._seg_array is not None:
            can_uac, uac_why = False, "Close the segmentation first."
        elif self._uac_worker is not None:
            can_uac, uac_why = False, "UAC are being computed."
        elif self.loader.kind == VOLUME:
            can_uac, uac_why = volume_uac.availability(self.loader.grid)
        else:
            can_uac, uac_why = uac_core.availability(self.loader.mesh)
        self.act_compute_uac.setEnabled(can_uac)
        self.act_compute_uac.setToolTip(uac_why)

        # Atrial fibres follow the UAC stored on the surface.
        if self._seg_array is not None:
            can_af, af_why = False, "Close the segmentation first."
        elif self._uac_worker is not None:
            can_af, af_why = False, "UAC are being computed."
        elif self.loader.kind == VOLUME:
            can_af, af_why = volume_fibres.availability(self.loader.grid)
            if can_af:
                af_why = ("Fibres through the wall, turning from the endocardial "
                          "to the epicardial atlas with depth.")
        elif self.loader.mesh is None:
            can_af, af_why = False, "Load an atrium first."
        elif not uac_core.has_coordinates(self.loader.mesh):
            can_af, af_why = False, "Compute UAC first (Actions > Compute UAC)."
        elif ("elemTag" in self.loader.mesh.cell_data
              and uac_core.which_atrium(self.loader.mesh.cell_data["elemTag"]) == "both"):
            can_af, af_why = False, uac_core.BOTH_ATRIA
        else:
            can_af, af_why = True, "Map the average atlas fibres through the UAC."
        self.act_atrial_fibres.setEnabled(can_af)
        self.act_atrial_fibres.setToolTip(af_why)

        # Bachmann's bundle on a left atrium surface (a volume holding both
        # atria gets it from Atrial fibres).
        if self._seg_array is not None:
            can_bb, bb_why = False, "Close the segmentation first."
        elif self.loader.kind == VOLUME:
            can_bb, bb_why = False, ("On a volume holding both atria, Atrial "
                                     "fibres draws Bachmann's bundle.")
        else:
            can_bb, bb_why = surface_band.availability(self.loader.mesh)
        self.act_bundle.setEnabled(can_bb)
        self.act_bundle.setToolTip(bb_why)

        if self._seg_array is not None:
            can_rb, rb_why = False, "Close the segmentation first."
        else:
            can_rb, rb_why = ra_bundles.availability(self.loader.dataset)
        self.act_ra_bundles.setEnabled(can_rb)
        self.act_ra_bundles.setToolTip(rb_why)

        # Exporting reads the mesh and changes nothing, so it needs only a
        # mesh — not a field to read, and not the segmentation closed.
        can_export, why_export = carp_availability(self.loader.dataset)
        self.act_export_carp.setEnabled(can_export)
        self.act_export_carp.setToolTip(why_export)

    # ------------------------------------------------------------------
    # Tag map: what each elemTag number means
    # ------------------------------------------------------------------
    def _element_tag_values(self) -> "Optional[np.ndarray]":
        """The working mesh's ``elemTag`` as integers, or ``None``."""
        data = self.loader.dataset
        if data is None or "elemTag" not in data.cell_data:
            return None
        return np.asarray(data.cell_data["elemTag"]).astype(int)

    def _proposed_tag_map(self) -> "tag_map.TagMap":
        """:func:`tag_map.propose` for the working mesh, cached per tag set.

        On a labelled ventricular volume with two tags the LV is told from
        the RV as UVC does it; that reads every tetrahedron, so the answer
        is kept until the tags or the labels change.
        """
        tags = self._element_tag_values()
        if tags is None:
            return {}
        present = tuple(int(t) for t in np.unique(tags))
        grid = self.loader.grid if self.loader.kind == VOLUME else None
        has_mask = grid is not None and LABEL_MASK_FIELD in grid.point_data
        key = (id(self.loader.dataset), present, has_mask)
        if key != self._tag_map_proposal_key:
            ventricles = None
            if has_mask and len(present) == 2:
                try:
                    ventricles = uvc_core.lv_rv_tags(
                        tetrahedra(grid), tags, grid.point_data[LABEL_MASK_FIELD])
                except ValueError:
                    ventricles = None
            self._tag_map_proposal = tag_map.propose(present, ventricles)
            self._tag_map_proposal_key = key
        return self._tag_map_proposal

    def _tag_map_in_use(self) -> "tag_map.TagMap":
        """The confirmed map, or the proposal when there is none."""
        if self._tag_map:
            return self._tag_map
        return self._proposed_tag_map()

    def _store_tag_map(self) -> None:
        """Put the confirmed map on the working mesh, so a save writes it."""
        for data in {id(d): d for d in (self.loader.dataset, self.loader.mesh)
                     if d is not None}.values():
            tag_map.write(data, self._tag_map)

    def _action_tag_names(self) -> None:
        """Actions → Tag names…: confirm or edit what each tag means."""
        tags = self._element_tag_values()
        if tags is None:
            return
        values, counts = np.unique(tags, return_counts=True)
        mapping = self._tag_map_in_use()
        ordered, colours, _ = _region_legend(values, mapping=mapping)
        dlg = TagMapDialog(
            counts={int(v): int(c) for v, c in zip(values, counts)},
            current=self._tag_map, proposed=self._proposed_tag_map(),
            colors=dict(zip(ordered, colours)),
            start_dir=str(self.recent_folder), parent=self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        new = dlg.mapping() or None
        if new == self._tag_map:
            return
        self._tag_map = new
        self._store_tag_map()
        self._mark_dirty()
        self._render_field()
        self.statusBar().showMessage(
            "Tag names saved with the mesh." if new else "Tag names cleared.")

    def _action_assign_tissue_property(self) -> None:
        """Write ``tissueTag`` from the dialog's choices, then show it."""
        dataset = self.loader.dataset
        if dataset is None:
            return
        try:
            dlg = TissuePropertyDialog(dataset, parent=self)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Assign tissue property", str(exc))
            return
        if dlg.exec_() != QtWidgets.QDialog.Accepted or dlg.result() is None:
            return
        result = dlg.result()
        dataset.cell_data[TISSUE_TAG] = result.tags
        if self.loader.kind == VOLUME:
            # The boundary surface carries a copy of the volume's cell data,
            # taken when it was derived, so it is derived again for the view
            # to show the new array. The geometry is untouched.
            self._replace_volume(dataset)
        else:
            self._mark_dirty()
            self._populate_fields(keep_selection=True)
        self.vis_widget.select_field(TISSUE_TAG)
        self._set_section_visible("visualisation", True)
        self._render_field()
        self.statusBar().showMessage(result.summary(), 30000)

    def _sync_surface_labels(self) -> None:
        """Rebuild the boundary's per-face labels from a stored mask.

        Only the mask is written to a file: it is the complete record, and
        the per-face form belongs to a boundary that is rebuilt whenever
        the volume changes. So whenever a mesh arrives or is replaced, the
        faces are derived again here, which is what makes a reopened
        labelling look exactly as it did when it was made.
        """
        mesh = self.loader.mesh
        if mesh is None or LABEL_FIELD in mesh.cell_data:
            return
        if LABEL_MASK_FIELD not in mesh.point_data:
            return
        faces = surface_faces_from_mask(mesh, mesh.point_data[LABEL_MASK_FIELD])
        if len(faces) == mesh.n_cells:
            mesh.cell_data[LABEL_FIELD] = faces

    def _action_label_surfaces(self) -> None:
        """Open the labelling window, non-modally so the plane can be dragged."""
        if self.loader.kind != VOLUME or self.loader.grid is None:
            return
        if self._labels_dialog is not None:
            self._labels_dialog.raise_()
            self._labels_dialog.activateWindow()
            return

        dlg = SurfaceLabelsDialog(self.loader.grid, parent=self)
        self._labels_dialog = dlg
        dlg.plane_edit_requested.connect(self._action_label_plane_edit)
        dlg.preview_requested.connect(self._action_label_preview)
        dlg.finished.connect(self._action_label_finished)
        dlg.show()

    def _action_label_atria(self) -> None:
        """Open the atrial labelling window (non-modal, like the ventricular)."""
        if self.loader.kind != VOLUME or self.loader.grid is None:
            return
        if self._labels_dialog is not None:
            self._labels_dialog.raise_()
            self._labels_dialog.activateWindow()
            return
        # Only names the user confirmed: a proposal made from a default tag
        # would name the atrium with no evidence.
        dlg = AtrialLabelsDialog(self.loader.grid, self._tag_map, parent=self)
        self._labels_dialog = dlg
        dlg.preview_requested.connect(self._action_label_preview)
        dlg.finished.connect(self._action_label_finished)
        dlg.show()

    def _on_endocardium(self) -> bool:
        """Whether the working surface is the endocardium being tagged."""
        session = self._endo_session
        mesh = self.loader.mesh
        return (session is not None and mesh is not None
                and self.loader.kind != VOLUME
                and volume_tags.VOLUME_NODE in mesh.point_data
                and mesh.n_points == session["n_points"])

    def _action_tag_endocardium(self) -> None:
        """Actions → Tag the endocardium…: the volume steps aside and its
        endocardium becomes the working surface, so seeds, tagging and
        every correction tool work on it unchanged."""
        grid = self.loader.grid
        if self.loader.kind != VOLUME or grid is None:
            return
        atria = volume_tags.endocardium_present(grid)
        if not atria:
            return
        atrium = atria[0]
        if len(atria) > 1:
            choice, ok = QtWidgets.QInputDialog.getItem(
                self, "Tag the endocardium", "Which atrium?", atria, 0, False)
            if not ok:
                return
            atrium = choice
        try:
            endo = volume_tags.endocardium(grid, atrium)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Tag the endocardium", str(exc))
            return
        mapping = self._tag_map
        # The openings are named by the tags the volume came with: once one
        # atrium of a volume holding both is applied, those are kept beside
        # the new labels (sourceTagMap), and the volume's own map is gone.
        openings = volume_tags.opening_names(grid, mapping)
        # The endocardium carries ccdaf's atrial labels, not the volume's
        # tags, so the volume's names do not describe it: 1 is the LA body
        # here even where the tag names call 1 the LV. They come back with
        # the volume if the session is left.
        self._tag_map = None
        self._tag_map_proposal_key = None
        self._endo_session = {"grid": grid, "atrium": atrium,
                              "n_points": endo.n_points, "tag_map": mapping,
                              "title": self.windowTitle(),
                              # Each known opening's edge: its vein grows
                              # from the whole cut edge, not the seed alone.
                              "loops": volume_tags.opening_loops(endo, openings)}
        self._replace_mesh(endo)
        # The tools gated on a surface (tagging, correction, clipping) come
        # back on: the working mesh is now one.
        self._sync_profile_panels()
        # Show the labels being drawn, not whichever field was on before.
        self.vis_widget.select_field("elemTag")
        # _replace_mesh leaves drawing to its caller: without this the old
        # volume stays on screen while the seeds sit on the endocardium.
        self._render_field()
        self.plotter.render()
        self.setWindowTitle(f"{self.windowTitle()} (tagging the {atrium} "
                            "endocardium)")
        # The seed set of this atrium, with every seed the recorded
        # openings can tell placed already.
        wanted = "seed_RA" if atrium == "RA" else "seed_LA"
        idx = self.seed_widget.combo_type.findData(wanted)
        if idx >= 0:
            self.seed_widget.combo_type.setCurrentIndex(idx)
        # Veins clipped at or near the ostium: a band at each known opening
        # is more reliable than growing from a seed (see BAND_MM).
        scale = UNITS[guess_unit(endo)]
        bands = volume_tags.band_openings(endo, openings, atrium,
                                          volume_tags.BAND_MM / scale)
        # Seeds only matter to Run tagging, so they are placed for you only
        # when there are no bands. With bands, a short stub would fail the
        # checks made on a seed picked by hand, which reads as an error.
        seeds = ({} if bands
                 else volume_tags.seeds_from_openings(endo, openings))
        if seeds:
            self._apply_loaded_seeds(seeds, "the recorded openings")
        self._sync_seed_panel()
        if bands:
            self.manual_widget.set_active(True)
            self._render_field()
            self.plotter.render()
        done = self.selector is not None and self.selector.is_complete
        if bands:
            steps = (f"A {volume_tags.BAND_MM:g} mm band is tagged at each known "
                     f"opening ({', '.join(sorted(bands))}). Correct it with "
                     "the Manual correction tools if needed (Band at opening "
                     "re-tags one opening at another width). For veins with a "
                     "longer stub you can instead place seeds and Run tagging; "
                     "a band stays when its seed is empty and not ticked in "
                     "Select seeds…, so the RAA can be grown alone")
        elif done:
            steps = "All seeds are placed: press Run tagging in the Tagging panel"
        else:
            steps = ("Place the remaining seeds, then press Run tagging in the "
                     "Tagging panel")
        placed = len(self.selector.seeds) if (seeds and self.selector) else 0
        text = (f"Tagging the {atrium} endocardium"
                + (f": {placed} seed(s) placed from the openings." if placed
                   else ".")
                + f"\n\n{steps}. When the regions look right, choose "
                "Actions > Apply to volume to carry the labels into the wall "
                "(it accepts the tagging first).")
        self.statusBar().showMessage(text.replace("\n\n", " "))
        QtWidgets.QMessageBox.information(self, "Tag the endocardium", text)

    def _action_apply_to_volume(self) -> None:
        """Actions → Apply to volume: extend the endocardium's labels into
        the tetrahedra and make the volume the working mesh again."""
        if not self._on_endocardium():
            return
        session = self._endo_session
        grid = session["grid"]
        # Accept tagging first, as the button would: pending picks are
        # committed and each region kept in one piece.
        stray = self._accept_tagging() if self.editor is not None else 0
        endo = self.loader.mesh
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            result = volume_tags.apply_to_volume(grid, endo, session["atrium"])
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(self, "Apply to volume", str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        new = grid.copy()
        # The tags the volume came with are kept beside the new ones, with
        # their names: they are what a re-merge into the source mesh needs.
        old_map = session["tag_map"]
        if old_map and SOURCE_TAG not in new.cell_data:
            new.cell_data[SOURCE_TAG] = np.asarray(new.cell_data["elemTag"])
            new.field_data[SOURCE_TAG_MAP] = np.array([tag_map.encode(old_map)])
        new.cell_data["elemTag"] = result.tags
        tag_map.write(new, None)
        self._endo_session = None
        self._tag_map = None
        self._replace_volume(new)
        self._sync_profile_panels()
        self.setWindowTitle(session["title"])
        text = result.summary()
        if stray:
            text = (f"Tagging accepted: {stray} stray label cell"
                    f"{'s' if stray != 1 else ''} reassigned to keep each "
                    f"region connected.\n\n{text}")
        self.statusBar().showMessage(text.replace("\n\n", " "))
        QtWidgets.QMessageBox.information(self, "Apply to volume", text)

    def _action_extract_chambers(self) -> None:
        """Actions → Extract chambers…: keep some chambers' tissue."""
        grid = self.loader.grid
        tags = self._element_tag_values()
        if self.loader.kind != VOLUME or grid is None or tags is None:
            return
        mapping = self._tag_map_in_use()
        present = np.unique(tags)
        dlg = ChamberExtractDialog(available_chambers(mapping, present),
                                   mapping, present, parent=self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            result = extract_chambers(grid, mapping, dlg.chambers())
        except ValueError as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "Extract chambers", str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._replace_volume(result.grid)
        self.statusBar().showMessage(result.summary())
        if result.warnings:
            QtWidgets.QMessageBox.warning(
                self, "Extract chambers",
                "The chambers are extracted, but the segmentation has a "
                "defect that later steps trip on:\n\n- "
                + "\n- ".join(w[0].upper() + w[1:] for w in result.warnings))

    def _action_refine_rims(self) -> None:
        """Actions → Refine opening rims…: split long rim edges."""
        grid = self.loader.grid
        tags = self._element_tag_values()
        if self.loader.kind != VOLUME or grid is None or tags is None:
            return
        mapping = self._tag_map_in_use()
        present = np.unique(tags)
        dlg = RimRefineDialog(available_chambers(mapping, present),
                              mapping, present, parent=self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        mm = UNITS[guess_unit(grid)]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            result = refine_rims(grid, mapping, dlg.chambers(), dlg.target_mm() / mm)
        except ValueError as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "Refine opening rims", str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._replace_volume(result.grid)
        text = result.summary(mm)
        self.statusBar().showMessage(text)
        QtWidgets.QMessageBox.information(
            self, "Refine opening rims",
            text + "\n\nSave this mesh: extract the chambers from it, and "
            "merge back into it.")

    def _action_merge_chambers(self) -> None:
        """Actions → Merge into source mesh…: put the extracted chambers'
        results back onto the mesh they came from."""
        part = self.loader.grid
        if self.loader.kind != VOLUME or part is None:
            return
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Mesh the chambers were extracted from",
            str(self.recent_folder), "Meshes (*.vtk *.vtu);;All files (*)")
        if not fn:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            reader = MeshLoader()
            reader.load(fn)
            if reader.kind != VOLUME:
                raise MergeError(f"{Path(fn).name} is not a tetrahedral volume")
            result = merge_into(reader.grid, part)
        except (MergeError, ValueError, OSError) as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "Merge into source mesh", str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._replace_volume(result.grid)
        self.setWindowTitle(window_title(display_name(fn) + " (merged)"))
        self.statusBar().showMessage(result.summary().splitlines()[0])
        QtWidgets.QMessageBox.information(self, "Merge into source mesh",
                                          result.summary())

    def _action_label_plane_edit(self, on: bool) -> None:
        """Show or remove the draggable plane for the labelling window.

        The same gizmo the segmentation view uses for its half-space
        relabel, and white for the same reason: pyvista would otherwise
        colour it from the theme's black font, invisible on a black
        viewport. Its callback writes straight into the window's boxes, so
        what is dragged and what will be checked cannot disagree.
        """
        if self._labels_plane_widget is not None:
            try:
                self.plotter.clear_plane_widgets()
            except Exception:
                pass
            self._labels_plane_widget = None
        if not on or self._labels_dialog is None or self.loader.grid is None:
            self.plotter.render()
            return

        dialog = self._labels_dialog
        plane = dialog.plane()
        bounds = self.loader.grid.bounds

        def _on_plane(normal, origin):
            try:
                dialog.set_plane(SurfaceLabelPlane(origin=origin, normal=normal))
            except ValueError:
                pass                      # a degenerate drag: keep the last pose

        self._focus_3d()
        try:
            self._labels_plane_widget = self.plotter.add_plane_widget(
                _on_plane,
                normal=tuple(plane.normal) if plane else (0.0, 0.0, 1.0),
                origin=tuple(plane.origin) if plane else None,
                bounds=bounds, factor=1.1, implicit=True,
                outline_translation=False, tubing=False, color="white",
            )
        except Exception as exc:
            dialog.btn_modify.setChecked(False)
            QtWidgets.QMessageBox.warning(
                self, "Label ventricular surfaces",
                f"Could not create the plane widget in this view:\n{exc}")
            return
        self.plotter.render()
        self.statusBar().showMessage(
            "Drag the plane, then press 'Modify plane' again and "
            "'Check this plane'.")

    def _action_label_preview(self, labels) -> None:
        """Draw the proposed base, or clear it when there is nothing to show."""
        for name in ("label_base", "label_plane", "label_openings",
                     "label_cuts"):
            try:
                self.plotter.remove_actor(name, reset_camera=False)
            except Exception:
                pass
        if labels is None or self.loader.mesh is None:
            self.plotter.render()
            return

        mesh = self.loader.mesh
        faces = np.where(labels.face_labels == SURFACE_BASE)[0]
        if len(faces) and len(labels.face_labels) == mesh.n_cells:
            self.plotter.add_mesh(
                mesh.extract_cells(faces), color="#e41a1c", show_edges=False,
                name="label_base", reset_camera=False, pickable=False)
        if labels.plane is not None:
            size = float(np.linalg.norm(np.asarray(mesh.bounds)[1::2]
                                        - np.asarray(mesh.bounds)[0::2]))
            self.plotter.add_mesh(
                pv.Plane(center=tuple(labels.plane.origin),
                         direction=tuple(labels.plane.normal),
                         i_size=size, j_size=size),
                color="white", opacity=0.18, name="label_plane",
                reset_camera=False, pickable=False)
        elif labels.openings:
            # One marker per opening, at its centre: the rings are already
            # drawn in red, the markers say which opening each belongs to.
            centres = np.array([o.centre for o in labels.openings], dtype=float)
            self.plotter.add_points(
                centres, color="yellow", point_size=14,
                render_points_as_spheres=True, name="label_openings",
                reset_camera=False, pickable=False)
        if getattr(labels, "cuts", None):
            # Holes in the wall the labels were cut through: small and easy
            # to miss, and each one is worth a look at the segmentation.
            centres = np.array([c.centre for c in labels.cuts], dtype=float)
            self.plotter.add_points(
                centres, color="magenta", point_size=14,
                render_points_as_spheres=True, name="label_cuts",
                reset_camera=False, pickable=False)
        self.plotter.render()

    def _action_label_finished(self, result: int) -> None:
        """Apply the labelling if it was accepted, and clean up either way."""
        dlg = self._labels_dialog
        self._labels_dialog = None
        self._action_label_plane_edit(False)
        self._action_label_preview(None)
        if dlg is None:
            return
        dlg.deleteLater()
        if result != QtWidgets.QDialog.Accepted or dlg.result() is None:
            return
        labels = dlg.result()
        self._write_surface_labels(labels)

    def _close_labels_dialog(self) -> None:
        """Shut the labelling window: whatever it measured no longer exists."""
        dlg = self._labels_dialog
        if dlg is None:
            return
        self._labels_dialog = None
        self._action_label_plane_edit(False)
        self._action_label_preview(None)
        dlg.reject()
        dlg.deleteLater()

    def _write_surface_labels(self, labels) -> None:
        """Write an accepted labelling onto the mesh, then show it."""
        if self.loader.kind != VOLUME or self.loader.grid is None:
            return

        # Node labels ride on the volume: they are what a Laplace solve
        # reads, and they survive saving and every re-derivation of the
        # boundary. The per-face labels go onto the boundary itself, which
        # is the honest form (a node can sit on two surfaces) but is
        # rebuilt whenever the volume changes.
        grid = self.loader.grid
        # The mask alone. A plain label per node is exactly its lowest set
        # bit — measured on the example ventricle, all 35,856 nodes agree —
        # so storing both would be storing the same thing twice, and the
        # mask is the half that can describe a node on a seam.
        grid.point_data[LABEL_MASK_FIELD] = surface_node_mask(grid, labels)
        if LABEL_FIELD in grid.point_data:
            del grid.point_data[LABEL_FIELD]      # written by older builds
        self._replace_volume(grid)
        if self.loader.mesh is not None:
            # Taking the boundary copies the volume's point arrays onto it,
            # so the node labels arrive here too. Left in place they would
            # list the field twice, once per association, and the wrong one
            # would draw a label as a smooth ramp between nodes.
            for name in (LABEL_FIELD, LABEL_MASK_FIELD):
                if name in self.loader.mesh.point_data:
                    del self.loader.mesh.point_data[name]
            if len(labels.face_labels) == self.loader.mesh.n_cells:
                self.loader.mesh.cell_data[LABEL_FIELD] = labels.face_labels
            self._populate_fields(keep_selection=True)

        self.vis_widget.select_field(LABEL_FIELD)
        self._set_section_visible("visualisation", True)
        self._render_field()
        self.statusBar().showMessage(labels.summary(), 30000)

    # ==================================================================
    # Actions → Generate fibres
    # ==================================================================
    def _action_generate_fibres(self) -> None:
        """Open the fibre window, non-modally so the apex can be clicked."""
        if self.loader.kind != VOLUME or self.loader.grid is None:
            return
        if self._fibre_dialog is not None:
            self._fibre_dialog.raise_()
            self._fibre_dialog.activateWindow()
            return
        ok, why = vfibres.availability(self.loader.grid)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Generate fibres", why)
            return
        dlg = FibreDialog(self.loader.grid, parent=self)
        self._fibre_dialog = dlg
        dlg.apex_changed.connect(self._show_apex)
        dlg.pick_requested.connect(self._fibre_pick_apex)
        dlg.run_requested.connect(self._fibre_run)
        dlg.finished.connect(self._fibre_dialog_finished)
        if self._fibre_worker is not None:
            dlg.set_running(True)
            dlg.set_status("A run is still in progress…")
        dlg.show()

    def _show_apex(self, apex) -> None:
        """Mark the apex nodes, or clear the marker for ``None``."""
        try:
            self.plotter.remove_actor("fibre_apex", reset_camera=False)
        except Exception:
            pass
        grid = self.loader.grid
        if apex is None or grid is None:
            self.plotter.render()
            return
        self.plotter.add_points(
            np.asarray(grid.points)[apex.nodes], color="#ffd700",
            point_size=14, render_points_as_spheres=True, name="fibre_apex",
            pickable=False, reset_camera=False)
        self.plotter.render()

    def _fibre_pick_apex(self, on: bool) -> None:
        """Hand the surface picker to the fibre window, or take it back."""
        if not on:
            if self._apex_picking:
                self._apex_picking = False
                try:
                    self.plotter.disable_picking()
                except Exception:
                    pass
            return
        self._focus_3d()
        self._take_picker("apex")
        try:
            self.plotter.enable_point_picking(
                callback=self._on_apex_pick, picker="hardware",
                use_picker=True, show_message=False, show_point=False,
                pickable_window=False, left_clicking=True)
        except Exception as exc:
            if self._fibre_dialog is not None:
                self._fibre_dialog.uncheck_pick()
            QtWidgets.QMessageBox.warning(
                self, "Generate fibres", f"Could not start picking:\n{exc}")
            return
        self._apex_picking = True
        self.statusBar().showMessage(
            "Click the epicardium where the apex is; the nearest epicardial "
            "node is taken.")

    def _on_apex_pick(self, point, *_args, **_kwargs) -> None:
        if not self._apex_picking or self._fibre_dialog is None or point is None:
            return
        self._fibre_dialog.set_apex_at(point)

    def _fibre_run(self, apex, angles) -> None:
        """Start a run on a worker thread."""
        dlg = self._fibre_dialog
        grid = self.loader.grid
        if self._fibre_worker is not None or dlg is None or grid is None:
            return
        points, tets, mask = dlg.inputs()
        worker = FibreWorker(points, tets, mask, apex, angles,
                             vfibres.cached_fields(grid, apex), parent=self)
        worker.status.connect(self._fibre_status)
        worker.done.connect(self._fibre_done)
        worker.failed.connect(self._fibre_failed)
        worker.finished.connect(self._fibre_worker_finished)
        self._fibre_worker = worker
        dlg.set_running(True)
        dlg.set_status("Starting…")
        self._sync_menu_actions()
        worker.start()

    def _fibre_status(self, text: str) -> None:
        if self._fibre_dialog is not None:
            self._fibre_dialog.set_status(text)
        self.statusBar().showMessage(text)

    def _fibre_done(self, run) -> None:
        """Write a finished run, unless the mesh changed under it."""
        grid = self.loader.grid
        current = (vfibres.digest(*vfibres.inputs(grid))
                   if self.loader.kind == VOLUME and grid is not None
                   and LABEL_MASK_FIELD in grid.point_data else None)
        if current is None or not np.array_equal(current, run.digest):
            text = ("The mesh or its labels changed while the fibres were "
                    "being generated, so the result was discarded.")
            self._fibre_status(text)
            return
        vfibres.write(grid, run)
        # Re-derive the boundary so the view lists the Laplace fields; the
        # digest still matches, so nothing is dropped and the window stays.
        self._replace_volume(grid, fibre_note=False)
        self.vis_widget.chk_fibres.setChecked(True)
        if self._fibre_dialog is not None:
            self._fibre_dialog.set_status(run.details())
            self._fibre_dialog.refresh_provenance(grid)
        self.statusBar().showMessage(run.summary(), 30000)

    def _fibre_failed(self, text: str) -> None:
        self._fibre_status(f"Fibre generation failed:\n{text}")
        QtWidgets.QMessageBox.warning(self, "Generate fibres", text)

    def _fibre_worker_finished(self) -> None:
        worker = self._fibre_worker
        self._fibre_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._fibre_dialog is not None:
            self._fibre_dialog.set_running(False)
        self._sync_menu_actions()

    def _fibre_dialog_finished(self, _result: int) -> None:
        dlg = self._fibre_dialog
        self._fibre_dialog = None
        self._fibre_pick_apex(False)
        self._show_apex(None)
        if dlg is not None:
            dlg.deleteLater()

    def _close_fibre_dialog(self) -> None:
        """Shut the fibre window: the mesh it measured is going away.

        A run in flight carries on; its result is checked against the mesh
        when it arrives, and discarded if the mesh is not the one it used.
        """
        if self._fibre_dialog is not None:
            self._fibre_dialog.reject()           # finished → the tidy-up above

    # ==================================================================
    # Actions → Compute UVC
    # ==================================================================
    def _action_compute_uvc(self) -> None:
        """Open the UVC window, non-modally so apices can be clicked."""
        if self.loader.kind != VOLUME or self.loader.grid is None:
            return
        if self._uvc_dialog is not None:
            self._uvc_dialog.raise_()
            self._uvc_dialog.activateWindow()
            return
        ok, why = uvc_core.availability(self.loader.grid)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Compute UVC", why)
            return
        dlg = UvcDialog(self.loader.grid, parent=self)
        self._uvc_dialog = dlg
        dlg.apices_changed.connect(self._show_uvc_apices)
        dlg.pick_requested.connect(self._uvc_pick_apex)
        dlg.run_requested.connect(self._uvc_run)
        dlg.finished.connect(self._uvc_dialog_finished)
        if self._uvc_worker is not None:
            dlg.set_running(True)
            dlg.set_status("A run is still in progress…")
        dlg.show()

    def _show_uvc_apices(self, lv, rv) -> None:
        """Mark the LV (gold) and RV (cyan) apex nodes; ``None`` clears one."""
        grid = self.loader.grid
        for name, apex, colour in (("uvc_lv_apex", lv, "#ffd700"),
                                   ("uvc_rv_apex", rv, "#00ced1")):
            try:
                self.plotter.remove_actor(name, reset_camera=False)
            except Exception:
                pass
            if apex is not None and grid is not None:
                self.plotter.add_points(
                    np.asarray(grid.points)[apex.nodes], color=colour,
                    point_size=14, render_points_as_spheres=True, name=name,
                    pickable=False, reset_camera=False)
        self.plotter.render()

    def _uvc_pick_apex(self, which: str) -> None:
        """Hand the surface picker to the UVC window for *which* apex, or
        take it back for ``""``."""
        if not which:
            if self._uvc_picking:
                self._uvc_picking = False
                try:
                    self.plotter.disable_picking()
                except Exception:
                    pass
            return
        self._focus_3d()
        self._take_picker("uvc_apex")
        try:
            self.plotter.enable_point_picking(
                callback=self._on_uvc_pick, picker="hardware",
                use_picker=True, show_message=False, show_point=False,
                pickable_window=False, left_clicking=True)
        except Exception as exc:
            if self._uvc_dialog is not None:
                self._uvc_dialog.uncheck_pick()
            QtWidgets.QMessageBox.warning(
                self, "Compute UVC", f"Could not start picking:\n{exc}")
            return
        self._uvc_picking = True
        cavity = "LV" if which == "lv" else "RV"
        self.statusBar().showMessage(
            f"Click the {cavity} endocardium where the apex is; the nearest "
            f"{cavity}-endocardial node is taken.")

    def _on_uvc_pick(self, point, *_args, **_kwargs) -> None:
        if not self._uvc_picking or self._uvc_dialog is None or point is None:
            return
        self._uvc_dialog.set_apex_at(point)

    def _uvc_run(self, lv, rv) -> None:
        """Start a run on a worker thread."""
        dlg = self._uvc_dialog
        if self._uvc_worker is not None or dlg is None or self.loader.grid is None:
            return
        worker = UvcWorker(*dlg.inputs(), lv, rv, parent=self)
        worker.status.connect(self._uvc_status)
        worker.done.connect(self._uvc_done)
        worker.failed.connect(self._uvc_failed)
        worker.finished.connect(self._uvc_worker_finished)
        self._uvc_worker = worker
        dlg.set_running(True)
        dlg.set_status("Starting…")
        self._sync_menu_actions()
        worker.start()

    def _uvc_status(self, text: str) -> None:
        if self._uvc_dialog is not None:
            self._uvc_dialog.set_status(text)
        self.statusBar().showMessage(text)

    def _uvc_done(self, run) -> None:
        """Write a finished run, unless the mesh changed under it."""
        grid = self.loader.grid
        dlg = self._uvc_dialog
        if (dlg is None or grid is None or self.loader.kind != VOLUME
                or not dlg.matches(grid)):
            self._uvc_status("The mesh or its labels changed while the UVC were "
                             "being computed, so the result was discarded.")
            return
        uvc_core.write(grid, run)
        # Re-derive the view so the new point arrays are listed; the mesh
        # and labels are unchanged, so nothing else is touched.
        self._replace_volume(grid, fibre_note=False)
        if self._uvc_dialog is not None:
            self._uvc_dialog.show_run(run)
        self.statusBar().showMessage(run.summary(), 30000)

    def _uvc_failed(self, text: str) -> None:
        self._uvc_status(f"UVC failed:\n{text}")
        QtWidgets.QMessageBox.warning(self, "Compute UVC", text)

    def _uvc_worker_finished(self) -> None:
        worker = self._uvc_worker
        self._uvc_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._uvc_dialog is not None:
            self._uvc_dialog.set_running(False)
        self._sync_menu_actions()

    def _uvc_dialog_finished(self, _result: int) -> None:
        dlg = self._uvc_dialog
        self._uvc_dialog = None
        self._uvc_pick_apex("")
        self._show_uvc_apices(None, None)
        if dlg is not None:
            dlg.deleteLater()

    # ==================================================================
    # Actions → Bachmann's bundle (a left atrium surface)
    # ==================================================================
    def _action_bundle(self) -> None:
        """Open the bundle window, non-modally so the entry can be clicked."""
        if self._bundle_dialog is not None:
            self._bundle_dialog.raise_()
            self._bundle_dialog.activateWindow()
            return
        ok, why = surface_band.availability(self.loader.mesh)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Bachmann's bundle", why)
            return
        dlg = BundleDialog(self.loader.mesh, parent=self)
        self._bundle_dialog = dlg
        dlg.entry_changed.connect(self._show_bundle_entry)
        dlg.pick_requested.connect(self._bundle_pick)
        dlg.draw_requested.connect(self._bundle_draw)
        dlg.finished.connect(self._bundle_dialog_finished)
        self._show_bundle_entry(dlg.entry())
        dlg.show()

    def _show_bundle_entry(self, node) -> None:
        """Mark the entry node (magenta); ``None`` clears it."""
        try:
            self.plotter.remove_actor("bb_entry", reset_camera=False)
        except Exception:
            pass
        mesh = self.loader.mesh
        if node is not None and mesh is not None and 0 <= int(node) < mesh.n_points:
            self.plotter.add_points(
                np.asarray(mesh.points)[[int(node)]], color="#ff00ff",
                point_size=16, render_points_as_spheres=True, name="bb_entry",
                pickable=False, reset_camera=False)
        self.plotter.render()

    def _bundle_pick(self, on: bool) -> None:
        """Hand the surface picker to the bundle window, or take it back."""
        if not on:
            if self._bb_picking:
                self._bb_picking = False
                try:
                    self.plotter.disable_picking()
                except Exception:
                    pass
            return
        self._focus_3d()
        self._take_picker("bb_entry")
        try:
            self.plotter.enable_point_picking(
                callback=self._on_bundle_pick, picker="hardware",
                use_picker=True, show_message=False, show_point=False,
                pickable_window=False, left_clicking=True)
        except Exception as exc:
            if self._bundle_dialog is not None:
                self._bundle_dialog.uncheck_pick()
            QtWidgets.QMessageBox.warning(
                self, "Bachmann's bundle", f"Could not start picking:\n{exc}")
            return
        self._bb_picking = True
        self.statusBar().showMessage(
            "Click the LA where Bachmann's bundle enters it; the nearest node "
            "of the LA body is taken.")

    def _on_bundle_pick(self, point, *_args, **_kwargs) -> None:
        if not self._bb_picking or self._bundle_dialog is None or point is None:
            return
        self._bundle_dialog.set_entry_at(point)

    def _bundle_draw(self, node: int) -> None:
        """Draw the band from *node* and write it on a copy of the atrium."""
        dlg = self._bundle_dialog
        mesh = self.loader.mesh
        if dlg is None or mesh is None:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            result = surface_band.la_band(mesh, start=node if dlg.picked() else None)
        except ValueError as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            dlg.set_status(str(exc))
            QtWidgets.QMessageBox.warning(self, "Bachmann's bundle", str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._replace_mesh(surface_band.write(mesh.copy(), result))
        # Replacing the mesh re-offers the fields but does not redraw the
        # one shown: show the band itself, as drawn now.
        self.vis_widget.select_field(surface_band.BUNDLE)
        self._render_field()
        self._show_bundle_entry(dlg.entry())
        text = " ".join(result.notes)
        dlg.set_status(text)
        self.statusBar().showMessage(text, 30000)

    def _bundle_dialog_finished(self, _result: int) -> None:
        dlg = self._bundle_dialog
        self._bundle_dialog = None
        self._bundle_pick(False)
        self._show_bundle_entry(None)
        if dlg is not None:
            dlg.deleteLater()

    def _action_ra_bundles(self) -> None:
        """Tag the RA's crista terminalis and pectinate muscles (ra_bundle)."""
        dataset = self.loader.dataset
        try:
            result = ra_bundles.compute(dataset)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(
                self, "Crista terminalis and pectinate muscles", str(exc))
            return
        if self.loader.kind == VOLUME:
            self._replace_volume(ra_bundles.write(self.loader.grid, result),
                                 fibre_note=False)
        else:
            self._replace_mesh(ra_bundles.write(self.loader.mesh.copy(), result))
        self.vis_widget.select_field(ra_bundles.FIELD)
        self._render_field()
        text = " ".join(result.notes)
        self.statusBar().showMessage(text, 30000)
        QtWidgets.QMessageBox.information(
            self, "Crista terminalis and pectinate muscles", text)

    def _close_bundle_dialog(self) -> None:
        if self._bundle_dialog is not None:
            self._bundle_dialog.reject()

    def _close_uvc_dialog(self) -> None:
        """Shut the UVC window: the mesh it measured is going away. A run in
        flight carries on and is discarded on arrival if the mesh changed."""
        if self._uvc_dialog is not None:
            self._uvc_dialog.reject()

    # ==================================================================
    # Actions → Compute UAC
    # ==================================================================
    def _action_compute_uac(self) -> None:
        """Open the UAC window (non-modal: the run takes minutes)."""
        if self.loader.kind == VOLUME:
            self._action_compute_volume_uac()
            return
        if self._uac_dialog is not None:
            self._uac_dialog.raise_()
            self._uac_dialog.activateWindow()
            return
        mesh = self.loader.mesh
        ok, why = uac_core.availability(mesh if self.loader.kind != VOLUME else None)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Compute UAC", why)
            return
        try:
            dlg = UacDialog(mesh, parent=self)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Compute UAC", str(exc))
            return
        self._uac_dialog = dlg
        dlg.run_requested.connect(self._uac_run)
        dlg.stop_requested.connect(self._uac_stop)
        dlg.undo_requested.connect(self._uac_undo)
        dlg.finished.connect(self._uac_dialog_finished)
        if self._uac_worker is not None:
            dlg.set_running(True)
            dlg.set_status("A run is still in progress…")
        dlg.show()

    def _action_compute_volume_uac(self) -> None:
        """Actions → Compute UAC… on an atrial volume (see volume_uac)."""
        grid = self.loader.grid
        dlg = getattr(self, "_vuac_dialog", None)
        if dlg is not None:
            dlg.raise_()
            dlg.activateWindow()
            return
        ok, why = volume_uac.availability(grid)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Compute UAC", why)
            return
        dlg = VolumeUacDialog(grid, parent=self)
        self._vuac_dialog = dlg
        dlg.finished.connect(self._volume_uac_finished)
        dlg.show()

    def _volume_uac_finished(self, result: int) -> None:
        dlg = getattr(self, "_vuac_dialog", None)
        self._vuac_dialog = None
        if dlg is None:
            return
        dlg.deleteLater()
        run = dlg.result()
        if (result != QtWidgets.QDialog.Accepted or run is None
                or not dlg.matches(self.loader.grid)):
            return
        grid = volume_uac.write(self.loader.grid, run)
        self._replace_volume(grid)
        if self.vis_widget.select_field(volume_uac.ALPHA):
            self._render_field()
        self.statusBar().showMessage(run.summary())

    def _uac_run(self) -> None:
        dlg = self._uac_dialog
        if self._uac_worker is not None or dlg is None or self.loader.mesh is None:
            return
        worker = UacWorker(*dlg.inputs(), parent=self, contact=dlg.contact())
        worker.status.connect(self._uac_status)
        worker.done.connect(self._uac_done)
        worker.failed.connect(self._uac_failed)
        worker.finished.connect(self._uac_worker_finished)
        self._uac_worker = worker
        dlg.set_running(True)
        dlg.set_status("Starting…")
        self._sync_menu_actions()
        worker.start()

    def _uac_stop(self) -> None:
        if self._uac_worker is not None:
            self._uac_worker.stop()
            self._uac_status("Stopping…")

    def _uac_status(self, text: str) -> None:
        if self._uac_dialog is not None:
            self._uac_dialog.set_status(text)
        self.statusBar().showMessage(text)

    def _uac_done(self, run) -> None:
        """Write a finished run, unless the surface changed under it."""
        mesh = self.loader.mesh
        dlg = self._uac_dialog
        if (dlg is None or mesh is None or self.loader.kind == VOLUME
                or not dlg.matches(mesh)):
            self._uac_status("The surface or its labels changed while the UAC were "
                             "being computed, so the result was discarded.")
            return
        # The run repaired the surface; the repaired copy, with every field
        # carried across and the coordinates added, replaces it. The window
        # follows it first, so the replacement does not close it, and keeps
        # the old surface for Undo.
        new_mesh = uac_core.write(mesh, run)
        dlg.adopt(new_mesh, before=mesh)
        self._replace_mesh(new_mesh)
        self.vis_widget.select_field(uac_core.ALPHA)
        self._set_section_visible("visualisation", True)
        self._render_field()
        dlg.show_run(run)
        self.statusBar().showMessage(run.summary(), 30000)

    def _uac_undo(self) -> None:
        """Put back the surface as it was before the last run."""
        dlg = self._uac_dialog
        old = dlg.before() if dlg is not None else None
        if old is None or self._uac_worker is not None:
            return
        dlg.adopt(old, before=None)
        self._replace_mesh(old)
        self._render_field()
        msg = "UAC undone: the surface is back as it was before Compute."
        dlg.set_status(msg)
        self.statusBar().showMessage(msg, 15000)

    def _uac_failed(self, text: str) -> None:
        self._uac_status(f"UAC not computed:\n{text}")
        if text != "Stopped.":
            QtWidgets.QMessageBox.warning(self, "Compute UAC", text)

    def _uac_worker_finished(self) -> None:
        worker = self._uac_worker
        self._uac_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._uac_dialog is not None:
            self._uac_dialog.set_running(False)
        self._sync_menu_actions()

    def _uac_dialog_finished(self, _result: int) -> None:
        dlg = self._uac_dialog
        self._uac_dialog = None
        if dlg is not None:
            dlg.deleteLater()

    def _close_uac_dialog(self) -> None:
        """Shut the UAC window: the surface it read is going away. A run in
        flight carries on and is discarded on arrival."""
        if self._uac_dialog is not None:
            self._uac_dialog.reject()

    #: What each outcome of a mesh change did to the fibres, in words.
    FIBRE_NOTES = {
        vfibres.KEPT: "Mesh and labels unchanged: fibres kept.",
        vfibres.CARRIED: "The mesh changed: the fibres were carried across "
                         "by interpolation. Generate again for fibres solved "
                         "on this mesh.",
        vfibres.REMOVED: "The surface labels changed, so the fibres built on "
                         "the old labels were removed.",
    }

    def _report_fibres(self, outcome: str) -> None:
        """Say what a mesh change did to the fibres, after the change's own
        message rather than instead of it."""
        note = self.FIBRE_NOTES.get(outcome)
        if not note:
            return
        if self._fibre_dialog is not None:
            self._fibre_dialog.set_note(note)

        def _show():
            current = self.statusBar().currentMessage()
            text = note if not current or note in current else f"{current}  {note}"
            self.statusBar().showMessage(text, 20000)
        # Queued, because the operation that replaced the volume reports
        # its own result right after this returns.
        QtCore.QTimer.singleShot(0, _show)

    def _fibre_dataset(self):
        """The mesh whose fibres can be drawn: the volume, or a surface
        with mapped atrial fibres."""
        if self.loader.kind == VOLUME:
            return self.loader.grid
        return self.loader.mesh

    def _fibre_fields(self) -> list:
        ds = self._fibre_dataset()
        if ds is None:
            return []
        names = ((vfibres.FIBRE_FIELD, vfibres.SHEET_FIELD) if self.loader.kind == VOLUME
                 else tuple(uac_fibres.FIELDS.values()))
        return [n for n in names if n in ds.cell_data
                and np.asarray(ds.cell_data[n]).ndim == 2]

    def _render_fibres(self, *_args) -> None:
        """Draw (or clear) the fibre segments over a see-through surface."""
        try:
            self.plotter.remove_actor("fibre_glyphs", reset_camera=False)
        except Exception:
            pass
        grid = self._fibre_dataset()
        name = self.vis_widget.fibre_direction()
        if (grid is not None and self.vis_widget.show_fibres()
                and name is not None and name in grid.cell_data):
            try:
                lines = vfibres.segments(grid, name, self.vis_widget.fibre_segments())
                self.plotter.add_mesh(lines, color="white", line_width=2,
                                      name="fibre_glyphs", pickable=False,
                                      reset_camera=False)
            except Exception as exc:
                self.statusBar().showMessage(f"Could not draw the fibres: {exc}")
        self._apply_fibre_see_through()
        self.plotter.render()

    def _apply_fibre_see_through(self) -> None:
        """Fade the surface while fibres are shown, so the wall is visible.

        One rule sets the surface opacity (see :meth:`_apply_surface_opacity`),
        so the fibres and the Opacity slider never overwrite each other.
        """
        self._apply_surface_opacity()

    # ------------------------------------------------------------------
    # Actions → Atrial fibres
    # ------------------------------------------------------------------
    def _action_atrial_fibres(self) -> None:
        """Map the average atlas fibres onto the atrium through its UAC."""
        if self.loader.kind == VOLUME:
            self._action_volume_fibres()
            return
        mesh = self.loader.mesh
        if mesh is None or self.loader.kind == VOLUME or not uac_core.has_coordinates(mesh):
            return
        dlg = AtrialFibreDialog(mesh, parent=self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted or dlg.result() is None:
            return
        layer, thickness = dlg.result()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            new_mesh, reports = uac_fibres.apply(mesh, layer, thickness)
        except (uac_fibres.fibre_atlas.AtlasError, ValueError) as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "Atrial fibres", str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._replace_mesh(new_mesh)
        lines = [ln for r in reports for ln in r.lines()]
        self.statusBar().showMessage(" ".join(lines), 30000)
        QtWidgets.QMessageBox.information(self, "Atrial fibres", "\n".join(lines))

    def _action_volume_fibres(self) -> None:
        """Atrial fibres on a volume with volume UAC (see volume_fibres)."""
        grid = self.loader.grid
        ok, why = volume_fibres.availability(grid)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Atrial fibres", why)
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            result = volume_fibres.compute(grid)
        except (uac_fibres.fibre_atlas.AtlasError, ValueError) as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "Atrial fibres", str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._replace_volume(volume_fibres.write(grid, result), fibre_note=False)
        lines = result.lines()
        self.statusBar().showMessage(" ".join(lines), 30000)
        QtWidgets.QMessageBox.information(self, "Atrial fibres", "\n".join(lines))

    def _action_export_carp(self) -> None:
        """Export → Carp: write the working mesh as CARP files."""
        dataset = self.loader.dataset
        if dataset is None:
            return
        stem = Path(self.loader.path).stem if self.loader.path else "mesh"
        dlg = CarpExportDialog(dataset, start_dir=str(self.recent_folder),
                               default_name=stem.replace(" ", "_"), parent=self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted or dlg.result() is None:
            return
        result = dlg.result()
        self.recent_folder = result.paths[0].resolve().parent
        self.statusBar().showMessage(result.summary(), 30000)

    def _action_export_eam(self) -> None:
        """Write the loaded mapping out as it currently stands — repairs,
        smoothing and the electrode displacement included."""
        if self._eam_data is None or self.loader.mesh is None:
            return
        dlg = EAMExportDialog(
            start_dir=str(self.recent_folder),
            default_name=str(self._eam_data.map_name).strip().replace(" ", "_"),
            parent=self,
        )
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        path = dlg.selected_path()
        if not path:
            QtWidgets.QMessageBox.warning(self, "Export", "Give the file a name.")
            return
        if not os.path.isdir(os.path.dirname(path)):
            QtWidgets.QMessageBox.warning(
                self, "Export", f"No such directory:\n{os.path.dirname(path)}")
            return
        if os.path.exists(path):
            reply = QtWidgets.QMessageBox.question(
                self, "Overwrite file", f"{path} already exists. Overwrite?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if reply != QtWidgets.QMessageBox.Yes:
                return
        try:
            if dlg.selected_format() == EXPORT_BINARY:
                # Carry the seeds and tagging too, as the pickle bundle does:
                # the reference downstream reads only surface/electrodes and
                # ignores the extra keys, while ccdaf reads them back — so an
                # export/reload keeps the work rather than resetting elemTag to
                # body and dropping the seeds.
                export_binary(path, self.loader.mesh,
                              electrodes=self._eam_data.electrodes,
                              electrode_points=self._eam_electrode_points,
                              egm=self._eam_data.egm,
                              point_sets=self._collect_point_sets(),
                              include_elem_tag=True)
            elif dlg.selected_format() == EXPORT_OPENEP:
                egm = self._eam_data.egm
                extra = egm_extra_channels(egm)
                chosen = []
                if extra:
                    n_pts = len(self._eam_electrode_points)
                    pick = ExportChannelDialog(extra, n_pts,
                                               int(egm["traces"].shape[2]),
                                               parent=self)
                    if pick.exec_() != QtWidgets.QDialog.Accepted:
                        return
                    chosen = pick.selected_channels()
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
                try:
                    export_openep_mat(path, self.loader.mesh,
                                      electrodes=electrodes_at(self._eam_data.electrodes,
                                                                self._eam_electrode_points),
                                      egm=egm, extra_channels=chosen)
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
            else:
                export_vtk(path, self.loader.mesh, binary=dlg.selected_binary())
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.statusBar().showMessage(f"Exported to {path}")

    def _on_surface_moved(self, old_mesh, new_mesh) -> None:
        """Carry the EAM electrodes when the wall moves under them.

        One path for both callers — post-processing's smoothing, and a
        segmentation round trip — because the electrodes are read from the
        two surfaces as shapes, which is all a marching-cubes result has in
        common with the Carto mesh it came from.

        Neither mesh is altered; this only moves the electrodes. No-op when
        no mapping is loaded.
        """
        pts = self._eam_electrode_points
        if self._eam_data is None or pts is None or len(pts) == 0:
            return
        if (old_mesh is None or new_mesh is None
                or old_mesh.n_cells == 0 or new_mesh.n_cells == 0):
            return
        self._eam_warp_note = None
        # The catheter electrodes of the electrograms ride along with the
        # _car.txt electrodes: same rule, one call, so a bipole's direction is
        # still right after smoothing.
        egm = self._eam_data.egm
        cat_pts = egm_positions(egm)
        try:
            moved = displace_electrodes_for(
                np.vstack([np.asarray(pts, dtype=float), cat_pts]),
                old_mesh, new_mesh,
                on_status=lambda msg: setattr(self, "_eam_warp_note", msg))
            self._eam_electrode_points = moved[:len(pts)]
            set_egm_positions(egm, moved[len(pts):])
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "EAM",
                f"The surface moved, but the electrodes could not follow "
                f"it:\n{exc}\n\nThey are left where they were.")

    def _on_postproc_applied(self) -> None:
        # Post-processing keeps the point fields, so an EAM mapping stays
        # displayable — put back whichever view the user chose rather than
        # dropping them into the region view.
        self._render_field()
        self._focus_3d()
        self.plotter.reset_camera()
        # Report the warp last. This runs from mesh_changed, and the widget
        # posts its own "done" message straight after emitting it — so defer
        # by one event-loop pass or the note is buried immediately.
        note = getattr(self, "_eam_warp_note", None)
        if note:
            self._eam_warp_note = None
            QtCore.QTimer.singleShot(
                0, lambda: self.statusBar().showMessage(note, 20000))

    def _reset_view(self) -> None:
        """Clear the 3D viewport — other panes (e.g. slice views) survive."""
        self._focus_3d()
        # plotter.clear() forgets the scalar-bar widgets without disabling
        # them, which leaves their representations drawn over the next mesh.
        self._clear_scalar_bars()
        self.plotter.clear()
        self.plotter.set_background("black")
        self.plotter.add_axes()
        # clear() also wiped the pane's title — put back the one the view
        # defines for the 3D role, if any.
        title = self._view.titles.get("3d")
        if title:
            self.plotter.add_text(
                title, font_size=9, color="white",
                name=title_actor_name(self._view.roles["3d"]),
            )
        self._mesh_actor = None

    def _render_mesh(self, field: str = "elemTag") -> None:
        """Draw the mesh coloured by a label field, as discrete regions.

        ``elemTag`` unless told otherwise: every tool that edits the tagging
        redraws through here. Any other label field (``tissueTag``) is named
        by number, never by the atrial table, which would call material
        region 11 a pulmonary vein.
        """
        mesh = self.loader.mesh
        if mesh is None:
            return
        # A label field may live on the points rather than the cells: a
        # volume stores its surface labels per node, because the boundary
        # they describe is rebuilt every time the volume changes. Falling
        # back to elemTag here would quietly draw the wrong field — on a
        # ventricular mesh that is the LV and RV walls, which looks like a
        # plausible answer and is not the one that was asked for.
        if field not in mesh.cell_data and field not in mesh.point_data:
            field = "elemTag"
        self._focus_3d()
        # Same ordering as _render_scalar_field, and for the same reason.
        self._clear_scalar_bars()
        if self._mesh_actor is not None:
            try:
                self.plotter.remove_actor(self._mesh_actor, reset_camera=False)
            except Exception:
                pass
            self._mesh_actor = None

        tags = _label_values(mesh, field)
        if tags is None:
            # Not there on either association. Retry once with the tagging,
            # and stop: recursing on a mesh with no elemTag either would
            # never end.
            if field != "elemTag":
                self._render_mesh()
            return
        if field == LABEL_FIELD:
            all_tags, all_colors, annotations = _surface_label_legend(tags)
        elif field == SOURCE_TAG:
            # The previous tags, named by the names they had.
            data = self.loader.dataset
            names = None
            if data is not None and SOURCE_TAG_MAP in data.field_data:
                try:
                    names = tag_map.decode(str(np.asarray(
                        data.field_data[SOURCE_TAG_MAP]).ravel()[0]))
                except ValueError:
                    names = None
            all_tags, all_colors, annotations = _region_legend(
                tags, anatomical=names is not None, mapping=names)
        else:
            all_tags, all_colors, annotations = _region_legend(
                tags, anatomical=(field == "elemTag"),
                mapping=self._tag_map_in_use())
        tag_to_idx = {tag: i for i, tag in enumerate(all_tags)}
        indexed_tags = np.array([tag_to_idx.get(t, 0) for t in tags])
        mesh.cell_data["render_idx"] = indexed_tags
        cmap = _discrete_cmap(all_colors)

        self._mesh_actor = self.plotter.add_mesh(
            mesh,
            scalars="render_idx",
            cmap=cmap,
            clim=(-0.5, len(all_tags) - 0.5),
            # One colour per legend entry. Not ``categories=True``: that
            # sizes the table by the values present, so a tagging with
            # regions still missing (a right atrium with no CS) squeezed
            # five legend entries onto three colours.
            n_colors=len(all_tags),
            annotations=annotations,
            show_edges=True,
            edge_color="black",
            line_width=0.5,
            pickable=True,
            name="atrium",
            reset_camera=False,
            scalar_bar_args={
                # Which labelling is on screen: the anatomical regions or a
                # derived one such as tissueTag.
                "title": "Regions" if field == "elemTag" else str(field),
                "n_labels": 0,
                "label_font_size": 18,
                # No "fmt": this bar labels regions through `annotations` and
                # draws no tick labels. VTK still formats them internally, and
                # applies the format to a double — "%d" is invalid there and
                # aborts (fatally, from VTK 9.6: "invalid format specifier").
                "shadow": True,
                # The theme's font is black and the 3D view is black, so the
                # bar has to name its colour or it draws invisibly. This one
                # bar labels regions through `annotations` rather than ticks,
                # and pyvista paints title, tick and annotation text from the
                # same value — so white here is what makes the region names
                # readable at all.
                "color": "white",
                # Interactive scalar bars are unsupported on multi-renderer
                # plotters — disable them on any multi-view layout.
                "interactive": not self._view.is_multiview,
            }
        )
        sbar = self.plotter.scalar_bar
        sbar.SetUnconstrainedFontSize(True)
        sbar.SetAnnotationTextScaling(False)
        # The Regions bar was interactive but its representation was never
        # built, so the widget and the actor disagreed about its geometry
        # and resize drags — the vertical ones visibly — were swallowed.
        # Same treatment as the field bar, keeping the default vertical slot.
        self._enable_bar_interaction("Regions" if field == "elemTag" else str(field))

        self.plotter.render()

    # ==================================================================
    # Segmentation — file actions
    # ==================================================================
    def _action_seg_load(self) -> None:
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load segmentation", str(self.recent_folder),
            "NIfTI (*.nii *.nii.gz);;All files (*)",
        )
        if not fn:
            return
        self.recent_folder = Path(fn).resolve().parent
        try:
            img = sitk.ReadImage(fn)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Load failed", str(exc))
            return
        self._set_segmentation(img)
        # A segmentation off disk has no source surface, so nothing can be
        # carried onto the mesh it converts to — whatever is loaded is
        # unrelated geometry, and matching against it would be nonsense.
        self._seg_source = None
        self.statusBar().showMessage(
            f"Loaded segmentation {Path(fn).name}{self._seg_orientation_note()}")

    #: Suffixes the segmentation writer can infer a format from, and the
    #: one appended when the user types a name without any. SimpleITK
    #: chooses its writer from the extension alone, so a bare name fails
    #: deep inside ITK with "Unable to determine ImageIO writer" — a
    #: message about a library the user never invoked.
    SEG_SUFFIXES: Tuple[str, ...] = (".nii", ".nii.gz", ".nrrd", ".mha",
                                     ".mhd", ".nhdr", ".img", ".hdr")
    SEG_DEFAULT_SUFFIX: str = ".nii.gz"

    @classmethod
    def _with_segmentation_suffix(cls, filename: str) -> str:
        """*filename* with a writable suffix, appending one if it has none."""
        if filename.lower().endswith(cls.SEG_SUFFIXES):
            return filename
        return filename + cls.SEG_DEFAULT_SUFFIX

    def _ask_segmentation_path(self) -> str:
        """The save dialog, with a suffix guaranteed. ``""`` if cancelled."""
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save segmentation", str(self.recent_folder),
            "NIfTI (*.nii *.nii.gz);;All files (*)",
        )
        return self._with_segmentation_suffix(fn) if fn else ""

    def _action_seg_save(self) -> None:
        if self._seg_array is None:
            return
        fn = self._ask_segmentation_path()
        if not fn:
            return
        self.recent_folder = Path(fn).resolve().parent
        self._write_segmentation(fn)

    def _seg_orientation_note(self) -> str:
        """Status-bar suffix naming the re-indexing applied on load."""
        if self._seg_orientation == LPS:
            return ""
        return f" (reoriented {self._seg_orientation} → {LPS})"

    def _write_segmentation(self, fn: str) -> bool:
        """Write the active segmentation to *fn*; True when it succeeded.

        The volume is put back into the orientation it was loaded in, so
        the file that comes out has the same voxel layout as the one that
        went in — the LPS re-indexing is an internal detail of the view.
        """
        try:
            self._sync_sitk_from_array()
            sitk.WriteImage(
                restore_orientation(self._seg_sitk, self._seg_orientation), fn)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Save failed", str(exc))
            return False
        self._clear_seg_dirty()
        self.statusBar().showMessage(
            f"Saved segmentation to {fn}{self._seg_orientation_note()}")
        return True

    def _action_seg_from_mesh(self) -> None:
        if self.loader.mesh is None:
            QtWidgets.QMessageBox.warning(self, "No mesh", "Load a mesh first.")
            return
        opts = self._prompt_voxelise_options()
        if opts is None:
            return
        spacing, flip = opts
        self.statusBar().showMessage("Voxelising mesh…")
        QtWidgets.QApplication.processEvents()
        try:
            img = voxelise_polydata(self.loader.mesh, spacing, flip=flip)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Voxelisation failed", str(exc))
            return
        self._set_segmentation(img)
        # A voxelisation exists nowhere on disk yet, however clean the mesh is.
        self._mark_seg_dirty()
        # Remember what this segmentation was made from. Converting it back
        # needs all three: the surface to read the fields off, the flip to
        # undo (the export prompt asks again, and may disagree), and the
        # spacing, which sets how far a rebuilt wall can honestly stray.
        self._seg_source = {
            "mesh": self.loader.mesh.copy(deep=True),
            "flip": bool(flip),
            "spacing": tuple(float(s) for s in spacing),
            # The volume, when there was one, so converting back can
            # return tetrahedra rather than demoting the mesh to its
            # boundary; and the segmentation as it was at this moment, so
            # the edits made to it can be measured against it.
            "grid": (self.loader.grid.copy(deep=True)
                     if self.loader.kind == VOLUME else None),
            "image": img,
        }
        self.statusBar().showMessage(
            f"Voxelisation complete — {img.GetSize()} @ spacing {spacing} (flip={flip})."
        )

    def _action_seg_to_vtk(self) -> None:
        if self._seg_array is None:
            return

        flip = self._prompt_export_flip()
        if flip is None:
            return

        # Converting closes the segmentation, so offer to keep it first.
        if not self._offer_save_segmentation(
                "Save the segmentation as a NIfTI file before converting?"):
            return

        # A segmentation made from a volume can go back to one, which is
        # the whole reason the tetrahedra were kept. It is tried first and
        # falls back to the surface when it cannot be done honestly.
        if self._volume_conversion_available():
            if self._convert_segmentation_to_volume(flip):
                return

        # Convert segmentation to VTK polydata via marching cubes.
        self.statusBar().showMessage("Running marching cubes…")
        QtWidgets.QApplication.processEvents()
        try:
            self._sync_sitk_from_array()
            poly = segmentation_to_polydata(
                self._seg_sitk,
                flip=flip,
                filt_stdev=list(self.seg_widget.gfilt_standard_deviation()),
                filt_rfact=list(self.seg_widget.gfilt_radius_factor()),
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Conversion failed", str(exc))
            return

        # Marching cubes hands back every isosurface it found in one polydata,
        # so a speck of stray voxels arrives as a second closed shell floating
        # beside the anatomy — and nothing downstream tells them apart. Drop
        # the specks, keep anything big enough to be real, and report either
        # way (the note is appended to the closing status message below).
        poly, shells = drop_stray_shells(poly)
        shell_note = self._stray_shell_note(shells)

        # Render the converted surface in the 3D quadrant while still in
        # segmentation mode, then close (reverts plotter to 1×1).
        self._action_seg_update_3d()
        self._close_segmentation()

        # Replace the previously loaded mesh with the converted polydata so
        # that all subsequent operations (tagging, clipping, …) act on it.
        new_mesh = pv.wrap(poly)
        new_mesh.cell_data["elemTag"] = np.full(
            new_mesh.n_cells, BODY_LABEL, dtype=np.int32
        )
        # Marching cubes attaches its own point normals, for shading. They are
        # not a field of this mesh: they would show up in the visualisation
        # list beside the measured quantities, and be written as three unnamed
        # columns of a Carto export. Saving recomputes normals from the
        # geometry when asked, exactly as it does for a Carto mapping.
        if "Normals" in new_mesh.point_data:
            new_mesh.point_data.remove("Normals")
        self._carry_source_onto(new_mesh, export_flip=flip)
        self._replace_mesh(new_mesh)
        self._render_field()
        self.act_save.setEnabled(True)
        self.plotter.reset_camera()
        self.plotter.render()
        self._sync_seed_panel()
        # The converted surface replaces whatever was loaded, so a volume
        # session ends here and the panels it had closed re-open.
        self._sync_profile_panels()
        if self._current_profile().count:
            self.seed_widget.set_prompt(
                "Mesh loaded. Click 'Start seed selection'.")
        notes = [n for n in (shell_note,
                             getattr(self, "_transfer_note", None),
                             getattr(self, "_eam_warp_note", None)) if n]
        self._eam_warp_note = self._transfer_note = None
        self.statusBar().showMessage(
            " ".join(["Segmentation converted and visualised."] + notes),
            20000 if notes else 0)

    def _volume_conversion_available(self) -> bool:
        """Whether this segmentation was made from a volume in this session.

        One loaded from a NIfTI has no mesh behind it to cut, and one made
        from a surface has no tetrahedra to keep.
        """
        src = self._seg_source
        return bool(src and src.get("grid") is not None
                    and src.get("image") is not None)

    def _warn_perforation_risk(self) -> bool:
        """Warn that a round trip can perforate a thin wall. False = abort.

        Unconditional, and once per session. Not a judgement call dressed
        up as one: two attempts at predicting *which* segmentations
        perforate both failed — the minimum of the distance field is one
        voxel for any shape, and the share eroded by one voxel tracks
        surface-to-volume rather than thinness, scoring a solid sphere the
        same as this ventricle. Whether a given mesh perforates is only
        answerable after the fact, by comparing the genus.

        So the warning states the risk rather than predicting it, and says
        it once. Repeating it on every conversion would train the user to
        dismiss it, which is worse than not saying it at all.
        """
        if self._perforation_warned:
            return True
        answer = QtWidgets.QMessageBox.question(
            self, "A round trip through an image can perforate a thin wall",
            "Voxelising drops tissue thinner than a voxel, which opens "
            "holes through a thin wall. Finer voxels do not reliably "
            "help: on a biventricular mesh whose source had no "
            "perforations, the reconstruction came back with 28 handles "
            "at 1 mm spacing, 12 at 0.5 mm and 15 at 0.25 mm.\n\n"
            "To smooth or repair a mesh you already have, Mesh "
            "post-processing → Remesh volume with 'Adapt the boundary "
            "too' does it without going through an image and cannot "
            "perforate anything.\n\n"
            "This is said once per session. Continue?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Yes)
        if answer != QtWidgets.QMessageBox.Yes:
            return False
        self._perforation_warned = True
        return True

    def _convert_segmentation_to_volume(self, flip: bool) -> bool:
        """Rebuild the working volume from the corrected segmentation.

        Returns True when it did, False to fall back to the surface path.

        The fallback is not a failure mode to hide. The mesh being cut can
        only lose elements, never gain them, so a correction that grew the
        anatomy past the original boundary has nowhere to put the new
        material and would be quietly clipped — the user asks for a
        dilation and gets their original shape back with nothing to say
        why. It is measured before anything is meshed, and said out loud.
        """
        src = self._seg_source
        self._sync_sitk_from_array()
        try:
            growth = growth_outside(self._seg_sitk, src["image"])
        except Exception:
            return False               # different grids: not comparable

        if growth.exceeds_tolerance:
            # Three real answers, so three buttons rather than a yes/no
            # that hides one of them. Keeping the volume and dropping the
            # new material is a legitimate choice — a closing that bridges
            # a cavity by a voxel is often not worth losing the mesh over —
            # but it is only legitimate when the size of what is dropped is
            # on screen, which is why it is never the default.
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("The correction grew the anatomy")
            box.setIcon(QtWidgets.QMessageBox.Warning)
            box.setText(
                f"{growth.volume:,.0f} mm³ of the corrected segmentation "
                f"({100 * growth.fraction:.1f}%) lies outside the current "
                f"mesh.")
            box.setInformativeText(
                "A volume can only be cut from the mesh you have: elements "
                "can be dropped, never created. So material outside it "
                "cannot be added.\n\n"
                "• Convert to a surface — keeps the whole corrected shape, "
                "with the labels and fibres carried onto the triangles. "
                "Loses the tetrahedra.\n"
                "• Carve anyway — keeps the tetrahedra, labels and fibres, "
                "and drops everything outside the mesh. An edit that only "
                "*adds* has nothing to cut, so this returns your current "
                "mesh essentially unchanged.")
            to_surface = box.addButton("Convert to a surface",
                                       QtWidgets.QMessageBox.AcceptRole)
            carve_anyway = box.addButton("Carve anyway",
                                         QtWidgets.QMessageBox.DestructiveRole)
            box.addButton(QtWidgets.QMessageBox.Cancel)
            box.setDefaultButton(to_surface)
            box.exec_()

            clicked = box.clickedButton()
            if clicked is to_surface:
                return False           # fall through to the surface path
            if clicked is not carve_anyway:
                return True            # cancelled: nothing happens

        # Whatever lies outside is dropped, whether the user was asked
        # about it or not. Below the tolerance it is not worth stopping
        # for, but it is always worth saying: silence is what would make
        # it a surprise later.
        self._growth_dropped = growth if growth.added else None

        if flip != bool(src["flip"]):
            # The mesh and the segmentation would be mirror images, and
            # every element test would be made against the wrong side.
            return False

        # Voxelising a thin wall is lossy, and no spacing fixes it: on a
        # mesh whose source had no perforations the round trip produced
        # 28 handles at 1 mm, 12 at 0.5 mm and 15 at 0.25 mm, because the
        # wall tapers to one voxel at every resolution. Said before the
        # work rather than left to be discovered in the result.
        if not self._warn_perforation_risk():
            return True

        self.statusBar().showMessage("Rebuilding the volume…")
        QtWidgets.QApplication.processEvents()
        try:
            grid = carve(
                src["grid"], self._seg_sitk,
                # The same smoothing the preview and the surface route
                # use, so Update 3D predicts what comes out.
                filt_stdev=list(self.seg_widget.gfilt_standard_deviation()),
                filt_rfact=list(self.seg_widget.gfilt_radius_factor()),
                on_status=self.statusBar().showMessage)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, "Rebuilding the volume failed",
                f"{exc}\n\nThe segmentation is unchanged.")
            return True

        before = src["grid"].n_cells
        self._close_segmentation()
        self._replace_volume(grid)
        self.act_save.setEnabled(True)
        self.plotter.reset_camera()
        self.plotter.render()
        self._sync_close_action()
        dropped = getattr(self, "_growth_dropped", None)
        self._growth_dropped = None
        note = ("" if dropped is None else
                f" {dropped.volume:,.0f} mm³ outside the mesh was dropped.")
        self.statusBar().showMessage(
            f"Volume rebuilt from the segmentation — "
            f"{before} → {grid.n_cells} tetrahedra.{note}", 20000)
        return True

    @staticmethod
    def _stray_shell_note(shells: StrayShells) -> str:
        """One sentence on what the connectivity pass found, or ``""``.

        Dropping a shell is a deletion, and one the user did not ask for, so
        it is always said out loud. A component too big to drop is said out
        loud too — it means the segmentation has a second structure in it,
        which is worth going back for before tagging starts.
        """
        if shells.n_components <= 1:
            return ""
        if shells.dropped:
            n = len(shells.dropped)
            pct = 100.0 * shells.dropped_cells / max(sum(shells.kept)
                                                     + shells.dropped_cells, 1)
            note = (f"Dropped {n} stray shell{'s' if n != 1 else ''} "
                    f"({shells.dropped_cells} cells, {pct:.1f}%).")
        else:
            note = ""
        if len(shells.kept) > 1:
            extra = ", ".join(str(c) for c in shells.kept[1:])
            note += (f" The surface is still in {len(shells.kept)} separate "
                     f"pieces ({sum(shells.kept[:1])} cells plus {extra}) — "
                     "too large to be specks; check the segmentation.")
        return note.strip()

    # ------------------------------------------------------------------
    def _carry_source_onto(self, new_mesh: pv.PolyData, *,
                           export_flip: bool) -> None:
        """Carry the voxelised surface's fields and electrodes onto the
        surface rebuilt from the segmentation.

        Does nothing unless this segmentation was made from a mesh here: one
        loaded from disk has no source to read, and the mesh that happens to
        be open is unrelated geometry.

        The two flip prompts are independent, so the round trip mirrors the
        anatomy whenever they disagree. The source is brought into the
        rebuilt surface's frame first — otherwise every match is made against
        a mirror image, and the result looks plausible and is wrong.
        """
        src = self._seg_source
        if src is None:
            return
        source_mesh = src["mesh"]
        electrodes = self._eam_electrode_points

        if bool(src["flip"]) != bool(export_flip):
            source_mesh = source_mesh.copy(deep=True)
            negate_xy_inplace(source_mesh)
            if electrodes is not None and len(electrodes):
                electrodes = np.asarray(electrodes, dtype=float).copy()
                electrodes[:, :2] *= -1.0
                self._eam_electrode_points = electrodes
            if self._eam_data is not None and self._eam_data.egm:
                cat_pts = egm_positions(self._eam_data.egm)
                cat_pts[:, :2] *= -1.0
                set_egm_positions(self._eam_data.egm, cat_pts)

        max_distance = guard_distance(source_mesh, src["spacing"])

        self._on_surface_moved(source_mesh, new_mesh)
        self._transfer_note = None
        try:
            transfer_fields(
                source_mesh, new_mesh, max_distance=max_distance,
                on_status=lambda msg: setattr(self, "_transfer_note", msg))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "Field transfer",
                f"The surface was rebuilt, but its fields could not be "
                f"carried over:\n{exc}\n\nThe new surface has geometry only.")

    # ------------------------------------------------------------------
    def _prompt_voxelise_options(self) -> Optional[Tuple[Tuple[float, float, float], bool]]:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Voxelisation options")
        form = QtWidgets.QFormLayout(dlg)
        spins = []
        for axis in ("x", "y", "z"):
            sp = QtWidgets.QDoubleSpinBox()
            sp.setToolTip(
                f"Voxel spacing along {axis} (smaller = finer and slower)."
            )
            sp.setRange(0.01, 100.0)
            sp.setDecimals(3)
            sp.setSingleStep(0.1)
            sp.setValue(0.5)
            form.addRow(f"Spacing {axis}:", sp)
            spins.append(sp)
        chk_flip = QtWidgets.QCheckBox("Flip X/Y (MIRTK orientation)")
        chk_flip.setToolTip(
            "Swap the X and Y axes to match MIRTK's voxel-orientation convention."
        )
        form.addRow(chk_flip)
        bb = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return None
        spacing = (float(spins[0].value()), float(spins[1].value()), float(spins[2].value()))
        return spacing, bool(chk_flip.isChecked())

    def _prompt_export_flip(self) -> Optional[bool]:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Export options")
        form = QtWidgets.QFormLayout(dlg)
        chk_flip = QtWidgets.QCheckBox("Flip X/Y (MIRTK orientation)")
        chk_flip.setToolTip(
            "Swap the X and Y axes to match MIRTK's voxel-orientation convention."
        )
        form.addRow(chk_flip)
        form.addRow(QtWidgets.QLabel(
            "<i>Smoothing iterations and relaxation factor"
            "<br>are taken from the Segmentation panel.</i>"
        ))
        bb = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return None
        return bool(chk_flip.isChecked())

    # ==================================================================
    # Segmentation — state synchronisation
    # ==================================================================
    def _set_segmentation(self, img: sitk.Image) -> None:
        """Adopt a new SITK image as the active segmentation.

        The volume is re-indexed into LPS first. Slices, crosshairs, the
        brush and the plane gizmo are all placed at
        ``origin + index * spacing``, which is only where the voxel
        really is when the direction matrix is the identity; marching
        cubes, meanwhile, always honours the direction. Without this a
        volume stored in any other orientation draws its 3D surface and
        its slice planes in two different places. Saving writes the
        original orientation back, so the round trip is invisible.
        """
        img, self._seg_orientation = reorient_to_lps(img)
        if not is_axis_aligned(img):
            # Re-indexing permutes axes; it cannot rotate them. An oblique
            # volume keeps its residual rotation, so the slice planes stay
            # approximate — squaring them up would mean resampling.
            QtWidgets.QMessageBox.warning(
                self, "Oblique segmentation",
                "This volume's voxel axes are not aligned with the world "
                "axes. The slice views and the 3D surface may not line up "
                "exactly. Resample it to an axis-aligned grid to edit it "
                "accurately.")
        self._seg_sitk = img
        self._seg_array = sitk.GetArrayFromImage(img).astype(np.int32)  # (Z, Y, X)
        self._seg_origin = tuple(img.GetOrigin())
        self._seg_spacing = tuple(img.GetSpacing())
        self._seg_undo_stack.clear()
        self.seg_widget.set_undo_enabled(False)

        # Centre slice indices.
        nz, ny, nx = self._seg_array.shape
        self._seg_idx = {"axial": nz // 2, "sagittal": nx // 2, "coronal": ny // 2}

        # Switch the plotter to 4-quadrant layout (rebuilds widget).
        self._enter_segmentation_mode()

        self.act_seg_save.setEnabled(True)
        self.act_seg_to_vtk.setEnabled(True)
        self.act_seg_close.setEnabled(True)
        self.act_save.setEnabled(False)
        self._sync_menu_actions()
        self._set_section_visible("segmentation", True)
        #close other sections to tyding up left panel
        for other_sec in ["meshinfo","postproc","seeds","tagging","manual","clipping"]:
            self._set_section_visible(other_sec, False)
        self._wire_slice_pickers()
        self._refresh_slices(reset_camera=True)
        self._action_seg_update_3d()
        self._sync_close_action()

    def _offer_save_segmentation(self, question: str) -> bool:
        """Offer to write the volume to NIfTI; False means "abort the caller".

        Yes opens the save dialog; No goes on without writing; Cancel — and a
        cancelled save dialog, and a failed write — abort, so the volume is
        never dropped on the assumption that it was written. Shared by
        Segmentation → Close and Export to VTK, so the two offer it alike.
        """
        if self._seg_array is None:
            return True
        reply = QtWidgets.QMessageBox.question(
            self, "Save segmentation?", question,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
            | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Yes,
        )
        if reply == QtWidgets.QMessageBox.Cancel:
            return False
        if reply != QtWidgets.QMessageBox.Yes:
            return True
        fn = self._ask_segmentation_path()
        if not fn:
            return False
        self.recent_folder = Path(fn).resolve().parent
        return self._write_segmentation(fn)

    def _action_seg_close(self) -> None:
        """Segmentation → Close segmentation, offering to save it first."""
        if self._seg_dirty and not self._offer_save_segmentation(
                "The segmentation has been modified.\n\n"
                "Save it as a NIfTI file before closing it?"):
            return
        self._close_segmentation()

    def _close_segmentation(self) -> None:
        """Drop the active segmentation and revert the plotter to 1×1.

        The teardown alone — asking about unsaved edits is the caller's job,
        so the callers that already asked (File → Close, Export to VTK) do
        not ask twice.
        """
        if self._seg_plane_widget is not None or self.seg_widget.btn_plane.isChecked():
            try:
                self.plotter.clear_plane_widgets()
            except Exception:
                pass
            self._seg_plane_widget = None
            self.seg_widget.btn_plane.setChecked(False)
        self._seg_sitk = None
        self._seg_array = None
        self._seg_orientation = LPS
        self._seg_undo_stack.clear()
        self.seg_widget.set_undo_enabled(False)
        self._slice_actors = {}
        self.act_seg_save.setEnabled(False)
        self.act_seg_to_vtk.setEnabled(False)
        self.act_seg_close.setEnabled(False)
        self.act_save.setEnabled(self.loader.mesh is not None)
        self._sync_menu_actions()
        self._set_section_visible("segmentation", False)
        self._exit_segmentation_mode()
        for other_sec in ["meshinfo","postproc","seeds","tagging","manual","clipping"]:
            self._set_section_visible(other_sec, True)
        self._sync_close_action()
        self._clear_seg_dirty()
        self.statusBar().showMessage("Segmentation closed.")

    def _sync_sitk_from_array(self) -> None:
        """Push numpy edits back into the SITK image (preserves geometry)."""
        if self._seg_array is None or self._seg_sitk is None:
            return
        self._seg_sitk = sync_sitk_from_array(self._seg_array, self._seg_sitk)

    # ==================================================================
    # Segmentation — slice rendering
    # ==================================================================
    def _slice_imagedata(self, axis: str) -> Optional[pv.ImageData]:
        """Build a 2D pv.ImageData lying in its true world plane.

        Returns a one-cell-thick ImageData oriented perpendicular to the
        requested axis. Cell-data layout matches VTK's flat ordering
        (X fastest, then Y, then Z).
        """
        if self._seg_array is None:
            return None
        arr = self._seg_array  # shape (Z, Y, X)
        ox, oy, oz = self._seg_origin
        sx, sy, sz = self._seg_spacing
        nz, ny, nx = arr.shape

        if axis == "axial":
            k = int(np.clip(self._seg_idx["axial"], 0, nz - 1))
            slc = arr[k, :, :]                              # (Y, X), C-order: outer Y, inner X
            grid = pv.ImageData(
                dimensions=(nx + 1, ny + 1, 1),
                spacing=(sx, sy, 1.0),
                origin=(ox, oy, oz + k * sz),
            )
        elif axis == "sagittal":
            i = int(np.clip(self._seg_idx["sagittal"], 0, nx - 1))
            slc = arr[:, :, i]                              # (Z, Y), C-order: outer Z, inner Y
            # Cell index for dims=(1, ny+1, nz+1) is iy + iz*ny — matches.
            grid = pv.ImageData(
                dimensions=(1, ny + 1, nz + 1),
                spacing=(1.0, sy, sz),
                origin=(ox + i * sx, oy, oz),
            )
        else:  # coronal
            j = int(np.clip(self._seg_idx["coronal"], 0, ny - 1))
            slc = arr[:, j, :]                              # (Z, X), C-order: outer Z, inner X
            # Cell index for dims=(nx+1, 1, nz+1) is ix + iz*nx — matches.
            grid = pv.ImageData(
                dimensions=(nx + 1, 1, nz + 1),
                spacing=(sx, 1.0, sz),
                origin=(ox, oy + j * sy, oz),
            )
        grid.cell_data["label"] = slc.ravel(order="C").astype(np.float32)
        return grid

    def _refresh_slices(self, reset_camera: bool = False) -> None:
        if self._seg_array is None:
            return
        for axis in ORIENTATIONS:
            loc = self._view.roles[axis]
            self.plotter.subplot(*loc)
            prev = self._slice_actors.get(axis)
            if prev is not None:
                try:
                    self.plotter.remove_actor(prev, reset_camera=False)
                except Exception:
                    pass
            grid = self._slice_imagedata(axis)
            if grid is None:
                continue
            actor = self.plotter.add_mesh(
                grid,
                scalars="label",
                cmap=_discrete_cmap(_SEG_COLOR_LIST),
                clim=(0, 8),
                n_colors=9,
                show_edges=False,
                show_scalar_bar=False,
                name=f"slice_{axis}",
                reset_camera=False,
                pickable=True,
            )
            self._slice_actors[axis] = actor
            # Overlay slice index & axis label.
            idx = self._seg_idx[axis]
            self.plotter.add_text(
                f"{self._view.titles[axis]}  idx={idx}",
                font_size=9, color="yellow",
                name=title_actor_name(loc),
            )
            # Lock the slice view to its canonical orthographic orientation.
            self._set_slice_camera(axis, reset=reset_camera)

        # Crosshair lines on each slice indicating the other two planes.
        self._refresh_slice_crosshairs()
        # Translucent plane overlays on the 3D quadrant.
        self._refresh_3d_plane_overlays(reset_camera=reset_camera)
        self.plotter.render()

    def _set_slice_camera(self, axis: str, *, reset: bool) -> None:
        """Force the slice subplot to its canonical orthographic view.

        Called on every refresh so accidental drags can never leave a
        slice view rotated/panned out of alignment.
        """
        ren = self.plotter.renderer
        cam = ren.GetActiveCamera()
        cam.ParallelProjectionOn()
        ox, oy, oz = self._seg_origin
        sx, sy, sz = self._seg_spacing
        nz, ny, nx = self._seg_array.shape

        if axis == "axial":
            k = int(np.clip(self._seg_idx["axial"], 0, nz - 1))
            cx = ox + 0.5 * nx * sx
            cy = oy + 0.5 * ny * sy
            cz = oz + k * sz
            cam.SetFocalPoint(cx, cy, cz)
            cam.SetPosition(cx, cy, cz + max(nx * sx, ny * sy))
            cam.SetViewUp(0.0, 1.0, 0.0)
        elif axis == "sagittal":
            i = int(np.clip(self._seg_idx["sagittal"], 0, nx - 1))
            cx = ox + i * sx
            cy = oy + 0.5 * ny * sy
            cz = oz + 0.5 * nz * sz
            cam.SetFocalPoint(cx, cy, cz)
            cam.SetPosition(cx + max(ny * sy, nz * sz), cy, cz)
            cam.SetViewUp(0.0, 0.0, 1.0)
        else:  # coronal
            j = int(np.clip(self._seg_idx["coronal"], 0, ny - 1))
            cx = ox + 0.5 * nx * sx
            cy = oy + j * sy
            cz = oz + 0.5 * nz * sz
            cam.SetFocalPoint(cx, cy, cz)
            cam.SetPosition(cx, cy + max(nx * sx, nz * sz), cz)
            cam.SetViewUp(0.0, 0.0, 1.0)

        if reset:
            ren.ResetCamera()
        ren.ResetCameraClippingRange()

    # ------------------------------------------------------------------
    # Crosshair indicators on the three 2D slice quadrants.
    # ------------------------------------------------------------------
    # Color convention: each axis owns one colour everywhere.
    _AXIS_COLOR = {"axial": "#ff5555", "sagittal": "#55aaff", "coronal": "#55ff77"}

    def _refresh_slice_crosshairs(self) -> None:
        """Draw two crosshair lines per slice, marking the other two planes."""
        if self._seg_array is None:
            return
        ox, oy, oz = self._seg_origin
        sx, sy, sz = self._seg_spacing
        nz, ny, nx = self._seg_array.shape
        ix = int(np.clip(self._seg_idx["sagittal"], 0, nx - 1))
        iy = int(np.clip(self._seg_idx["coronal"], 0, ny - 1))
        iz = int(np.clip(self._seg_idx["axial"], 0, nz - 1))
        x_w = ox + ix * sx
        y_w = oy + iy * sy
        z_w = oz + iz * sz
        x_min, x_max = ox, ox + nx * sx
        y_min, y_max = oy, oy + ny * sy
        z_min, z_max = oz, oz + nz * sz

        # axis -> list of (other_axis, p0, p1) lines to draw.
        # Draw each line slightly off the slab so it isn't co-planar
        # (z-fighting with the image).
        eps = 1e-3
        plan = {
            "axial": [
                # Sagittal indicator: vertical line at x = x_w.
                ("sagittal", (x_w, y_min, z_w + eps), (x_w, y_max, z_w + eps)),
                # Coronal indicator: horizontal line at y = y_w.
                ("coronal",  (x_min, y_w, z_w + eps), (x_max, y_w, z_w + eps)),
            ],
            "sagittal": [
                # Coronal indicator: vertical line at y = y_w (in YZ plane).
                ("coronal",  (x_w + eps, y_w, z_min), (x_w + eps, y_w, z_max)),
                # Axial indicator: horizontal line at z = z_w.
                ("axial",    (x_w + eps, y_min, z_w), (x_w + eps, y_max, z_w)),
            ],
            "coronal": [
                # Sagittal indicator: vertical line at x = x_w.
                ("sagittal", (x_w, y_w + eps, z_min), (x_w, y_w + eps, z_max)),
                # Axial indicator: horizontal line at z = z_w.
                ("axial",    (x_min, y_w + eps, z_w), (x_max, y_w + eps, z_w)),
            ],
        }

        for axis, lines in plan.items():
            self.plotter.subplot(*self._view.roles[axis])
            for other_axis, p0, p1 in lines:
                actor_name = f"crosshair_{axis}_{other_axis}"
                try:
                    self.plotter.remove_actor(actor_name, reset_camera=False)
                except Exception:
                    pass
                line = pv.Line(p0, p1)
                self.plotter.add_mesh(
                    line,
                    color=self._AXIS_COLOR[other_axis],
                    line_width=2,
                    name=actor_name,
                    pickable=False,
                    reset_camera=False,
                    show_scalar_bar=False,
                )

    # ------------------------------------------------------------------
    # Translucent plane overlays on the 3D quadrant.
    # ------------------------------------------------------------------
    def _refresh_3d_plane_overlays(self, *, reset_camera: bool) -> None:
        """Show the three slice planes in 3D as α=0.5 textured quads."""
        if self._seg_array is None or self.plotter is None:
            return
        self._focus_3d()

        ox, oy, oz = self._seg_origin
        sx, sy, sz = self._seg_spacing
        nz, ny, nx = self._seg_array.shape

        # Reuse the same slice ImageData built for the 2D views.
        plane_specs = {
            "axial":    self._slice_imagedata("axial"),
            "sagittal": self._slice_imagedata("sagittal"),
            "coronal":  self._slice_imagedata("coronal"),
        }
        for axis, grid in plane_specs.items():
            actor_name = f"plane3d_{axis}"
            border_name = f"plane3d_{axis}_border"
            for name in (actor_name, border_name):
                try:
                    self.plotter.remove_actor(name, reset_camera=False)
                except Exception:
                    pass
            if grid is None:
                continue
            self.plotter.add_mesh(
                grid,
                scalars="label",
                cmap=_discrete_cmap(_SEG_COLOR_LIST),
                clim=(0, 8),
                n_colors=9,
                opacity=0.5,
                show_edges=False,
                show_scalar_bar=False,
                name=actor_name,
                reset_camera=False,
                pickable=False,
            )
            self.plotter.add_mesh(
                grid.outline(),
                color=self._AXIS_COLOR[axis],
                line_width=3,
                name=border_name,
                reset_camera=False,
                pickable=False,
            )

        if reset_camera:
            self.plotter.reset_camera()

    # ==================================================================
    # Segmentation — picking on slice planes
    # ==================================================================
    def _wire_slice_pickers(self) -> None:
        """Enable a single picker that dispatches to the clicked subplot.

        PyVista uses one shared picker per render window — re-enabling
        per-subplot raises ``Picking is already enabled``. Instead we
        capture each slice's renderer reference, then dispatch on click
        using FindPokedRenderer to identify which quadrant the click hit.
        """
        # Capture each slice subplot's renderer.
        self._slice_renderers: Dict[str, object] = {}
        for axis in ORIENTATIONS:
            self.plotter.subplot(*self._view.roles[axis])
            self._slice_renderers[axis] = self.plotter.renderer

        # Take the picker off any mesh-side tool still holding it. Entering
        # segmentation mode tears those down already, so this is normally a
        # no-op — it keeps every grab of the picker going through one place.
        self._release_picker()

        self.plotter.enable_point_picking(
            callback=self._on_slice_pick_dispatch,
            show_message=False,
            show_point=False,
            left_clicking=True,
            use_picker=True,
        )
        self._install_slice_observers()

    def _install_slice_observers(self) -> None:
        """Lock slice quadrants and bind mouse-wheel to step slice index.

        Uses high-priority observers on the interactor:
          * MouseWheelForward/Backward over a slice quadrant → step slice;
            the default zoom is suppressed via ``cmd.AbortFlagOn()`` so
            the trackball style (priority 0) never runs.
          * MouseMove while a drag state is active and the cursor is over
            a slice quadrant → terminate the drag (``StopState()``) and
            abort the event so no camera motion is applied.
          * Left/Middle/RightButtonPress is *not* observed — pyvista's
            picker fires on press and the trackball's drag-state setup
            is harmless if the matching MouseMove never reaches it.
        """
        self._uninstall_slice_observers()
        try:
            iren = self.plotter.interactor
        except Exception:
            return

        def axis_for(poked):
            for ax, ren in self._slice_renderers.items():
                if ren is poked:
                    return ax
            return None

        # Forward-declare to allow capturing IDs in callbacks.
        wheel_fwd_id = {"id": None}
        wheel_bwd_id = {"id": None}
        move_id      = {"id": None}
        btn_rgt_id   = {"id": None}
        btn_mid_id   = {"id": None}
        lbt_id       = {"id": None}

        def on_wheel_fwd(caller, _evt):
            x, y = caller.GetEventPosition()
            ax = axis_for(caller.FindPokedRenderer(x, y))
            if ax is None:
                return
            self._step_slice(ax, +1)
            cmd = caller.GetCommand(wheel_fwd_id["id"])
            if cmd is not None:
                cmd.AbortFlagOn()

        def on_wheel_bwd(caller, _evt):
            x, y = caller.GetEventPosition()
            ax = axis_for(caller.FindPokedRenderer(x, y))
            if ax is None:
                return
            self._step_slice(ax, -1)
            cmd = caller.GetCommand(wheel_bwd_id["id"])
            if cmd is not None:
                cmd.AbortFlagOn()

        def on_move(caller, _evt):
            style = caller.GetInteractorStyle()
            if style is None:
                return
            try:
                state = style.GetState()
            except Exception:
                return
            if state == 0:
                return  # idle hover — let it through
            x, y = caller.GetEventPosition()
            ax = axis_for(caller.FindPokedRenderer(x, y))
            if ax is None:
                return
            # Terminate the drag interaction so subsequent moves are idle.
            try:
                style.StopState()
            except Exception:
                pass
            # Re-snap the canonical slice camera in case any motion happened.
            self.plotter.subplot(*self._view.roles[ax])
            self._set_slice_camera(ax, reset=False)
            cmd = caller.GetCommand(move_id["id"])
            if cmd is not None:
                cmd.AbortFlagOn()

        def on_right_btn(caller, _evt):
            """Abort right-button press over slice viewports (prevents zoom/dolly)."""
            x, y = caller.GetEventPosition()
            if axis_for(caller.FindPokedRenderer(x, y)) is not None:
                cmd = caller.GetCommand(btn_rgt_id["id"])
                if cmd is not None:
                    cmd.AbortFlagOn()

        def on_mid_btn(caller, _evt):
            """Abort middle-button press over slice viewports (prevents pan)."""
            x, y = caller.GetEventPosition()
            if axis_for(caller.FindPokedRenderer(x, y)) is not None:
                cmd = caller.GetCommand(btn_mid_id["id"])
                if cmd is not None:
                    cmd.AbortFlagOn()

        def on_left_btn(caller, _evt):
            """Pick slice coordinate and abort so the trackball never enters ROTATE state."""
            if self._seg_array is None:
                return
            x, y = caller.GetEventPosition()
            poked = caller.FindPokedRenderer(x, y)
            ax = axis_for(poked)
            if ax is None:
                return  # 3D viewport — let all normal interactions proceed

            # Display → world via the slice renderer's camera (parallel projection).
            coord = vtk.vtkCoordinate()
            coord.SetCoordinateSystemToDisplay()
            coord.SetValue(float(x), float(y), 0.0)
            world = coord.GetComputedWorldValue(poked)
            world_xyz = np.array(world, dtype=float)

            # Override the axis perpendicular to the slice with the exact plane position
            # so brush painting and crosshair navigation use the correct layer.
            ox, oy, oz = self._seg_origin
            sx, sy, sz = self._seg_spacing
            if ax == "axial":
                world_xyz[2] = oz + self._seg_idx["axial"] * sz
            elif ax == "sagittal":
                world_xyz[0] = ox + self._seg_idx["sagittal"] * sx
            elif ax == "coronal":
                world_xyz[1] = oy + self._seg_idx["coronal"] * sy

            self._on_slice_clicked(ax, world_xyz)

            # Abort: the trackball never sees this press, so it cannot enter ROTATE state.
            cmd = caller.GetCommand(lbt_id["id"])
            if cmd is not None:
                cmd.AbortFlagOn()

        # Priority 10 — runs before the trackball style's priority-0 observers.
        wheel_fwd_id["id"] = iren.AddObserver("MouseWheelForwardEvent",  on_wheel_fwd, 10.0)
        wheel_bwd_id["id"] = iren.AddObserver("MouseWheelBackwardEvent", on_wheel_bwd, 10.0)
        move_id["id"]      = iren.AddObserver("MouseMoveEvent",          on_move,      10.0)
        btn_rgt_id["id"]   = iren.AddObserver("RightButtonPressEvent",   on_right_btn, 10.0)
        btn_mid_id["id"]   = iren.AddObserver("MiddleButtonPressEvent",  on_mid_btn,   10.0)
        lbt_id["id"]       = iren.AddObserver("LeftButtonPressEvent",    on_left_btn,  10.0)
        self._slice_observer_ids = [
            ("MouseWheelForwardEvent",  wheel_fwd_id["id"]),
            ("MouseWheelBackwardEvent", wheel_bwd_id["id"]),
            ("MouseMoveEvent",          move_id["id"]),
            ("RightButtonPressEvent",   btn_rgt_id["id"]),
            ("MiddleButtonPressEvent",  btn_mid_id["id"]),
            ("LeftButtonPressEvent",    lbt_id["id"]),
        ]

    def _uninstall_slice_observers(self) -> None:
        if self.plotter is None or not self._slice_observer_ids:
            self._slice_observer_ids = []
            return
        try:
            iren = self.plotter.interactor
            for _evt, oid in self._slice_observer_ids:
                try:
                    iren.RemoveObserver(oid)
                except Exception:
                    pass
        except Exception:
            pass
        self._slice_observer_ids = []

    def _step_slice(self, axis: str, direction: int) -> None:
        """Advance or retreat the active slice along *axis*."""
        if self._seg_array is None:
            return
        nz, ny, nx = self._seg_array.shape
        limits = {"axial": nz, "sagittal": nx, "coronal": ny}
        cap = limits[axis]
        new_idx = int(np.clip(self._seg_idx[axis] + direction, 0, cap - 1))
        if new_idx == self._seg_idx[axis]:
            return
        self._seg_idx[axis] = new_idx
        self._refresh_slices()
        self.statusBar().showMessage(
            f"{axis} slice → {new_idx} / {cap - 1}"
        )

    def _on_slice_pick_dispatch(self, world_xyz, *args) -> None:
        """Route a pick event to the slice whose renderer was clicked."""
        if self._seg_array is None or not self._slice_renderers:
            return
        # Resolve which renderer the click landed in.
        poked = None
        try:
            iren = self.plotter.interactor  # QVTKRenderWindowInteractor
            x, y = iren.GetEventPosition()
            poked = iren.FindPokedRenderer(x, y)
        except Exception:
            poked = self.plotter.renderer
        for axis, ren in self._slice_renderers.items():
            if ren is poked:
                self._on_slice_clicked(axis, np.asarray(world_xyz))
                return
        # Click outside the three slice quadrants (e.g. on the 3D view) — ignore.

    def _on_slice_clicked(self, axis: str, world_xyz: np.ndarray) -> None:
        if self._seg_array is None:
            return
        if self._paint_active:
            self._apply_brush(world_xyz, axis)
        else:
            self._update_other_slices_from_click(axis, world_xyz)
        self._refresh_slices()

    def _update_other_slices_from_click(self, axis: str, world_xyz: np.ndarray) -> None:
        """Move the orthogonal slice indices to where the user clicked."""
        ix, iy, iz = self._world_to_index(world_xyz)
        if axis == "axial":
            self._seg_idx["sagittal"] = ix
            self._seg_idx["coronal"] = iy
        elif axis == "sagittal":
            self._seg_idx["axial"] = iz
            self._seg_idx["coronal"] = iy
        elif axis == "coronal":
            self._seg_idx["axial"] = iz
            self._seg_idx["sagittal"] = ix
        self.statusBar().showMessage(
            f"Slice idx — axial:{self._seg_idx['axial']} "
            f"sagittal:{self._seg_idx['sagittal']} "
            f"coronal:{self._seg_idx['coronal']}"
        )

    def _world_to_index(self, world_xyz: np.ndarray) -> Tuple[int, int, int]:
        """Convert world XYZ to clamped (i, j, k) voxel indices."""
        ox, oy, oz = self._seg_origin
        sx, sy, sz = self._seg_spacing
        nz, ny, nx = self._seg_array.shape
        ix = int(np.clip(round((world_xyz[0] - ox) / sx), 0, nx - 1))
        iy = int(np.clip(round((world_xyz[1] - oy) / sy), 0, ny - 1))
        iz = int(np.clip(round((world_xyz[2] - oz) / sz), 0, nz - 1))
        return ix, iy, iz

    # ==================================================================
    # Segmentation — brush painting
    # ==================================================================
    def _action_seg_paint_toggled(self, on: bool) -> None:
        self._paint_active = on
        msg = "Paint mode active — click a slice to apply brush." if on \
            else "Paint mode off — clicks navigate slices."
        self.statusBar().showMessage(msg)

    def _apply_brush(self, world_xyz: np.ndarray, axis: str) -> None:
        self._seg_push_undo()
        ix, iy, iz = self._world_to_index(world_xyz)
        radius = self.seg_widget.brush_radius()
        depth_3d = self.seg_widget.is_3d_brush()
        depth = self.seg_widget.brush_depth()
        shape = self.seg_widget.brush_shape()
        actual_label = self.seg_widget.actual_label()
        new_label    = self.seg_widget.new_label()

        nz, ny, nx = self._seg_array.shape

        # Index-space half-extents along each axis.
        hx, hy, hz = radius, radius, radius
        if not depth_3d:
            # 2D: collapse extent perpendicular to the click plane.
            if axis == "axial":
                hz = 0
            elif axis == "sagittal":
                hx = 0
            elif axis == "coronal":
                hy = 0
        else:
            # 3D: extend `depth` voxels along the orthogonal axis (centred on click).
            half = max(0, depth // 2)
            if axis == "axial":
                hz = half
            elif axis == "sagittal":
                hx = half
            elif axis == "coronal":
                hy = half

        x0, x1 = max(0, ix - hx), min(nx - 1, ix + hx)
        y0, y1 = max(0, iy - hy), min(ny - 1, iy + hy)
        z0, z1 = max(0, iz - hz), min(nz - 1, iz + hz)

        zz, yy, xx = np.ogrid[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1]
        dx = (xx - ix).astype(np.float32)
        dy = (yy - iy).astype(np.float32)
        dz = (zz - iz).astype(np.float32)

        if shape == "sphere":
            mask = (dx * dx + dy * dy + dz * dz) <= float(radius * radius)
        elif shape == "square":
            mask = np.ones_like(dz + dy + dx, dtype=bool)
        else:  # cylinder — radial in the click plane, full extent along orthogonal axis.
            if axis == "axial":
                mask = (dx * dx + dy * dy) <= float(radius * radius)
                mask = np.broadcast_to(mask, (z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1)).copy()
            elif axis == "sagittal":
                mask = (dy * dy + dz * dz) <= float(radius * radius)
                mask = np.broadcast_to(mask, (z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1)).copy()
            else:
                mask = (dx * dx + dz * dz) <= float(radius * radius)
                mask = np.broadcast_to(mask, (z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1)).copy()

        sub = self._seg_array[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1]
        paint_mask = mask & (sub == actual_label)
        sub[paint_mask] = new_label
        self._seg_array[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1] = sub
        self.statusBar().showMessage(
            f"Painted {shape} r={radius} ({'3D' if depth_3d else '2D'}) "
            f"label {actual_label}→{new_label} at ({ix},{iy},{iz})"
        )

    # ==================================================================
    # Segmentation — undo
    # ==================================================================
    def _seg_push_undo(self) -> None:
        if self._seg_array is None:
            return
        self._seg_undo_stack.append(self._seg_array.copy())
        self._mark_seg_dirty()
        if len(self._seg_undo_stack) > 2:
            self._seg_undo_stack.pop(0)
        self.seg_widget.set_undo_enabled(True)

    def _action_seg_undo(self) -> None:
        if not self._seg_undo_stack:
            return
        self._seg_array = self._seg_undo_stack.pop()
        self._mark_seg_dirty()
        self._sync_sitk_from_array()
        self._refresh_slices()
        self.seg_widget.set_undo_enabled(bool(self._seg_undo_stack))
        self.statusBar().showMessage("Undo applied.")

    # ==================================================================
    # Segmentation — morphology / fill holes / 3D refresh
    # ==================================================================
    def _action_seg_morphology(self, op: str) -> None:
        if self._seg_array is None:
            return
        self._sync_sitk_from_array()
        radius = list(self.seg_widget.kernel_radius())
        if all(r == 0 for r in radius):
            self.statusBar().showMessage("Kernel radius is 0 on every axis — nothing to do.")
            return
        self._seg_push_undo()
        try:
            mask = binary_mask_image(self._seg_sitk)
            if op == "dilate":
                out = sitk.BinaryDilate(mask, radius, kernelType=sitk.sitkBox)
            elif op == "erode":
                out = sitk.BinaryErode(mask, radius, kernelType=sitk.sitkBox)
            elif op == "morph_open":
                out = sitk.BinaryDilate(sitk.BinaryErode(mask, radius,kernelType=sitk.sitkBox), radius,kernelType=sitk.sitkBox)
            elif op == "morph_close":
                out = sitk.BinaryErode(sitk.BinaryDilate(mask, radius,kernelType=sitk.sitkBox), radius,kernelType=sitk.sitkBox)
            else:
                raise Exception(f"{op} not known")

            # Erosion — and the erode half of an opening — takes `radius`
            # voxels off every side, so a structure thinner than twice the
            # radius vanishes. That is arithmetic, not a fault, but losing
            # a segmentation to it without being asked is not something to
            # discover through the undo button.
            before = int(np.count_nonzero(sitk.GetArrayFromImage(mask)))
            after = int(np.count_nonzero(sitk.GetArrayFromImage(out)))
            limit = SEG_SHRINK_WARN_FRACTION.get(op)
            if limit is not None and before and after < limit * before:
                left = ("nothing at all" if after == 0
                        else f"{after:,} of {before:,} voxels "
                             f"({100.0 * after / before:.1f}%)")
                why = ("An opening erodes and then dilates, and anything "
                       "thinner than twice the radius is gone before the "
                       "dilation runs — so on a thin wall it removes the "
                       "wall rather than smoothing it."
                       if op == "morph_open" else
                       "Erosion removes the radius from every side, so "
                       "anything thinner than twice it disappears.")
                answer = QtWidgets.QMessageBox.question(
                    self, "This removes most of the segmentation",
                    f"A {op.replace('morph_', '')} at radius "
                    f"x={radius[0]}, y={radius[1]}, z={radius[2]} leaves "
                    f"{left}.\n\n{why} A myocardial wall is often only "
                    f"two or three voxels thick at 1 mm spacing.\n\n"
                    f"Apply it anyway?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
                    QtWidgets.QMessageBox.Cancel)
                if answer != QtWidgets.QMessageBox.Yes:
                    self._seg_undo_stack.pop()
                    self.seg_widget.set_undo_enabled(
                        bool(self._seg_undo_stack))
                    self.statusBar().showMessage(
                        f"{op} cancelled — the segmentation is unchanged.")
                    return

            self._seg_sitk = sitk.Cast(out, self._seg_sitk.GetPixelID())

        except Exception as exc:
            self._seg_undo_stack.pop()
            self.seg_widget.set_undo_enabled(bool(self._seg_undo_stack))
            QtWidgets.QMessageBox.critical(self, "Morphology failed", str(exc))
            return
        self._seg_array = sitk.GetArrayFromImage(self._seg_sitk).astype(np.int32)
        self._refresh_slices()
        self.statusBar().showMessage(
            f"Binary {op} (radius x={radius[0]}, y={radius[1]}, z={radius[2]}) applied."
        )

    def _action_seg_fill_holes(self) -> None:
        if self._seg_array is None:
            return
        self._sync_sitk_from_array()
        self._seg_push_undo()
        try:
            mask = binary_mask_image(self._seg_sitk)
            filled = sitk.BinaryFillhole(mask)
            self._seg_sitk = sitk.Cast(filled, self._seg_sitk.GetPixelID())
        except Exception as exc:
            self._seg_undo_stack.pop()
            self.seg_widget.set_undo_enabled(bool(self._seg_undo_stack))
            QtWidgets.QMessageBox.critical(self, "Fill holes failed", str(exc))
            return
        self._seg_array = sitk.GetArrayFromImage(self._seg_sitk).astype(np.int32)
        self._refresh_slices()
        self.statusBar().showMessage("Holes filled.")

    def _action_seg_convert_all(self, actual_label: int, new_label: int) -> None:
        if self._seg_array is None:
            return
        count = int(np.sum(self._seg_array == actual_label))
        if count == 0:
            self.statusBar().showMessage(
                f"No voxels with label {actual_label} found — nothing to do."
            )
            return
        self._seg_push_undo()
        self._seg_array[self._seg_array == actual_label] = new_label
        self._sync_sitk_from_array()
        self._refresh_slices()
        self.statusBar().showMessage(
            f"Converted {count} voxel(s) from label {actual_label} to label {new_label}."
        )

    def _action_seg_plane_toggle(self, on: bool) -> None:
        """Show/hide a freely orientable plane in the 3D quadrant.

        The plane is the selector for a half-space relabel: its callback keeps
        the current centre and normal, which ``_action_seg_plane_apply`` reads.
        """
        if self._seg_plane_widget is not None:
            try:
                self.plotter.clear_plane_widgets()
            except Exception:
                pass
            self._seg_plane_widget = None
        if not on or self._seg_array is None:
            self.plotter.render()
            return

        ox, oy, oz = self._seg_origin
        sx, sy, sz = self._seg_spacing
        nz, ny, nx = self._seg_array.shape
        bounds = (ox, ox + (nx - 1) * sx, oy, oy + (ny - 1) * sy,
                  oz, oz + (nz - 1) * sz)
        centre = (ox + 0.5 * (nx - 1) * sx, oy + 0.5 * (ny - 1) * sy,
                  oz + 0.5 * (nz - 1) * sz)
        self._seg_plane_normal = (0.0, 0.0, 1.0)
        self._seg_plane_point = centre

        def _on_plane(normal, origin):
            self._seg_plane_normal = tuple(float(v) for v in normal)
            self._seg_plane_point = tuple(float(v) for v in origin)

        self._focus_3d()
        try:
            self._seg_plane_widget = self.plotter.add_plane_widget(
                _on_plane, normal=self._seg_plane_normal, origin=centre,
                bounds=bounds, factor=1.1, implicit=True,
                outline_translation=False, tubing=False,
                # Left unset, pyvista colours the normal arrow and the outline
                # from the theme font colour — black, and so invisible against
                # the black viewport. The arrow is how the user reads which
                # half-space gets relabelled, so it has to be visible.
                color="white",
            )
        except Exception as exc:
            self.seg_widget.btn_plane.setChecked(False)
            QtWidgets.QMessageBox.warning(
                self, "Plane relabel",
                f"Could not create the plane widget in this view:\n{exc}")
            return
        self.plotter.render()
        self.statusBar().showMessage(
            "Orient the plane, set Actual/New label, then 'Apply plane relabel'. "
            "The normal side is relabelled.")

    def _action_seg_plane_apply(self) -> None:
        """Relabel Actual→New on the normal side of the current plane."""
        if self._seg_array is None or self._seg_plane_normal is None:
            return
        actual = self.seg_widget.actual_label()
        new = self.seg_widget.new_label()
        out = relabel_halfspace(
            self._seg_array, self._seg_origin, self._seg_spacing,
            self._seg_plane_point, self._seg_plane_normal, actual, new)
        changed = int(np.count_nonzero(out != self._seg_array))
        if changed == 0:
            self.statusBar().showMessage(
                f"No label-{actual} voxels on the plane's normal side — nothing to do.")
            return
        self._seg_push_undo()
        self._seg_array = out
        self._sync_sitk_from_array()
        self._refresh_slices()
        self._action_seg_update_3d()
        self.seg_widget.set_undo_enabled(True)
        self.statusBar().showMessage(
            f"Relabelled {changed} voxel(s) from {actual} to {new} on the plane's "
            "normal side.")

    def _action_seg_update_3d(self) -> None:
        """Refresh the 3D-quadrant rendering from the current voxel volume.

        Renders one surface actor per present label (1–8), each coloured by
        SEG_LABEL_COLORS. Rendering-only: does not touch the mesh, tagger, or
        save state.
        """
        if self._seg_array is None:
            return

        present_labels = [int(v) for v in np.unique(self._seg_array) if int(v) > 0]
        self.statusBar().showMessage(
            f"Rebuilding 3D rendering (labels {present_labels})…"
        )
        QtWidgets.QApplication.processEvents()
        self._sync_sitk_from_array()

        filt_stdev = list(self.seg_widget.gfilt_standard_deviation())
        filt_rfact = list(self.seg_widget.gfilt_radius_factor())

        polys: Dict[int, vtk.vtkPolyData] = {}
        for lbl in present_labels:
            try:
                polys[lbl] = segmentation_to_polydata(
                    self._seg_sitk,
                    flip=False,
                    filt_stdev=filt_stdev,
                    filt_rfact=filt_rfact,
                    label=lbl,
                )
            except Exception as exc:
                QtWidgets.QMessageBox.critical(
                    self, f"Update 3D failed (label {lbl})", str(exc)
                )
                return

        self._focus_3d()
        if self._mesh_actor is not None:
            try:
                self.plotter.remove_actor(self._mesh_actor, reset_camera=False)
            except Exception:
                pass
            self._mesh_actor = None
        for actor in self._seg_3d_actors:
            try:
                self.plotter.remove_actor(actor, reset_camera=False)
            except Exception:
                pass
        self._seg_3d_actors = []

        for lbl, poly in polys.items():
            color = SEG_LABEL_COLORS.get(lbl, "#d9d9d9")
            actor = self.plotter.add_mesh(
                pv.wrap(poly),
                color=color,
                show_edges=False,
                name=f"seg_surface_lbl{lbl}",
                reset_camera=False,
                show_scalar_bar=False,
            )
            self._seg_3d_actors.append(actor)

        self.plotter.reset_camera()
        self.plotter.render()
        self.statusBar().showMessage("3D rendering updated from segmentation.")

    # ------------------------------------------------------------------
    # Help menu
    # ------------------------------------------------------------------
    def _action_help_getting_started(self) -> None:
        help_dialogs.HelpDialog(
            "Getting started", help_dialogs.GETTING_STARTED_HTML, self).exec_()

    def _action_help_shortcuts(self) -> None:
        help_dialogs.HelpDialog(
            "Keyboard & mouse", help_dialogs.SHORTCUTS_HTML, self).exec_()

    def _action_help_docs(self) -> None:
        """Open the docs: a local ``mkdocs build`` if present (offline), else
        the online repository."""
        index = help_dialogs.local_docs_index()
        url = (QtCore.QUrl.fromLocalFile(index) if index
               else QtCore.QUrl(help_dialogs.DOCS_URL))
        QtGui.QDesktopServices.openUrl(url)

    def _action_about(self) -> None:
        help_dialogs.AboutDialog(__version__, self).exec_()


# ---------------------------------------------------------------------------
def _discrete_cmap(hex_colors):
    from matplotlib.colors import ListedColormap
    return ListedColormap(hex_colors)


def _eam_lookup_table(cmap_name: str, lo: float, hi: float,
                      bar_lo: float, bar_hi: float, n_bands: int):
    """Colour table for an EAM field, spanning ``bar_lo..bar_hi``.

    The table covers the *union* of the data range and the chosen min/max, so
    the bar keeps showing data that falls outside the chosen range instead of
    rescaling to it. Inside ``lo..hi`` it is ``cmap_name`` in ``n_bands``
    steps; below ``lo`` a flat brown and above ``hi`` a flat magenta. When the
    chosen range covers the data, ``bar_lo/bar_hi`` are ``lo/hi`` and neither
    flat band exists — the ordinary fixed-range colour map.
    """
    from matplotlib import colormaps
    from pyvista import Color

    span, inner = bar_hi - bar_lo, hi - lo
    # Enough entries that the coloured part still resolves n_bands steps, since
    # it only occupies inner/span of the table. Capped: a very narrow range
    # over a wide bar would otherwise ask for a huge table.
    total = n_bands
    if span > inner > 0:
        total = int(round(n_bands * span / inner))
    total = int(min(max(total, n_bands), 4096))

    cmap = colormaps[cmap_name]
    below, above = Color(EAM_BELOW_COLOR).float_rgb, Color(EAM_ABOVE_COLOR).float_rgb

    lut = pv.LookupTable()
    lut.SetNumberOfTableValues(total)
    lut.SetTableRange(bar_lo, bar_hi)
    for i in range(total):
        value = bar_lo + (i + 0.5) * span / total
        if value < lo:
            rgb = below
        elif value > hi:
            rgb = above
        else:
            frac = 0.0 if inner <= 0 else (value - lo) / inner
            band = min(int(frac * n_bands), n_bands - 1)   # quantise to n_bands
            rgb = cmap((band + 0.5) / n_bands)[:3]
        lut.SetTableValue(i, rgb[0], rgb[1], rgb[2], 1.0)
    lut.SetNanColor(*Color("lightgrey").float_rgb, 1.0)
    return lut


def _region_legend(tags: np.ndarray, anatomical: bool = True,
                   mapping: "Optional[Dict[int, str]]" = None):
    """The colour table and names the Regions view should draw *tags* with.

    ``anatomical=False`` skips the atrial table outright: a material region
    that happens to be numbered 11 is not a vein.

    Two cases, because one table cannot serve both.

    An **atrial** tagging — every value a label the workflow defines —
    gets the full six-entry legend in the anatomical colours, whether or
    not each region has been tagged yet. That legend doubles as a key to
    what tagging will produce, so it lists what is missing too.

    **Anything else** — a mesh arriving with its own labelling, such as a
    ventricular mesh whose 1 is the left ventricle and 2 the right — gets
    a legend built from the values actually present, named by number and
    coloured from
    :data:`FALLBACK_TAG_COLORS`. Naming those after pulmonary veins would
    be false, and folding them into the body colour (which is what a
    fixed table does to a value it does not know) leaves the mesh a
    single flat grey with no hint that it carries a labelling at all.

    A **tag map** (``mapping``, see :mod:`ccdaf.core.tag_map`) names the
    values it covers instead of their numbers: a ventricular mesh shows
    "LV" and "RV", a four-chamber mesh its chambers. A known meaning keeps
    its own colour. A map that agrees with the atrial scheme changes
    nothing, so a confirmed atrial map keeps the full atrial legend.

    Returns ``(tags_in_order, colours, {index: name})``.
    """
    present = {int(t) for t in np.unique(tags)}
    if not anatomical:
        mapping = None
    # Triangles left unassigned by tagging (until it is accepted) do not
    # make a tagging stop being atrial: they get an entry of their own.
    labelled = present - {UNASSIGNED}
    atria = (atrial_labels.legend_atria(labelled)
             if anatomical and labelled
             and tag_map.follows_atrial_scheme(mapping, labelled) else None)
    if atria:
        # Every label of each atrium tagged (a fresh mesh, body 1 only, is
        # the left atrium); both legends when the mesh holds both.
        ordered = sorted(v for a in atria for v in a.values)
        colours = [LABEL_COLORS[t] for t in ordered]
        names = {j: _label_name(t) for j, t in enumerate(ordered)}
        if UNASSIGNED in present:
            ordered = [UNASSIGNED] + ordered
            colours = [UNASSIGNED_COLOUR] + colours
            names = {0: "unassigned",
                     **{j + 1: n for j, n in names.items()}}
        return ordered, colours, names

    ordered = sorted(present) or [BODY_LABEL]
    colours = [FALLBACK_TAG_COLORS[i % len(FALLBACK_TAG_COLORS)]
               for i in range(len(ordered))]
    for j, t in enumerate(ordered):
        known = tag_map.color_of(tag_map.name_of(t, mapping))
        if known is not None:
            colours[j] = known
    names = {j: tag_map.name_of(t, mapping) for j, t in enumerate(ordered)}
    return ordered, colours, names


#: Legend colour of triangles tagging could not decide (UNASSIGNED).
UNASSIGNED_COLOUR: str = "#404040"


#: Legend colour of each surface label. Fixed, so a surface keeps its
#: colour whichever others are present.
SURFACE_LABEL_COLORS: Dict[int, str] = {
    SURFACE_UNLABELLED: "#bdbdbd",
    SURFACE_BASE: "#ffd92f",
    SURFACE_EPI: "#66c2a5",
    SURFACE_LV_ENDO: "#fc8d62",
    SURFACE_RV_ENDO: "#8da0cb",
    SURFACE_LA_ENDO: "#e78ac3",
    SURFACE_RA_ENDO: "#a6d854",
}


def _surface_label_legend(labels: np.ndarray):
    """Colours and names for a ``surfaceLabel`` view: base, epicardium, ….

    Built from the labels present, each in its fixed colour and named, so
    the legend says "epicardium" rather than 2. Returns the same triple as
    :func:`_region_legend`.
    """
    ordered = sorted({int(t) for t in np.unique(labels)}) or [SURFACE_UNLABELLED]
    colours = [SURFACE_LABEL_COLORS.get(
        t, FALLBACK_TAG_COLORS[i % len(FALLBACK_TAG_COLORS)])
        for i, t in enumerate(ordered)]
    atrial = surface_is_atrial(ordered)
    names = {j: surface_label_name(t, atrial) for j, t in enumerate(ordered)}
    return ordered, colours, names


def _label_values(mesh, field: str):
    """Per-cell values of a label *field*, whichever association it is on.

    A label field is not always cell data. A volume stores its surface
    labels per **node**, because the boundary they describe is rebuilt
    every time the volume changes, so a labelling read back from a file
    arrives on the points. Each face then takes the label its three nodes
    agree on; a face whose nodes disagree is unlabelled rather than an
    average, since the average of two labels is a value that means
    nothing.

    ``None`` when the mesh does not carry the field at all.
    """
    if field in mesh.cell_data:
        return np.asarray(mesh.cell_data[field], dtype=int)
    # The membership mask is preferred over the plain labels, because it
    # rebuilds every face exactly: a node on a seam belongs to both
    # surfaces there, where a single label has to pick one and leaves the
    # faces around it disagreeing, and so unlabelled.
    if (field in (LABEL_FIELD, LABEL_MASK_FIELD)
            and LABEL_MASK_FIELD in mesh.point_data):
        return surface_faces_from_mask(
            mesh, mesh.point_data[LABEL_MASK_FIELD]).astype(int)
    if field in mesh.point_data:
        return surface_face_labels(
            mesh, mesh.point_data[field]).astype(int)
    return None


def _label_name(tag: int) -> str:
    return atrial_labels.NAMES.get(int(tag), str(tag))


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """The command-line parser: one optional file to open on start-up."""
    parser = argparse.ArgumentParser(
        prog="ccdaf",
        description="CCDAF — Cardiac Clinical Data Analysis Framework.",
    )
    parser.add_argument(
        "path", nargs="?", metavar="PATH",
        help="data file to open on start-up: a surface mesh (.vtk, .vtp, "
             ".ply, .stl, .obj), a .pkl/.pickle bundle, or a .nii/.nii.gz "
             "segmentation. Opens the same way as File → Load data.",
    )
    parser.add_argument(
        "--version", action="version", version=f"ccdaf {__version__}")
    return parser


def main(argv: "Optional[list]" = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.path is not None and not Path(args.path).exists():
        # Fail on the command line rather than behind a modal dialog the
        # window would raise a moment after it appeared.
        print(f"ccdaf: no such file: {args.path}", file=sys.stderr)
        return 2
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = CCDAF(initial_data=args.path)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
