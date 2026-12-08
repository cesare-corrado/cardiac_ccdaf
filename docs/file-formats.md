# File formats

## Region labels (`elemTag`)

Tags live in the mesh's `elemTag` **cell** array:

![Region labels](assets/img/region-legend.png){ width="320" }

| Label | Region |
|---|---|
| 11 | LSPV |
| 13 | LIPV |
| 15 | RSPV |
| 17 | RIPV |
| 19 | LAA |
| 1  | body (background) |
| −1 | unassigned (internal; becomes body on *Accept tagging*) |

## Tag names (`tagMap`)

What each `elemTag` number means ("LV", "LA body", "LSPV", …), as set in
**Actions → Tag names…** (see [Tag names](user-guide/tag-names.md)). A `.vtk`
file stores it as **field data** named `tagMap`: one string holding a JSON
object from tag number to the tag's name, chamber and role, for example
`{"21": {"name": "LSPV ring", "chamber": "LA", "role": "vein"}}`. It is
written only when names have been confirmed, and a file without it loads as
before.

### Opening rims (`openingTag`)

**Actions → Extract chambers…** removes the caps and valves of a tagged
mesh and writes a **point** array `openingTag` on the kept volume: each node
of a face the tissue shared with a removed cap or valve carries that cap's
tag, and every other node 0. **Label atrial surfaces** reads it to find the
rims (see [Atrial surfaces](user-guide/atrial-surfaces.md)). It is saved
with the volume.

### Source ids (`sourcePoint`, `sourceCell`)

**Actions → Extract chambers…** also writes, for each node and element of
the kept volume, its id in the mesh it was extracted from: the **point**
array `sourcePoint` and the **cell** array `sourceCell`. When a volume was
extracted from an extracted volume, the ids still refer to the first mesh.
**Merge into source mesh…** uses them to find the elements again (see
[Merging back](user-guide/atrial-surfaces.md#merging-back-into-the-four-chamber-mesh)).
They are saved with the volume and not offered for colouring.

Extraction also writes the **point** array `sourceInterface` (1 on a node
the kept tissue shares with the rest of the source mesh, 0 elsewhere) and
the **field data** `sourceCells` (the ids of every extracted element). A
remesh that keeps the interface keeps both, and the ids of the nodes that
stayed put; its new nodes have `sourcePoint` -1 and every element
`sourceCell` -1. The merge then replaces the elements listed in
`sourceCells` (see
[Remeshing an extracted atrium](user-guide/atrial-surfaces.md#remeshing-an-extracted-atrium)).

### Neighbours (`contactTag`)

Extraction also writes the **point** array `contactTag`: on each node the
kept tissue shares with something left behind other than a cap or a valve
(tissue of another chamber, a great vessel, a plane), that neighbour's tag;
0 elsewhere. A node on two neighbours takes the one with more tetrahedra
there. A second extraction keeps the first mesh's neighbours, and a remesh
that keeps the interface keeps the array. Compute UAC reads it to side a
right atrium that has no CS and no appendage (see
[UAC](user-guide/uac.md#without-the-cs-or-the-appendage)). It is saved with
the volume and not offered for colouring.

### Not computed (`-32000`)

A field the merge adds to the four-chamber mesh reads "not computed"
outside the atrium: NaN for decimal fields, and -32000 for integer fields.

### Previous tags (`sourceTag`, `sourceTagMap`)

**Actions → Apply to volume** rewrites `elemTag` in ccdaf's atrial labels.
When the volume had tag names, the tags it had before are kept as the cell
array `sourceTag`, and their names as the field `sourceTagMap` (the same
JSON as `tagMap`).

### Tag names file (`.json`)

**Save…** in the Tag names dialog writes the same JSON object to a file of
its own. **Load…** reads three forms:

| Form | Example | Chamber and role |
|---|---|---|
| ccdaf's own | `{"21": {"name": "LSPV ring", "chamber": "LA", "role": "vein"}}` | as written |
| names only | `{"21": "LSPV ring"}` | from the name |
| name to number | `{"LSPV_ring": 21, "LSPV": 11}` | from the name |

The name-to-number form is how four-chamber cohorts ship their tags
(`tags_lvrv.json`). Its names are translated: `LA` becomes "LA body",
`PV` "Pulmonary valve", and a bare vein name such as `LSPV` is the cap that
closes the vein ("LSPV cap"), since the vein tissue is the ring
(`LSPV_ring`, "LSPV ring"). When two names share a number, the first wins.

## Material regions (`tissueTag`)

**Actions → Assign tissue property** writes `tissueTag`, an integer **cell**
array: one material ID per element, for a simulation to assign properties by.
Every element carries an ID and none is negative. The IDs are whatever the
dialog was given (by default 0 for healthy tissue, 1 to N for the region rows,
and each excluded `elemTag` value its own number), so unlike `elemTag` they
carry no fixed meaning. See [Tissue properties](user-guide/tissue-properties.md).

As with `elemTag`, a surface VTK stores it as `float32` and a volume keeps it
as an integer. CCDAF recognises it by name either way, so it is never offered
as a field to classify by.

## Meshes — `.vtk`

Triangular surfaces and tetrahedral volumes are read/written through
`ccdaf.io.vtkfunctions`. `read_dataset` returns what the file holds — a
surface as polydata, a volume as an unstructured grid — while `readvtk`
returns a surface whatever the file held, reducing a volume to its boundary.
`writevtk` picks its writer from the dataset it is given.

- **Encoding:** legacy ASCII, legacy binary, and XML are supported. The project
  default on save is ASCII.
- **No-data / NaN:** binary and XML `.vtk` carry `NaN` natively. The legacy
  **ASCII** reader cannot parse a `nan` token — the first one trips the stream
  and every value after it misreads — so CCDAF writes a sentinel on ASCII export
  and restores it to `NaN` on import. If a downstream tool (e.g. ParaView) must
  read the file, prefer **binary** to keep `NaN` intact.

## Seeds — `.json` / `.pkl`

- **`.json`** — human-readable `{"seed_LA": {name: [x, y, z], ...}}`. Stores
  **coordinates only**, no vertex ids, so seeds reload onto a clipped or refined
  mesh (each snapped to the nearest surface point). Every seed type uses the
  same layout under its own key: the right-atrial seeds under `seed_RA`. A
  file that still carries the retired `landmarks_LA_UAC` set loads, with that
  set ignored.
- **`.pkl`** — the seeds alongside a Carto-dict surface.

!!! note "The `seeds` key was renamed"

    The six-seed set is written under `seed_LA`; it used to be `seeds`. Both
    spellings are accepted on read (`seed` too), and CCDAF says in the status
    bar when it read a file under the old key. Saving writes `seed_LA`, so a
    file converts the first time you save it.

## Volumes — `.vtk`

A legacy `.vtk` holding an unstructured grid of tetrahedra is kept whole.
Saving writes the volume back with every array it carried, at its original
precision — unlike the surface path, nothing is cast to `float32` and no
`Normals` are computed, because both of those exist to satisfy the downstream
surface format and a volume has no such reader. An integer `elemTag` stays an
integer, and a fibre field stays whatever it was.

A volume **cannot** be saved as a `.pkl` bundle. The bundle stores a Carto
surface dictionary — points, triangles and vertex colours — and there is
nowhere in it to put tetrahedra; a bundle holding only the boundary would be
a quiet way to lose the volume. The option is greyed out in the save dialog
rather than left to fail.

## Session bundles — `.pkl`

A **File → Save data** bundle packs the surface, tagging, every completed point
set (each under its seed type's own key) and electrodes together, so a session
round-trips in one file (`read_bundle` / write path in
`ccdaf.core.eam_loader`).

A set appears **only when it has been completed**. That is load-bearing, not
tidiness: nothing in the file says which anatomy it holds, so an absent key has
to mean absent. A ventricular mesh therefore carries no `seed_LA` key, and an
atrial one carries no right-atrial key, rather than each carrying an empty one
that a reader would take at face value.

**Other cell fields.** The Carto surface dictionary only has room for vertex
values, so every other chosen cell field (`tissueTag`, and `Normals` if ticked)
is stored under one `cell_fields` key: a dictionary from name to one value per
triangle. `elemTag` keeps its own key and is never read from `cell_fields`.
Bundles written before the key existed load exactly as before, and an older
version of CCDAF opens a new bundle and simply leaves those fields out.

**Tag names.** Confirmed tag names are stored under a `tag_map` key, a
dictionary from tag number to the tag's name, chamber and role. Bundles
without it load as before.

### Electrograms

When electrograms are loaded, the bundle has an `egm` key. Bundles without it
load as before. `read_bundle` returns it with the traces decompressed. The
module is `ccdaf.io.carto_egm`.

A *placement* is one catheter location: one Carto
`<map>_ECG_Export_<StartTime>.txt`.

| Key | Content |
| --- | --- |
| `channel_names` | Trace column order: reference, point bipoles, their unipoles, extra channels |
| `gain` | mV per raw count (0.003 in the exports seen) |
| `woi` | Window of interest `(from, to)` in ms, relative to the reference annotation |
| `traces` | int16, (placements, channels, samples); samples at 1 kHz, as recorded (the recorder clips at −32768 and 32767, so both are real, saturated samples). Stored zlib-compressed in the file |
| `channel_missing` | bool, (placements, channels): True where the channel is not in that placement's ECG file (its trace is then all 0) |
| `reference_annotation` | Per placement: the sample (counted from 0) where the reference activates |
| `catheters` | One entry per catheter, keyed by connector (only the mapping catheter for now) |
| `warnings` | Notes from the import (missing splines, skipped points, …) |

Each `catheters` entry:

| Key | Content |
| --- | --- |
| `electrode_channels` | Unipolar channel of each electrode |
| `positions` | float32, (placements, electrodes, 3); NaN where the position is not known |
| `electrode_column` | Trace column of each electrode's unipole |
| `bipole_electrodes` | The two electrode indices of each bipole |
| `bipole_column` | Trace column of each bipole |
| `point_link` | (placements, bipoles): the bipole's row in `electrodes` (`_car.txt`), or −1 when it is not a point there |
| `point_electrode` | int8, (placements, bipoles): 1 when the point sits on the bipole's second electrode, else 0. |

Time on a trace: `t (ms) = sample − reference_annotation[placement]`.

## EAM export

`ccdaf.core.eam_export` writes:

- **Binary** (`EXPORT_BINARY`) — a pickled `{'surface', 'electrodes'}`
  dictionary, as the reference Carto pipeline dumps. The electrograms ride
  along under `egm` when loaded; a reader that only wants the surface and
  electrodes ignores the key.
- **VTK** (`EXPORT_VTK`) — the surface with every field, for ParaView.
  Electrodes are separate geometry and are **not** embedded in the VTK.
- **OpenEP** (`EXPORT_OPENEP`) — an OpenEP case, see below.

## OpenEP — `.mat`

`ccdaf.io.openep_functions` reads and writes OpenEP cases: a MATLAB file
(v7 or older) holding one `userdata` struct.

**Import.** `surface.triRep` becomes the mesh (OpenEP's triangles are
1-based). The point fields are `LAT` and `Bipolar` (from `act_bip`),
`Unipolar`, `Impedance` and `Force` (from `uni_imp_frc`), plus `Thickness`
when present; `cell_region` is kept as a cell field. The mapping points
(`electric.egmX`, voltages, LAT = `mapAnnot − referenceAnnot`) fill the same
electrode table as a Carto `_car.txt`. The electrograms become an `egm`
dictionary (see [Electrograms](#electrograms)) with **one placement per
point** and the trace columns `reference, bipolar, unipole 1, unipole 2`,
then one column per `ecg` channel (named from `ecgNames`). The traces sit on
Carto's 0.003 mV step in every case seen, so they are stored without loss.

**Export.** The other way round, for a map from either source: each point
takes, from the placement `point_link` ties it to, its bipole, its two
unipoles (the electrode it sits on first, as OpenEP orders them), the
reference, and the extra channels chosen at export, all in mV. A point
with no electrogram gets NaN traces. `egmSurfX` and `barDirection` are the
mesh vertex nearest each point and the surface normal there. The window of
interest is the map's, written for every point. Carto's −10000 no-LAT
value is written as found.

## CARP — `.pts` / `.elem` / `.lon`

**Export → Carp** writes the working mesh as three ASCII files sharing one
prefix, for a simulator such as openCARP. See
[Export](user-guide/export.md).

| File | Contents |
|---|---|
| `.pts` | node count, then `x y z` per node, **in micrometres** |
| `.elem` | element count, then `Tt` + four nodes (tetrahedron) or `Tr` + three (triangle), then an integer region tag |
| `.lon` | `1` or `2` (fibre, or fibre and sheet), then one direction per element |

CCDAF multiplies the point coordinates by a **scale factor** (1000 by default)
because the mesh is normally in millimetres and CARP reads micrometres.

The region tag is what a simulation assigns properties by: `tissueTag` written
there carries the material regions into the simulation, and a tag no region
lists falls into region 0. The format allows the column to be left out, but
CCDAF always writes it — as 0 for every element when no array is chosen — so
the file states each element's region rather than leaving it to convention. A
reader written for files without the column has to skip the last field of each
row. Tags must be whole and non-negative; above 255 CCDAF warns, because older
CARP versions held the tag in an unsigned char.

When the region tag is [combined with a second
array](user-guide/export.md#combining-two-arrays), the tags are numbers 1,
2, … standing for pairs of values, and a plain-text key `<name>.tags` is
written beside the three files: comment lines starting with `#`, then one line
per tag, `tag region class name`.

A mesh with no fibre field is written with the fibre-only form and `(1, 0, 0)`
everywhere, which is valid only for isotropic conductivity. Vectors that are
not unit length are normalised in the file, never in the mesh.

A **bilayer** (see [Export](user-guide/export.md#bilayer)) writes twice the
nodes (the endocardial layer, then its copy), the triangles of both layers,
then one `Ln` line element per node (`Ln i i+n tag`), with a fibre-only
`.lon` in the same element order. With [Bachmann's
bundle](user-guide/export.md#bachmanns-bundle-in-a-bilayer) it writes three times the
nodes, the triangles of three layers, then the two line sets (`Ln i i+n`,
then `Ln i+n i+2n`).

## Segmentation images — `.nii` / `.nii.gz`

Label images are read/written with SimpleITK. Surfaces are reconstructed with
marching cubes; see [Segmentation](user-guide/segmentation.md).

**Orientation.** A NIfTI header records which anatomical direction each voxel
axis grows towards — `LPS`, `RAS`, `LAS` and so on. CCDAF works internally in
`LPS`, so a volume in any other orientation is **re-indexed on load**: the voxel
array is permuted and flipped, and the origin moved to match. Nothing moves in
world coordinates — every label keeps its physical position, and so does the
surface built from it — but it lets the slice views, the brush and the plane
gizmo place voxels correctly. The status bar names the change, e.g.
*"Loaded PVeinsLabelled.nii (reoriented RAS → LPS)"*.

**Saving** writes the orientation the file arrived in, so a `RAS` volume loaded
and edited is saved back as `RAS` and the rest of your pipeline sees the layout
it expects.

Volumes whose voxel axes are **oblique** to the world axes cannot be squared up
by re-indexing — that would need resampling. CCDAF warns on load and the slice
views stay approximate; resample such a volume to an axis-aligned grid before
editing it.
