# Export

The **Export** menu writes the working mesh in another tool's format. It
leaves the mesh alone: nothing an export does changes the data in CCDAF.

## Carp

**Export → Carp…** writes three ASCII files that share one prefix, in the
format a simulator such as openCARP reads. It is available whenever a mesh is
loaded, surface or volume.

| Control | What it does |
|---|---|
| **directory** | Where the files go. **Browse…** picks it. |
| **file name** | The prefix of all three files, without a suffix. |
| **scale factor** | Point coordinates are multiplied by this. CARP works in micrometres, so a mesh in millimetres needs **1000**. The dialog starts from the unit that makes the mesh heart-sized and shows it beside the box: **1000** for millimetres, **10000** for centimetres, **1** for micrometres. |
| **region tag** | The cell array written as the `.elem` region column. Only whole-numbered arrays are offered, so `tissueTag` and `elemTag` qualify and a measured field does not. It starts on `tissueTag` when the mesh has one. With *(none)* the column is still written, as 0 for every element. |
| **combined with** | A second whole-numbered array paired with the region tag, or *(nothing)*. See [Combining two arrays](#combining-two-arrays). |
| **fibres** | The direction written to `.lon`, or the placeholder. Only the names the project treats as directions are offered (`fiber`, `fibre`, and the atrial `fibre_endo`, `fibre_epi`). |
| **sheets** | A second direction per element (`sheet`), which makes the `.lon` header 2. It needs a fibre direction, so it stays greyed until one is chosen. |

### What the three files hold

| File | Contents |
|---|---|
| `<name>.pts` | A line with the node count, then `x y z` per node, in micrometres |
| `<name>.elem` | A line with the element count, then one row per element: `Tt` and four nodes for a tetrahedron, `Tr` and three for a triangle, then the region tag |
| `<name>.lon` | A line holding `1` (fibre only) or `2` (fibre and sheet), then one direction per element |

Node numbers are the mesh's own, counted from 0.

### The region tag is how a simulation sees your regions

openCARP groups elements by that column: regions there are "conglomerations of
element region tags", and the tags decide which ionic model and which
conductivities an element gets. Writing `tissueTag` is therefore what carries
the work of [Tissue properties](tissue-properties.md) into a simulation.

Two things to know:

- **A tag that no region of your simulation lists falls into region 0**, with
  region 0's properties, and nothing says so. The status message lists every
  tag written, with its element count, so you can check them against your
  parameter file.
- **The column is always written.** The format allows leaving it out, but a
  file without it only says which region an element is in by convention.
  Choosing *(none)* therefore writes 0 for every element, which is the region a
  simulation's default (normally healthy) properties sit in. A reader written
  for files without the column has to skip the last field of each row.

### Combining two arrays

A simulation often needs two labellings at once: where an element is
(`elemTag`: the LA body, each vein, the LAA) and what it is (`tissueTag`:
normal or fibrotic, see [Tissue properties](tissue-properties.md)). Choose one
as the **region tag** and the other in **combined with**. Each pair of values
present then gets its own tag, numbered 1, 2, … in order of region, then
class, and a key file `<name>.tags` beside the mesh says what each stands for:

```
# Region tags of la.elem: each is one pair of elemTag and tissueTag.
# tag  elemTag  tissueTag  region
1  1  1  LA body
2  1  2  LA body
3  11  0  LSPV
```

- **Tags the export writes for something else are skipped**: Bachmann's
  bundle and the septal insulation, and in a bilayer the line tag and the
  bundle layer's two tags. The key lists those too, and the epicardial offset
  of a bilayer.
- **Numbering follows what is present**, so the same pair can get a
  different number on another mesh. Read the numbers from that mesh's key
  when writing its parameter file.

### Bachmann's bundle

On a volume whose atrial fibres drew Bachmann's bundle (the cell field
`bb_band`, see [Both atria, and Bachmann's bundle](uac.md#both-atria-and-bachmanns-bundle)),
the window shows **Bachmann's bundle as tag**, ticked, with a tag (50 by
default). The band's elements are written with that tag over the region
tag chosen above, so a simulation can give the bundle its own conductivity
in a region of its own. Untick it to leave them their region's tag.

### Septal insulation

On the same volume the atrial fibres also mark the layer that keeps the
atria apart outside Bachmann's bundle (the cell field
`septal_insulation`, see [Septal insulation](uac.md#septal-insulation)).
The window then shows **Septal insulation as tag**, ticked, with a tag (51
by default). Give that tag a near-zero conductivity in the simulation, and
activation crosses between the atria only through the band. Where an
element is in both, the band's tag wins (by construction there is none).

### Crista terminalis and pectinate muscles

On an atrium whose crista terminalis and pectinate muscles were tagged
(the cell field `ra_bundle`, see
[Crista terminalis and pectinate muscles](uac.md#crista-terminalis-and-pectinate-muscles)),
the window shows **Crista terminalis as tag** (52 by default) and
**Pectinate muscles as tag** (53). Their elements are written with that tag
over the region tag, so a simulation can give each its own conductivity.
Untick a box to leave those elements their region's tag. In a bilayer they
are tags of the endocardial layer, and their epicardial copies get the
epicardial offset like every other tag (152, 153). Where an element is in
more than one of these, Bachmann's bundle wins, then the muscles, then the
septal insulation.

### Fibres

With no fibre field the file is written in the fibre-only form with every
element pointing along `(1, 0, 0)`. That is a placeholder, and it is only
valid where conductivity is isotropic; the export says so before writing.

Vectors that are not unit length are normalised **in the file**, never in the
mesh, and the count is reported. A vector of zero length has no direction to
normalise, and stops the export.

### Bilayer

An atrial surface with bilayer fibres (**Actions > Atrial fibres**, layer
bilayer: `fibre_endo`, `fibre_epi` and `thickness`) can be written as a
**bilayer**, the format of the published bilayer atrial models (Roney et al.
2023; Labarthe et al.). Choose **fibre_bilayer** as the fibres in the window:
its two tags (epicardial offset and line tag) then appear below.

**What a bilayer holds**

| Part | Elements | Tag | Fibre |
|---|---|---|---|
| Endocardial layer | the surface's triangles (`Tr`) | the chosen region tag | `fibre_endo` |
| Epicardial layer | a copy of every triangle, moved outwards along the point normals by the thickness | region tag + the epicardial offset (100 by default) | `fibre_epi` |
| Lines | one `Ln` per node, joining it to its copy | the line tag (32 by default) | the line's own direction |

- **Points:** the endocardial nodes, then their copies in the same order, so
  node *i* is joined to node *i* + *n*.
- **Thickness:** taken from the point field `thickness` (mm), which
  Atrial fibres writes for a bilayer; a surface without it gets 0.1 mm
  everywhere. A simulation reads wall thickness from the lines'
  conductivity, so the distance is nominal: 0.1 mm in the published models.
- **Tags:** the published files tag the epicardium with the endocardial tag
  + 1. ccdaf adds 100 by default, because + 1 would turn ccdaf's LA body (1)
  into its RA body (2). Clashing tags are reported before writing.
- **Line fibres:** each line's own direction. With the usual finite-element
  conductivity, a line then conducts at the longitudinal conductivity of the
  line region whichever way it points. The published files write (1, 0, 0)
  on every line, which gives the same result only when the line region is
  isotropic; otherwise their coupling depends on how each line lies relative
  to the x axis.
- **Points are written with 8 significant digits**, so the 0.1 mm lines keep
  their length to about 0.01 µm (with 6 digits it would vary by ±0.6%).

### Bachmann's bundle in a bilayer

A left atrium with bilayer fibres that also carries Bachmann's bundle
(**Actions > Bachmann's bundle**, see
[Bachmann's bundle on a left atrium](uac.md#bachmanns-bundle-on-a-left-atrium):
cell fields `bb` and `fibre_bb`) can be written with the bundle as a **third layer**, as in the
published left-atrial bilayer models. Choose **fibre_bilayer + Bachmann's
bundle** as the fibres: the bundle's two tags and its distance then appear
below the bilayer's.

**What the third layer adds to a bilayer**

| Part | Elements | Tag | Fibre |
|---|---|---|---|
| Third layer | a copy of every triangle, moved out from the epicardium along the same normals by the distance (0.1 mm by default) | the bundle tag (10) on the bundle, the rest tag (0) elsewhere | `fibre_bb` on the bundle, `fibre_epi` elsewhere |
| Lines | one more `Ln` per node, joining its epicardial copy to its third-layer copy | the line tag | the line's own direction |

- **Order:** points are endocardium, epicardium, then the third layer (node
  *i*, *i* + *n*, *i* + 2*n*). Elements are the triangles of the three
  layers in that order, then the endocardium-epicardium lines, then the
  epicardium-third-layer lines. This is the order of the published files.
- **Distance:** measured from the epicardium, so the third layer follows a
  variable thickness and is never inside the wall. Without a thickness field
  it lies at 0.2 mm from the endocardium, as in the published models.
- **The rest of the third layer** is there only to keep the layer whole. Its
  region (tag 0 by default) must be given properties in the simulation like
  every other. Clashing tags are reported before writing.
- **Left atrium only.** The bundle's right-atrial part and the part that
  joins the two atria are not written: they need a biatrial mesh.

## Checks before writing

The export refuses, with a message, when:

- the name is empty, or carries one of the suffixes it writes;
- the directory does not exist;
- the scale factor is not above 0;
- a sheet direction is chosen without a fibre direction;
- the region array holds values that are not whole numbers, or holds a
  negative value;
- a fibre or sheet vector has no length.

It asks before writing when:

- files with those names already exist;
- the scaled mesh is smaller than 0.5 cm or larger than 50 cm across, which
  usually means the wrong scale factor;
- no region array was chosen, so every element is written as 0 and the mesh's
  material regions are left out of the file;
- the fibres are the placeholder, or a fibre field holds the same direction on
  every element, which is a placeholder in disguise;
- the highest region tag is above 255, which older CARP versions cannot hold
  because they store the tag in an unsigned char;
- a sheet direction is not perpendicular to its fibre;
- **a node is in the mesh but in no element.** A solver numbers its nodes from
  the element list, so a node no element mentions makes the count come up
  short and the run stops before the first time step. CARP reports it as
  `renumber_nodes_simply error: Not all node numbers could be indexed`. Run
  **Clean volume** and export again.

## Worked example

With `examples/AJR5d03295_myo_scar_lge_masked_lvonly.vtk` loaded and a
`tissueTag` assigned (see [Tissue properties](tissue-properties.md)):

1. **Export → Carp…**, choose a directory, name it `ventricle`.
2. Leave the scale factor at 1000: the dialog sees that the mesh is in millimetres.
3. Set **region tag** to `tissueTag` and **fibres** to `fiber`.

That writes 66,819 nodes and 290,474 `Tt` elements, with the four tags from
the tissue assignment listed in the status bar, and the fibres taken from the
mesh.
