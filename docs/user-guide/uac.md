# Universal atrial coordinates

**Actions → Compute UAC…**

Gives every point of a labelled atrial surface, left or right, two coordinates
on a fixed unit square, so the same place in different atria has the same
coordinates. The veins and the appendage land in the same place for every
patient. The coordinates are written as point arrays and can be shown like any
other field. Which atrium it is comes from the labels; the right atrium is
described in [Right atrium](#right-atrium). A surface that carries labels of
both atria is refused for now: the two together are not supported yet.

**The two coordinates and their ranges**

| Array | Coordinate | Range |
|---|---|---|
| `uac_alpha` | septal to lateral | 0 on the septal side (right veins) to 1 on the lateral side (left veins) |
| `uac_beta` | posterior to anterior, over the roof | 0 at the posterior mitral valve, 0.5 on the roof, 1 at the anterior mitral valve |

The posterior wall is the lower half of the square (`uac_beta` below 0.5), the
anterior wall the upper half.

<figure markdown="span">
  ![The UAC template](../assets/img/uac_template.png)
  <figcaption>The template square. The inferior veins are circles on the
  posterior half; the superior veins are half-ellipses standing on the roof
  line; the appendage is an ellipse on the anterior half. The small circles are
  the veins' open ends.</figcaption>
</figure>

## What it needs

The item is enabled on a **triangle surface** whose `elemTag` has all six left
atrial labels:

| Label | Region |
|---:|---|
| 1 | body |
| 11 | LSPV |
| 13 | LIPV |
| 15 | RSPV |
| 17 | RIPV |
| 19 | LAA |

These are the labels [Seeds & tagging](seeds-tagging.md) writes. The surface
must be open at the mitral valve and at the end of each vein (see
[Clipping](clipping.md)). The appendage stays closed. No landmarks are needed.
Lengths are taken to be in millimetres.

Otherwise the item is greyed out, and its tooltip says what is missing.

## The window

There is nothing to choose. **Compute** runs in the background (a few minutes
on a typical atrium) and reports progress; **Stop** stops it and changes
nothing. When the run finishes, the surface is replaced by its repaired copy
(see [Repairs to the surface](#repairs-to-the-surface)), with `uac_alpha` and
`uac_beta` added and shown. Every other field comes along. **Undo** puts back
the surface as it was before Compute.

**Save flat map…** saves the square itself as a mesh (see
[The flat map](#the-flat-map)). It works on any surface that has `uac_alpha`
and `uac_beta`, also one loaded from a file, with no need to compute again.
**File → Save** ticks the two arrays by default.

If the surface already has `uac_alpha` and `uac_beta` (from an earlier run or
from the file), the window says so: **Compute** replaces them, computed from
the labels as they are now. Use this to recompute after changing the tagging.
The replaced values stay in the file on disk until you save.

The window is not modal, so you can keep working in the view. If the surface or
its labels change while a run is in progress, the result is discarded.

**The report** gives:

- the solver used (see [Speed](#speed));
- how the atrium was cut open;
- for each half, the number of folded triangles (0 is the normal result) and
  how far each ring ended from its place on the template (in units of the
  square; below 0.01 is a close fit);
- any patch the map collapsed to a point (see [When it fails](#when-it-fails));
- what the repair changed on the surface, and any vein extensions added;
- warnings, if the fit is poor.

## How it works

The method follows Roney et al. (*Med Image Anal* 2019), with changes that make
it fully automatic and keep the map free of folds.

1. **Repair** the surface (see below). The repairs are kept.
2. **Vein extensions.** Each vein fills a ring between its ostium and its open
   end on the template. Clipped veins are usually shorter than that ring
   needs, and a short vein would be crushed. Each vein is lengthened with a
   virtual extension for the computation only; it is never written to the
   surface and gets no coordinates.
3. **Cut.** The atrium is opened along a line from the mitral valve up the
   lateral wall, round the posterior half of the LSPV ostium, over the roof,
   round the posterior half of the RSPV ostium and down the septal wall back to
   the valve. Both inferior veins must end on the posterior half; both
   superior veins and the appendage on the anterior half.
4. **Flat map.** Each half is laid on its half of the square with a map that
   cannot fold, then warped so every ring reaches its template place, again
   without folding a triangle.

**Points on the cut** belong to both halves and so have two values. The point
arrays carry the posterior value. The anterior value follows from it: on the
lateral and septal lines it is (`uac_alpha`, 1 − `uac_beta`), and on the roof
the two are the same. The flat map has both.

### Repairs to the surface

A flat map cannot be made of every surface a segmentation or a clip leaves.
Compute repairs these, in this order, and keeps the result as your surface.
No point moves.

**What Compute repairs, and which other step does the same**

| Repair | What it fixes | Also done by |
|---|---|---|
| Label islands | A small patch of one label inside another joins the label round it, so each label is one patch | Tagging (on accept and on load) |
| Duplicate triangles | A zero-area flap listed twice goes; the wall keeps its triangle | [Clean](post-processing.md#clean) |
| Winding | Triangle orientation made consistent | Clean |
| Ears and slivers on openings | A triangle with two sides on an opening, or a very flat one along it, is removed with any point it leaves unused | [Apply clip](clipping.md) |
| Edge flips | A long thin pair of triangles is re-cut along its other diagonal | Clean (tick box), [Flip edges](post-processing.md#flip-edges) |
| Pinched points | A point the rim passes through twice gets one copy per side | Clean, Apply clip |
| Thin tunnels | A bridge of tissue is cut along its shortest loop, under 15 mm, and both cut ends are closed with a patch that takes the label round it | Clean |

A surface already repaired by those steps needs nothing more, so Compute leaves
it as it is and the report says "no repair needed". A tunnel whose shortest
loop is longer than 15 mm is not a thin bridge: it is not cut, and the run stops
and asks you to fix the segmentation.

A copied point (pinch or tunnel cut) keeps its fields; a tunnel patch's centre
point gets the mean of its neighbours. That value is filled in, not measured.

## The flat map

**Save flat map…** writes the square as a VTK surface in the plane z = 0:

- the points' x and y are `uac_alpha` and `uac_beta`;
- points on the cut appear once for each half;
- it is drawn from the stored `uac_alpha` and `uac_beta`, so it is the same
  map whether you save it right after Compute or after loading the atrium
  from a file;
- point array `uac_source` is the index of the atrium's point each flat point
  comes from, so any field of the atrium can be carried to the square;
- every other point field and every cell field of the atrium (`elemTag`
  included) is carried across;
- vein extensions are left out (they are never part of the surface).

## When it fails

**Messages that stop a run, and what to do**

| Message | Meaning | What to do |
|---|---|---|
| Labels missing | One of the six labels is absent | Tag the atrium |
| No mitral valve opening | No opening borders body tissue | Clip the mitral valve |
| Left and right veins look swapped | A "left" vein is farther from the LAA than the "right" vein at the same level. The LAA lies next to the left veins (on 226 labelled atria the right vein was always at least 1.18 times as far), so the labels are reversed | Swap the left and right vein labels |
| The surface has N tunnel(s) … longer than 15 mm | A wide tunnel, not a thin bridge | Fix the segmentation |
| No valid cut. The left and right vein labels touch … | No body tissue between the left and right veins for the roof | Shrink the vein labels |
| No valid cut. … The vein layout may be twisted, or vein labels swapped | No cut can put both inferior veins on the posterior half | Check which vein is which |

A run can also finish with a **warning** that a ring is far from its template
place. The coordinates are still fold-free, but they are less precise around
that ring. The usual cause is a vein label that runs well onto the body; the
warning names any ostium longer than 90 mm.

The report can also list a **patch collapsed to a point**, with its size in
millimetres and its label. This is almost always a thin spike in the
segmentation: a closed finger of tissue a few millimetres long and a fraction
of a millimetre wide. Every flat map squeezes such a spike to a point, so all
its points get the coordinates of its base. The rest of the map is not
affected. Triangles inside the patch have no size on the map, so they are not
counted as folded. To remove the spike, smooth or clean the segmentation.

## Speed

The warp solves a large sparse system about 200 times per atrium. The fastest
solver installed is used, without asking:

1. CHOLMOD (`scikit-sparse`, installed by `environment.yml`);
2. PARDISO (`pypardiso`, Intel and AMD processors only);
3. SciPy's built-in solver, always present and slowest.

The report says which one ran. All three give the same coordinates.

## Right atrium

On a surface tagged as a right atrium ([Seeds & tagging](seeds-tagging.md#right-atrium)),
Compute UAC runs the right-atrial version of the same method: the same repairs,
virtual extensions of short vessels, cut, first map and warp to a template,
with the right atrium's cut and template.

**What it needs:** the right-atrial labels (RA body 2, SVC 21, IVC 23, and
CS 25 and RAA 27 when the atrium has them), the surface open at the
tricuspid valve and at the end of each vessel. Without the CS and the
appendage, see [Without the CS or the appendage](#without-the-cs-or-the-appendage).

**The two coordinates on the right atrium**

| Array | Coordinate | Range |
|---|---|---|
| `uac_alpha` | lateral to septal, over the roof | 0 at the lateral tricuspid valve, 0.5 on the roof between the venae cavae, 1 at the septal tricuspid valve |
| `uac_beta` | IVC to SVC | 0 on the IVC side, 1 on the SVC side |

This is the published convention for the right atrium. The cut runs along the
roof between the venae cavae and from each cava to the tricuspid valve; it
splits the atrium into a lateral half, which holds the appendage, and a septal
half, which holds the coronary sinus.

**The right-atrial template, from the published fibre atlas**

| Structure | Place on the square | Size |
|---|---|---|
| SVC ostium | half-ellipse on the roof, centre (0.5, 0.885) | 0.115 along beta, 0.11 across alpha |
| IVC ostium | half-ellipse on the roof, centre (0.5, 0.115) | same |
| SVC, IVC ends | circles at (0.555, 0.885), (0.555, 0.115) | radius 0.02 |
| CS ostium, end | circles at (0.85, 0.38) | radius 0.03, 0.015 |
| RAA ostium | ellipse at (0.135, 0.839) | 0.075 along alpha, 0.069 along beta |

These places were measured on the 16 labelled right atria of the published
fibre atlas (Roney et al., 2021), whose coordinates put each structure at a
fixed place. On those 16 atria the run gave 0 folded triangles and every ring
within 0.008 of its place; its coordinates differ from the published ones by
a median of 2 to 8 mm per atrium, about as much as on the left atrium.

The window, the report, Undo and **Save flat map…** work as for the left
atrium. A right atrium whose superior vena cava and inferior vena cava are
labelled the wrong way round is refused: the appendage lies nearer the SVC.

### Without the CS or the appendage

A right atrium cut from a four-chamber mesh usually has no coronary sinus
(the segmentation has none) and an appendage only if someone tags it. The
run then leaves the missing structure out of the template: every other
place stays where it is, and the CS's place is body.

Something must still say which half is septal. In this order:

1. **The appendage**, when tagged: its half is lateral.
2. **The CS**, when tagged: its half is septal.
3. **What the atrium touched.** **Actions → Extract chambers…** records,
   on each node of the right atrium that touched the aorta or left-atrial
   tissue, that neighbour's tag (`contactTag`, see
   [File formats](../file-formats.md)). Both lie against the septal wall.
   Each recorded node votes for the half nearest it, every candidate cut is
   built, and the cut with the largest mean septal share of the two is
   taken, when that mean is at least 0.6.

With none of them the run is refused and says what to tag.

Why both markers: on four-chamber meshes the left atrium touches the right
atrium on the septum and also on the posterior wall between the venae
cavae, round the roof line, and the aorta's contact sometimes runs onto a
side line. Measured on 7 cohort right atria, neither alone picked a good
cut on every one (the aorta's share stayed under 0.8 on two, the left
atrium's was 0.67 on one); their mean picked a cut on all 7.

**Without the CS and the appendage, measured**

| Test | Result |
|---|---|
| 7 four-chamber cohort right atria (volumes, no CS, no appendage) | 0 folded triangles on the endocardium, every ring within 0.003 of its place; 99.5 to 100% of the aorta's contact on the septal half |
| The 14 distinct published right atria (endocardium and epicardium), the CS and the appendage turned into body and the CS's end closed, the left atrium's contact from the published left atria | 0 folded triangles, every ring within 0.002 of its place; against the same atrium with every label, a median change of 0.001 to 0.009 in alpha and 0.003 to 0.036 in beta, and 0 to 7% of the points on the other half |

Without the CS, the line from the IVC to the valve is the plain shortest
path; on one published atrium it ran round the other side of where the CS
would be, and 7% of the wall changed half. Building every candidate cut
makes the run slower: on two cohort right atria, the endocardium's surface
UAC took 24 and 33 s, against 14 to 17 s when the first good cut is taken.

## Volumes

On an atrial volume, **Actions → Compute UAC…** gives α and β through the
wall, and a third coordinate, the **depth**: 0 on the endocardium, 1 on the
epicardium. It follows Roney et al. (*Interface Focus* 2023), for one atrium
or for both atria at once (see [Both atria](#both-atria)).

**What it needs:** a volume holding one or both atria, with its surfaces labelled
([Atrial surfaces](atrial-surfaces.md)) and its regions tagged in the
tetrahedra ([Tagging the regions of the volume](atrial-surfaces.md#tagging-the-regions-of-the-volume)).
A right atrium may lack the CS and the appendage when it was extracted from
a four-chamber mesh with the aorta or the left atrium in it (see
[Without the CS or the appendage](#without-the-cs-or-the-appendage)); the
contact is kept through a remesh that keeps the interface.

**How it works:**

1. The surface UAC are computed on the endocardium, exactly as on a surface.
2. The cut opens the atrium into a posterior and an anterior half, and on
   the lateral and septal lines β jumps from b to 1 − b (on the right
   atrium: a lateral and a septal half, and on the lines from the venae
   cavae to the valve α jumps from a to 1 − a). Each tetrahedron takes the
   half of the endocardium behind it, and the two halves are solved
   separately, so the jump is kept through the wall instead of being
   averaged. α and β follow each atrium's convention, as on a surface.
3. In each half, one Laplace problem per coordinate carries α and β from the
   endocardium into the wall, with no condition on the rims or between the
   halves. Each surface node then takes back the value of the half its
   triangles are in, so the endocardium keeps the surface map exactly.
   α and β stay in [0, 1]: a value just beyond the map's edge is put back
   on it.
4. The depth is one Laplace problem: 0 on the endocardium, 1 on the
   epicardium.

**Where the epicardium's α and β come from** is the one choice in the
window:

| Choice | What it does | Trade-off |
|---|---|---|
| From the endocardium (default) | α and β run straight out through the wall | The epicardium fits the template approximately; no folds of its own |
| Its own surface UAC | The epicardium gets its own surface UAC, also held fixed | The epicardium fits the template exactly, but folds of its surface map are carried into the wall; about twice as long |

Measured on one four-chamber left atrium (wall 2.35 mm): the epicardium's
own cut lies a median 2.5 mm from the endocardium's, so the jump runs almost
straight through the wall, and the two choices differ by a median 0.004 in α
and 0.002 in β. The epicardium's own map had 122 folded triangles, the
endocardium's none.

**Folded tetrahedra.** The report counts the tetrahedra the three
coordinates turn inside out (0.24% on that atrium from the endocardium,
0.62% with the epicardium's own UAC). Most lie along the cut: each
tetrahedron belongs wholly to one half, so the face between the halves
follows tetrahedron faces in steps rather than the cut itself.

**What is written:**

| Field | On | Meaning |
|---|---|---|
| `uac_alpha`, `uac_beta` | nodes | the coordinates, in [0, 1]; on a surface node, its half's surface value; inside, on the face between the halves, the posterior value |
| `uac_depth` | nodes | 0 endocardium, 1 epicardium |
| `uac_alpha_tet`, `uac_beta_tet` | tetrahedra | each tetrahedron's mean in its own half: exact on both sides of the cut |
| `uac_atrium` | tetrahedra | -1 for the LA, +1 for the RA |

### Both atria

A volume holding both atria, as **Extract chambers** gives with LA and RA
ticked, is computed in one run. Label its surfaces, then tag each atrium's
regions (see
[A volume holding both atria](atrial-surfaces.md#tagging-the-regions-of-the-volume)).

Each atrium is computed on its own tetrahedra, exactly as when it is
extracted alone: where the two atria touch, those faces are each atrium's
epicardium (depth 1), and the RA knows which side the LA is on, which gives
its septal side. BB is in one atrium or the other, as the tagging split it.
The α and β of the two atria are different coordinates, so they cannot be
averaged where the atria meet: a node both share holds the LA's values (as
UVC give a node shared by the ventricles to the LV), and the tetrahedron
fields hold each atrium's own. `uac_atrium` says which atrium each
tetrahedron is in. The report gives each atrium's result, and how many
nodes are shared.

**One biatrial run against each atrium extracted and computed alone, on one four-chamber heart**

| | LA | RA |
|---|---|---|
| Tetrahedra | the same 223,067 | the same 312,356 |
| α, β and depth | the same (largest difference under 0.0001) | the same |
| Folded tetrahedra | 0.22% | 0.12% |

The run took 66 s for both atria; 2,793 nodes are shared. **Merge into
source mesh** puts both atria back at once, with BB still tagged BB.

## Atrial fibres

**Actions > Atrial fibres** maps fibres onto an atrium that has UAC, left or
right. The fibres come from the average fibre atlas of Roney et al. (2021),
built from ex vivo diffusion-tensor data and published under CC BY 4.0, which
has a left-atrial and a right-atrial average for each layer. The atlas of the
atrium the labels describe is used; a surface holding both atria is refused.

**The choices in the window**

| Choice | What it writes |
|---|---|
| Layer: endocardium | Cell field `fibre_endo` |
| Layer: epicardium | Cell field `fibre_epi` |
| Layer: bilayer | Both fields, and point field `thickness` (mm) |

For a bilayer, the thickness is the distance between the two layers:

- **Fixed:** one value for every point. The default is 0.1 mm, the
  separation of the published bilayer models.
- **Point field:** a point field of the mesh. Only fields with a finite value
  of 0 or more at every point are offered.
- **File:** one value per point, as text (`.txt`, `.dat`, `.csv`; an optional
  first line with the point count) or `.npy`. The file must hold exactly one
  value per point, or the window says what is wrong.

**How a fibre is mapped.** Each triangle of the atrium is placed on the flat
map by its coordinates, and the atlas triangle at the same place gives the
fibre. The atlas fibre is written as a direction on the flat map, then turned
back into 3D through the atrium's own triangle. So a fibre keeps its course
relative to the anatomy (round a vein, along the roof) whatever the shape.
The fibres are unit vectors in the plane of each triangle.

**Beyond the atlas.** The atlas vessels are short, so the outer part of a long
vein, or of a long vena cava, has no atlas tissue at the same place on the
map. Those triangles take the nearest atlas fibre on the map, which lies
further in along the same vessel at the same position round it. The report
gives that area per vessel. A
triangle squeezed to nothing on the map (a collapsed spike) takes the mean
fibre of its neighbours.

**The atlas files.** The first use on each atrium downloads its two atlas files
(about 13 MB for each atrium) from the ccdaf release `fibre-atlas-2` into
`~/.cache/ccdaf/fibre_atlas`
(on Windows, under `%LOCALAPPDATA%`) and checks their checksums. To work
offline, copy the files into a folder and set the environment variable
`CCDAF_FIBRE_ATLAS` to it.

**Exporting.** Export > Carp offers `fibre_endo` and `fibre_epi` as the fibre
direction for `.lon`.

**Checks.** Mapping each of the four atlases onto its own mesh gives back its
fibres (median 0.00°). Mapped onto the individual hearts of the atlas (six of
the seven, endocardium), the average differs from each heart's own fibres by a
median of 35° to 41° on the right atrium and 30° to 39° on the left: that is
how far one heart is from the average, not an error of the mapping. On seven
left atria with fibres from the original pipeline, the same
mapping, given the original coordinates and the average fibre field that
pipeline used, gives back those fibres exactly. So the method is the same;
the fibres still differ in two ways:

- **The coordinates.** With ccdaf's coordinates the fibres differ by a median
  of about 25° to 30°. That is what a shift of about 5 mm gives: the atlas
  fibres change fast along the wall (points 5 mm apart differ by a median of
  26°), and ccdaf's coordinates differ from the original ones by about 5 mm.
- **The average.** ccdaf uses the average published on Zenodo. The original
  pipeline used another version of the average on the same anatomy; the two
  differ by a median of about 28°, so with the original coordinates and the
  Zenodo average the fibres differ from that pipeline's by 24° to 31°.

### Bachmann's bundle on a left atrium

**Actions > Bachmann's bundle…** draws the bundle on a left atrium given as
a surface alone, with its UAC and its LAA tagged, for the third layer of a
CARP bilayer (see [Export](export.md#bachmanns-bundle-in-a-bilayer)). On a
volume holding both atria the bundle comes from **Atrial fibres** instead
(see [Both atria, and Bachmann's bundle](#both-atria-and-bachmanns-bundle)).

A left atrium alone has no SVC, so the band starts where the bundle enters
the LA:

1. **The entry**: by default the LA body node nearest α 0.14, β 0.65 on the
   flat map. That is the median of where the band from the SVC entered the
   LA on 11 hearts whose volume held both atria. **Pick entry** takes the
   node nearest a click on the LA body instead; **Automatic** goes back to
   the default. The entry is marked in magenta.
2. **The path**: the shortest path over the surface from the entry to the
   LAA's ring.
3. **The band**: the triangles within 4.3 mm of the path (half of 8.6 mm),
   over the surface and in 3D, in one piece.
4. **Its fibres**: one Laplace problem on the band, held along the path at
   the share of its length travelled from the entry; the fibre is the
   gradient, in the plane of each triangle.

**Draw band** writes the cell fields `bb` (1 in the band) and `fibre_bb`
(its fibre; empty elsewhere). The window stays open, so the entry can be
moved and the band drawn again.

**The band on a left atrium alone, against the band on the same 11 hearts with both atria**

| Path from the default entry | Hearts | Band inside the biatrial band | Fibres, median angle |
|---|---|---|---|
| the same path (within 2 mm on average) | 5 | 72 to 92% | 5° to 9° |
| another path, 3 to 10 mm away on average | 5 | 12 to 61% | 13° to 26° |
| far off (a heart whose tags put the SVC on the LA) | 1 | 0% | |

Each heart was tested with the entry from the other 10 (leave one out).
The biatrial band is itself a rule (the shortest path from the SVC), not a
measured bundle, so this shows how the two rules agree, not how either
matches the anatomy. When the default entry lands away from where you know
the bundle enters, pick it.

### Crista terminalis and pectinate muscles

**Actions > Crista terminalis and pectinate muscles** tags these two
structures of the right atrium from its UAC, on a surface or a volume (an
RA alone, or both atria). It writes the cell field `ra_bundle`: 1 on the
crista terminalis (CT), 2 on the pectinate muscles (PM), 0 elsewhere. Only
tags: the fibres stay the atlas'. **Export > Carp** can write each with a tag
of its own (see [Export](export.md#crista-terminalis-and-pectinate-muscles)).

Both lie on the lateral half of the right atrium (α below 0.5), and only on
its body: the venae cavae, the appendage and the CS keep their regions.

| Structure | Where, in the RA's UAC | Width |
|---|---|---|
| CT | centred on α 0.25, from β 0.10 to 0.90 (from near the IVC to near the SVC) | 6.6 mm |
| PM | 15 stripes along lines of constant β, evenly spaced from β 0.15 to 0.77 (below the appendage), each from α 0.05 to the CT | 1.32 mm each |

- **Where:** read from the published fibre atlas. On its lateral body
  between β 0.3 and 0.7, the endocardial fibres run along β, as the CT's do,
  for α 0.20 to 0.31 (65 to 81% of them within 30° of β), and across it, as
  the PMs' do, most often for α 0.075 to 0.175. Below α 0.05 they run round
  the tricuspid valve: the smooth vestibule, which the PMs stop short of.
- **How wide, and how many:** the atlas is an average, which widens the CT
  and blurs single muscles away, so these follow Wachter et al. (2015): a CT
  7.92 mm wide at the SVC narrowing to 5.28 mm (their mean is used), and 15
  muscles 1.32 mm wide. A width in mm is turned into one in α or β through
  the local gradient of that coordinate, so it does not depend on the size
  of the atrium.
- **In a volume** the CT goes through the whole wall, and the PMs through its
  inner half (depth up to 0.5), since they are ridges on the endocardium.

On 11 four-chamber hearts (volumes holding both atria), the CT came out as
one piece 57 to 83 mm long, 3.8 to 8.3% of the RA's volume, and the PMs
0.9 to 2.1%, in 2 to 6 s. These are rules, not a segmentation: where the CT
and the muscles run in a given heart is not checked against anatomy.

### Fibres in a volume

On an atrial volume with volume UAC (see [Volumes](#volumes)), **Actions >
Atrial fibres** gives every tetrahedron a fibre and a sheet. There is no
window: the endocardial and the epicardial atlas are both used.

1. The endocardial atlas is mapped onto the volume's endocardium and the
   epicardial atlas onto its epicardium, exactly as on a surface.
2. Each tetrahedron takes the fibre of the nearest endocardial triangle and
   of the nearest epicardial triangle.
3. Through the wall the fibre turns smoothly from the endocardial fibre
   (depth 0) to the epicardial one (depth 1), by an angle that grows
   linearly with the depth, in the plane of the wall. There is no switch at
   half thickness.
4. The sheet is the direction through the wall (the gradient of the depth),
   and the fibre is perpendicular to it. A tetrahedron whose four nodes lie
   on one surface has no direction through the wall of its own and takes
   its neighbours' sheet.

They are written as the cell fields `fiber` and `sheet`, the names of the
ventricular fibres, so **Export > Carp** writes them as they are and the
visualisation panel draws them.

The report gives the turn from the endocardial to the epicardial fibre
through the wall. On one four-chamber left atrium: median 29°, 90% 69°.
Neighbouring tetrahedra differ by a median 7°, about as smooth as the
atlas itself: on the two surfaces, neighbouring triangles differ by a
median 10° and 12°.

#### Both atria, and Bachmann's bundle

On a volume holding both atria, with its volume UAC (see
[Both atria](#both-atria)), each atrium gets its fibres as above, on its
own tetrahedra and with its own coordinates, exactly as when it is
extracted alone. Where the atria share nodes, those hold the LA's α and β;
the RA's own are found again for its fibres.

Then **Bachmann's bundle** (BB) gets fibres of its own. BB carries
activation from the right atrium to the left: it runs from the RA at the
superior vena cava, across the groove between the atria, and along the
anterior wall of the LA to the base of its appendage (Wachter et al. 2015;
Labarthe et al. 2014). The atlas cannot give its fibres, which cross from
one atrium's coordinates to the other's. Four-chamber segmentations tag a
much larger sheet of wall "BB" (18% of the volume on one heart), which
stops short of the appendage, so the band is drawn from the anatomy:

1. **Its path**: the shortest path over the outer epicardium from the SVC's
   ring to the LAA's ring (where each region meets its atrium's body). So
   the SVC and LAA regions must be tagged.
2. **The band**: the tetrahedra under an 8.6 mm wide strip along that path,
   no deeper than 4.3 mm from it: a bundle under the epicardium.
3. **Its fibres**: they follow the path. One Laplace problem inside the
   band, held along the path at the distance travelled from the SVC end,
   gives the direction, turned into the plane of the wall.

Outside the band the fibres are the atlas', unchanged. The band is written
as the cell field `bb_band` (1 in the band); `elemTag` is not changed, so
BB keeps its tag. **Export > Carp** can write the band with a tag of its
own (see [Export](export.md#bachmanns-bundle)), so a simulation can give it
its own conductivity. The report says how long the band is, how many
tetrahedra it holds and how much of it lies in the tissue tagged BB.

**Bachmann's bundle on 11 four-chamber hearts**

| | Range over the hearts |
|---|---|
| Path, SVC to LAA | 39 to 85 mm |
| Band | 1.7 to 3.5% of the volume; 4 to 31% of it in the tissue tagged BB |
| Fibres along the band, from the path's direction | median 5 to 8°; 4 to 12% of the band more than 45° off |
| Time for both atria and the band | 13 to 38 s |

Outside the band, each atrium's fibres are those it gets when extracted
and computed alone, wherever the two atria were labelled the same way: on
7 of the hearts, all but at most 0.2% of the tetrahedra agree within 5°.
On the other 4 (0.4 to 8% of one atrium), labelling both atria together
gives a slightly different rim than labelling that atrium alone, so the
depth, and with it the fibres, differ next to that rim. On 2 of them the
valve rims needed closing together and not alone (see
[Gaps in a valve's rim](atrial-surfaces.md#gaps-in-a-valves-rim)); on a
third, 135 faces were epicardium alone and rim together. On the fourth
(1.6% of the LA), the segmentation puts IVC and SVC tissue against the LA
roof: extracted with the RA, whose openings they are, about 400 faces of
LA wall where they touched become rim; extracted alone, the LA has no such
openings and those faces stay epicardium.

The fibres stray from the path at the band's two ends, where it reaches
half its width beyond the path into the SVC and LAA rings, and where the
path dips into the groove between the atria and runs through the wall.

#### Septal insulation

Where the two atria touch, along the septum and the groove between them,
they share nodes. A simulation conducts through any node its elements
share, so activation would cross the whole contact and not only
Bachmann's bundle. The atrial fibres therefore also mark an insulating
layer: the LA tetrahedra that hold a node the RA also holds, outside the
band. It is written as the cell field `septal_insulation` (1 in the
layer). **Export > Carp** can write it with a tag of its own (see
[Export](export.md#septal-insulation)); give that tag a near-zero
conductivity and the band is the only bridge between the atria.

One layer of elements on one side is enough: no other LA tetrahedron
holds a shared node, so outside the band no conducting LA element shares
a node with an RA one. The LA side is used because its wall is usually the
thicker. The report gives the layer's size and warns if the atria still
meet outside the band, or no longer meet at all (no band was drawn).

**Septal insulation on 11 four-chamber hearts**

| | Range over the hearts |
|---|---|
| Nodes the atria share | 251 to 3,085 |
| Insulating layer | 0.5 to 6.8% of the LA |
| Atria meeting outside the band | none |
| Bridge left by the band | 32 to 91 nodes, 4.6 to 9.4 mm across |
