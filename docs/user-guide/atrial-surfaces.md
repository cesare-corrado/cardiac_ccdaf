# Labelling the atrial surfaces

An atrial volume has a wall with two sides: the **endocardium** (the blood
side) and the **epicardium** (the outside). They meet only at the openings:
the mitral or tricuspid valve, the clipped veins and a clipped appendage.
There, the wall ends in a crown one wall thick, the **rim**.

**Actions → Label atrial surfaces…** splits the boundary of an atrial volume
into the rim, the epicardium and the endocardium of each atrium present: the
left, the right, or both. Volume UAC need these surfaces.

## From a four-chamber mesh: Extract chambers

A four-chamber mesh holds all four chambers, the valve planes, the caps that
close the veins and the appendage, and the great vessels. **Actions →
Extract chambers…** keeps the tissue of the chambers you tick and removes the
rest.

1. Name the tags first (**Actions → Tag names…**, see
   [Tag names](tag-names.md)). Extraction reads each tag's chamber and role,
   not its number. Load the cohort's tag file if it has one.
2. Open **Extract chambers…**. It lists each chamber with tissue in the mesh,
   with the tags it would keep. The atria are ticked.
3. Press OK. The kept tissue replaces the working mesh.

**What extraction keeps and removes**

| Kept | Removed |
|---|---|
| tags whose chamber is ticked and whose role is wall, layer, vein or appendage | caps, valves, vessels, the other chambers, and tags with no role |
| tissue on two chambers (BB, "LA+RA"): all of it when both are ticked, the part lining the ticked atrium when one is | the part lining the other atrium |
| every cell and point array, and the tag names | the old surface labels, which described the old boundary |

**Tissue shared by two chambers.** When you keep only one of them, a tag on
two chambers (BB, "LA+RA") is split between them. In the four-chamber
cohort BB is not a thin bundle: it is full-thickness wall over the roof, the
septum and round the right veins, and lines about a quarter of the LA
endocardium. So each BB element goes to the atrium **whose blood it
lines**: ccdaf first labels both atria together (see below), takes the BB
elements on each endocardium, and gives every other BB element to the
endocardium nearer along BB. The cut then runs inside the wall, as the
septum between the LA and RA bodies does, and becomes epicardium of each
atrium. Measured on one four-chamber mesh: each atrium's endocardium is the
same, face for face, whether it is extracted alone or with the other.
Extraction takes about 15 seconds instead of 6 when it splits.

When the two atria cannot be labelled together, or the labelling does not
find each endocardium, the split falls back to the tags: each BB element
goes to the atrium whose own tissue (body and rings) is nearer along BB.
Extraction then warns. In 37 four-chamber hearts this happened in 1: BB did
not line the RA endocardium, and labelling the LA extracted alone then
failed.

**Defects of the segmentation.** Extraction warns about defects that later
steps trip on. Fix them in the segmentation: ccdaf does not repair them.
(A gap in a valve's rim is different: labelling closes it, see
[Gaps in a valve's rim](#gaps-in-a-valves-rim).)

**Defects that extraction or labelling reports**

| Defect | When it is said | What goes wrong |
|---|---|---|
| Two caps or valves touch on the kept tissue (the IVC cap and the tricuspid valve, say) | after extraction, with the tags and the number of nodes | They leave one hole instead of two. The hole takes one opening's name, so the other gets no band, and the [atrial coordinates](uac.md), which need each opening apart, fail |
| Shared tissue (BB) split by nearness: BB does not line each atrium's endocardium | after extraction, and again in the labelling error | The split can leave a hole in the wall. In the 1 heart of 37 like this, labelling the LA alone failed |
| The atrium touches ventricular tissue | in the labelling error, as a place to look | A valve's rim may not go all the way round, so the endocardium and the epicardium stay joined |

In 37 four-chamber hearts, two openings touched in 2 (at 1 to 20 nodes).
An atrium touched ventricular tissue in 14 (at 1 to 111 nodes). That
contact is said only when labelling fails, as a place to look.

Where a removed cap or valve met the kept tissue is exactly the rim. Before
the caps go, each node of those faces gets the cap's tag in a point array,
`openingTag` (see [File formats](../file-formats.md)). Labelling reads it, so
the rims come from the tags, not from the shape.

## Labelling

**Actions → Label atrial surfaces…** opens a window that labels the volume at
once and shows the result: the rims in red in the 3D view, and a report of the
area of each surface. Nothing is written until you press OK.

The window uses one of two methods, shown at the top.

**How the rim is found**

| Method | When | How |
|---|---|---|
| Recorded rims | the volume came from **Extract chambers** | a boundary face whose three nodes carry `openingTag` is a rim face |
| Openings from the shape | any other atrial volume | the volume is voxelised; each blood pool is filled with a large ball; an opening is where a pool meets the outside; the rim is the shortest ring round each opening |

The shape method needs the mesh units (guessed from the mesh size) and a voxel
size about half the thinnest wall (0.5 mm by default). It takes 10 to 30
seconds; the recorded rims take about one second.

Removing the rims leaves one epicardium, and one endocardium per atrium.
Stray pieces of a few faces next to a rim join the rim. Anything else (an
opening missed, or a hole in the wall) is refused with a message, rather than
labelled wrongly.

### Gaps in a valve's rim

At the mitral or tricuspid valve, a few faces of the atrium can touch the
AV plane (a tag with role "other" and no chamber) or ventricular tissue,
instead of the valve. The recorded rim then has a gap there, and the
endocardium joins the epicardium through it. Labelling fails, or, with both
atria, finds one endocardium only.

ccdaf then labels again with each gap closed: the rim grows over the
boundary faces whose three nodes touch that tissue, where they join a rim.
The report says how many faces were added and what they touch. This is done
only when labelling fails without it, so a volume that labels without it
gets the same labels as before.

**Labelling of 16 four-chamber hearts with the gaps closed**

| Hearts | LA alone | RA alone | Both together |
|---|---|---|---|
| 9 with a gap: before | failed on 9 | failed on 6 | one endocardium on 7, failed on 2 |
| 9 with a gap: now | 9 labelled | 9 labelled | both endocardia on 9 |
| 1 with BB not lining the RA | failed, before and now | labelled | labelled |
| 6 without a gap | same labels as before | same | same |

Each endocardium found lay, node for node, on the segmentation's own
endocardium. Where the gap is closed, the rim is 2 to 9% of the surface
larger, taken from the epicardium near the valves.

### Which atrium is which

The epicardium is the surface nearest the outside (the convex hull). Each
endocardium is named from the tags behind it, through the tag names: an
endocardium on "LA body" and the left veins is the LA. Tissue shared by both
atria (BB) has no vote.

Without tag names, or on a volume with no tags, the name is a guess (a
mesh loaded without tags gets the default tag 1, which is the LA body's
number, but that proves nothing and is not used): the
cavity with more openings is the LA (four veins and the mitral valve, against
two caval veins and the tricuspid valve). The report then says the naming is
uncertain. Press **Swap LA and RA** if the guess is wrong; on a single atrium
it renames its endocardium.

## What is written

The same arrays as the ventricular labels (see
[Surface labels](surface-labels.md#what-is-written)): `surfaceLabelMask` on the
volume's points, and `surfaceLabel` on the boundary's faces.

**Atrial surface labels**

| Surface | `surfaceLabel` | `surfaceLabelMask` bit |
|---|---|---|
| rim | 1 | 1 |
| epicardium | 2 | 2 |
| LA endocardium | 5 | 16 |
| RA endocardium | 6 | 32 |

The rim shares value 1 with the ventricular base: both are where an
endocardium meets the epicardium. The legend calls it "rim" on an atrial
volume and "base" on a ventricular one.

## Tagging the regions of the volume

Volume UAC need each tetrahedron's region: the body, each vein, the
appendage. The tagging tools all work on triangles, so the regions are drawn
on the endocardium and then carried into the wall.

1. **Actions → Tag the endocardium…** (after Label atrial surfaces). The
   volume steps aside and its endocardium becomes the working surface. With
   both atria, you choose which one.
2. On a volume from **Extract chambers**, the seeds the openings can tell
   are placed for you: each vein and appendage seed just inside the opening
   its cap closed, and the MV or TV seed at the valve. Seeds with no cap
   (the CS and the RAA) are left for you to place, or to leave empty.
3. Each vein and appendage opening the tag names explain gets a **3 mm
   band** along its edge at once, as **Band at opening** would give. In the
   four-chamber cohorts the veins are clipped at or near the ostium, so
   there is too little stub to grow a region from a seed, and the band is
   the reliable answer: on one Zenodo mesh every tetrahedron of the
   segmentation's own vein rings took its vein's label. For veins with a
   longer stub, **Run tagging** grows them from their seeds instead. A
   band stays when its seed is empty and not ticked in **Select seeds…**
   (see [Seeds left empty](seeds-tagging.md#seeds-left-empty)), so you
   can grow the RAA alone and keep the SVC and IVC bands. Each vein
   whose opening is known grows from its whole cut edge too, so it wraps
   round its circumference and cannot take the next vein's edge. On a clipped vein that growth reaches too far
   into the body, which is why the band comes first.
   Two openings closer than twice the band width would meet halfway, on a
   line of shared vertices; the band triangles at those vertices go back to
   the body, which keeps a corridor one triangle wide between the veins (on
   one four-chamber mesh, 40 of the LSPV and LIPV bands' 697 triangles).
   The triangles off the rims give way first; a triangle on a vein's rim
   gives way only where it still touches another vein's band after that.
   Where the openings are only about two triangles apart, that still
   happens: on the mesh below, after a 0.7 mm remesh without refined rims,
   9 of the 287 rim triangles there became body, and 6 with this rule.
   The UAC are unaffected: on that mesh they had 0 folded triangles with
   and without the corridor. **Refine opening rims** before the remesh
   avoids it (see
   [Remeshing an extracted atrium](#remeshing-an-extracted-atrium)).
4. Correct as usual (see [Manual correction](manual-correction.md)): every
   tool works, including **Band at opening** for a vein clipped at its
   ostium.
5. **Actions → Apply to volume** accepts the tagging first, as **Accept
   tagging** would (pending corrections are committed, a triangle left
   unassigned becomes body, and each region is kept in one piece), then
   carries the labels into the tetrahedra and makes the volume the working
   mesh again. To change something, tag the
   endocardium again and apply again.

**How the labels cross the wall.** Copying the nearest endocardial label
fails when the wall is several tetrahedra thick: the border between two
regions can zig-zag inside the wall even when it is clean on the
endocardium. Instead, for each label one Laplace problem is solved in the
volume: 1 on the endocardium with that label, 0 on the rest of the
endocardium, and no condition on the epicardium and the rims. Each
tetrahedron takes the label with the highest value. Borders between regions
are then smooth surfaces through the wall, and a vein on the endocardium is
the same vein on the epicardium, which takes its labels from the
tetrahedra. Small islands join the neighbouring region they touch most. The
report gives how well the tetrahedra behind the endocardium agree with it
(99% on the two four-chamber meshes measured).

**A volume holding both atria.** Tag each atrium in turn: **Tag the
endocardium…** and **Apply to volume** for the LA, then again for the RA.
Each pass changes only the tetrahedra of the atrium being tagged. Which
atrium a tetrahedron belongs to comes from the tags the volume came with:
LA tissue is the LA's, RA tissue the RA's, and the tissue both share (BB)
is split as extraction splits it, by which endocardium it lines. The BB tag
itself is kept in `sourceTag`, and a merge back writes it unchanged. On one
four-chamber heart, each atrium then had exactly the tetrahedra it has
when extracted alone. (Before, the Laplace problems decided for every
tetrahedron, and 1,817 tetrahedra of LA body ended in the RA.)

**What is kept.** The new regions are written as `elemTag` in ccdaf's
atrial labels (1 LA body, 11 LSPV, …). When the volume had tag names (from
a four-chamber mesh), its previous tags are kept as the cell array
`sourceTag`, with their names in the field `sourceTagMap`, for a later
merge back into the four-chamber mesh. Colour by `sourceTag` to see them
with their names.

!!! note "Rings in the four-chamber cohorts"

    The vein rings of both four-chamber cohorts lie on the outside of each
    vein end, with no endocardium of their own: the veins on the
    endocardium are tagged as LA body. That is why a volume from Extract
    chambers still needs tagging, and why the seeds come from the caps
    rather than from the rings.

## Merging back into the four-chamber mesh

**Actions → Merge into source mesh…** writes what was computed on the
extracted atrium (its regions, UAC, depth, fibres, …) back onto the same
elements of the four-chamber mesh. Load the atrium, choose the action, and
pick the four-chamber file it was extracted from. The merged mesh opens as
the working mesh; save it as usual. To merge both atria, merge the left
atrium, then merge the right atrium into the result.

The atrium's elements must be the four-chamber mesh's own: an atrium that
was remeshed or cleaned after extraction is refused, and so is a different
mesh. Extraction stores each point's and element's id in the four-chamber
mesh (`sourcePoint`, `sourceCell`), and the merge uses them. An atrium
extracted before these ids were stored is matched by its coordinates
instead, with the same result.

**The fields.** Each field of the atrium is written on its elements or
nodes.

- **Same name in the four-chamber mesh** (for example `fiber` and `sheet`,
  which the ventricles have too): one array for the whole heart. The
  atrium's rows are replaced and the rest is unchanged.
- **New field:** outside the atrium it reads "not computed": NaN for
  decimal fields such as `uac_alpha`, and -32000 for integer fields.
- **Nodes shared with other tissue:** a value already there is kept. So
  after merging the left atrium and then the right, the nodes the two atria
  share keep the left atrium's α and β. The report says how many.
- **Not written:** `openingTag`, `surfaceLabelMask` and `sourceTag`, which
  describe the extracted atrium alone.

**The tags.** The regions of the tagged atrium are the same entities as the
four-chamber tags (body, vein rings, appendage ring), numbered differently,
and the tagging moves their borders into the body. They are written into
the four-chamber `elemTag` in its own numbering, matched by name: an
element of the atrium's body tag (LA body, RA body) that the tagging put in
a vein takes the tag of that vein's ring. Every other element keeps its
tag:

- a ring element the tagging left in the body;
- a tag shared by both atria, such as the interatrial bundle, where it lies
  in a vein's region;
- the elements of a region with no tag in the four-chamber mesh (for
  example the CS).

The report gives each count. On a Zenodo mesh, the left atrium's merge
retagged 11,539 body elements to the veins and the appendage, and left
151,093 as body.

## Remeshing an extracted atrium

An atrium can be remeshed on its own and put back, for example to refine it
where two veins are less than an element apart. On one four-chamber mesh
the LSPV and LIPV openings are 1.5 mm apart on the wall, about one element,
so only a one-triangle corridor of body fits between their bands; at
0.5 mm the strip between them is three elements wide.

1. **Refine opening rims…** (optional), on the four-chamber mesh, choosing
   the atrium and the longest rim edge, then save the result. See below.
2. **Extract chambers…**, choosing the atrium.
3. **Remesh volume** (see [Post-processing](post-processing.md#keep-the-interface-with-the-source-mesh))
   with **Adapt the boundary too** and **Keep the interface with the source
   mesh** ticked. The faces the atrium shares with the rest of the heart
   stay where they are; the endocardium and the rest of the epicardium are
   remeshed.
4. **Merge into source mesh…**, choosing the four-chamber file (the refined
   one, if you refined the rims). The old
   atrial elements are removed and the remeshed ones put in their place,
   joined at the interface. The result is a new four-chamber mesh.
5. Save it, and continue from there: **Extract chambers…** again, then
   label, tag, and compute as usual.

The merge refuses an atrium whose interface moved (remeshed without the
option, or from another mesh), and checks that every face between the old
atrium and the rest of the heart is on the remeshed atrium, so the result
is conforming. The report gives the change in volume (+0.01% on the
four-chamber mesh above, where the remesh took the atrium from 223,067 to
785,158 elements).

Two things to know:

- **The mesh is renumbered.** Nodes only the old atrium used are dropped,
  so atria extracted from the old four-chamber mesh no longer match the new
  one by their ids. Extract again from the new mesh.
- **A tag shared by both atria is split again** when you extract from the
  new mesh, on its new elements, so a few of its elements can change side
  (271 of 193,717 on the mesh above).

### Refining the opening rims

The remesh keeps the faces the atrium shares with its caps and valves, so
the rims keep the edges of the four-chamber mesh (about 0.9 mm, up to
1.3 mm, on the mesh above). Where two openings are close, two rows of
triangles do not fit between them on such edges. Moving the rim nodes does
not help, as it keeps the number of edges; the rims need more nodes.

**Actions → Refine opening rims…** splits every edge longer than the length
you give where the tissue of the chambers ticked meets their caps and
valves (the cap and valve roles of the tag names). Each element on such an
edge, tissue and cap alike, is cut in two at the edge's midpoint, in
passes, until no rim edge is longer. So:

- the mesh stays conforming and nothing changes shape: the volume of each
  tag and the area of the surface are unchanged;
- the halves keep every element field (tags, fibres); a new node takes the
  mean of its edge's two nodes for a decimal field, and for an integer
  field the value both share, or 0;
- the result is a new four-chamber mesh. Save it: extract from it, and
  merge back into it.

Use a length no longer than the remesh size, so the remesh can place small
elements along the rims. The default is 0.45 mm. With **Keep the interface
with the source mesh**, the remesh also keeps the elements next to the rims
close to the rims' size (see
[Post-processing](post-processing.md#keep-the-interface-with-the-source-mesh)).

**Measured on the four-chamber mesh above (left atrium, 0.45 mm, then a
0.7 mm remesh)**

| Step | Result |
|---|---|
| Refine opening rims | 14,966 edges split in 8 passes; longest rim edge 1.32 to 0.45 mm; 2,331,143 to 2,400,720 elements; volume of each tag and the surface area unchanged; 80 s |
| Remesh and merge | 257,459 elements replaced by 938,737; volume +0.02% |
| Bands | 48 corridor triangles between the LSPV and LIPV, none on the rim (9 without the refinement) |

**Rim triangles of the four veins and the appendage that became body, by
remesh size, after refining the rims (same mesh; "before" is the corridor
rule without rim triangles giving way last)**

| Remesh | Elements next to the rims | Triangles between LSPV and LIPV (median edge) | Rim triangles lost, before / now |
|---|---|---|---:|
| 0.7 mm | one size | 39 (0.48 mm) | 0 / 0 |
| 0.7 mm | interface size | 48 (0.47 mm) | 0 / 0 |
| 1.0 mm | one size | 23 (0.79 mm) | 9 / 0 |
| 1.0 mm | interface size | 49 (0.51 mm) | 4 / 0 |

The interface size costs elements where the remesh is coarse (437,000
against 340,000 at 1.0 mm; 939,000 against 883,000 at 0.7 mm). It
matters where the corridor rule alone is not enough: on one 0.7 mm remesh
whose triangles between the two veins were 0.71 mm (median), 6 rim
triangles still became body.

## Measured accuracy

On a four-chamber mesh from each of two cohorts, the recorded rims gave one
epicardium and one endocardium per atrium, for the left atrium, the right and
both, with at most 24 stray faces. The naming from the tags was certain in
every case.

The shape method was run on the same volumes with their tags and rims
removed, and compared with the recorded rims.

**Agreement of the shape method with the recorded rims (share of area)**

| Volume | Epicardium | LA endocardium | RA endocardium |
|---|---|---|---|
| LA, cohort 1 | 0.996 | 0.968 | |
| LA, cohort 2 | 0.986 | 0.989 | |
| LA + RA, cohort 1 | | 0.966 | 0.959 |
| LA + RA, cohort 2 | | 0.989 | 0.980 |

The rims themselves differ more, because they are different things: the
recorded rim is the crown the cap covered, and the shape rim is the shortest
ring round the opening. Both separate the same two sides. On both biatrial
volumes the guess from the number of openings named the atria correctly.
