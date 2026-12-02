# Seeds & tagging

## Seed selection

The **Seed type** dropdown at the top of the panel chooses which set of
surface points you are placing — and, with it, what the rest of the workflow
offers:

- **seed_LA** (default) — the left atrium: the six anatomical landmarks below
  that drive region tagging. Exported under the `seed_LA` key.
- **seed_RA** — the right atrium: five seeds (see
  [Right atrium](#right-atrium)), the same tagging, correction and clipping
  with the right-atrial labels. Exported under the `seed_RA` key.

The sets are independent: you can complete both in one session — switching
the dropdown keeps each set's picks — and a saved bundle carries every
completed set at once. The rest of this section describes the default
**seed_LA** set; the right atrium works the same way.

!!! note "`landmarks_LA_UAC` removed"

    An earlier version offered a `landmarks_LA_UAC` set of four left-atrial
    landmarks. The atrial coordinates are computed without them, so the set is
    gone. A file that still carries it loads; that set is ignored.

!!! note "Renamed from `seed`"

    The six-seed set was called **seed** and written under the `seeds` key.
    New files use `seed_LA`. Files carrying the old key still load, and the
    status bar says so; the next save writes the new spelling.

### One dropdown drives four panels

**Seed type** is the workflow's one anatomy switch. Tagging, Manual correction
and Clipping have no dropdown of their own: each follows this one and offers
only what that seed type defines, so the left atrium's veins never appear on a
mesh that has none. Each of the three names the type it is following, and says
so when there is nothing to offer.

| Seed type | Pick points | Tagging | Manual correction | Clipping |
|---|---|---|---|---|
| `seed_LA` | 6 seeds | LSPV, LIPV, RSPV, RIPV, LAA radii | LA body, LSPV, LIPV, RSPV, RIPV, LAA | LSPV, LIPV, RSPV, RIPV, MV |
| `seed_RA` | 5 seeds | SVC, IVC, CS, RAA radii | RA body, SVC, IVC, CS, RAA | SVC, IVC, CS, TV |

The tools act on the atrium of the chosen seed type: switch to `seed_LA` to
correct or clip a left atrium, to `seed_RA` for a right one. Values you tuned
(a radius factor, the active label, the clip region) are remembered for each
seed type across the switch.

**Run automatic tagging** acts on the chosen seed type and no other, so
changing the dropdown never re-runs another set's tagging behind your back.

Tagging needs six anatomical landmarks, placed **in order**:

| # | Seed | Meaning |
|---|---|---|
| 1 | LSPV | Left superior pulmonary vein |
| 2 | LIPV | Left inferior pulmonary vein |
| 3 | RSPV | Right superior pulmonary vein |
| 4 | RIPV | Right inferior pulmonary vein |
| 5 | LAA  | Left atrial appendage |
| 6 | MV   | Mitral valve (centre) |

**Start seed selection**, then click each landmark on the surface. The heads-up
prompt shows which seed is next. Each pick:

1. snaps to the nearest **visible** surface vertex (hardware picking — no
   bleed-through to the far wall);
2. is rejected if it is too close to an existing seed;
3. for the PV seeds, is checked against an anatomical prior (the pick must sit
   on a protrusion — see [Concepts](../concepts.md#seed-geometry)).

Controls:

- **Select seeds…** opens a list of the seeds, each with a checkbox. All are
  ticked at first. **Start**, **Undo** and **Reset** act on the ticked seeds
  only, and the others stay where they are. To re-pick the LAA and the LIPV
  of a finished set, tick those two and press **Start**. When not every seed
  is ticked, the panel shows the ones you are working on.
- **Undo** removes the last ticked seed placed, so you can re-pick it.
- **Reset** removes the ticked seeds. It does not start picking again: a
  seed left empty is a choice (see [Seeds left empty](#seeds-left-empty)),
  and **Start** is the way to pick it again. With every seed ticked, Reset
  clears the whole set.
- **Start seed selection** asks for the ticked seeds, in order. With every
  seed ticked it begins a fresh set. The exception is when
  another tool interrupted this one (see
  [Troubleshooting](../troubleshooting.md#a-tool-switched-itself-off-when-i-started-another-one)):
  then it resumes where it stopped, keeping the seeds already placed.
- **Save seeds… / Load seeds…** — seeds are stored as names + coordinates (no
  vertex ids), so they reload onto a clipped or refined mesh, each snapped to
  the current surface by nearest point. A set with seeds left empty saves
  too; on load, a seed missing from the file is reported only if tagging
  needs it.

### Seeds left empty

**Run tagging** decides what to do with each region from its seed:

**What Run tagging does with a region, by the state of its seed**

| Seed | Region |
|---|---|
| Placed | Grown from the seed |
| Empty, not ticked, region already on the mesh (a band at an opening, say) | Kept as it is |
| Empty, and the atrium can do without the region (CS, RAA) | Absent: its area stays in the body |
| Empty otherwise | Tagging stops and names the seed |

So, on a right atrium, tick the RAA and press **Reset** to leave the
appendage out; the [atrial coordinates](uac.md) run without it. The left
atrium has no seed that can be left empty yet: an LA without its appendage
is untested.

<figure markdown="span">
  ![Placing seeds on the surface](../assets/screenshots/seeds.png)
  <figcaption>Seed placement — markers on the surface with the next-seed prompt.</figcaption>
</figure>

## Automatic tagging

Once the seeds are in, the **Tagging** panel grows each region as a **geodesic
region** from its seed and writes the labels into `elemTag`.

- **Radius factors** — a per-region cap on how far each region grows, expressed
  as *factor × median edge length*. Each vein has its own factor and the LAA has
  a larger default (it is a lobed pouch that expands more than the vein tubes).
- **Disable automatic tagging** — a guard that greys out the run button to
  prevent accidental re-runs.
- **Run automatic tagging** — performs the tagging.

The regions and their labels:

![Region labels](../assets/img/region-legend.png){ width="320" }

<figure markdown="span">
  ![Atrium coloured by region after tagging](../assets/screenshots/tagged-regions.png)
  <figcaption>The tagged atrium — each region in its label colour.</figcaption>
</figure>

After tagging, refine the result in [Manual correction](manual-correction.md).

## Right atrium

Choose **seed_RA** and place five seeds, **in order**:

| # | Seed | Meaning |
|---|---|---|
| 1 | SVC | Superior vena cava (inside it) |
| 2 | IVC | Inferior vena cava (inside it) |
| 3 | CS  | Coronary sinus (inside it) |
| 4 | RAA | Right atrial appendage (inside it) |
| 5 | TV  | Tricuspid valve (centre); used for clipping, not tagged |

The CS and the RAA can be left empty (see
[Seeds left empty](#seeds-left-empty)): a right atrium from a four-chamber
heart has neither.

### Guess RAA

With **seed_RA** chosen, the seed panel shows **Guess RAA**. It places the
RAA seed where the appendage probably is, in two steps, because neither
works alone:

1. ccdaf maps the atrium without its appendage (the
   [atrial coordinates](uac.md), about 30 s) and takes the point at the
   appendage's place on the template. That is near the appendage, but
   often not in it.
2. Within 35 mm of that point along the wall, away from the openings and
   the vessels, it takes the point that stands out most: the farthest
   outward from a heavily smoothed copy of the wall. An appendage is a
   pouch, so it stands out. Over the whole wall, other bumps win.

The marker reads **RAA (guess)** until you replace it.

It needs the SVC and IVC tagged (the bands of **Tag the endocardium** are
enough) and something that tells the septal side: a CS tag, or an atrium
extracted from a four-chamber mesh.

Check the guess. It was measured on the 14 published right atria (CS
tagged) and on one four-chamber right atrium whose appendage was tagged by
hand:

**Where the guessed RAA seed landed on 15 right atria**

| Rule | Inside the appendage | Farthest miss |
|---|---:|---:|
| Step 1 only (published atria measured with the CS turned into body) | 5 | 21.7 mm |
| Steps 1 and 2 (what the button does) | 12 | 33.5 mm |

The search distance and the smoothing were chosen on these same atria, so
expect fewer hits on new ones.

If it is not inside the appendage, tick RAA in **Select seeds…** and press
**Start** to pick it yourself, or **Reset** to leave the appendage out.

Tagging writes these labels to `elemTag`:

**Right-atrial labels**

| Region | `elemTag` |
|---|---:|
| RA body | 2 |
| SVC | 21 |
| IVC | 23 |
| CS | 25 |
| RAA | 27 |

The right-atrial body is 2, not the left atrium's 1, so a mesh that holds both
atria keeps them apart. The legend and its colours follow the labels present:
a left atrium, a right atrium, or both.

The radius factors start at 50 for the venae cavae and the appendage, which
are wider than the pulmonary veins, and at 25 for the narrower coronary sinus.
On the 16 labelled right atria of the published fibre atlas, these starting
values gave regions that overlap the published ones by a Dice coefficient of
about 0.6 to 0.9. Tune them before running, as for the left atrium.
