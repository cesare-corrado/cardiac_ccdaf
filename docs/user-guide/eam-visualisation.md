# EAM & visualisation

## Loading an EAM mapping

**EAM → Import EAM** reads a mapping and adopts its surface as the working
mesh. Pick the source with **EAM format** in the file dialog:

- **Carto-Study** — a Carto study `.xml`; you then choose one of its mappings.
- **Carto-mappings** — a Carto `<map_name>.mesh` (+ its electrodes).
- **OpenEP** — an OpenEP case (`.mat`, MATLAB v7 or older; a v7.3 file must be
  re-saved with `save(..., '-v7')`).

The surface arrives with its point-data fields (bipolar/unipolar voltage,
LAT, …) and a set of **electrode** positions drawn as spheres.

CCDAF's guarantee: whenever the surface later moves — smoothing, clipping, a
segmentation round trip — the electrodes are re-warped to keep their
distance-to-wall, on the same side. The method is in
[Concepts → Electrode displacement](../concepts.md#electrode-displacement).

### Electrograms

Tick **Load electrograms** in the EAM file dialog to also read the
electrograms (EGMs) of the map. It is off by default: it takes a few seconds
to tens of seconds (about 14 s for a 1500-point PentaRay map, 27 s for a
6700-point OctaRay map) and adds 20–75 MB to a saved bundle.

Once the map is chosen, an **Electrograms** dialog shows:

- **Mapping catheter** — the connector whose electrode positions are stored,
  set to the one CCDAF detected from where the points sit. Change it only if the
  detection is wrong.
- **Always stored** — the reference channel, every bipole that a point of the
  map uses (for a PentaRay: 1-2 and 3-4 of each spline), and the unipoles of
  those bipoles.
- **Extra channels** — every other channel in the map's ECG files (surface ECG,
  CS, …), unticked. A ticked channel is stored as a trace only, with no
  position.

**Load** reads them; **Cancel** keeps the map without electrograms.

An **OpenEP** case holds its electrograms in the same file, so there is no
dialog: **Load electrograms** keeps them (reference, bipolar, its two
unipoles, and every extra channel the case was built with) or drops them.
Each OpenEP point is stored as one placement.

What is stored, per catheter placement (one placement = one ECG file, the
catheter at one location):

- the traces, as raw integer counts plus the gain to convert them to mV;
- the reference annotation: the sample where the reference channel activates,
  which is time 0. A point's activation is at its LAT on that axis;
- the position of every mapping-catheter electrode, so non-point electrodes
  have a position too.

Notes the import may report:

- **Missing splines.** Some Carto position files lack whole splines. When the
  points of that placement show which spline is missing, the others keep their
  positions; otherwise their positions are left empty. Traces are always kept.
- **Points from another catheter.** A point recorded with another catheter
  (for example the ablation catheter) keeps its electrode, but no electrogram
  is stored for it.

The electrograms are kept in a **File → Save data** bundle and reloaded with
it. When the surface moves, the catheter electrodes move with the other
electrodes, by the same rule. See [File formats](../file-formats.md#electrograms).

## Exporting

**EAM → Export** writes either:

- **Binary** — a pickled `{'surface', 'electrodes'}` bundle, as the reference
  Carto pipeline consumes (plus the electrograms under `egm`, when loaded); or
- **VTK** — the surface with every field, for ParaView (electrodes are separate
  geometry and are not embedded).

- **OpenEP (.mat)** — an OpenEP case: the surface with its fields
  (LAT, Bipolar, Unipolar, Impedance, Force; the region tags as
  `cell_region`), the mapping points and, when loaded, their electrograms.
  This works for a map imported from Carto too: each point gets the bipole,
  unipoles and reference of the placement it was recorded at.

  When the map has extra channels (surface ECG, CS, …), a dialog lists them
  all, ticked. Untick the ones you do not need: OpenEP stores each one as a
  full trace for every point, so each adds about as much to the file as the
  bipolar electrograms. The dialog shows the estimate.

The dialog also offers an **ASCII** VTK option (text rather than binary; VTK
only — a pickle has no text form). See [File formats](../file-formats.md).

## Visualisation panel

<figure markdown="span">
  ![Mesh coloured by an EAM field with electrodes](../assets/screenshots/eam-field.png)
  <figcaption>A mapping rendered by field, with electrode positions shown.</figcaption>
</figure>

Controls how the mesh is coloured:

- **Field** — which point-data field to project onto the surface.
- **Colour map** — the colour map used to render it.
- **Auto min/max** — take the colour range from the field's own data range; when
  off, set **Min** / **Max** by hand.
- **Iso lines** — number of discrete colour bands.
- **Opacity** — how opaque the surface is (10–100 %). Lower it to see electrodes
  inside the chamber. While fibres are shown the surface is faded to at most
  25 %; a lower setting still applies.
- **Show electrodes** — draw the mapping's electrode positions (greyed until a
  mapping with electrodes is loaded).
- **Show fibres**, **Direction**, **Segments**: draw a volume's `fiber` or
  `sheet` directions as line segments over a see-through surface (greyed until
  the volume carries `fiber`). See [Fibres](fibres.md#showing-the-fibres).

The **Visualise** menu and the **Display** options control which overlays
(points, projected points, slices) are shown. **Visualise → Control panel**
hides the whole left panel, to give the views more room; tick it again to bring
it back at the width it had.

## Electrogram view

With a map loaded with electrograms (see [Electrograms](#electrograms), or a
`.pkl` bundle that carries them), tick **Visualise → Electrograms**. The 3D view
stays as it is, and an electrogram panel opens on its right; drag the divider to
resize it. Untick it to close the panel.

**Picking an electrode.** Press **Pick electrode** at the top of the panel, then
left-click near an electrode in the 3D view. The nearest `_car.txt` point is
picked, and the panel shows the electrograms of its catheter placement (the
catheter at that location). The 3D view then also shows that placement's
bipoles:

- **blue** — a point (in `_car.txt`), drawn where the point is. Carto puts a
  point on either electrode of its bipole, so this is the first or the second
  electrode;
- **red** — a bipole Carto did not keep as a point, drawn at its first
  electrode;
- the **picked** bipole is larger, with a white arrow that always points from
  the bipole's first electrode to its second (the bipole direction). For a
  point on the second electrode, the arrow ends at the sphere instead of
  starting from it. Untick **Show bipole** at the top of the panel to hide the
  arrow.

The blue and red bipoles can be picked too. Picking a point of another placement
replaces them with that placement's bipoles. Like the other picking tools,
**Pick electrode** stops any tool that was using the mouse.

**The panel**, top to bottom:

- **Reference**, **Bipolar**, **Unipolar**, **Extra** — tick to show or hide
  each type of trace; **−** / **+** lower or raise that type's gain. Each type
  has one vertical scale for all its rows, so amplitudes can be compared by eye
  (a low-voltage bipole looks small).
- **WOI** zooms to the window of interest, **Full** shows the whole recording;
  the toolbar zooms and pans the time axis only (rows move with the scroll bar,
  amplitudes with **−** / **+**). The reference trace always follows the time
  range of the traces below it.
- The **reference** trace, pinned at the top with the time axis: ms, with 0 at
  the reference activation.
- The other traces, scrolling: one group per bipole (the bipolar trace, then its
  two unipoles), then the extra channels. A channel that was not recorded at this
  placement keeps its row, labelled *not recorded*.

**Units.** The vertical axis has no units: each row has its own baseline, and
each type its own scale. Two things give the amplitude:

- a **scale bar** on the first row of each type (for example *1 mV*): a round
  value that fits in a row. It follows **−** / **+**;
- the **readout** at the right of the toolbar: the channel, the time and the
  value in mV of the trace under the mouse, for example
  `20A_7-8   t = 12 ms   0.534 mV`. It works on the reference trace too.

A trace taller than its row runs into its neighbours, and the reference trace
is cut at the edge of its strip; press **−** to bring it back. Values at the
recorder's limits (about ±98 mV) are stored as recorded: they are saturated
samples, not missing data.

The window of interest is shaded, 0 ms is a dashed line, and a bipole that is a
point has a red tick at its LAT. The picked bipole's rows have a shaded
background. Clicking another bipole's rows selects that bipole, in the panel and
in 3D.
