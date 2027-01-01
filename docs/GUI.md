# vkraw desktop

`vkraw gui` is a native desktop front end for vkraw. It queues RAW frames and
folders, edits every processing setting, shows where outputs will be written,
exports one frame or the whole queue, and inspects a developed frame in a
float viewer. It uses the same processing library, defaults and validation
as the `vkraw` command line; it never runs or parses the command line.

```sh
cargo build --release --locked
target/release/vkraw gui                         # empty queue
target/release/vkraw gui /media/raw/2026         # queue a folder (recursive)
target/release/vkraw gui --output renders --view frame.DNG
```

| Option | Effect |
| --- | --- |
| `PATH...` | Open one `.vkraw` project or add files and folders to a new queue. |
| `--output DIR` | Use `DIR` as the output folder. |
| `--view FILE` | Add `FILE` and open it in the viewer. |
| `--no-sequences` | Disable sequence grouping for this launch. |
| `--wayland` | Use native Wayland (see [Linux](#linux-wayland-and-x11)). |

## Main window

- **Menu bar** at the top of the queue pane. **File** contains project and preset
  commands. **About** contains *Processing details* and *About and diagnostics*.
- **Toolbar** below the menu bar includes Add files, Add folder, Add glob (a pattern as `vkraw` accepts
  it), Image sequences and the Log toggle.
- **Queue** (left, full height, resizable): imported folders are roots with
  nested folders; files added on their own appear under *Loose files*. Rows
  show status as an icon and text, the elapsed time and a details button; the
  destination appears when the column is wide, and always in the row's
  tooltip.
- **Settings** (right of the viewer, above the output settings): grouped processing and performance settings and a
  search field (Ctrl/Cmd+F over the panel). Scroll with the wheel or
  Alt+left-drag, which stops at either end; a plain drag never scrolls.
- **Output** (right column, below the settings, with a draggable divider): the output folder, *Replace existing files*, *Set modified time to capture time* (on by default),
  the *Frame rate* of playback and movies (a clip's own recorded rate is used while *Use clip frame rate* is on, which is the default),
  the sequence name and start frame, a summary of the outputs to write, then
  the file format with its output gamut (EXR), its DNG recompression settings
  (DNG), or, for display-referred output, its colorspace and LUT followed by
  the ProRes or JPEG settings, and performance. *Retry failed*, *Cancel batch*
  and **Render queue** are pinned at the bottom.
- With the viewer floated, the main window shows the queue at the left and
  the output settings at the right; the process settings stay beside the
  floating viewer.
- **Status strip** (bottom): scanning, batch progress, elapsed time, the
  actual backend and processing memory. **Log**, from the toolbar, opens a
  panel at the bottom of the queue column with errors, warnings, per-frame
  timings and run summaries.

Drop files or folders anywhere on the main window, or on the viewer. Drops on
the viewer are added to the queue without changing the viewer's frame.

### Queue behaviour

- Frames are identified by their canonical source path. Dropping the same
  file or an overlapping folder again does not duplicate it or reset its
  status. A later import of a parent folder moves existing frames under it
  (keeping their identity) and the output preview changes to match.
- Imports run in the background and add files by RAW extension without
  opening them, so large folders import quickly. A file the decoder cannot
  read is reported when it is previewed or exported, and that frame fails.
  A failing folder does not discard others. Directory symlinks inside a walk
  are skipped, as on the command line; an explicitly chosen link is followed.
  Submissions wait until scans finish. *Cancel scan* keeps what was already
  added.
- X-Trans frames always develop with DMOD's X-Trans form (half size's when
  Half or HalfCD is selected) and the configured lowpass, whatever the demosaic
  algorithm. Settings look the same whatever sensors are queued; the viewer
  shows a warning when a previewed X-Trans frame uses a different algorithm
  than the one selected.
- **Remove from queue** never deletes or moves source files. Selecting a
  folder removes every frame below it. *Undo* restores the most recent
  removals (64 groups) with their status. Frames in a running batch are
  locked (🔒) and stay until it finishes.
- Filters change only what is shown. **Render queue always submits every
  queued frame**, including rows hidden by filters or collapsed folders, in
  natural path order.
- Selection: click, Shift-click for a range, Ctrl/Cmd-click to toggle.
  Keyboard: Up/Down move, Left/Right collapse/expand the first level,
  Shift+Left/Right collapse/expand nested folders recursively, Ctrl/Cmd+Shift+C
  copies the selected item filepaths, Enter opens the viewer or toggles a
  folder, Delete removes, Ctrl/Cmd+Z undoes. Double-click opens
  a frame in the viewer or toggles a folder.

### Image sequences

Drop or add a Magic Lantern `.MLV` clip like any RAW file: it is one sequence,
labelled `A001.mlv [0-813]`; its split chunks
(`.M00`…) are picked up with it and never listed. An Apple ProRes RAW `.mov`
clip is added the same way (`A001.mov [0-345]`); other `.mov` files in a
dropped folder, such as ProRes 422 renders, are skipped. A Blackmagic RAW
`.braw` clip is added the same way (`A001.braw [0-289]`). A clip is a sequence
whether or not detection is on.

**Image sequences** is enabled by default in the main toolbar and saved
with the project. Files in the same directory form a sequence when their
basenames have the same prefix followed by a final decimal frame number and
the same extension (case-insensitive). For example,
`A002_998_20261017_000001.DNG` through `A002_998_20261017_000190.DNG`
form one sequence. Any separator, or none, is accepted; padding may vary.
Different folders and extensions stay separate. Detection uses the files you
import; opening a single numbered RAW does not import its siblings.

Sequences require at least two frames, and at least 80% of the numbered range
must be present: `take_1`, `take_3`, `take_4`, `take_5` is one sequence with a
gap, while camera stills such as `IMG_0012`, `IMG_0047` and `IMG_0103` stay
individual images. Duplicate
numbers such as `take1.dng` and `take01.dng` make that candidate group ambiguous,
so its files stay individual images. Numeric suffixes beyond the unsigned
64-bit range also stay individual images.

A sequence, clip or numbered files, is a single queue row showing its frame
range and aggregate status; its frames are not listed. Double-click or press
Enter to open it in the viewer and step through its frames there; viewing any
of its frames selects the row. Selecting a sequence includes all of its frames
for rendering the selection and **Remove from queue**; to drop single frames
of a file sequence, turn **Image sequences** off. A filter keeps the
row while any of its frames matches. Each frame keeps its own status, source
identity and output filename. **Render queue** includes
every queued frame with grouping either on or off.

**Sequence name** (Output) names every sequence frame from a template, default
`{name}/{name}.%05d` (the file format adds its extension), with a sample name
under the field; **Start frame**
renumbers sequences (Auto starts clips at 1001 and keeps file sequences'
numbers). See [the README](../README.md#inputs-and-output) for the tokens and
placement. When the template writes no folder, or in ProRes mode, file
sequences are shown where their outputs go: outside their source folder.

The viewer shows a bottom **Sequence frame** slider for the current sequence,
along with the source frame number, position/count and range. Scrubbing visits
existing frames in numeric order and skips gaps; it requests an ordinary
preview, with no playback or frame-rate assumptions. The selected sequence
stays selected while scrubbing, so exporting the selection still exports the
whole sequence. Disabling detection hides the slider and restores individual
queue rows while preserving the inspected frame and selected member frames.

**In and out points.** **I** and **O** mark the viewed clip's in and out
points at the frame shown; **Alt+I** and **Alt+O** clear them. A Ctrl+click on
the time bar marks the frame under the pointer without moving the playhead:
left of the playhead it sets the in point, right of it the out point. An in
point after the out point (or an out point before the in point) clears the
other. **\\** clears both, and right-clicking the time bar offers the same
marks and clears. The time bar shows the range as a blue band with a bracket at
each end (at the clip's own first or last frame when only one point is set),
and its row reads `In n · Out m`. Drag a bracket to move its point; a tag above
it shows the frame, and a point stops at the other rather than crossing it.
**Home** and **End** go to the in and out points, or to the clip's first and
last frame when they are not set. Playback (J, K, L) loops between the points, starting at
the in point (backwards: the out point) when the frame shown lies outside
them, and exports of the clip leave out the frames outside them; the log says
how many. The points are the source frame numbers, stored per clip (a clip
file, or a file sequence as one entry) with the project, like clip exposures.


### Settings

Settings apply to all queued frames; there are no per-frame overrides.
Controls, choices, ranges, defaults and help come from shared descriptors
(`vkraw-app`'s `schema`), so every registered algorithm, highlight method,
transfer, gamut and compression appears without GUI changes. Defaults match
the command line (DMOD with the lowpass filter at sharpen 0.15, signed log transfer, RHI, camera white balance,
camera-native gamut, active-area crop, half ZIPS EXR, skip existing).

Settings that the command line hides (currently the demosaic interpolation
transfer and the typed lateral CA model) are not shown; they keep their
defaults. *Pre-demosaic* holds what happens to the mosaic before it is
demosaiced: hot and cold pixel repair with its threshold (see
[HOT_PIXELS.md](HOT_PIXELS.md)) and lateral chromatic aberration correction;
raw CFA exports bypass both. Lateral CA is a checkbox, *Correct lateral CA*;
the solve is never typed. A frame outside a sequence is measured on its own.
A sequence is solved once, on its first frame, whichever of its frames is
viewed first, and the solve serves every frame of the clip in previews and
exports alike, so the correction does not jitter from frame to frame. *Solve
current frame* measures the frame in the viewer instead and holds that solve
for the clip from then on. *Copy solve* puts the viewed image's solve on the
clipboard as the `--lateral-ca fixed --lateral-ca-model "…"` options, under a
comment saying what the ten numbers are, ready to paste into a command line.
Projects save held solves by sequence. Processing presets omit them. *Axial CA*, listed
after lateral CA because it runs after it, is a checkbox with its radius, its
mode (both passes, transfer or spill removal) and, among the advanced
settings, a sharpness gate (see [AXIAL_CA.md](AXIAL_CA.md)). Custom gamut
primaries and matrices are typed as one list, as with `-g` on the command
line: values separated by spaces or commas; a wrong count or a non-number is
reported under the field, and an invalid gamut by the same validation the
command line uses.

*Decoder downscale*, first in the Demosaic group, decodes ProRes RAW and
Blackmagic RAW clips smaller, straight from the bitstream: *Full*, or *Level
1*, *2* or *3*. What a level means depends on the clip, as its tooltip
explains: 1/2, 1/4 and 1/8 for ProRes RAW and most Blackmagic RAW; 2/3, 1/3
and 1/6 for the URSA Cine 12K LF and 17K; 1/2 and 1/4 for banded and
four-colour Blackmagic RAW, whose level 3 gives 1/4. A level a clip lacks gives
its smallest; the viewer stats show the size delivered. At a level the
algorithm and its settings, the interpolation transfer and hot pixel repair
are disabled with "A decoder downscale level skips this for ProRes RAW and
Blackmagic RAW"; the post-filter (lowpass and sharpen), lateral and axial CA
and highlight reconstruction stay, since they apply to RGB. The post-filter
runs in the configured interpolation transfer, greyed but still used. The
level greying does not know the source: an MLV clip or a still in the queue keeps its mosaic and is still
demosaiced and repaired by vkraw with the disabled settings' values. A
Blackmagic RAW clip has no mosaic: it always hands over braw_rs's RGB, which
the settings above never touch. So the same settings are also disabled, at any
level, while the viewer shows a source stored as RGB (Blackmagic RAW, Canon
sRAW, linear DNG), with "This source is stored demosaiced (RGB); the demosaic
settings do not apply". This follows the frame on show, so stepping between a
mosaic frame and an RGB one in the queue toggles it; with no frame shown only
the level greys them. A CFA export always takes the mosaic, so the
choice is disabled while *Export CFA* is on.

CFA export is a checkbox, *Export CFA*, in the CFA export group; while it is
on, the level, layout and clip-normalization settings apply and settings that
the chosen level does not use (demosaic, highlights, and white balance or
gamut below levels 3 and 4) are disabled.

**DNG format** (*Format → DNG* in Output Settings) recompresses queued raw
frames, sequences and MLV/ProRes RAW clips into compact DNG files using LJ92,
JPEG XL (lossless modular or lossy 16-bit XYB), or Uncompressed, with optional
bit-depth reduction (`16`/`14`/`12`/`10`-bit `XLog` linearization) and sidecar
copying. Selecting DNG disables non-applicable develop, framing and CFA
controls, while keeping the live developed viewer, show LUT and **Clip
exposure** active so you can dial per-clip exposure and write it losslessly
into each DNG's `BaselineExposure` tag (*Write clip exposure to
BaselineExposure*). Original DNG filenames and case are kept verbatim by
default (*Keep original DNG filenames*). Settings that do not apply are
disabled with the reason beside them (for example white balance during a
level-2 CFA export) and are kept for when
you switch back; they never cause errors. Numeric fields accept exact values
beside their sliders. In any numeric field, Up/Down step the digit at the
text cursor (with `0.01` and the cursor before `1`, Up gives `0.02`); with
the cursor at the end of a decimal number they step a new decimal place
(Down on `0.1` gives `0.09`). The mouse wheel over a focused field steps
the same digit instead of scrolling. Alt+drag steps the digit under the
pointer (right or up increases).
Ctrl+click (Cmd+click on macOS) on any slider or numeric field restores its
default. Text that does not parse, or values the shared
validators reject, show an inline error; the last valid value stays in force
and previews and submissions are blocked until it is fixed. Values are never
clamped silently. Each group has a reset and *Reset all* restores every
default.

*Pixel aspect ratio*, in the output settings, declares how wide a stored
pixel is shown: *Auto* (the default) takes the ratio the source records (a
Blackmagic RAW clip's anamorphic squeeze, DNG DefaultScale, an MLV clip's
sensor readout) and 1 when it records none; *Custom* gives the *Custom ratio*
(slider 0.5–3, typed 0.1–10, default 1; Ctrl+click resets it) for footage shot
anamorphic whose files do not say so. Pixels are not resampled unless *Crop
and size* asks for it: EXRs keep the squeezed pixels and record the ratio in their `pixelAspectRatio` header,
and the viewer shows them stretched. The ratio describes the sensor as the
camera held it, so a frame turned a quarter by its orientation takes the
reciprocal. ProRes movies record it as their `pasp` atom and JPEGs as their
JFIF density, which few viewers apply; the setting also applies to the
viewer (see [Viewer](#viewer)). The setting is
saved with presets and projects and is `--pixel-aspect` on the command line.

*Crop and size*, after the format in the output settings, frames every
developed format the same way (see the README's *Crop and size*). *Crop to
aspect* (*Off* or *Custom*) crops to a centred rectangle of the *Aspect ratio*
(displayed width over height, default 2.39). *Square pixels* stretches
anamorphic frames to their displayed shape. *Size* is *Native*, *Scale* (a
factor up to 4) or *Long edge* (pixels), and *Filter* is Lanczos2 or
Blackman-Harris, which applies when resizing or squaring pixels. None of them
develops again: the viewer outlines a crop aspect over the image, darkening
what it cuts, and the info bar adds the output size (`· output 1920×803`).
On the command line they are `--crop-aspect`, `--resize`, `--square-pixels`
and `--resize-filter`.

### Clip exposure

Developed output applies an exposure in stops as a gain in linear light,
the last step before the output gamut conversion (CFA exports stay
sensor-referred). Two controls set it:

- *Default exposure* in the **Exposure** group of the settings is the default
  for every clip: *Metadata* (the default) applies what each source records
  (Blackmagic RAW and ProRes RAW baseline exposure, DNG BaselineExposure; 0
  for a source that records none), *Off* applies none (sensor-referred, as
  earlier versions), and *Custom* applies the *Custom exposure* value to all clips.
  It is `--exposure` on the command line and is saved with presets and
  projects.
- The **Clip exposure** row at the top of the settings, framed in the accent
  colour because it belongs to the viewed clip alone, sets that clip's own
  exposure: a −6..+6 stop slider with a typed value, a tick at the default
  the clip would have without a choice of its own (usually what the source
  records), a badge saying where the value comes from (*metadata*, *off*,
  *setting* or *custom*) and *Reset*, which also answers double-click or
  Ctrl+click on the slider. A file sequence is one clip, with one value for
  all its frames. Only clips you change keep a value, which is saved in the
  project (see [Presets and projects](#presets-and-projects)): a file or clip
  by its path, a file sequence by one entry naming its frames with the frame
  number as `%0Nd`, such as `/shoot/A_%04d.dng`, however many frames it has.
  A sequence's value applies while **Image sequences** groups it; with
  grouping off its frames are individual images. The row is disabled, with the
  reason, for a CFA export and while the selection spans several clips.
  Edits show at once and develop again; the demosaic is not redone.

Holding **Shift+E** and dragging over the image changes the viewed clip's
exposure (left darkens, right brightens); **E** alone changes the viewer's
display exposure, which never reaches an export, and **Y** changes the
display gamma. An overlay at the top of the image names the value being
changed and shows it as you drag; it floats over the image, so the viewer
does not move.

### Exports

An output folder must be chosen before the first export; vkraw-gui never writes
into the launch folder implicitly. **Render queue**, at the bottom of the
output settings, exports everything. To export part of the queue, select
frames (or a folder or sequence) and hold **Shift**: the button becomes
**Render selection (N)**. The same is in a selected row's context menu
(**Render N selected frames**). Either exports the selected frames and every
frame inside a selected folder, including rows hidden by filters.
Every export goes to the output folder. The prospective outputs are computed in
the background without creating anything and keep the command line's tree:
each imported folder's name, then its relative path, with the format's
extension (`.exr` or `.jpg`), and sequence
frames named by the sequence name. Distinct
frames that would map to the same output (including case-equivalent names and
two imported folders with the same name) are a blocking error; one frame is
never silently dropped.

A submission freezes its frames, effective settings and destinations. Edits
afterwards affect the preview and the next run; the status strip shows
*Preview/next run settings changed*, and *Run N settings* in the log lists
what the run captured. Only one export runs at a time.

Statuses are Ready, Queued, Waiting for resources, Decoding, Developing,
Encoding, Finalizing, Succeeded, Skipped, Failed and Cancelled, and only
stages the scheduler actually reports are shown. Progress counts finished
frames (including skipped, failed and cancelled) over the submitted count; an
ETA appears only after several completions and is labelled as an estimate.
*Cancel batch* stops admitting frames; frames already being processed finish
their current stage, completed outputs remain, and frames that never started
become Cancelled. *Retry failed* resubmits failed, cancelled and interrupted
frames. Closing the window during a batch asks whether to keep running or to
cancel and quit after in-flight work drains.

## Viewer

Double-click a frame (or press Enter) to open the single viewer window, or
focus it if it is already open. While it is open, selecting another frame
shows that frame; with several frames selected, the most recently clicked one
is shown. Selecting a folder does not change it. The window has its own size
and position and can be moved to another monitor; closing it never removes
frames or cancels exports.

The viewer develops the frame in memory through the production pipeline to
scene-linear float32, labelled **Live float preview**: EXR half rounding and
lossy compression are not shown. Crop, CFA layout trimming and the
applied orientation match the export; the status line shows the orientation
actually applied (1 when **Ignore orientation** is on) and the crop. The pixel
inspector reports decoded sensor coordinates. A CFA export shows the sparse RGB mosaic the EXR would contain; inspect
it at 100%, since zooming out averages neighbouring photosites.

Changing a processing setting re-renders the frame: after about 150 ms of
continuous editing, or as soon as the edit ends. Until the new result arrives
the previous image stays, marked *Updating — previous settings*. White balance
and gamut edits instead show their colour on it at once, marked *Live colour —
updating*, until the develop replaces it. When changing
frames, the last completed image stays visible while the new target decodes and
develops. The title and timeline name the requested frame; an overlay identifies
the displayed previous frame, and the status and pixel inspector describe those
retained pixels. If loading fails, the previous image stays with an error.
The first preview uses a placeholder until its pixels arrive. Encoder settings
do not re-render.

Non-square pixels are drawn stretched across by the frame's pixel aspect
ratio, as the EXR or movie declares it: a 2x anamorphic frame appears twice as wide as
it is stored. The zoom shown is per stored row (at 100% a 2x frame's pixels
are two screen pixels wide and one tall); fit, fill and the window fit use the
stretched width. Changing the ratio applies at once, without developing again.
The pixel inspector still reports stored pixel coordinates. The status line
shows the ratio after the resolution when it is not 1 (`4096×2160 · PAR
2.00`), for every output format alike.

### Snapshot comparison

Click **Snapshot** in **Process Settings** to store all current settings and
retain the matching float preview. The button becomes **Toggle Snapshot**.
Click it or press and release **T** to switch between the two settings states;
the controls show the active state, and edits affect that state. Key repeat,
release and window focus changes do not toggle again.

The saved settings follow image navigation. On the first toggle after changing
images, the new image is rendered with those settings; subsequent toggles reuse
the two cached previews. A previous image is never presented as a completed
snapshot of the new target. While rendering, the usual updating/error overlays
identify any retained pixels. Cached float buffers are shared without copying
and remain charged to the processing memory budget; textures share the display
cache budget.

**Ctrl+T** or **Ctrl-click** replaces the snapshot with the active settings;
**Shift+T** or **Shift-click** clears the alternate state and keeps the active
settings. Capture also works before a preview is available. T without a saved
state does nothing. These shortcuts work over viewer controls and Process
Settings, except during text entry.

Exposure, tonescale, gamma and channel selection are independent display
controls and apply equally to both states. Zoom and pan preserve the inspected
area, including full/half resolution comparisons. The status and pixel
inspector describe the displayed pixels. The settings snapshot lasts until
cleared, the project changes or the application exits. Exports use
the active settings.

### Display contract

For each channel of a linear sample `L`, exposure `E` (stops) and display
gamma `G` (0.2–4.0, default 2.2):

```text
X = L × 2^E
T = X                           if tonescale is off or X < 0.18
T = 0.6724 / (-0.64 - X) + 1    otherwise
D = min(1, max(0, T))^(1/G)
```

With display-referred output (ProRes or JPEG) and a `.cube` LUT loaded (an
export setting the viewer mirrors), the tonescale is replaced: each channel of
`X` is encoded by the output colorspace's log curve (the same 65537-entry
table the export uses) and
the triple is looked up in the LUT with the export's tetrahedral
interpolation, `T = LUT(curve(X))`, then clamped and shown as it is: the LUT
encodes for display, so the gamma control is disabled while it applies. The
shaper is the output colorspace. The **LUT** checkbox at the right of
the viewer controls switches the preview on and off (the export always applies
the LUT); loading a LUT switches it on, and with it off the tonescale and gamma
apply as usual.

`D` is the value written to the window's framebuffer. There is no piecewise
sRGB curve, display-gamut conversion, chromatic adaptation or automatic
exposure. The selected processing gamut
is part of development; nothing further is converted for display, so
camera-native, wide-gamut and XYZ data appear as numbers, not as a
colour-managed photograph.
Negative values show black. The default-on tonescale compresses highlights
smoothly toward white; disabling it clips values above the display range.
NaN/infinite samples show a magenta/black checker (their
count is in the status line).

- **Exposure**: −6 to +6 EV, default 0. The first half of the slider's travel
  either side of centre covers 2 stops and the rest 4 more (ticks at −6, −2, 0,
  +2, +6). Type an exact value; Ctrl+click or double-click the slider, or
  press *0*, to reset. Hold **E** and drag over the image: left darkens,
  right brightens (hold **Y** and drag to change gamma the same way; an
  overlay on the image shows the value). This is the display only; **Shift+E** changes the clip's
  exposure (see [Clip exposure](#clip-exposure)).
- **tonescale**: on by default; unavailable while a LUT is shown. Compresses
  highlights to help with preview and evaluation, after exposure and before gamma. Values below 0.18 pass
  through unchanged; the hyperbolic branch uses precomputed coefficients.
- **Gamma**: a linear slider from 0.2 to 4.0, default 2.2; type an exact value,
  Ctrl+click or press *2.2* to reset. Hold **Y** and drag horizontally over
  the image to adjust. Increasing G lightens mid-tones. This
  is separate from the demosaic interpolation transfer. Disabled while a LUT
  is shown.
- **Channels**: RGB, or R, G or B replicated to grey before exposure, tonescale
  and gamma.
  Press **R**, **G** or **B** to show that channel and again to return to RGB.
- **Reset display** (**Shift+R**) restores 0 EV, LUT on, tonescale on, gamma
  2.2 and RGB.
- **LUT** and **tonescale** sit at the right end of the controls. **LUT** is
  available while a LUT is loaded, and switches its preview on and off.

Exposure, tonescale, gamma and channels are display preferences only: they
never change processing, exports or metadata (the LUT is part of the export
settings), and changing them only redraws
the resident float image. They are kept across frames and projects.

Fit (F or 0), 100%–400% (1–4), zoom with the scroll wheel around the cursor,
or Ctrl+left-drag or Alt+middle-drag: right or up zooms in, around where the
drag started. A left drag on a clip or file sequence scrubs its frames,
like dragging the sequence slider: the width of the image spans the whole
clip, right moves forward, and gaps in a sequence are skipped. Panning is
Alt+left-drag or middle-drag, and a still image pans with a plain left drag.

While you scrub, or step through frames or stills quickly with the keys or
clicks in the queue (each change within a third of a second of the last),
frames are developed cheaply so they follow the drag: only
white balance, exposure, the gamut conversion and any LUT apply, with
highlight reconstruction, chromatic aberration correction, hot pixel repair
and the post-filter off. Each clip is decoded as near HD (1920 pixels across) as
its source allows: at the decoder level (ProRes RAW, Blackmagic RAW) or with
the half-size demosaic (stills, MLV) that comes nearest, so a 4K clip is
shown at 2048 pixels across, a 1080p mosaic clip at 960 (the half-size
demosaic is the cheapest it has) and a 17K Blackmagic RAW clip at its
smallest level. When you let go, or stop for a third of a second, the frame is developed
again with your settings and replaces the quick one. CFA mosaic views are not changed.
**Fit window** (Ctrl+Shift+R; Cmd+Shift+R on macOS) resizes the viewer window
to the image at the current zoom, keeping it within the monitor and
correcting once if the toolbar or status line rewraps at the new width.
**Left/Right** move between still images, or within the current sequence.
**Shift+F/D** move forward/back one still or sequence frame;
**Alt+Shift+F/D** move forward/back ten sequence frames. The existing
**Shift+Left/Right** ten-frame sequence shortcut remains available, including
when the sequence slider has focus. Steps stop at the ends and skip gaps.
**Up/Down** move between clips (sequences or standalone images).

Zoom, pan and Fit/Fill mode remain across image navigation. The centre keeps
its fractional horizontal and vertical position; manual zoom scales inversely
with image width. Matching aspect ratios therefore show the same relative
area at different resolutions. Full-to-half processing doubles the native
pixel zoom and halves the centre coordinates, preserving the displayed area.
For differing aspect ratios, width determines magnification and each centre
coordinate scales with its own dimension.
The queue selection follows the viewer, and
the queue scrolls to it when it is off screen. At 100% one image pixel covers one physical display pixel on
HiDPI displays, sampled nearest-neighbour; zoomed-out views filter the linear
data (a box pyramid and bilinear sampling) before display encoding. Hovering
shows display and sensor coordinates and the original linear values, read
from the float data rather than the screen.

### Presentation path and colour configuration

The image is drawn by vkraw's own wgpu shader from Rgba32Float tiles, not by
egui's sRGB image path. egui prefers a non-sRGB (Unorm) swapchain, in which
case the shader writes `D` directly. If a platform provides an sRGB-encoding
swapchain, the shader writes the sRGB EOTF of `D`, so the stored, encoded value
is still `D`; About shows which applies. Readback tests verify both cases on a
real device.

`D` is what the application writes. The operating system's compositor,
display colour management, monitor calibration and panel response are outside
vkraw's control. For numerical inspection, disable display colour
transformations that would alter framebuffer values (for example a macOS
display profile conversion or HDR/"auto colour management" modes) where your
platform allows; vkraw does not claim that a monitor physically implements the
selected gamma.

## Resources

Previews and exports share one memory admission budget, one compute pool and
one development stage, so a preview never runs development concurrently with
a batch frame on the same backend workspace and never exceeds the configured
memory limit. With a batch running, the latest preview is admitted at the next
safe boundary and admissions alternate between preview and batch, so neither
starves the other; a waiting preview shows *Waiting for batch resources*. At
most one preview develops at a time, and one newer request waits; a newer
request supersedes the older one before admission or development. While a
batch owns the backend, previews use it too (the status line shows the actual
backend).

The viewer's float image (about 16 bytes per pixel including its pyramid) stays
charged to the processing budget while displayed. So do the preview cache's
frames (4 bytes per photosite each): the viewed image's decoded mosaic and its
frame at the input of the stage last edited, and the decoded mosaics of the
previous and next queued images, prefetched once the viewer is idle and never
during an export. After a step to another image the neighbours are also
developed in the background, next first, and the image left behind stays
finished, so stepping shows them at once and the status line reads *cached*;
each finished image costs about 16 bytes per pixel. After a settings edit
neighbours are only decoded, and the finished ones are dropped. Prefetching
uses free memory only. Everything cached is evicted, finished images first,
whenever a preview or an export needs the room, and dropped when it stops being
a neighbour. Display textures are tiled,
uploaded on demand and limited to 384 MiB of the rendering device. A first
preview loads progressively over coarser levels; an image that replaces the
shown one (the next frame, a new develop, a snapshot switch) uploads every
visible tile before it is drawn, so it never flashes coarse blocks. Texture
memory is separate from processing memory (About shows the resident amount).

On a discrete Vulkan GPU or on Metal on macOS, the window draws with the
processing device (About says whether it does). Developed frames for the viewer
(previews, neighbours, and frames while playing or dragging the time bar) then
stay on the GPU: the develop leaves them as half-float textures with their own
coarser levels and the window draws those directly, with no readback, host
pyramid or upload. The pixel inspector reads the pixel under the pointer back,
in half-float precision, and the status line does not count NaN or infinite
samples for such frames. A CFA view, a frame larger than the GPU's texture
limit or one that does not fit the GPU memory left is read back as before.
Elsewhere (an integrated Vulkan adapter, a software adapter, an adapter on
another backend, or `VKRAW_SHARE_GPU=0`) the window has its own device and
every frame is read back and uploaded as tiles. Using the GPU to draw the
window is not evidence that demosaicing ran on the GPU: see the backend shown
per run and in the viewer.

## Presets and projects

vkraw starts with an empty **Untitled** project. Open a project from **File**,
drop one `.vkraw` file onto the window, or launch `vkraw gui shot.vkraw`.
Opening a project never starts an export. An asterisk in the window title
marks unsaved edits. Projects are saved only on request.

| File command | Shortcut | Effect |
| --- | --- | --- |
| New Project | Ctrl+N | Start with an empty queue and default processing settings. |
| Open Project… | Ctrl+O | Open a project file. Open Recent lists the last ten projects. |
| Save Project | Ctrl+S | Save to the active file. Choose a location the first time. |
| Save Project As… | Ctrl+Shift+S | Save a new version and continue working in that file. |
| Revert Project… | | Confirm discarding edits and reload the file on disk. |
| Quit | Ctrl+Q | Close vkraw. A running batch needs confirmation before cancellation. |

Use Cmd on macOS. Before leaving a modified project, choose **Save**,
**Don't Save** or **Cancel**. Cancelling the file picker or a failed save
leaves your project open. If you keep editing during a save, the asterisk
stays until those later edits are saved too.

A project stores the queue, sequence grouping, output folder, processing
and export settings, clip exposures, in and out points and completed lateral
CA solves. **Solve current frame** changes the project. An automatic solve
or an export finishing leaves the modified indicator alone. Use **Save Project**
to record their latest results. Missing sources appear as Missing and
in-progress frames reopen as Interrupted.

Window placement, viewer controls, recent files and the default grouping
for new queues are application preferences. A project brings its own
grouping so its sequence edits still apply. Source media stays on disk.
Projects store full paths, including native filenames outside UTF-8.

**Save processing preset…** writes settings alone. **Load processing preset…**
can read settings from either a preset or a project without replacing your
queue or changing the active file. Both use `.vkraw` TOML files with a
file kind and version. This pre-release build reads version 1 only.
vkraw does not import or update earlier sessions or presets on startup.

## Platforms

### Linux: Wayland and X11

winit 0.30, which eframe 0.33 uses, delivers file drops on X11 but not on
native Wayland. On a Wayland session that also provides XWayland
(`DISPLAY` is set), vkraw-gui therefore connects through X11 so drag-and-drop
works. `--wayland` uses native Wayland; Add files, Add folder and Add glob
still work there. Native dialogs use the XDG desktop portal.

### macOS and Windows

CPU processing always works. On macOS, GPU processing uses Metal, as on
the command line. The window itself is drawn with Metal on macOS and with Vulkan or DirectX 12 on Windows.

### macOS

- **Shortcuts use Cmd.** egui's `Modifiers::COMMAND` is Cmd on macOS and Ctrl
  elsewhere, so Ctrl+Shift+R does nothing there; Fit window is Cmd+Shift+R.
- **Blank viewer after a programmatic resize.** egui-wgpu's default feature
  `macos-window-resize-jitter-fix` turns on the Metal layer's
  `presentsWithTransaction` when a window reports a resize and turns it off at
  the window's next other event. After Fit window resized the viewer, the
  viewer intermittently stayed blank — title bar only — while it kept
  rendering correctly sized frames, until the user resized it by hand. Moving
  the pointer over it or clicking did not help. vkraw-gui therefore depends on
  egui-wgpu with `default-features = false` (Metal comes from its direct
  `wgpu` dependency). The cost is a slight flicker while drag-resizing.
  Re-check this when upgrading eframe/egui-wgpu before re-enabling defaults.
- **Window placement.** egui reports the monitor's size but not its origin, so
  Fit window only moves the viewer to keep it on screen when the window lies
  within (0, 0) to the monitor size, taken to be the primary monitor; on any
  other monitor it is limited to the monitor's size but not moved. Negative
  saved positions are valid (a monitor left of the primary) and are restored
  as saved; the restored size is limited to the current monitor. macOS
  itself keeps windows below the menu bar, so a programmatic move or resize
  may land a little away from the requested position.
- **Investigating window bugs.** System Events keystrokes reach winit without
  their modifiers (Cmd+Shift+R arrives as a plain R), and its synthetic
  clicks are unreliable. Post real events with `CGEvent` instead, for example
  from a small Swift script. Capturing the screen needs Screen Recording
  permission for the terminal or editor running the session.

## Validation status

Verified on Linux X11 (NVIDIA RTX 3060, Vulkan): the automated tests listed in
[TESTING.md](../TESTING.md#gui-and-application-services), a run on Canon CR2
files with GPU processing and the viewer, and a 10,000-frame queue at about
5 ms per main-window frame (UI logic, excluding GPU paint). **Not yet verified**:
packaged builds on Windows, macOS, Linux Wayland, mixed-DPI monitors and
non-NVIDIA adapters, and native file-manager drag-and-drop end to end (drops
are delivered by winit; the import path they feed is tested). These need the
platform acceptance checks in the specification before cross-platform support
is claimed.
