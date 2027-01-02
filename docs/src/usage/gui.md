# Desktop interface

The desktop application combines a render queue, an image viewer and
processing controls. Run `vkraw` with no arguments on a desktop, or use
`vkraw gui` to open files without exporting them.

```sh
vkraw gui /media/raw/2026
vkraw gui --output renders --view frame.DNG
vkraw gui shot.vkraw
```

See [launch options](../reference/cli.md#desktop-launch) and
[keyboard shortcuts](../reference/shortcuts.md).

## Main window

The queue sits on the left, the viewer in the centre and the settings
panels on the right. You can move the viewer and **Process Settings**
into a separate window.

![File and About above the queue, viewer in the centre and settings on the right](../assets/gui-main.jpg)

| Region | Purpose |
| --- | --- |
| **Menu bar** | **File** manages [projects and presets](projects.md). **About** opens **Processing details** and **About and diagnostics**. |
| **Toolbar** | Opens dialogs to add files, folders, or globs, toggles **Image sequences**, and toggles the **Log** drawer |
| **Queue** | Lists imported folders as roots with nested folders, loose files under *Loose files*, and sequences as single rows with frame ranges, statuses, elapsed time, and destination tooltips |
| **Settings** | Groups processing and performance controls with a live search field (`Ctrl+F` / `Cmd+F`), per-group resets, and **Reset all** |
| **Output** | Selects the output folder, overwrite policy, capture-time preservation, frame rate, sequence naming, file format, framing, and export buttons |
| **Status strip** | Displays scan progress, batch progress, elapsed time, active backend, and processing memory |

Drag and drop files or folders anywhere on the main window or onto the viewer.
Drops on the viewer add items to the queue without replacing the displayed
frame. Drop a `.cube` file onto the window to load it as the show LUT.

## Queue management

If you add the same file twice, vkraw keeps its existing queue entry and
status. This also applies when you add folders that overlap. During a scan,
vkraw checks file extensions in the background. If a file is unreadable,
you see the error when you preview or export it.

- Removing rows with **Remove from queue** or `Delete` never deletes or moves
  source files on disk.
- Undo (`Ctrl+Z` / `Cmd+Z`) restores up to 64 recent removal groups with their
  prior statuses.
- Rows belonging to a running batch display a lock icon and stay locked until
  the batch finishes.
- **Render queue** includes rows hidden by filters and processes files in
  natural path order.

| Key or action | Queue behaviour |
| --- | --- |
| `Up` / `Down` | Move selection across rows |
| `Left` / `Right` | Collapse or expand the selected folder |
| `Shift+Left` / `Shift+Right` | Collapse or expand nested folders recursively |
| `Enter` or double-click | Open a frame or sequence in the viewer, or toggle a folder |
| `Ctrl+Shift+C` / `Cmd+Shift+C` | Copy selected file paths to the clipboard |
| `Delete` | Remove selected items from the queue |
| `Ctrl+Z` / `Cmd+Z` | Undo the last removal |

## Sequences, playback, and trim points

Cinema clips (`.MLV`, ProRes RAW `.mov`, `.braw`) always appear as single
sequence rows. Still image sequences group into single rows while **Image
sequences** is enabled in the toolbar. See
[Input formats and sequences](inputs.md#sequence-detection-and-naming) for the grouping
rules.

The **Sequence frame** bar below the viewer shows the source frame number,
your position in the sequence and the frame range. Drag across the image or
the bar to scrub.

If you change frames more than once every third of a second, vkraw switches
to a preview about 1920 pixels wide and skips some processing steps. It
decodes ProRes RAW and Blackmagic RAW at reduced resolution and uses
half-size demosaicing for Bayer and X-Trans images. Pause to see the frame
with all your settings applied.

![Sequence range and marked in and out points](../assets/gui-timeline.png)

In and out points trim both playback and exports. In this example the clip
starts at 1001. Marking 1024 through 1120 includes 97 frames. The project
stores the source frame numbers for each clip.

| Shortcut or action | Timeline behaviour |
| --- | --- |
| `J` / `K` / `L` | Play backwards, pause, or play forwards within the active range |
| `Left` / `Right` or `Shift+D` / `Shift+F` | Step back or forward by one frame or still |
| `Shift+Left` / `Shift+Right` or `Alt+Shift+D` / `Alt+Shift+F` | Step back or forward by ten sequence frames |
| `Up` / `Down` | Switch to the previous or next clip in the queue |
| `I` / `O` | Mark the in or out point at the current frame |
| `Alt+I` / `Alt+O` | Clear the in or out point |
| `\` | Clear both in and out points |
| `Ctrl+click` on time bar | Set the in point (left of playhead) or out point (right of playhead) without moving the playhead |
| `Home` / `End` | Jump to the in or out point (or clip start and end when unset) |

## Settings and per-clip exposure

Processing settings apply to the whole queue. If a control is unavailable
for the current format or source, the panel explains why. When you switch
back, the control retains its value.

In a numeric field, use `Up`, `Down` or the mouse wheel to change the digit
at the cursor. Hold `Alt` and drag to change the digit under the pointer.
To reset a slider or numeric field, use `Ctrl+click` (`Cmd+click` on macOS).

The **Clip exposure** row at the top of the settings panel belongs to the viewed
clip or sequence alone. It adjusts linear gain from `-6` to `+6` stops before
the gamut matrix and displays a badge showing whether the active value comes
from `metadata`, `off`, `setting`, or `custom`. Hold `Shift+E` and drag
horizontally over the viewer image to adjust the viewed clip's exposure directly.
In **Format → DNG**, **Write clip exposure to BaselineExposure** writes each
clip's resolved exposure into the output DNG's `BaselineExposure` tag without
altering raw samples.

## Viewer and display controls

The viewer processes the selected frame in scene-linear RGB using 32-bit
floating point. A GPU shader converts these values for display. The preview
does not include the effects of rounding to half precision or applying
lossy compression when you export an EXR.

![Viewer controls and the pixel inspector](../assets/gui-viewer.png)

Without a loaded LUT, each channel of a linear sample $L$ converts to
framebuffer value $D$ using viewer exposure $E$ (stops) and display gamma $G$
(`0.2` to `4.0`, default `2.2`):

$$X = L \cdot 2^E$$

$$T = \begin{cases} X & \text{if tonescale is off or } X < 0.18 \\ \dfrac{0.6724}{-0.64 - X} + 1 & \text{otherwise} \end{cases}$$

$$D = \operatorname{clamp}(T, 0, 1)^{1/G}$$

Here $L$ is the scene-linear pixel value, $E$ is display exposure in stops,
$T$ is the tonescaled value, $G$ is display gamma, and $D$ is the framebuffer
value. `vkraw` performs no display gamut conversion, chromatic adaptation, or
piecewise sRGB curve. Negative values display as black, and NaN or infinite
values display as a magenta and black checker pattern.

When you load a `.cube` file and enable **LUT**, the viewer applies the
selected log curve to $X$ and uses tetrahedral interpolation to look up
the result in the 3D LUT. This replaces the viewer’s tone curve. Display
exposure, tone curve, gamma and channel selection affect only the preview.

| Shortcut or action | Viewer behaviour |
| --- | --- |
| `F` or `0` | Fit image to viewer |
| `1` to `4` | Zoom to 100% through 400% (100% maps one image pixel to one physical display pixel) |
| Scroll wheel, `Ctrl+left-drag`, or `Alt+middle-drag` | Zoom around cursor or drag origin |
| `Alt+left-drag` or middle-drag (plain left-drag on stills) | Pan image |
| Hold `E` and drag | Adjust display exposure (`-6` to `+6` EV) |
| Hold `Y` and drag | Adjust display gamma (`0.2` to `4.0`) |
| Hold `Shift+E` and drag | Adjust the viewed clip's export exposure |
| `R`, `G`, `B` | Isolate one channel in monochrome, or press again to return to RGB |
| `Shift+R` | Reset display exposure, LUT preview, tonescale, gamma, and RGB channels |
| `Ctrl+Shift+R` (`Cmd+Shift+R` on macOS) | Resize viewer window to fit the image at the current zoom |

## Snapshot comparison

Click **Snapshot** in **Process Settings** to capture the current settings and
keep a copy of the preview. The button changes to **Toggle Snapshot**.
Press `T` (or click the button) to switch between the two setting states while
holding zoom, pan, and display controls fixed.

- Press `Ctrl+T` (or `Ctrl+click`) to overwrite the saved snapshot with the
  active settings.
- Press `Shift+T` (or `Shift+click`) to clear the snapshot and keep the active
  settings.
- When you step to another frame, vkraw renders that frame with the saved
  settings as needed.
- Exports use whichever settings are active when you start the render.

## Export controls

Choose an output folder before your first export. Click **Render queue**
to export all queued frames. To export a subset, select rows, folders or
sequences and hold `Shift`. The button changes to **Render selection (N)**.
You can also right-click a selected row to render the selection.

When you start a batch, vkraw records the files, settings and destinations
for that batch. You can keep previewing frames and adjust settings for the
next batch while the current one runs.

Click **Cancel batch** to stop starting new frames. Work already in progress
can finish. Click **Retry failed** to resubmit failed, cancelled or
interrupted frames.

## Platform notes

On Linux sessions that run Wayland with XWayland (`DISPLAY` set), vkraw
connects through X11 by default so file drag-and-drop works reliably under
`winit 0.30`. Pass `--wayland` to run native Wayland (file and folder dialogs
still work through the XDG desktop portal).

On macOS with Metal and on systems with a discrete Vulkan GPU, the viewer
and image processing share a GPU device. Preview frames stay on the GPU
as half-precision textures, avoiding a copy back to system memory.
Set `VKRAW_SHARE_GPU=0` to use separate devices.
