# Keyboard shortcuts

The active panel determines what a key does. For example, the arrow keys navigate
rows in the queue and step through frames in the viewer. On macOS use
`Cmd` in place of `Ctrl` for application commands.

## Projects

The [File menu](../usage/projects.md) above the queue contains project
commands. After **Save Project As…**, subsequent saves update the new file.

| Key | Action |
| --- | --- |
| `Ctrl+N` | New project |
| `Ctrl+O` | Open project |
| `Ctrl+S` | Save project |
| `Ctrl+Shift+S` | Save project as |
| `Ctrl+Q` | Quit |

## Queue and settings

Select a [queue row](../usage/gui.md#queue-management) to navigate the tree.
Removing a row leaves the source file on disk.

| Key | Action |
| --- | --- |
| `Up` / `Down` | Select previous or next row |
| `Left` / `Right` | Collapse or expand a folder. Hold `Shift` to include descendants. |
| `Enter` | Open a frame or clip, or toggle a folder |
| `Ctrl+Shift+C` | Copy selected paths |
| `Delete` / `Ctrl+Z` | Remove rows or undo removal |
| `Ctrl+F` | Focus the search field when the pointer is over **Process Settings** |
| `Shift` while clicking **Render queue** | Render the selection |

## Playback and trim

Open a [sequence](../usage/gui.md#sequences-playback-and-trim-points) in the
viewer to set the playback and export range.

| Key | Action |
| --- | --- |
| `J` / `K` / `L` | Reverse, pause or play |
| `Left` / `Right` or `Shift+D` / `Shift+F` | Step one frame |
| `Shift+Left` / `Shift+Right` or `Alt+Shift+D` / `Alt+Shift+F` | Step ten frames |
| `Up` / `Down` | Previous or next clip |
| `I` / `O` | Mark in or out |
| `Alt+I` / `Alt+O` | Clear in or out |
| `\` | Clear both points |
| `Home` / `End` | Go to the first or last frame of the range |

## Viewer and comparison

Display adjustments affect the viewer. Clip exposure and active processing
settings also affect [exports](../usage/gui.md#export-controls).

| Key | Action |
| --- | --- |
| `F` / `0` | Fit to viewer |
| `1` through `4` | Zoom to 100% through 400% |
| `Ctrl+Shift+R` | Fit the window to the image |
| `E` / `Y` while dragging | Change display exposure or gamma |
| `Shift+E` while dragging | Change clip exposure |
| `R` / `G` / `B` | Toggle one channel |
| `Shift+R` | Reset display controls |
| `T` | Toggle an existing [snapshot](../usage/gui.md#snapshot-comparison) |
| `Ctrl+T` / `Shift+T` | Replace or clear the snapshot |
