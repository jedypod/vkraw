# Projects and presets

A project saves your queue, edits and output settings. A processing preset
lets you reuse settings on a different queue.

## Open and save a project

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

On macOS, use `Cmd` in place of `Ctrl`. If you quit or switch projects
with unsaved changes, vkraw asks you to **Save**, **Don't Save** or
**Cancel**. If you cancel the file dialog or the save fails, the current
project stays open. Edits you make while a save is in progress keep the
asterisk visible until you save again.

For example, open `shot.vkraw` and use **Save Project As…** to create
`shot-v2.vkraw`. Subsequent saves update `shot-v2.vkraw`. **Revert Project…**
reloads that version and discards changes since the last save.

## What a project contains

A project stores the queue, sequence grouping, output folder, processing
and export settings, per-clip exposure, and in and out points. It also
stores completed [lateral chromatic aberration corrections](../processing/optical.md).

Choosing **Solve current frame** marks the project as modified. An automatic
lens correction or a completed export leaves the modified indicator unchanged.
Use **Save Project** to keep the latest correction data and export status.

The project records the full path to each source file, including paths with
non-UTF-8 filenames. The media stays in its original location. When you reopen
a project, unavailable sources appear as **Missing** and frames that were
still rendering appear as **Interrupted**.

Window placement, viewer controls, recent files and the default sequence
grouping for new queues are application preferences. Opening a project
restores its own grouping so that edits still apply to the same sequences.

## Reuse processing settings

**Save processing preset…** writes settings alone. **Load processing preset…**
can read settings from either a preset or a project without replacing your
queue or changing the active file. Both use `.vkraw` TOML files with a
file kind and version. This pre-release build reads version 1 only.

For example, to reuse the settings from `daylight.vkraw` on a night shoot,
open the night project and choose **File → Load processing preset…**.
Select `daylight.vkraw`. Check the new settings in the [viewer](gui.md#snapshot-comparison)
before saving the night project.
