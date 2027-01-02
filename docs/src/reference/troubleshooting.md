# Troubleshooting

To isolate a problem, try one frame in an empty output folder. In the desktop application,
check the queue row and **Log**. Use **About → Processing details** to inspect
the processing path and **About → About and diagnostics** for build information.

## A command exported files instead of opening the viewer

Passing a path directly to `vkraw` starts an export. To inspect the file
first, put `gui` before the path. For example, `vkraw gui --view frame.DNG` opens a still and
`vkraw gui shot.vkraw` opens a [project](../usage/projects.md).

## A project opens with missing files

Projects store full paths to the originals. Check that the source drive
is mounted at the same path and the files are readable. Restore the original
paths and reopen the project. If you need only the settings, load the project
as a processing preset into a new queue.

## The render skips an image or part of a clip

Check the output path in the queue tooltip. Existing files are skipped by
default. Choose a new destination to keep both versions. If a clip is short,
check its in and out points. Press `\` in the viewer to clear both before
submitting again. Changing the range has no effect on a batch already running.

## The preview differs from the export

Pause playback and wait for the full-quality preview. Check display exposure,
gamma and the viewer LUT. They can change the preview while leaving an EXR
untouched. In the compositor, match the [EXR input gamut](../usage/first-run.md#view-the-result)
and display transform. For ProRes or JPEG, check **Apply LUT** before export
and avoid applying a baked transform twice.

## GPU processing fails or falls back to CPU

Use separate filenames to compare runs. The trace shows which stages used
the GPU and why a stage fell back.

```sh
vkraw frame.DNG --backend auto --trace -o auto.exr
vkraw frame.DNG --backend cpu --trace -o cpu.exr
```

If the CPU succeeds, try `--backend gpu --trace` with a new filename to
check whether vkraw can connect to the GPU. On macOS, remove any `VKRAW_GPU_API` override
to restore Metal. On Linux and Windows, check the Vulkan driver. Some stages
always use the CPU. See [backend selection](../performance/backends.md).

If memory runs out, try `--parallel 1` and check the
[memory budgets](../performance/memory.md). Half-size methods process
a whole frame at once.

## File drops fail on Linux

On native Wayland, use **Add files** or **Add folder**. If XWayland is
available, launch without `--wayland` for file drops.
