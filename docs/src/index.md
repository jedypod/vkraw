# vkraw

vkraw develops camera RAW stills and cinema footage for compositing, grading
and photography. The desktop application and command line use the same
processing engine on Linux, Windows and macOS.

[Install vkraw](usage/install.md) · [Develop your first image](usage/first-run.md) · [Open a project](usage/projects.md)

![The desktop queue, viewer and processing controls](assets/gui-main.jpg)

## Choose an output

For compositing, keep the image scene-linear. For dailies, apply a display
transform if the player cannot apply one during playback.

| Task | Output |
| --- | --- |
| Composite a shot | [Scene-linear OpenEXR](usage/exr.md) preserves highlight headroom and negative values. |
| Send clips to grading | [ProRes](usage/prores-jpeg.md) stores camera log values in the selected gamut. |
| Review stills or dailies | Apply a [3D LUT](usage/prores-jpeg.md#optional-3d-lut) to encode JPEG or ProRes for the target display. |
| Archive the original mosaic | [Recompress to DNG](usage/recompress.md) bypasses demosaicing. Choose lossless compression and retain the original bit depth to preserve samples. |

## Develop a shot

Start with a [RAW file, folder or clip](usage/inputs.md). Use the
[desktop viewer](usage/gui.md) to compare settings and trim a sequence, or
[run a batch](reference/cli.md) from the command line.

White balance and gamut conversion affect the exported RGB values.
Adjusting the viewer’s exposure or gamma changes only what you see on screen.

## About vkraw

We consider [DMOD](processing/dmod.md) and [Ratio Harmonic Infill (RHI)](processing/highlights.md)
among the best open-source methods for demosaicing and highlight reconstruction.
Both run by default in vkraw’s [processing pipeline](processing/pipeline.md).

RHI estimates the colour of clipped highlights from nearby samples, helping
a bright lamp keep its hue all the way to the centre. DMOD then reconstructs
RGB while suppressing false colour in fine patterns such as woven fabric.
