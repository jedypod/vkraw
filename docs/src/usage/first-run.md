# Develop your first image

Start with one RAW still and an empty output folder. Both workflows below
produce a scene-linear OpenEXR file using the default processing settings.
Use your own filename in place of `frame.DNG`.

## Desktop

Launch vkraw from the desktop or run `vkraw gui`. A new project has an empty
queue.

1. Click **Add files** above the queue and select your RAW file.
2. Double-click the row to open the image. Press `F` to fit it in the viewer.
3. In **Output Settings**, choose the output folder and leave **Format** set to **EXR**.
4. Click **Render queue**. When the export finishes, hover over the row
   to see the output path. Open the EXR in your compositor.

To keep the queue and settings, choose **File → Save Project**. The
[project file](projects.md) and the exported image are separate files.

## Command line

Run the command from the directory containing the RAW still. An explicit
output filename makes the result easy to find.

```sh
vkraw frame.DNG -o frame.exr
```

Check that the command finishes successfully and that `frame.exr` appears
beside the source. Existing outputs are skipped by default. Choose a new
filename when comparing two versions.

## View the result

By default, vkraw applies the camera’s recorded white balance and writes
the EXR in the camera’s native gamut.
A viewer that sends those linear values straight to the display can make
midtones look dark. A mismatched input gamut can also shift colours.

For a compositor working in ACEScg, select **ACEScg** as the EXR gamut or
run `vkraw frame.DNG -g acescg -o frame_acescg.exr`. Interpret the file as
linear ACEScg and enable the compositor's display transform. For a file
you can send directly to a reviewer, use a [JPEG with a display LUT](prores-jpeg.md#jpeg-stills).
