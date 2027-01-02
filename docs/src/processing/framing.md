# Crop and resize

vkraw crops and resizes images during export. Changing the framing in
the desktop application leaves the demosaicing and highlight reconstruction
results intact.

## Sensor crop

`-c` (`--crop`) selects which portion of the oriented sensor image is kept
after demosaicing (see the diagram in [Processing pipeline](pipeline.md#sensor-mosaics-and-crop-order)).

| `-c` value | Kept sensor rectangle |
| --- | --- |
| `active` (default) | Sensor `ActiveArea`, ignoring camera `DefaultCrop` |
| `default` | Camera metadata `DefaultCrop` relative to `ActiveArea`, falling back to `active` when absent |
| `none` | All decoded sensor pixels, including optical-black and border margins |

## Aspect crop, square pixels, and resize

Four output framing flags apply consistently across EXR, ProRes, and JPEG
exports. Raw `--cfa` exports ignore them.

- `--crop-aspect RATIO` crops the image around its centre without resampling.
  Enter the displayed width divided by the height (`0.1` to `10`). For
  example, use `2.39` for a widescreen crop. The calculation accounts for
  anamorphic pixels.
- `--square-pixels` resamples anamorphic footage for players that ignore
  pixel aspect ratio. If the ratio exceeds 1, vkraw increases the width.
  If it is below 1, vkraw increases the height. The output uses square pixels.
- `--resize N` resamples the frame while preserving its shape. Values up to `4`
  act as a scale factor (`0.5` halves both dimensions, `2` doubles them). Values
  above `4` set the long edge in whole pixels (`1920`), measured after
  `--square-pixels` when both are enabled.
- `--resize-filter lanczos2|blackman-harris` chooses the separable resampling
  kernel (default `lanczos2`).

```sh
vkraw anamorphic.braw -o scope_exr --crop-aspect 2.39
vkraw anamorphic.braw -o dailies --format prores --crop-aspect 2.39 --square-pixels --resize 1920
vkraw frame.DNG -o half_soft.exr --resize 0.5 --resize-filter blackman-harris
```

## Resampling filters and encoding domain

The CPU filters rows first and then columns, repeating the nearest pixel
at each boundary. As in OpenImageIO, output pixel $i$ maps to source
position $(i + 0.5) / s - 0.5$, where $s$ is the scale factor. When
reducing the image size, vkraw widens the filter by $1 / s$ to reduce
aliasing.

<figure>
  <img src="../assets/resize-kernels.svg" alt="Lanczos2 and Blackman-Harris resampling filter kernels">
  <figcaption>The 1-D kernels for `lanczos2` (default, radius 2 px with negative lobes) and `blackman-harris` (radius 1.5 px, strictly non-negative).</figcaption>
</figure>

- Use `lanczos2` (default) for sharper edges when slight ringing beside
  high-contrast transitions is acceptable.
- Use `blackman-harris` (OpenImageIO's 3-pixel width) when you want a softer,
  strictly non-negative filter that cannot ring or produce negative undershoots.

For OpenEXR, vkraw resamples scene-linear RGB. The negative lobes of
`lanczos2` can produce small negative values beside bright highlights.
The EXR retains these values.

For ProRes and JPEG, vkraw resamples log-encoded values before applying
the 3D LUT. When resizing ProRes footage, the CPU converts RGB to Y′CbCr.

EXR exports record `vkraw/crop-aspect`, `vkraw/square-pixels`, `vkraw/resize`,
and `vkraw/resize-filter` metadata.
