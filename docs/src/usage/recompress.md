# Recompress RAW to DNG

`vkraw recompress` repacks camera RAW stills, DNG sequences, Magic Lantern MLV
clips, and Apple ProRes RAW clips into compact DNG files without demosaicing.
Blackmagic RAW clips are rejected because they store demosaiced RGB rather than
a Bayer mosaic.

In **Output Settings**, choose **Format → DNG**. You can still preview
the developed image, apply a LUT in the viewer and adjust clip exposure.
The DNG retains the sensor mosaic.

```sh
vkraw recompress /media/raw/A002_001 -o compact -c lj92 -b 10
vkraw recompress /media/raw/A002_001 -o compact -c jxl --jxl-effort 3 -b 10
vkraw recompress /media/raw/A002_001 -o compact -c jxl --jxl-distance 1.0
vkraw recompress A001.MLV -o dngs -c lj92 -b 12 --baseline-exposure -0.5
```

## Compression codecs

`-c` (`--compression`) chooses the DNG compression format.

| `-c` value | Codec | When to use |
| --- | --- | --- |
| `lj92` (default) | Lossless JPEG-92 (`--predictor` 1 to 7, default `7`) | Use when broad compatibility with DaVinci Resolve, Lightroom, and CinemaDNG tools matters |
| `jxl` | DNG 1.7 JPEG XL via runtime `libjxl >= 0.11` | Use when you want smaller lossless (`--jxl-distance 0`) or lossy 16-bit XYB (`--jxl-distance > 0`) archives |
| `uncompressed` | 16-bit uncompressed DNG | Use when converting MLV or ProRes RAW into uncompressed CinemaDNG |

For `jxl`, `vkraw` loads `libjxl` at runtime. Set `RAWLER_LIBJXL` if your system
installs it under a non-default library name. `--jxl-effort` (`1` to `9`,
default `3`) trades encoder speed against file size, and `--jxl-decode-speed`
(`1` to `4`, default `4`) controls lossy decode speed.

## Bit depth and XLog Lin Ext linearization

`-b` (`--bit-depth`) sets the stored bit depth to `source` (default), `16`,
`14`, `12`, or `10`. `--linearization` selects how linear sensor codes map into
that bit depth.

- Use `--linearization log` (default) when reducing bit depth to keep shadow
  noise intact while allocating code values logarithmically across highlights.
- Use `--linearization linear` to write linear samples with no
  `LinearizationTable`, expanding any source table.
- Use `--linearization source` to preserve the source file's existing
  `LinearizationTable` and raw codes verbatim.

When the original range no longer fits at the new bit depth,
`--linearization log` creates a DNG `LinearizationTable` using the
`XLog Lin Ext` curve. Each stored code maps to a distinct, increasing
sensor value. The curve has three regions.

1. **Below black.** Up to eight codes represent values far below the
   optical black level, including unusually dark pixels.
2. **Around black.** A one-to-one mapping preserves read noise near black.
   It starts a margin $M$ below the lowest measured black level $B_{\min}$
   and extends up to four digital counts above the highest level $B_{\max}$
   to allow for drift.
3. **Above black.** The remaining codes cover the range up to the white
   level $D$. For normalized input $x$ in this region, the normalized
   output is $y = \ln(1 + x / s) / \ln(1 + 1 / s)$. vkraw chooses $s$ so
   the slope matches the one-to-one region where the two curves meet.

<figure>
  <img src="../assets/xlog-curve.svg" alt="XLog Lin Ext three-zone DNG linearization curve">
  <figcaption>The three-zone XLog Lin Ext mapping for a 12-bit linear source (black 256, ceiling 4095) quantized to 10-bit DNG.</figcaption>
</figure>

Every frame in a sequence uses the same table. This prevents flicker caused
by changes in quantization between frames.

## BaselineExposure, metadata, and sidecars

Use `--baseline-exposure EV` to set the exposure offset in stops in the
DNG `BaselineExposure` tag (`50730`). This leaves the sensor samples unchanged.
Omit the option to keep the original tag.

In the desktop application, you can adjust exposure while previewing the shot
through a LUT. Enable **Write clip exposure to BaselineExposure** to record
that exposure in each clip’s DNG files.

Source EXIF, DNG calibration tags, CinemaDNG tags (`TimeCodes`, `FrameRate`,
`TStop`, `ReelName`, `CameraLabel`), XMP, and `OpcodeList2`/`3` are preserved.
`OpcodeList1` is applied before pixel quantization and stripped. Embedded RGB
thumbnails (`--thumbnail`) and JPEG previews (`--preview`) are omitted by
default to keep archives compact.

Recognized sidecar files (`.wav`, `.xmp`, `.gcsv`, `.json`, `.pp3`, `.cube`,
`.txt`) copy alongside the output DNGs by default (`--copy-sidecars false`
disables copying).

## Filename preservation

By default, `vkraw recompress` preserves the original DNG filenames,
including the capitalization of the extension. Use `--sequence-name` to
rename the frames. Clips expand into sequences of `.dng` files.

In the desktop application, DNG and EXR exports use the same **Sequence name**
template by default. Enable **Keep original DNG filenames** to retain the
source filenames.
