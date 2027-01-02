# Output metadata

Each OpenEXR file records the processing settings, colour matrices, framing
and available camera metadata for that frame. vkraw omits processing times
so that they do not change the metadata between runs.

## Standard OpenEXR attributes

vkraw uses two standard header attributes to describe the geometry and
colour space of the output.

- `pixelAspectRatio` records the output pixel aspect ratio (displayed width over
  height, `1.0` when square or when `--square-pixels` is set).
- `chromaticities` records the eight CIE xy primary and white coordinates for
  RGB outputs with known colour primaries.

## Processing attributes (`vkraw/`)

Custom OpenEXR attributes use the `vkraw/` prefix. Chromaticities store eight
space-separated values (`rx ry gx gy bx by wx wy`), and matrices store nine
row-major values.

| Attribute group | Key examples | Meaning |
| --- | --- | --- |
| Demosaic and post-filter | `vkraw/demosaic`, `vkraw/decoder-downscale`, `vkraw/post-filter`, `vkraw/demosaic-transfer`, `vkraw/output-scale` | Algorithm or decoder source (with `(GPU)` when GPU-decoded), downscale level, post-filter settings, interpolation transfer, and scale (`1/2` for `half`/`halfcd`) |
| Optical and sensor cleanup | `vkraw/hot-pixels`, `vkraw/lateral-ca`, `vkraw/lateral-ca-model`, `vkraw/axial-ca` | Enabled pre-demosaic corrections, ten lateral CA correction coefficients, and axial CA mode and radius |
| Highlight reconstruction | `vkraw/highlight`, `vkraw/highlight-stage`, `vkraw/rhi-*`, `vkraw/sensor-clipping`, `vkraw/highlight-clipping`, `vkraw/highlight-clipping-source`, `vkraw/highlight-clipping-estimator`, `vkraw/highlight-clipping-phase-evidence`, `vkraw/highlight-saturation` | Highlight method, execution stage (`linear-bayer`, `linear-xtrans`, `linear-rgb`), RHI parameters, clipping levels used for normalization and estimated from the image, and X-Trans saturation plateaus |
| Colour and exposure | `vkraw/camera-gamut_name`, `vkraw/camera-gamut_primaries`, `vkraw/camera-rgb_to_xyz`, `vkraw/output-gamut_name`, `vkraw/output-gamut_primaries`, `vkraw/output-rgb_to_xyz`, `vkraw/camera-to-output`, `vkraw/clip-exposure-ev`, `vkraw/clip-exposure-source` | Camera D50 calibration, output primaries, combined white-balanced exposure and gamut matrix (`camera-to-output`), and clip exposure source (`metadata`, `custom`, or `off`) |
| Orientation, crop, and framing | `vkraw/source-orientation`, `vkraw/applied-orientation`, `vkraw/output-crop`, `vkraw/pixel-aspect`, `vkraw/pixel-aspect-mode`, `vkraw/source-pixel-aspect`, `vkraw/crop-aspect`, `vkraw/square-pixels`, `vkraw/resize`, `vkraw/resize-filter` | Recorded versus applied EXIF orientation, final crop rectangle, source of the pixel aspect ratio and output framing settings |
| Raw CFA export | `vkraw/cfa-pattern`, `vkraw/cfa-layout`, `vkraw/raw-linearization`, `vkraw/cfa-clip-normalization` | Output CFA phase, trimmed Bayer layout, level-1 divisor, and `--cfa-clip-normalize` divisor |
| Encoder parameters | `vkraw/encoder-blocks`, `vkraw/encoder-lanes` | Number of blocks compressed at once and number of parallel encoders |

Camera RGB-to-XYZ maps the white-balanced native camera RGB to D50 XYZ, so
changing white balance or calibration changes the reported native chromaticities.
When a source lacks camera calibration, native export succeeds and omits the
unavailable colour attributes.

## Source and camera metadata

vkraw groups camera metadata by source format. Each group has its own
prefix in the EXR header.

| Namespace | Source | Fields recorded |
| --- | --- | --- |
| `exif/` | Still RAW and DNG files | Decoded EXIF tags including camera make/model, lens, exposure time, aperture, ISO, capture dates, and GPS (`exif/decode-error` if optional EXIF fails to decode) |
| `mlv/` | Magic Lantern `.MLV` clips | Camera, lens, ISO, shutter, frame rate, and recording time |
| `prores-raw/` | Apple ProRes RAW `.mov` clips | Bitstream version, frame index, frame rate, white level, crop, white balance CCT, `prores-raw/gain`, and `prores-raw/baseline-exposure-ev` |
| `braw/` | Blackmagic RAW `.braw` clips | Camera, lens, ISO, shutter, aperture, focal length, recording date, `braw/baseline-exposure-ev`, and clip settings |

## ProRes, JPEG, and DNG metadata

ProRes, JPEG and DNG each use their own metadata fields.

- **ProRes movies** write QuickTime colour atoms (`colr`) matching `--lut-output`
  when a LUT is baked (or unspecified primaries and transfer when writing
  scene-referred log), plus pixel aspect ratio in the `pasp` atom (nearest
  fraction with denominator at most `1000`).
- **JPEG files** carry no colour profile or EXIF metadata, writing only unitless
  JFIF pixel density for pixel aspect ratio.
- **Recompressed DNGs** preserve source EXIF, DNG calibration, CinemaDNG tags
  (`TimeCodes`, `FrameRate`, `TStop`, `ReelName`, `CameraLabel`), XMP, and
  `OpcodeList2`/`3`, and update `BaselineExposure` (tag `50730`) when
  `--baseline-exposure` or GUI clip exposure is enabled.
