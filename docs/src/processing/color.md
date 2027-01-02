# Exposure, white balance, and colour

After demosaicing, vkraw converts the image back to linear light. It then
applies white balance, clip exposure and the conversion to the output gamut.

vkraw computes the colour matrix in double precision. This includes
interpolation between two calibration illuminants, analog balance,
Bradford chromatic adaptation and matrix inversion. It converts the
finished 3×3 matrix to single precision before applying it to each pixel.

## White balance

`-w` (`--white-balance`) multiplies linear camera RGB by channel gains
normalized so green equals `1.0`.

| `-w` value | Behaviour |
| --- | --- |
| `camera` (default) | Uses the camera's recorded as-shot white balance gains |
| `none` | Leaves all gains at one (`1, 1, 1`) |
| `R,G,B` or `'R G B'` | Applies explicit finite positive gains normalized so green is `1.0` |
| `5600k` or `5600` | Solves gains for a correlated colour temperature from `2000` to `50000` K (`k` or `K` optional) |

When using Kelvin mode, `-t` (`--tint`) shifts colour along the signed CIE 1960
$\Delta uv$ isotherm axis (default `0`). Positive tint shifts toward green.

```sh
vkraw frame.DNG -w camera -o wb_camera.exr
vkraw frame.DNG -w 5600k -t 0.005 -o wb_daylight.exr
vkraw frame.DNG -w '2.1 1 1.45' -o wb_custom.exr
```

## Clip exposure

Each stop of exposure doubles the linear RGB values. For an offset of
$\text{EV}$ stops, vkraw multiplies RGB by $2^{\text{EV}}$ before converting
to the output gamut. Exposure changes leave the thresholds for highlight
reconstruction unchanged because RHI runs earlier.

| `--exposure` value | Behaviour |
| --- | --- |
| `metadata` (default) | Applies each source's recorded baseline exposure (below) |
| `off` | Leaves exposure unchanged |
| `STOPS` (`-6` to `6`) | Applies the same exposure offset in stops to every input |

Sources record baseline exposure in format-specific tags:

| Source | Recorded baseline exposure |
| --- | --- |
| Blackmagic RAW | `braw/baseline-exposure-ev` (calibration linear scale at frame ISO over code range) |
| ProRes RAW | $\log_2(\text{gain})$ from the frame header (a gain of `8` is `+3` stops) |
| DNG | `BaselineExposure` tag (`50730`) |
| MLV and other RAW | `0` stops |

`--exposure` is rejected with `--cfa`, which stays sensor-referred. The applied
gain is folded into `vkraw/camera-to-output` and recorded in
`vkraw/clip-exposure-ev` and `vkraw/clip-exposure-source`.

In the desktop application, **Default exposure** sets the queue default while the top
**Clip exposure** slider (or `Shift+E` drag in the viewer) overrides individual
clips or sequences.

## Output gamuts

`-g` (`--gamut`) chooses the scene-linear RGB primaries for OpenEXR output (and
level-4 CFA export). When exporting ProRes or JPEG, `--colorspace` replaces
`-g` ([ProRes movies and JPEG files](../usage/prores-jpeg.md)).

| `-g` value | Colour space |
| --- | --- |
| `native` (default) | Camera-native linear RGB |
| `acescg` | ACEScg (AP1, D60) |
| `ap0` | ACES 2065-1 (AP0, D60) |
| `egamut2` | FilmLight E-Gamut 2 |
| `egamut` | FilmLight E-Gamut |
| `dwg` | DaVinci Wide Gamut (D65, scene-linear) |
| `awg3` | ARRI Wide Gamut 3 |
| `awg4` | ARRI Wide Gamut 4 |
| `rec2020` | ITU-R BT.2020 (scene-linear) |
| `sgamut3` | Sony S-Gamut3 |
| `sgamut3cine` | Sony S-Gamut3.Cine |
| `rwg` | REDWideGamutRGB |
| `cgamut` | Canon Cinema Gamut |
| `vgamut` | Panasonic V-Gamut |
| `dgamut` | DJI D-Gamut |
| `bmdwg5` | Blackmagic Wide Gamut Gen 5 |
| `xyz-d65` | CIE XYZ (D65), stored in the R, G, and B channels |

Non-native gamuts require camera colour calibration (DNG dual-illuminant colour
and forward matrices, analog balance, camera calibration signatures, or clip
calibration). Rendering LUTs and profile looks embedded in DNG files are
excluded so output stays strictly scene-linear.

> **Note:** `vkraw frame.DNG -g dwg` outputs scene-linear DaVinci Wide Gamut,
> not DaVinci Intermediate log. Select DaVinci Wide Gamut with Linear input
> gamma in your grading or compositing application.

## Custom primaries and matrices

`-g` also accepts custom gamut definitions directly on the command line or in
the GUI's custom gamut field, separated by spaces or commas:

- Eight CIE xy chromaticities in `rx ry gx gy bx by wx wy` order (imaginary
  primaries are supported).
- Nine row-major 3×3 RGB-to-XYZ matrix coefficients that are finite,
  invertible, and map RGB `[1, 1, 1]` to XYZ with $Y = 1$.

```sh
vkraw frame.DNG -g '0.64 0.33 0.30 0.60 0.15 0.06 0.3127 0.3290' -o srgb_linear.exr
vkraw frame.DNG --gamut '0.64,0.33,0.30,0.60,0.15,0.06,0.3127,0.3290' -o srgb_linear.exr
```

## Colour metadata

Developed EXRs record `vkraw/camera-gamut_name`, `vkraw/camera-gamut_primaries`,
`vkraw/camera-rgb_to_xyz`, `vkraw/output-gamut_name`,
`vkraw/output-gamut_primaries`, `vkraw/output-rgb_to_xyz`, and the exact
`vkraw/camera-to-output` matrix applied after white balance. RGB outputs with
known primaries also write the standard OpenEXR `chromaticities` attribute.
See [Output metadata](../reference/metadata.md).
