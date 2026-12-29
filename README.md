# vkraw

Scene-linear camera RAW development for Linux, Windows and macOS, with Rust CPU
and Vulkan GPU implementations. Requires Rust 1.89 or newer.

Optional [hot/cold pixel repair](docs/HOT_PIXELS.md) may help older sensors with
hot pixels. Enable it with `--hot-pixels`; adjust sensitivity with
`--hot-pixel-threshold` (default 0.02). It is disabled by default.

Optional [axial chromatic aberration correction](docs/AXIAL_CA.md) removes the
purple and green halos that a channel focused less sharply than the others
leaves on high-contrast edges, and gives that channel the sharper edge back.
Enable it with `--axial-ca`; `--axial-ca-radius` (default 4 px) is the widest
fringe it corrects. Bayer frames are corrected on the mosaic before demosaicing,
X-Trans and RGB sources after it. It is disabled by default.

```sh
cargo build --release --locked
vkraw frame.DNG -o frame.exr
vkraw 'sequence/*.DNG' -o renders --backend gpu --parallel 4
vkraw A001.MLV -o renders          # every frame: renders/A001/A001.01001.exr ...
vkraw A001.mov -o renders          # a ProRes RAW clip, likewise
vkraw A001.braw -o renders         # a Blackmagic RAW clip, likewise
vkraw /media/raw/2026 -o renders --memory-limit 16G --gpu-memory-limit 2G
vkraw frame.DNG -o comparison.exr --crop none --highlight off \
  --compression piz --sample-type float
vkraw A001.MLV -o review --format jpeg --colorspace acescct --lut look.cube
vkraw recompress /media/raw/A002_001 -o compressed -c lj92 -b 10
vkraw recompress /media/raw/A002_001 -o compressed -c jxl -b 10 --baseline-exposure +1.0
```

## Desktop GUI

`vkraw-gui` queues files and folders by drag-and-drop or dialogs, edits every
setting, previews the output tree, exports one frame or the whole queue, and
inspects a developed frame in a float viewer with exposure, optional highlight
compression and pure power-law gamma. It uses the same library, defaults and
validation as the command line.
See [docs/GUI.md](docs/GUI.md).

```sh
cargo build --release --locked -p vkraw-gui
target/release/vkraw-gui /media/raw/2026 --output renders
```

## Installation

Build with `cargo build --release --locked` and copy `target/release/vkraw`
onto your `PATH`. The CPU backend needs nothing else. `--backend gpu` needs a
Vulkan driver: Linux and Windows GPU drivers normally provide one.

`./build [OUTPUT_DIR]` builds both `vkraw` and `vkraw-gui` and copies them into
`OUTPUT_DIR` (default `dist/`), replacing any existing binaries there. By
default it uses the quick-compiling release profile for local testing; pass
`--optimized` for the smaller, slower-to-compile binaries the release workflow
ships. Pass `--cli` or `--gui` to build only one, `--no-vulkan` for a CPU-only
build, or `--compress` to also write a `.tar.xz` archive of each binary.
Intermediate build files stay in `target/`.

On macOS `./build` also packages both as `vkraw.app`, which you can move to
Applications. Plain `cargo build` cannot make the package.
[docs/MACOS.md](docs/MACOS.md) describes running the command-line tool inside it
and opening it on another Mac.

On Windows the icon is part of `vkraw-gui.exe`. On Linux, install it and the menu
entry once; Wayland also takes the window's icon from them:

```sh
install -Dm644 crates/gui/assets/vkraw.png ~/.local/share/icons/hicolor/256x256/apps/vkraw.png
install -Dm644 crates/gui/assets/vkraw.desktop ~/.local/share/applications/vkraw.desktop
```

### macOS

GPU processing runs on Metal, which is part of macOS: there is nothing to
install. Check it with `vkraw --backend gpu frame.DNG -o /tmp/`, which should
print `Metal adapter: Apple ...`.

The rest of this section is only for comparing against Vulkan. Set
`VKRAW_GPU_API=vulkan` to process through
[MoltenVK](https://github.com/KhronosGroup/MoltenVK), which translates Vulkan to
Metal. vkraw loads Vulkan at runtime by the name `libvulkan.dylib`. Without
it, GPU mode then fails with `no Vulkan adapter: ... vulkan drivers/libraries could
not be loaded`. Install MoltenVK one of these ways.

#### MacPorts

```sh
sudo port selfupdate
sudo port install vulkan-loader MoltenVK-latest
export DYLD_FALLBACK_LIBRARY_PATH=/opt/local/lib:/usr/local/lib:/usr/lib
```

`vulkan-loader` provides `/opt/local/lib/libvulkan.dylib`. `MoltenVK-latest`
provides `/opt/local/lib/libMoltenVK.dylib` and, with its default `+manifest`
variant, `/opt/local/share/vulkan/icd.d/MoltenVK_icd.json`. Keep that manifest
installed so the loader can find the driver. The plain `MoltenVK` port selects
a version appropriate for your macOS release.

If activation reports a manifest conflict, check which port owns the file with
`port provides /opt/local/share/vulkan/icd.d/MoltenVK_icd.json`. If an existing
loader or SDK installation already supplies it, install `MoltenVK-latest` with
`-manifest` to avoid the duplicate. See the
[MacPorts package definition](https://github.com/macports/macports-ports/blob/master/graphics/MoltenVK/Portfile)
for the available variants.

`/opt/local/lib` is not on the default library search path. The `export` line
fixes this for the current terminal only. See
[Making the library path permanent](#making-the-library-path-permanent) to keep
it.

If GPU mode still reports `no Vulkan adapter`, check that both ports are active
and that the library exists:

```sh
port installed | grep -i 'vulkan\|molten'    # vulkan-loader and MoltenVK-latest: (active)
ls /opt/local/lib/libMoltenVK.dylib /opt/local/lib/libvulkan.dylib
```

An installed port that is not marked `(active)` has no files in `/opt/local`.
Activate it with `sudo port activate <name> @<version>`. When switching from an
installed `+manifest` variant to `-manifest`, deactivate the old variant first,
then activate the replacement. Ensure another installed port supplies the
manifest before using `-manifest`.

#### Homebrew

```sh
brew install molten-vk vulkan-loader
export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib:/usr/local/lib:/usr/lib
```

On Intel Macs Homebrew installs into `/usr/local/lib`, which is already searched,
so the `export` line is not needed there. On Apple silicon, make it permanent as
described below.

#### Making the library path permanent

`export` lasts only for the current terminal session. To set it for every new
session, append it to your login shell's startup file. The default shell is zsh
on macOS 10.15 and later, which reads `~/.zshrc`. Bash reads `~/.bash_profile`.
This one-liner picks the right file from `$SHELL` and appends the MacPorts path:

```sh
case "$SHELL" in */zsh) rc=~/.zshrc ;; *) rc=~/.bash_profile ;; esac; echo 'export DYLD_FALLBACK_LIBRARY_PATH=/opt/local/lib:/usr/local/lib:/usr/lib' >> "$rc" && . "$rc"
```

For Homebrew, replace `/opt/local/lib` with `/opt/homebrew/lib`. Run it once:
each run appends another copy. Check the result in a new terminal with
`echo $DYLD_FALLBACK_LIBRARY_PATH`.

#### Release download

Download a macOS release from the MoltenVK GitHub releases page and move it out of
`~/Downloads` to a permanent location, for example `~/opt/MoltenVK`. MoltenVK
exports the Vulkan entry points itself, so it can stand in for the loader under
the expected name:

```sh
xattr -dr com.apple.quarantine ~/opt/MoltenVK
sudo mkdir -p /usr/local/lib
sudo ln -sf ~/opt/MoltenVK/MoltenVK/dylib/macOS/libMoltenVK.dylib \
  /usr/local/lib/libvulkan.dylib
```

Archive layouts vary; older releases may put the library under
`MoltenVK/dynamic/dylib/macOS/`. Use the path present in your extracted release.

The `xattr` step clears the download quarantine flag. Without it macOS blocks the
library with "Apple could not verify “libMoltenVK.dylib” is free of malware".
To avoid `sudo`, link it into a private directory and set
`DYLD_LIBRARY_PATH` to that directory instead.

#### Notes

- Check the setup with `VKRAW_GPU_API=vulkan vkraw --backend gpu frame.DNG -o /tmp/`.
  It should print `Vulkan adapter: Apple ...`.
- macOS strips `DYLD_*` variables when it launches system binaries such as
  `/bin/sh` and `/usr/bin/env`. If GPU mode works in your terminal but fails from
  a script, export the variable inside the script, or use the `/usr/local/lib`
  symlink, which needs no variable.
- MoltenVK's verbose device report is hidden by default. See
  [MoltenVK logging](#moltenvk-logging) to bring it back.

#### MoltenVK logging

MoltenVK logs hundreds of lines of extension and GPU details at info level.
With `VKRAW_GPU_API=vulkan`, vkraw restarts itself once with
`MVK_CONFIG_LOG_LEVEL=1`, so only driver errors appear, as on Linux, and with
`MVK_CONFIG_FAST_MATH_ENABLED=0`, because fast math makes RI, MLRI and axial CA
correction inaccurate. Values you set yourself are respected: `MVK_CONFIG_LOG_LEVEL=0` silences MoltenVK
completely and `MVK_CONFIG_LOG_LEVEL=3` restores the full report for bug reports.

### Prebuilt releases

The [release workflow](.github/workflows/release.yml) builds Linux x64, Windows
x64, Intel macOS and Apple silicon macOS packages when a version tag is pushed.
Each has the command-line tool and the GUI; on macOS both are in `vkraw.app`, and
[docs/MACOS.md](docs/MACOS.md) says how to open it.
Linux and macOS archives are `.tar.xz` (`tar -xf` extracts them); Windows
archives are `.zip`. Archives include the CPU and GPU backends,
documentation, license notices and build details. A separate source bundle includes the locked dependencies
for offline builds, and `SHA256SUMS` covers every archive. GPU use on Linux and
Windows requires a Vulkan driver; macOS uses Metal and needs none.
See [RELEASING.md](RELEASING.md) for supported systems and how to publish a release.

## Inputs and output

Inputs are positional files, recursive directories or quoted shell globs.
Files are canonicalized, deduplicated and naturally sorted. Directory symlinks
are not followed. Still extensions come from rawler; camera/sensor support
still depends on the decoder. Directory inputs and quoted globs retain their
source folder name and relative tree in the destination. Shell-expanded files
use their basenames. Output names of single frames replace the source extension
with the format's: `.exr`, or `.jpg` for JPEG output.

**Clips.** Magic Lantern MLV clips (`.MLV`, uncompressed or LJ92, 10/12/14-bit)
are read with [mlvio](https://github.com/jedypod/mlvio). A clip is one input
holding many frames; its split chunks (`NAME.M00`…) are found automatically,
skipped in folders and globs, and rejected when named alone. Adding a clip reads
only its headers; it is indexed once per run, when a frame is first needed. Black and white levels, CFA, active area, the colour
matrix and the as-shot white balance (`WBAL` gains) come from the clip; camera,
lens, ISO, shutter and recording time are kept as `mlv/*` EXR metadata. Dual ISO
clips flagged by their `DISO` block develop as ordinary mosaics with a warning.

Apple ProRes RAW clips (`.mov` whose video track is `aprn` or `aprh`, as
recorded by Atomos recorders for Sony, Panasonic and other cameras, or by an
iPhone 17 through the Blackmagic Camera app) are read with
[proresraw_rs](https://github.com/jedypod/proresraw_rs): bitstream versions 0
and 1, every Bayer pattern and the header's linearization curve. Frames decode
on the CPU, tile rows in parallel. The recorder stores white-balanced sensel
values, so the as-shot white balance is unity and the header's camera-to-XYZ
(D65) matrix is the camera profile; black is 256 and white comes from the
header. The header's gain, which other applications apply as a baseline
exposure, is recorded as `prores-raw/gain` and `prores-raw/baseline-exposure-ev`
and not applied, so output stays sensor-referred as for every other format. The
recommended crop is kept as the frame's camera crop; output keeps every sensel
unless cropped. `--decoder-downscale` decodes it smaller, as RGB (see the
table below). Make comes from the header's vendor tag (Atomos, Apple,
Panasonic); the model is empty. Other `prores-raw/*` keys record the version,
frame index, frame rate, white level, crop and white balance CCT. Presentation
starts at the movie's first edit, a clip with variable frame durations takes the
most common one as its rate, and audio and timecode tracks are ignored. Frames
are turned or mirrored as the video track's display matrix says (the Blackmagic
Camera app stores the iPhone's 4:3 frames upside down and marks them turned
180°); `--ignore-orientation` keeps them as stored, and a matrix that is not a
quarter turn or mirror is ignored with a warning. Invalid
tiles in a damaged frame decode as black with a warning on that frame. A `.mov`
that is not ProRes RAW, such as a ProRes 422 render, is skipped in folders and
globs; named explicitly it is refused with its codec. A clip's movie output
would have the clip's own name, so a movie that would replace one of its inputs
is refused.

Blackmagic RAW clips (`.braw`) are read with
[braw_rs](https://github.com/jedypod/braw_rs). braw_rs rebuilds linear camera RGB
from the coded luma and colour-difference planes and gives no mosaic, so every
frame arrives demosaiced, at full size unless `--decoder-downscale` asks for a
level (see the table below): the clip's crop, the recorded picture inside the coded area (3840×2160
inside 3872×2176, say), on a 16-bit scale with the sensor's black. On the
luma-guided and colour-ratio sensors every channel clips at the companding
curve's top, just under 1 normalized on most and 0.78 on the URSA Mini Pro
4.6K; on the four-colour and large-block sensors the clip level is estimated.
braw_rs's colour calibration for the camera and colour science generation
becomes the DNG colour matrices, illuminants and forward matrices, and the
frame's kelvin and tint its as-shot white balance (cameras that record balanced
data, such as the EVA1, also get the analog balance they applied), so a develop
to `bmdwg5` uses Resolve's camera-to-Blackmagic Wide Gamut matrix. Outside the
camera's two calibration temperatures vkraw holds the nearer one where Resolve
extrapolates. Resolve's tone curve, 3D LUT, highlight recovery and gamut soft
clip are display processing and are not applied; neither is the exposure scale
to its scene-linear values, recorded as `braw/baseline-exposure-ev`. The
cameras are those braw_rs has sensor parameters for: every Blackmagic camera
that records Blackmagic RAW, and the Canon, Fujifilm, Leica, Nikon, Panasonic,
SIGMA and Z CAM cameras recorded through Blackmagic recorders. Each
frame is reconstructed for its analog gain and the clip's calibration variant.
A clip from another camera is refused naming its camera. Every frame must share the first
frame's codec layout and size. Frames are as stored (braw_rs does not read the
display matrix), anamorphic clips keep their squeezed pixels and declare the
squeeze as their pixel aspect ratio (see [pixel aspect ratio](#pixel-aspect-ratio)), and
incomplete tiles decode as far as their data goes with a warning. Camera, lens,
ISO, shutter, aperture, focal length and recording date fill the shot
information; these and the clip's other settings are kept as `braw/*` EXR
metadata.

**Sequences.** A clip's frames always form a sequence. Image sequence detection
also groups still files in the same folder with an identical basename prefix
and trailing frame numbers; padding may vary and gaps are allowed.
`--no-sequences` disables that grouping for stills. Supplying one numbered file
does not pull in its siblings. The GUI groups sequences into expandable queue
rows and provides a viewer frame slider; see
[image sequences](docs/GUI.md#image-sequences).

Sequence frames are named by `--sequence-name` (default
`{name}/{name}.%05d`), to which the format adds its extension (`.exr` or
`.jpg`). The rendered name takes the sequence's place in the
mirrored source tree: a clip's place is the clip file, a file sequence's place
is its folder. Tokens: `{name}` (the clip's stem, or the files' prefix without
trailing separators), `{dir}` (the folder holding the frames or clip),
`{width}` and `{height}` (recorded resolution), and the frame number as `%05d`,
`%d` or `#####` (one `#` per digit). Folders are separated by `/`.
`--start-frame N` renumbers each sequence from N (default 1001); `--start-frame auto`
keeps file sequences' own numbers and starts clips at 1001.

| Source | `{name}/{name}.%05d` (default) | `{name}.%05d` |
| --- | --- | --- |
| `shoot/A001.MLV`, frame 0 | `shoot/A001/A001.01001.exr` | `shoot/A001.01001.exr` |
| `shoot/A001/A001_0001.dng` | `shoot/A001/A001.01001.exr` | `shoot/A001.01001.exr` |

`{width}x{height}/{name}.%05d` sorts outputs into resolution folders. A name
that still ends in `.exr`, `.jpg` or `.jpeg`, as names did before JPEG output,
works unchanged: that extension is ignored, and presets and sessions drop a
saved `.exr` when loaded. Presets and sessions saved with the former
flatten-sequence option load as `{name}.%05d`.

### Pixel aspect ratio

Pixels are not resampled unless you ask for it ([Crop and size](#crop-and-size)).
A source shot through an anamorphic lens keeps its
squeezed pixels, and every EXR declares their pixel aspect ratio (displayed
width over height of a stored pixel) in the standard OpenEXR `pixelAspectRatio`
header attribute, so compositing and grading applications show it correctly.
`--pixel-aspect auto` (the default) takes the ratio the source records, 1 when
it records none:

| Source | Recorded ratio |
| --- | --- |
| Blackmagic RAW | the clip's `anamorphic` squeeze (`2x` → 2, `1.33x` → 1.33) |
| DNG | DefaultScale (50718): horizontal over vertical scale |
| MLV | sensor readout (RAWC): columns over rows binned or skipped, ⅓ for Magic Lantern 1x3 modes |
| ProRes RAW, other RAW | none (1) |

`--pixel-aspect RATIO` (such as `2` or `1.33`, from 0.1 to 10) sets a custom
ratio for footage shot anamorphic whose files do not say so. Both describe the
sensor as the camera held it: a frame turned a quarter by its recorded
orientation gets the reciprocal (0.5 for a 2x squeeze shot in portrait), and
`--ignore-orientation` keeps the ratio as recorded. The written ratio is kept
as `pixel-aspect` metadata, with `pixel-aspect-mode` (auto or custom) and the
source's own `source-pixel-aspect` when it records one. ProRes movies carry
the ratio as the sample description's `pasp` atom (horizontal:vertical
spacing, the nearest fraction with a denominator of at most 1000: 2 → 2:1,
1.33 → 133:100), which QuickTime, Resolve and ffmpeg read as the sample
aspect ratio. JPEG files carry the same fraction as their JFIF density with
no unit (X density 1, Y density 2 for a 2x squeeze), which few viewers apply.

### Crop and size

Every developed format (EXR, ProRes, JPEG) can be cropped and resized on its
way out. Both are output settings: changing them never develops a frame again.

- `--crop-aspect RATIO` crops each frame to a centred rectangle of that
  displayed width over height (`2.39` for scope, from 0.1 to 10), inside the
  `--crop` area and after orientation. Anamorphic pixels count at their
  displayed width, so a 2x squeezed frame cropped to 2.39 looks 2.39 wide.
  A crop alone copies pixels: nothing is resampled.
- `--resize N` resamples to a new size of the same shape. A number up to 4 is
  a scale factor (`0.5` halves both dimensions, `2` doubles them); a larger
  one is the long edge in whole pixels (`1920`). Sizes round to whole pixels.
- `--square-pixels` stretches anamorphic frames to their displayed shape,
  widening them by the pixel aspect ratio (or heightening them when it is
  below 1), and records square pixels: for players that ignore the declared
  ratio. A long edge is measured after the stretch.
- `--resize-filter lanczos2|blackman-harris` picks the filter (Lanczos2 by
  default). Lanczos2 is sharp, with slight ringing at hard edges.
  Blackman-Harris is OpenImageIO's (3 pixels wide), softer, and never
  negative, so it cannot ring. When shrinking, the filter widens by the
  scale so it averages every source pixel; edge pixels repeat beyond the frame.

The filter runs in the output's own encoding: an EXR resamples its
scene-linear RGB, so Lanczos2's negative lobes may leave small negative values
beside bright highlights, which are kept, not clipped. ProRes and JPEG
resample the colorspace's log codes before the LUT, where highlights barely
ring. Resized frames are converted on the host, so a framed ProRes export does
not use the GPU's Y'CbCr route. EXRs record `crop-aspect`, `square-pixels`,
`resize` and `resize-filter` metadata. CFA export ignores these settings.

`-o`/`--output` accepts a file or directory; omitted output uses the current
directory. Existing directories, trailing separators and new extensionless
paths select directory output. Several inputs require a directory. Source files
are protected, and file/directory collisions are rejected before creating folders.

Existing outputs are **skipped by default**. `-O`/`--overwrite` replaces them. When
several individual inputs map to the same output with overwrite enabled, the
last naturally sorted input wins and that destination is written once. Otherwise
colliding new outputs are an error. Distinct source folders with the same root
name require separate runs or distinct names.

Each output file's modification time is set to the capture time its source
records (an EXR, JPEG or DNG's EXIF, a clip's recorded date and time), read as
local time; a movie takes the time its first frame was captured. A source that
records no full date and time keeps the time the file was written.
`--ignore-capture-time` turns this off.

Each completion prints source and destination on one line, then `|`-separated
processing times (`decode: … | demosaic: … | highlights: … | encode: … | total: …`)
on the next; the total includes colour, which has no column of its own. Failed frames print warnings and other frames
continue; the batch exits with failure if any frame fails. Ctrl-C cancels
between stages.

## Processing

Decode and linearization → black subtraction and normalization → highlight
reconstruction → interpolation transfer → demosaic → inverse transfer → white
balance → output gamut. Highlight reconstruction runs on normalized linear CFA
data, before the interpolation transfer.
Pixel buffers, GPU arithmetic and transfer evaluation use float32. CPU guided
filters retain wider statistics/model reductions where cancellation requires
it; colour matrices and white-balance preparation also use f64. There is no
selectable calculation precision. [Transfer implementation](docs/DEMOSAIC_TRANSFER.md)
explains the shared CPU/GPU curve definitions.

One-component 2×2 RGB Bayer and 6×6 Fujifilm X-Trans sensors are supported.
X-Trans RAF files develop with DMOD (its X-Trans form, without the diagonal
candidates) and the lowpass post-filter, on the CPU or the GPU; hot-pixel
repair and both highlight reconstruction methods have X-Trans forms.
Signed values and headroom are preserved without clamping. Normalization writes the mosaic in the
recorded EXIF orientation, so every later stage works in output orientation;
`--ignore-orientation` keeps the sensor layout (the recorded value stays in the
`source-orientation` metadata, with the applied one in `applied-orientation`).
Demosaic uses every decoded sensor pixel; the selected crop is applied afterwards:

| `-c` / `--crop` | Output rectangle |
| --- | --- |
| `none` | All available decoded pixels |
| `active` (default) | ActiveArea only; ignores DefaultCropOrigin/DefaultCropSize |
| `default` | Metadata default crop relative to ActiveArea; falls back to active when absent |

The default signed log interpolation transfer (toe 0.004) is inverted before all
linear colour processing. The hidden `--demosaic-transfer linear` option bypasses
it for algorithm reference comparisons. All algorithms preserve measured
photosites; the lowpass/sharpen post-filter that follows every full-resolution
algorithm by default does not (`--lowpass off` disables it, `--sharpen K` sets its
strength, default 0.2).

| `-a` / `--algorithm` | Method |
| --- | --- |
| `dmod` (default) | Demodulation of the colour difference with a blend of four sides and four diagonals (`-a dmod:diag=0` turns the diagonals off); this project's method |
| `dwi` | Lu–Tan directional interpolation, without median post-processing |
| `gdwi` | Wang–Jeon gradient directional interpolation |
| `mhc` | Malvar–He–Cutler fixed 5×5 stencil; the fastest full-resolution method, for playback of smaller raws, at lower quality than `dwi` |
| `ri` | Residual interpolation, ICIP 2013 |
| `mlri` | Weighted minimized-Laplacian residual interpolation, TIP 2016 MLRI2 |

The [algorithm guide](docs/ALGORITHMS.md) is a beginner's introduction with
approaches, advantages, limitations, paper authors and source links.

ProRes RAW and Blackmagic RAW clips can be decoded smaller, straight from the
bitstream, at a fraction of a full decode's cost:

| `--decoder-downscale` | What the clip hands vkraw |
| --- | --- |
| `full` (default) | ProRes RAW: its mosaic; vkraw demosaics with `--algorithm`. Blackmagic RAW: braw_rs's full-size reconstruction |
| `1`, `2`, `3` | The decoder's reduced-resolution RGB at that level; its size depends on the clip (below) |

| Clip | Level 1 | Level 2 | Level 3 |
| --- | --- | --- | --- |
| ProRes RAW | 1/2 | 1/4 | 1/8 |
| Blackmagic RAW, classic layout (most cameras) | 1/2 | 1/4 | 1/8 |
| Blackmagic RAW, banded and four-colour layouts (URSA Mini Pro 12K, ...) | 1/2 | 1/4 | 1/4 |
| Blackmagic RAW, large-block layout (URSA Cine 12K LF, 17K) | 2/3 | 1/3 | 1/6 |

A level a clip lacks gives its smallest; a ProRes RAW clip too small for any
level gives its mosaic. ProRes RAW's own full-size demosaic is not used. With
`--backend auto` or `gpu` the mosaic is decoded on the GPU, with the same
samples, and stays there for the demosaic: it is read back once for the CPU's
stages (highlight reconstruction by default) and not uploaded again, which
about halves the CPU time per frame.

Blackmagic RAW has no mosaic to give: braw_rs reconstructs it (luma-guided,
colour-ratio or four-colour lattice, by sensor and codec layout). With
`--backend auto` or `gpu` a full-size frame is decoded on the GPU after its
entropy decode on the CPU, with the same values bit for bit and about half the
CPU time; `--backend cpu`, or a frame the GPU declines, decodes on the CPU.
When nothing on the CPU reads the RGB (`--highlight off`, no axial CA, lateral
CA off or with a known solve, no CFA export), an export decodes and develops
the frame on the GPU in one go and reads back only the output, within a few
f32 ulps of the CPU develop. So does a frame at a decoder downscale level, of
Blackmagic RAW (within the same few ulps) and of ProRes RAW (bit for bit).
With RHI (the default) such frames stay on the GPU too when the decoder knows
their clip levels (ProRes RAW levels, Blackmagic RAW luma-guided and ratio
frames): only the tiles around clipped samples are read back, repaired on the
CPU and written back into the GPU's copy, which then develops as above. Other
CPU stages on the RGB, and frames without decoder clip levels, decode on the
CPU. A CFA export of a Blackmagic RAW frame writes its
RGB, with a warning, as for any source stored demosaiced.

A frame at a level, and every Blackmagic RAW frame, then develops like any
source stored demosaiced: hot pixel repair and the algorithm are bypassed;
highlight reconstruction (at the decoder's own clip levels), the lowpass/sharpen
post-filter (in the interpolation transfer), lateral and axial CA correction,
white balance and the output gamut apply. A level is a smaller source: the crop is divided with
it and the output has the level's size. The EXR's `demosaic` metadata names
where its RGB came from (with "(GPU)" when the GPU decoded it), and
`decoder-downscale` the level. MLV clips and stills ignore the option, and a
CFA export always takes the mosaic. With `--lateral-ca`, sources that arrive as
RGB (a decoder downscale level, Blackmagic RAW, linear DNG, Canon sRAW) are
corrected after the demosaic, as X-Trans frames are.

`--backend auto` selects GPU when available and falls back to CPU after device
or resource failure. `--backend gpu` explicitly selects Vulkan; `--backend cpu`
uses CPU. `--trace` prints each frame's steps: where each ran (GPU, GPU tiles
or CPU), its wall time, and why a step fell back. All seven algorithms support
bounded halo tiling. GPU processing uses
one Bayer upload and one RGB readback per frame or tile. GPU transfers share
that submission. With a Bayer highlight method or none, white balance and gamut
conversion are a fixed epilogue of GPU development, whole frame or tile, half or
float: half output is also rounded to binary16 exactly as the EXR writer would
(round to nearest even) and downloaded at 6 instead of 12 bytes per pixel; float
output is coloured in place and downloaded at 12. The `color` time is then zero,
as it is for tiled frames, which finish colour per tile. Whole-frame CPU
processing applies white balance and gamut conversion in one host pass that also
inverts the demosaic transfer, so `color` covers the inverse transfer, white
balance, gamut conversion and the finite check. EXR encoding runs on CPU. The default
RHI method prepares compact ratio graphs on CPU and solves them on Vulkan
when selected; it adds one compact upload/readback phase per repaired color field. [Tiling](docs/TILING.md) describes memory accounting and limitations.

`-w` / `--white-balance` defaults to `camera`, using the recorded camera setting.
Use `-w none` to disable it, `-w '2 1 1.5'` or `-w 2,1,1.5` for RGB gains,
or `-w 5600k` / `-w 5600` for Kelvin. A single integer or float always means
Kelvin; temperature accepts 2000–50000 K, and `k` or `K` is optional. Explicit
gains must be finite and positive and normalize green to one. Quote gains
separated by spaces. `-t` / `--tint` accepts signed CIE 1960 Delta uv for Kelvin
white balance, for example `-w 6500k -t 0.005`; positive tint shifts toward green.
`-h rhi` / `--highlight rhi` (Ratio Harmonic Infill) is the default: restore highlights on
linear Bayer or X-Trans data using aligned MINRGB tonality and guided harmonic ratios,
including one shared green field. On X-Trans it also removes the sensor's 6x6
phase response from MIN and ends each colour's blend at its measured saturation
plateau (`highlight-saturation` metadata). `--rhi-threshold` (default
0.95, range 0.5–1) is the fraction of each channel's clip above which samples
are repaired, blending in up to the clip; samples at or below it are donors.
It never exceeds 99% of the level where each channel actually saturates (its
reference, or the measured X-Trans plateau), so a soft-saturating channel is
still repaired.
Lower it when colours already converge toward white below the clip. Defaults
are 10 iterations per color field and residual tolerance 0.001. Change them with
`--rhi-iterations 16` and `--rhi-tolerance 0.00001`; smaller
tolerance is stricter. These budgets apply only to RHI.
`--rhi-color-spread` (default 0.1 stops) sets how far restored colour
spreads across changes in highlight level: smaller changes are crossed freely, larger
ones act as edges.
`--rhi-neutralize` (default 0, off) removes the white-balance tint of clipped
highlights: a clip records raw white, which white balance turns into a tint
(usually magenta) that reconstruction can carry into the repair. After
reconstruction, repaired colours within that chrominance distance of the tint
move toward neutral; 0.5 to 1 removes it on typical frames. It also
neutralizes genuinely magenta clipped light.
`--rhi-prevent-descent` (default off) keeps every repaired value at or above
what the photosite recorded: a clipped photosite only underestimates the
scene, so this protects clip edges where colours change sharply. In smooth
gradients, such as sky around the sun, it can hold a flat ring at the clip
where reconstruction dips below the recorded value, so by default the
reconstruction is followed there.
Each clipped region's solve starts at its own donor mean and regions of at most
256 unknowns are solved exactly. `--rhi-extrapolate STOPS`
optionally continues the highlight gradient upward into areas where every
channel clipped instead of a flat clip, rising at most STOPS above the clip
level; the default 0 disables it.
MIN, graph construction and both CPU/Vulkan solvers use float32. Capped solves
return the best finite estimate.

`-h off` disables reconstruction and `-h gainmatch` removes the white-balance
cast from clipped Bayer or X-Trans highlights. The separate `highlights` timer measures
CFA-stage preparation, solve and writeback; it is not added to `color` again. Frames
without a CFA stage show `fused/bypass`. Bayer export still bypasses reconstruction.
See [highlight reconstruction](docs/HIGHLIGHTS.md) for the model, settings,
CPU/Vulkan behavior and limits.

### Clip exposure

Cameras record how a frame should be exposed for a normal rendering, and
developed output now applies it: a gain in stops in linear light, as the last
step before the output gamut conversion, after highlight reconstruction and
demosaicing (which keep working in sensor terms, so RHI's thresholds are
unchanged). `--exposure metadata` (the default) applies what each clip
records:

| Source | Recorded exposure |
| --- | --- |
| Blackmagic RAW | `baseline-exposure-ev`: the calibration's linear scale at the frame's ISO over the code range |
| ProRes RAW | log2 of the frame header's gain (a gain of 8 is +3 stops) |
| DNG | BaselineExposure (50730) |
| MLV, other RAW | none (0 stops) |

`--exposure off` applies none, giving the earlier sensor-referred output, and
`--exposure STOPS` (such as `1.5` or `-2`, from -6 to 6) applies the same
exposure to every input. CFA exports stay sensor-referred whatever the
exposure, and `--exposure` is refused with `--cfa`. The exposure applied is
recorded in the EXR as `clip-exposure-ev` and `clip-exposure-source` (`metadata`,
`custom` or `off`); `camera-to-output` already includes the gain.

**Outputs from clips that record an exposure are brighter or darker than those
of earlier versions;** use `--exposure off` for the earlier result. The GUI
also sets an exposure for a single clip (see [GUI](docs/GUI.md#clip-exposure)).

## Gamuts and metadata

`-g` / `--gamut native` (default) exports camera native RGB. Built-in output gamuts are
`egamut2`, `acescg`, `rec2020`, `awg3`, `awg4`, `dwg` (DaVinci Wide Gamut),
`xyz-d65`, `ap0`, `egamut`, `sgamut3`, `sgamut3cine`, `rwg` (REDWideGamutRGB),
`cgamut` (Canon Cinema Gamut), `vgamut`, `dgamut` and `bmdwg5` (Blackmagic Wide
Gamut Gen 5). XYZ output stores
X/Y/Z in R/G/B. Non-native output requires a supported camera calibration.
DNG dual-illuminant interpolation, analog balance, calibration/forward matrices
and Bradford adaptation are applied; rendering LUTs and profile looks are excluded.

`vkraw frame.DNG -g dwg` exports scene-linear DaVinci Wide Gamut RGB,
using the primaries and D65 white point from
[Blackmagic's specification](https://documents.blackmagicdesign.com/InformationNotes/DaVinci_Resolve_17_Wide_Gamut_Intermediate.pdf).
For these EXRs, select DaVinci Wide Gamut with a linear input gamma in your
color-managed application. DaVinci Intermediate is a separate log encoding.

Custom gamut definitions accept eight xy values in `rx ry gx gy bx by wx wy`
order, or nine row-major RGB-to-XYZ matrix values. Spaces and commas are accepted.
A matrix must be finite, invertible and map RGB white `[1,1,1]` to XYZ with Y=1;
its white point is derived from that result. Imaginary primaries are supported.

```sh
vkraw frame.DNG --gamut '0.64 0.33 0.3 0.6 0.15 0.06 0.3127 0.329'
vkraw frame.DNG --gamut '0.64,0.33,0.3,0.6,0.15,0.06,0.3127,0.329'
vkraw frame.DNG --gamut 0.64 0.33 0.3 0.6 0.15 0.06 0.3127 0.329
vkraw frame.DNG -g '0.64 0.33 0.3 0.6 0.15 0.06 0.3127 0.329'
```

EXR attributes use the `vkraw/` prefix. Decoded source EXIF fields are saved
under `exif/`, including exposure, ISO, dates, lens information and GPS when the
decoder provides them. This retains the decoded fields, not opaque MakerNote
blobs. Failure to decode optional EXIF is recorded as `exif/decode-error`.

Output colour metadata uses `output-gamut_name`, `output-gamut_primaries` and
`output-rgb_to_xyz`. Camera metadata uses `camera-gamut_name`,
`camera-gamut_primaries` and `camera-rgb_to_xyz`. Chromaticities are eight plain
space-separated values, including white. Matrices are nine row-major values;
`camera-to-output` is the actual conversion applied after white balance.
Camera RGB-to-XYZ maps the selected white-balanced native RGB to D50 XYZ;
primaries come from its columns and white from their sum. The selected calibration
and white balance can therefore change the reported native chromaticities.
When camera calibration is unavailable, native export still works and those
unavailable attributes are omitted. RGB output with known primaries also carries
standard EXR chromaticities. Every EXR carries the standard `pixelAspectRatio` attribute
(see [pixel aspect ratio](#pixel-aspect-ratio)).

## Display-referred output: ProRes movies and JPEG files

EXR output is scene-linear. `--format prores` and `--format jpeg` (**Format**
in the GUI) are display-referred instead: each developed frame is encoded by a
camera log curve and then, optionally, a LUT. vkraw adds no display transform
of its own, so the LUT decides what the output looks like; without one the
files hold log code values.

- `--colorspace` chooses the camera log encoding: its gamut replaces the output
  gamut and its curve encodes scene-linear values. `acescct`, `acescc`,
  `egamut-tlog`, `egamut2-tlog` (default), `egamut2-tloge`, `dwg-di`,
  `awg3-logc3`, `awg4-logc4`, `sgamut3-slog3`, `sgamut3cine-slog3`,
  `rwg-log3g10`, `cgamut-clog2`, `cgamut-clog3`, `vgamut-vlog`, `fgamut-flog`,
  `fgamut-flog2`, `rec2020-nlog`, `dgamut-dlog`, `bmdwg5-film5`. Curves and
  primaries follow mucolor and the vendor documents it cites.
- `--lut look.cube` applies a 3D `.cube` LUT (DOMAIN_MIN/MAX supported, 1D LUTs
  rejected) to the log codes with tetrahedral interpolation, making the output
  display-referred. In the GUI, drop a `.cube` file on the window to load it
  (switching EXR output to ProRes); the viewer then shows the LUT instead of
  the tonescale.

### ProRes movies of image sequences

`--format prores` (or **Format → ProRes QuickTime** in the GUI) writes one
QuickTime movie per clip and per detected image sequence instead of one file per
frame. Frames outside every sequence are skipped with a note. A movie is named
after the clip, or the sequence prefix without trailing separators
(`A002_998_000001.dng`… → `A002_998.mov`, or the folder name for frames named by
number alone), and takes the sequence's place: beside the clip, or in place of
the sequence's folder. Existing movies are kept unless `-O` is given.

- `--prores-profile` `proxy`, `lt`, `standard`, `hq` (default; 10-bit 4:2:2)
  or `4444`, `4444xq` (12-bit 4:4:4). Video-range YCbCr, BT.709 matrix.
- `--fps` 24 by default, for still sequences and for clips that record no rate;
  `23.976`, `29.97` and other NTSC rates, or ratios such as `24000/1001`, are
  stored exactly. A clip's movie keeps the clip's recorded rate unless
  `--ignore-clip-fps` writes every movie at `--fps`.
- `--lut-output` tags a movie made through a LUT `rec709` (default), `srgb`,
  `display-p3`, `rec2100-pq`, `rec2100-hlg` (both coded with the BT.2020
  matrix) or `unspecified`. Without a LUT, movies are tagged unspecified
  primaries and transfer.

Frames develop in parallel as for EXR and are appended to the movie as they
finish; nothing but the movie's sample table is held in memory. On the GPU
backend the conversion to the movie's Y'CbCr (curve, LUT, matrix, chroma
pairing) runs as part of each frame's develop and only the codes are read back,
a third less than half RGB for 4:2:2; a frame the GPU does not take is
converted on the CPU, and either way a code is within one of the other route's.
Numbering gaps and frames that fail are written black so the movie keeps the
sequence's timing; failures are still reported and make the run fail.

### JPEG files

`--format jpeg` writes one 8-bit JPEG per frame, named like EXR output but with
`.jpg`: single frames by their source, sequence frames by `--sequence-name`.
The codes are rounded from the curve and LUT output, clipped to 0–1. Files
carry no colour profile, so viewers read them as sRGB; choose a LUT for that
display. Frames develop and encode in parallel; the conversion runs on the CPU
from half-float frames. A baseline file is coded in horizontal strips on
several threads and joined with standard restart markers (DRI/RSTn), which
every JPEG decoder reads; its pixels are those one encoder would write.
Progressive and optimized-Huffman files are coded on one thread.

- `--jpeg-quality` 1–100 (default 95).
- `--jpeg-subsampling` `444` (default; full colour resolution), `422` or
  `420`; subsampled chroma is averaged.
- `--jpeg-progressive` codes progressive scans instead of one baseline scan.
- `--jpeg-optimize-huffman` fits the Huffman tables to each frame for smaller
  files. It is off by default: zune-jpeg 0.5 (image-rs's JPEG decoder)
  misreads some baseline files coded this way, which libjpeg and FFmpeg
  decode correctly.

## DNG recompression (`vkraw recompress`)

`vkraw recompress` recompresses camera RAW files and sequences (DNG, CR3, CR2,
NEF, ARW, RAF, RW2, ORF, and other rawler formats, plus Magic Lantern MLV and
Apple ProRes RAW clips; Blackmagic RAW is rejected because it stores demosaiced
RGB rather than a Bayer mosaic) into compact DNGs without demosaicing. In the
GUI, choose **Format → DNG** in Output Settings to use the same engine while
keeping the developed viewer, show LUT and per-clip exposure active.

```sh
vkraw recompress /media/raw/A002_001 -o compact -c lj92 -b 10
vkraw recompress /media/raw/A002_001 -o compact -c jxl --jxl-effort 3 -b 10
vkraw recompress /media/raw/A002_001 -o compact -c jxl --jxl-distance 1.0
vkraw recompress A001.MLV -o dngs -c lj92 -b 12 --baseline-exposure -0.5
```

- `-c` / `--compression`: `lj92` (default; Lossless JPEG-92 with `--predictor`
  1–7, default 7), `jxl` (DNG 1.7 JPEG XL via runtime `libjxl >= 0.11`, set
  `RAWLER_LIBJXL` if installed under another soname), or `uncompressed` (16-bit
  source-preserving).
- JPEG XL parameters: `--jxl-distance 0` (default) writes mathematically
  lossless modular DNGs; `--jxl-distance > 0` writes lossy 16-bit XYB DNGs
  (`--jxl-decode-speed` 1–4, default 4). `--jxl-effort` 1–9 (default 3).
- `-b` / `--bit-depth`: `source` (default), `16`, `14`, `12`, or `10`.
- `--linearization`: `log` (default), `linear`, or `source`. `log` builds an
  automatic 3-zone `XLog Lin Ext` `LinearizationTable` calibrated to the
  sequence's black/white levels whenever reducing bit depth (keeping linear
  samples when the range already fits): a coarse floor below the shadow noise
  band, an exact 1:1 shadow/below-black band that preserves every shadow code
  without clipping, and a $C^1$-continuous log body up to white. Sequences share
  one table across all frames so quantization does not flicker. `linear` writes
  linear samples with no `LinearizationTable` (expanding any source table).
  `source` preserves the source file's `LinearizationTable` and raw codes
  verbatim.
- `--baseline-exposure EV`: sets DNG `BaselineExposure` (tag 50730) to an
  absolute stop offset without altering raw pixel samples. In the GUI, **Write
  clip exposure to BaselineExposure** writes each clip's resolved vkraw exposure
  (including per-clip overrides).
- Metadata and sidecars: source EXIF, DNG calibration, CinemaDNG tags
  (`TimeCodes`, `FrameRate`, `TStop`, `ReelName`, `CameraLabel`), XMP, and
  `OpcodeList2`/`3` are preserved (`OpcodeList1` is applied before pixel
  quantization and stripped). Embedded thumbnails (`--thumbnail`) and previews
  (`--preview`) are omitted by default. Original DNG filenames and `.DNG` case
  are preserved verbatim by default (`--sequence-name` opts into renaming; clips
  are named into `.dng` frame sequences). Recognized sidecar files (`.wav`,
  `.xmp`, `.gcsv`, `.json`, `.pp3`, `.cube`, `.txt`) are copied by default
  (`--copy-sidecars false` disables).

## Bayer export and EXR settings

`--cfa N` exports the CFA as an RGB EXR instead of demosaicing: each sensor site
is written to its CFA color channel (for RGGB, the R, G and B grids) and the other
channels are zero there. It bypasses demosaic; orientation and crop are
applied exactly as for demosaiced output, and the `cfa-pattern` metadata records
the CFA phase of the cropped, oriented image. `N` selects how far the pipeline
runs, each level adding to the previous:

| N | Output |
| - | ------ |
| 1 | Raw sensor values as decoded, divided by the largest white level so they are floats near 0–1; the black level is kept and the divisor is recorded in `raw-linearization` |
| 2 | Black-subtracted and normalized (default for a bare `--cfa`) |
| 3 | As 2, with white balance (`-w`, default `camera`; Kelvin takes `--tint`) |
| 4 | As 3, with gamut conversion (`-g`) |

At level 4 each site is written as its channel's column of the camera-to-output
matrix, so summing neighbouring sites reproduces the converted pixel; with native
gamut it equals level 3. `-w` and `--tint` require level 3 or 4 and `-g` requires
level 4. A bare `--cfa` must follow the inputs (or be written `--cfa=N`), since
a following path would otherwise be read as its value. Algorithm, demosaic transfer
and highlight switches conflict with `--cfa`, and no GPU is initialized.

`--cfa-layout RGGB|GRBG|GBRG|BGGR` conforms every CFA export to one Bayer layout,
whatever the camera's. After the crop is chosen, up to one photosite is dropped
from each edge so that the oriented output starts with the requested pattern;
samples are never resampled or shifted. Of the trims that match, the one keeping
the most photosites is used. The `cfa-layout` metadata records the layout and the
crop it was trimmed from, and `output-crop` the final crop. It has no effect on
sources stored already demosaiced.

`--cfa-clip-normalize` also divides the export by the sensor clip level estimated
from the frame (see [docs/HIGHLIGHTS.md](docs/HIGHLIGHTS.md)), which can sit
above the level implied by the white level. One divisor, the lowest of the three
color levels, is used for every site, so the first channel to clip reaches 1 and
color ratios are kept. Where no plateau is found, a color's level falls back to
its normalization margin. It is applied before white balance and requires
`--cfa 2` or above, since level 1 keeps the black level. The divisor is recorded
in `cfa-clip-normalization` and the estimate in the `highlight-clipping*` metadata.

EXR output defaults to **half-float storage**, independently of float32 processing.
`--sample-type float` selects float32 channels. Nonfinite samples and half-float
overflow are rejected. Compression defaults to lossless **ZIPS** for RGB and
Bayer output. `--compression piz|zip` selects other lossless codecs;
`--compression dwaa` selects lossy DWAA with `--dwa-level` defaulting to 45.
DWAA can change grain and fine detail. Files are synced and published atomically
from adjacent temporary files, with normal creation permissions respecting umask.

## Resources and validation

`-p`/`--parallel` defaults to four admitted frames across decode, processing,
encoding and queues, also bounded by memory. It enables pipeline overlap; GPU
demosaic remains serialized behind one shared workspace. `--threads` controls
the shared Rayon pool. EXR compression runs in 32-scanline groups (one DWAA/PIZ
block, two ZIP blocks or 32 ZIPS lines); the scheduler chooses how many run at
once from the worker count and memory budget. Each batch is
written while the next compresses. A finished frame's storage sync and atomic
publication run on a separate thread, after its pixels are released, so they
overlap the next frame's compression.

Memory caps accept integer bytes or `K`, `M`, `G`, `T` binary suffixes, as in
`512M`, `2G` or `16G`. `KiB/MiB/GiB/TiB` are equivalent; `KB/MB/GB/TB` are decimal.
`--memory-limit auto` leaves 20% host-memory headroom and observes Linux cgroups.
`--gpu-memory-limit auto` reserves 10% of total VRAM on NVIDIA, uses 80% of available RAM capped at 65% of total RAM on Metal unified memory, and falls back to 4 GiB otherwise.
GPU caps cover buffers/readback, excluding host storage and driver overhead.
Host reservations cover each frame's largest pipeline phase and the shared
demosaic workspace rather than strict RSS: the process and driver baseline and
allocator caching of freed frame storage (roughly 200–330 MiB over a batch) come
on top. A frame that cannot fit reports the smallest limit that admits it.
24 MP frames need about 250M with half-float output; see
[docs/TILING.md](docs/TILING.md).

See [TESTING.md](TESTING.md) for committed reference tests, regression tests,
required hardware checks and independent OpenEXR validation. Linux/Windows need
a Vulkan driver; macOS needs a Vulkan loader and MoltenVK. Packages have
publishing disabled. Attribution is retained in [THIRD_PARTY.md](THIRD_PARTY.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option. Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in vkraw, as
defined in the Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions. Third-party attribution and dependency licenses
are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Development

Development uses short-lived feature/fix branches from updated `main`, with one
focused PR against `main` per change. Run local checks before pushing. GitHub CI
runs only when manually requested, checking Linux, Windows and macOS; branch
pushes and PRs do not start runners. Version tags start only the release workflow.
Use drafts for
unfinished work. Merge with owner authorization after checks pass, then delete
the merged branch.
