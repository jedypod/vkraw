# vkdemosaic

Rust camera-raw development utility with CPU and Vulkan MHC/DWI/GDWI/RI/MLRI/ARI/ARI2 processing for
Linux, Windows, and macOS. Log JPEG XL is a subsequent milestone.

Processing: decode/normalize -> interpolation transfer -> demosaic -> inverse
transfer -> white balance -> highlight reconstruction -> gamut -> half EXR.

Development proceeds through small, dependent draft pull requests. Branches and
PR records are retained; merging is left to the project owner. Package publishing
is disabled while licensing of the assembled implementation is reviewed. The
repository's existing license is preserved; upstream notices apply to their code.

Agent directions and supporting work live in `/work/dev/image/vkdemosaic/ai/`.
Development plans are retained under `ai/plans/`, including earlier revisions.

## Build and use

Requires Rust 1.89 or newer. All packages have publishing disabled.

```sh
cargo build --release --locked
cargo run --release -- frame.DNG --output frame.exr
cargo run --release -- 'sequence/*.DNG' -o renders \
  --memory-limit 4GiB --max-inflight 8
cargo run --release -- /media/raw/2026 -o /renders --compression piz
cargo run --release -- frame.DNG --output comparison.exr \
  --demosaic-transfer linear --highlight off --compression zips
```

Conversion is the default; there are no subcommands. `--help` shows accepted
values and defaults for processing options. Inputs combine positional files,
directories, and quoted shell-style globs (`*`, `?`, `[12]`, `**`). An existing
literal path takes precedence over glob syntax.
Directory scans use rawler's supported extensions, case-insensitively; supported
extensions do not imply support for every camera or sensor layout. Recursive
scans and glob expansion do not follow directory symlinks. Paths are canonicalized,
deduplicated, and naturally sorted. Missing paths, unreadable directories and globs
without supported matches fail discovery before processing. Regex is not supported.

Use `-o PATH` or `--output PATH`; omitted output uses the current directory.
An existing directory or trailing separator selects directory output. With one
input, an existing regular file or a new name with any extension selects file
output; a new extensionless name selects a directory. With several inputs, PATH
is a directory even if its name has an extension; an existing file is rejected.
Output is always EXR, regardless of an explicitly supplied filename extension.
Parent directories are created recursively after mapping validation.

Directory inputs include their source folder's name inside the destination,
even for one root:

```sh
vkdemosaic /media/raw/2026 -o /renders
# /media/raw/2026/sept/DCIM001.CR3 -> /renders/2026/sept/DCIM001.exr
vkdemosaic /media/raw/2025 /media/raw/2026 -o /renders
vkdemosaic '/media/raw/2026/**/*.DNG' -o /renders
```

Quoted globs preserve paths beneath the directory before the first wildcard,
including that directory's basename. A prefixless glob uses the working directory
as an unnamed root. Explicit files and shell-expanded arguments use their
basenames, so quote patterns to retain source-tree information. For overlapping
inputs, rooted discovery wins over explicit files, and the most specific root
wins. Conflicting source-root basenames and destination names are rejected before
creating output directories; choose distinct source roots or separate runs.

`--overwrite` and `--skip-existing` are mutually exclusive. Each frame's status
and stage timings print as its completion report arrives, including failures;
completion order can differ from input order. The final summary prints once
after the batch. Frame failures continue and produce a failing exit status; `--fail-fast` stops
subsequent work. Ctrl-C cancels between stages.

## Raw Bayer export

`vkdemosaic frame.DNG -o sensor.exr --raw-bayer` exports normalized linear sensor
samples in one `Y` channel, bypassing demosaic, interpolation transfer, white balance,
highlights and gamut conversion. `--raw-bayer sensor` (also `--raw-bayer=sensor`)
skips black subtraction and normalization; rawler's decoder linearization still applies.
Both modes default to half-float EXR and lossless PIZ. Use `--sample-type float` to
select 32-bit float for raw or RGB output; values above half's finite limit of 65504
require this override. Half quantization applies to unnormalized counts too.

Raw output preserves sensor coordinates and records the source orientation instead
of rotating the Bayer grid. Active-area cropping remains available, with the
output CFA origin recorded. Explicit RGB processing switches conflict with raw mode;
no GPU is initialized. `--compression` overrides the raw mode's PIZ default.

## Processing

The pipeline subtracts repeating black levels and DNG black-level deltas, then
normalizes sensor samples without clamping. rawler applies DNG linearization.
Only 2x2 RGB Bayer layouts with one component per pixel are supported. Full-sensor
processing preserves the CFA origin. Output includes every decoded sensor pixel
by default, including pixels outside the camera default crop or active area.
Use `--crop-active-area` to select the DNG active-area rectangle. EXIF orientation
is applied when writing; both source rectangles and the selected output crop
are recorded in metadata. The camera default crop is retained as metadata.
Unsupported sensors and invalid crop metadata fail clearly.

Default DWI (Lu & Tan, interpolation only) demosaics camera-native samples inside a signed, extended sRGB
wrapper. The curve is applied to Bayer samples, then inverted on all RGB planes.
Negative samples and values above one survive. Select `--demosaic-transfer linear`
for the supplied interpolation reference behavior. Select `--algorithm gdwi` for
Wang & Jeon's eight-direction green interpolation; DWI uses four directions,
with the same diagonal and axial chroma stages. DWI omits the paper's median
post-processing, preserving measured photosites and efficient local processing. Curves are independent Rust registrations,
and interpolation-domain types cannot enter linear color stages accidentally.

`--algorithm mlri` selects Kiku et al.'s TIP 2016 weighted minimized-Laplacian
residual interpolation (MLRI2). The reference defaults use sigma 1, a 7x7
directional window and an 11x11 chroma window, with 27-pixel support. The CPU
port uses banded f64 moment sums and reference epsilon/floors without clamping.
The larger scratch requirement is included in frame admission. MLRI runs on
CPU or Vulkan, with automatic CPU fallback on device/resource failure. Parameters
are declared in the library registry; this milestone fixes them to the reference defaults.

MLRI CPU window statistics use f64 running sums rebased every 64 pixels.
Conservative roundoff bounds trigger direct recomputation for uncertain
Laplacian or residual-cost windows, preserving zero-texture behavior and floors.

Additional algorithms cover the speed/quality range:

| CLI selection | Method | Implementation |
| --- | --- | --- |
| `--algorithm mhc` | Malvar–He–Cutler, 2004 | Fixed 5x5 filters with gains 1/2, 5/8 and 3/4; fused CPU loop and one Vulkan pass. Fastest CPU option; fine edges can show zipper/false-colour artifacts. |
| `--algorithm ri` | Residual interpolation, ICIP 2013 | 1x11 directional filters, 11x11 chroma filters and Gaussian GBTF combination. CPU f64 running sums; separable Vulkan filters. |
| `--algorithm ari` | Adaptive residual interpolation, ICIP 2015 | Eleven growing-window RI/MLRI refinements in each axis; per-pixel iteration selection, adaptive blend and cubic chroma residuals. |
| `--algorithm ari2` | Extended adaptive residual interpolation, Sensors 2017 | The same corrected green stage, then two adaptive diagonal chroma iterations and two horizontal/vertical iterations. CPU and device-resident Vulkan precision modes. |

ARI corrects the reference's asymmetric vertical red mask and uses float-raw
slope epsilon `1e-4/255²`. It implements the original 2015 variant; the Sensors
2017 ARI2 chroma refinement is registered separately as `ari2` (see
[implementation conventions](docs/ARI2.md)). None of these algorithms clamp
signed values or headroom, and all preserve measured photosites. The existing
transfer selector applies to every algorithm; DWI remains the default.

RI, ARI and ARI2 keep their intermediates on the GPU, using one Bayer upload and one
RGB readback per full frame or halo tile. GPU arithmetic defaults to compensated
FP32. Select `--gpu-precision float64` for native double arithmetic or
`--gpu-precision half` for selected half image fields with FP32 guided filtering.
The selection applies to all seven algorithms. Native double requires shader-f64
support; automatic backend selection falls back to CPU when unavailable.
Models/statistics use packed paired-f32 storage
between passes, with a maximum binding of 16 bytes/pixel. Cooperative window
caches and cached Laplacians reduce repeated loads and arithmetic. The device
buffers plus readback cost 132 bytes/pixel for RI, 212 for ARI and 236 for ARI2, plus padded reduction rows. CPU scratch
bounds are 224 and 384 bytes/pixel; ARI shares reciprocal regression moments and both Laplacian slope statistics,
and uses separable Gaussian smoothing. Explicit `--backend vulkan` admission
reserves the GPU route including host Bayer/RGB buffers; `--backend auto` reserves
the larger of the active GPU and sequential CPU-fallback workspaces. Native
tiling reduces these workspaces when needed. Numeric pipeline and GPU caps
remain available; automatic limits prefer complete frames when available host
memory, VRAM and device limits permit. Queued host images are charged individually,
while one retained GPU workspace is shared by the serialized processing stage.
All seven algorithms support halo tiles, including conservative bounds for ARI's
and ARI2's chained filters.

Earlier matched 1024×768 benchmarks measured about 20% faster MLRI CPU
processing, 13–14% faster ARI Vulkan processing and 33–45% faster MHC Vulkan
processing with retained frame storage. The original MHC GPU stencil was kept:
direct-indexing and cooperative-halo variants did not establish an improvement.

The 2026-10-07 RTX 3060 audit measured warm 24.5 MP ARI2 at 8.5–8.7 seconds
with the FP32 default, versus 36.8–37.2 seconds before optimization. Optimized
FP64 takes 21.3–21.6 seconds; selective half takes 8.5–8.6 seconds. Half adds
little ARI2 speed on this GPU. Reduced modes can produce larger local errors,
especially on synthetic high-contrast detail; measured photosites remain FP32.
See [timings, accuracy and limits](docs/ARI2_PERFORMANCE.md) and the
[earlier CPU/GPU and quality comparisons](docs/PERFORMANCE.md).
ARI2 improved four of six photographic crops on average, but ARI was better on
two crops and several synthetic edge/checkerboard cases.

White balance follows the inverse transfer. Choose `--white-balance as-shot`
(default), `none`, `gains --gains R G B`, or `kelvin --kelvin 6500 --tint 0.005`.
Gains normalize green to one. Kelvin accepts 2000–50000; tint is signed CIE 1960
Delta-uv, positive toward green. ART Blend is on by default (`--highlight off`
disables it). It uses gain-adjusted sensor clipping points in linear camera RGB;
mathematically undefined pixels remain unchanged.

Camera-native export is the default. Select `--gamut egamut2|acescg|rec2020|awg3|awg4|xyz-d65`
or `--gamut-file custom.toml`. Color calibration follows the DNG dual-illuminant
model, including analog balance, matching calibration signatures, forward matrices,
and a color-matrix fallback. Matrices compile in f64, Bradford adapts white points,
and pixels transform in f32. Missing calibration rejects non-native export.
Rendering LUTs and profile looks are deferred. XYZ export uses R=X, G=Y, B=Z and
records this explicitly; camera-native and XYZ exports do not claim RGB primaries.

The CPU color stage fuses white balance, builtin highlight reconstruction, the
FP32 gamut transform and finite checks into one traversal. FP64 matrix
construction is retained. The 24.5 MP EGamut 2 audit measured about 23–25 ms,
versus 106–114 ms previously, with byte-identical output. Custom image-wide
highlight methods retain their full-image processing contract. See
[color-stage timings and GPU placement](docs/COLOR_PERFORMANCE.md).

Custom gamut files specify exactly one of `primaries` or a nine-element,
row-major `rgb_to_xyz` matrix. The latter must map RGB white to the declared XYZ
white with Y=1. Virtual primaries are allowed.

```toml
name = "My gamut"
white_point = [0.3127, 0.3290]
primaries = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]
```

## EXR and resources

EXR defaults to finite half-float channels and scene-linear output; `--sample-type float`
selects 32-bit float. Samples beyond the selected finite range are rejected. DWAA level 45 is the default; set
`--dwa-level` to tune its lossy compression. DWAA can change grain and fine detail.
PIZ, ZIPS (one scanline ZIP), and ZIP (16 scanlines) are lossless alternatives.
Metadata records camera, algorithm, interpolation curve/revision, gains, highlights,
gamut, matrix, crop, orientation, and compression. Defined RGB gamuts carry
standard EXR chromaticities. Temporary files live beside their destinations and
are atomically persisted after encoding and file synchronization. Existing files
are protected without `--overwrite`; failed writes remove temporary files.

Decode, processing, and encoding overlap through bounded queues. A frame's
reservation lasts until writing completes. Automatic memory sizing and the eight-frame default limit apply together.
`--max-inflight` counts frames across all three stages and their queues. Decoded
frames can wait in RAM while one frame uses the shared demosaic workspace and
another is encoded; it does not request simultaneous GPU demosaics. Frame status
lines report completed writes; the final peak frame count shows actual admission.
See [measured pipeline overlap](docs/PIPELINE_PERFORMANCE.md) for repeated
mixed-format Vulkan batches, memory figures and output parity checks.
`--memory-limit auto` reserves 20% host-memory headroom and observes cgroup
limits; numeric values such as `4GiB` remain hard caps. Estimates cover source storage,
decoder samples, planar processing buffers, algorithm scratch, and codec allowances.
Sensor dimensions are probed from DNG, CR3, CR2, NEF and ARW metadata without
decoding pixel data. Unhandled layouts reserve the whole budget exclusively for
decode, then release unused bytes and exclusivity once their actual size is known.
Consecutive unhandled layouts can still drain the pipeline before each decode.
Oversized demosaic
workspaces automatically use sequential halo tiles on CPU or Vulkan, retaining
the current precision and measured photosites. Binding/dispatch limits also
trigger GPU tiling. NVIDIA auto sizing uses available VRAM with 10% of total
VRAM reserved as headroom; unavailable telemetry uses a conservative 4 GiB cap.
`--gpu-memory-limit 1GiB` caps device buffers and readback separately; it does not include host images or driver overhead. Allocation
failures retry smaller GPU tiles before automatic CPU fallback. Frames whose
full host images, minimum halo and codec allowance cannot fit are still rejected.
See [tiling and memory limits](docs/TILING.md). The budget measures reserved pipeline storage, not a strict RSS
cap: rawler's parser/decoder temporaries, memory mappings, allocator behavior,
Rayon stacks, runtime libraries, and operating-system caches can add overhead.
Decode probing also allocates third-party metadata before frame admission.

One Rayon pool serves compute work and EXR packing/compression. CPU workers
default to all logical threads available to the process; `--threads N` overrides
this count. Encoder concurrency is automatic: for each frame it uses up to the
worker count, bounded by the available blocks and codec memory allowance. It
first reserves room for up to three overlapping stages (or fewer inputs/in-flight
frames), then spends the remaining per-frame budget on encoder blocks. If even
one block cannot fit at that overlap, it tries fewer overlapping frames; frames
that cannot fit alone are rejected. `--encode-blocks N` sets an explicit cap
(use 1 for sequential encoding); explicit caps are limited by available workers
and blocks but are not reduced to fit the budget.

Completed batches are written in scanline order. Reservations include codec
scratch for the resolved block limit and both possible output orientations.
The selected limit is recorded in `vkdemosaic/encoder-blocks` metadata. Standalone
library writes without a scheduler use the current Rayon worker count in auto
mode; callers must budget their own memory. No codec worker pool or full-image
half copy is created. CLI reports sub-second timings in milliseconds and longer timings in seconds,
peak reserved bytes, and peak admitted frames; peak RSS is measured externally.

## Development and validation

See [TESTING.md](TESTING.md) for the tracked test inventory, fixture provenance,
focused commands, and required Vulkan/native OpenEXR checks.

Run `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`,
and `cargo test --workspace --locked`. CI defines Linux, Windows, and macOS jobs.
To conserve Actions usage, development branches and draft PRs are validated
locally; the workflow enables automatic `main` checks and manual dispatch.
GitHub manual dispatch requires the workflow to be present on the default branch;
the development stack remains unmerged for review.
For independent OpenEXR checks, install OpenEXR 3.5.2 and NumPy 2.5.3 and set
`VKDEMOSAIC_OPENEXR_PYTHON` to that Python executable. CI requires this check.
Reference fixtures cover supplied linear-domain GDWI equations and ART's original
C++ Blend. Transfer tests cover signed reference values, branch boundaries,
monotonicity, both round-trip directions, headroom, and measured photosites.

Libraries expose codec-independent buffers and registries plus backend resource
and execution contracts. See `crates/core/src/{image,backend,algorithms,transfer,color,highlight,raw,encoding,develop,scheduling}.rs`.
Preserve attribution in [THIRD_PARTY.md](THIRD_PARTY.md). Work and measurements are
recorded in `/work/dev/image/vkdemosaic/ai/`. Draft branches remain unmerged for review.

Future export work adds selectable output transfers and 10-bit log JPEG XL.
Demosaic transfers remain independently selectable from output encoding.

## Vulkan acceleration

`--gpu-precision float32` is the default for every Vulkan algorithm. Use
`--gpu-precision float64` for the accurate reference route or `--gpu-precision half`
for lower-precision interpolation estimates. Statistics, fitted models, criteria, weights and
small safeguards remain FP32 in half mode; MHC uses a native half fixed stencil.
Measured photosites and RGB readback remain FP32. Half uses FP32 when native half
support is unavailable or an input magnitude exceeds 32. CPU processing retains
its existing arithmetic. See [GPU precision](docs/GPU_PRECISION.md) for the exact
per-algorithm formats, measured differences and timings.
EXR `--sample-type half` controls output storage independently of GPU arithmetic.
See [performance and precision validation](docs/PERFORMANCE.md).

The default build includes a separate `vkdemosaic-vulkan` package. Select
`--backend auto` (default), `cpu`, or `vulkan`. Automatic mode chooses a Vulkan
compute adapter, falls back when none is available, and retries a frame on CPU
if GPU execution or buffer limits fail. After a runtime failure it keeps using
CPU for the batch. Explicit `vulkan` reports failures instead of falling back.
A CPU-only CLI build is available with
`cargo build --release -p vkdemosaic --no-default-features --locked`.

Vulkan executes DWI/GDWI green, diagonal chroma, and axial chroma passes on planar
f32 buffers. MLRI keeps all ten guided filters, directional residuals and chroma
reconstruction on device, uploading Bayer once and reading final RGB once.
Its 86 passes reuse scratch buffers: 128 bytes/pixel of device storage plus
12 bytes/pixel readback, in addition to the conservative host/fallback estimate.
The largest MLRI binding is 16 bytes/pixel; oversized frames fall back to CPU
in automatic mode. Workgroup neighborhoods and separable moment/model sums
limit repeated global-memory reads. The signed demosaic transfer and its inverse run on Vulkan around
interpolation in the same upload/submission/readback for every algorithm. CPU
processing uses the same curve definitions. Transfer defaults to FP32, including
half mode; explicit float64 selects FP64 transfer on CPU or during fallback.
White balance, highlights, gamut conversion and EXR encoding run on CPU. See
[transfer implementation](docs/DEMOSAIC_TRANSFER.md). Pipeline reservations also cover device buffers and readback.
Driver memory and shader compilation remain external allocation overhead.

Linux and Windows require a Vulkan-capable driver. macOS requires a Vulkan
loader and MoltenVK; otherwise automatic mode selects CPU. CI checks software
Vulkan on Linux; hardware parity was exercised on an NVIDIA RTX 3060. GPU
interpolated values allow normal rounding differences: parity tests require
`1e-5 * max(1, abs(reference))` for MHC/DWI/GDWI/RI and `3e-4 * max(1, abs(reference))`
for MLRI/ARI, measured after inverse transfer. MLRI uses paired-f32 statistics
instead of CPU f64 sums, direct squared residual costs, and materialized
subtractions/products to preserve CPU rounding in nearly singular models.
Additional flat/ramp/near-singular, diagonal-edge, checkerboard, dark-detail and
clipped-channel tests require `1e-4`; measured photosites
retain the same `1e-6` transfer round-trip tolerance. Set
`VKDEMOSAIC_REQUIRE_VULKAN=1` to make missing adapters fail parity tests.

A single full-sensor Sigma fp frame (3464x2304, RTX 3060, 32 CPU workers,
sRGB interpolation, no white balance or highlights, float PIZ output) measured
demosaic at 578/304 ms for DWI, 779/323 ms for GDWI and 6.815 s/454 ms for MLRI
(CPU/Vulkan). This stage includes forward/inverse transfer and GPU readback;
startup is outside it. These single runs are illustrative, not throughput guarantees.
Maximum CPU/GPU pixel differences in the lossless float EXRs were
6.56e-7, 7.75e-7 and 1.30e-6 respectively. Detailed measurements and commands
are retained under `ai/benchmarks/dwi-mlri-performance.*`.
