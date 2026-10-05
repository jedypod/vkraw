# vkdemosaic

Rust camera-raw development utility with CPU and Vulkan GDWI processing for
Linux, Windows, and macOS. Log JPEG XL is a subsequent milestone.

Processing: decode/normalize -> interpolation transfer -> GDWI -> inverse
transfer -> white balance -> highlight reconstruction -> gamut -> half EXR.

Development proceeds through small, dependent draft pull requests. Branches and
PR records are retained; merging is left to the project owner. Package publishing
is disabled while licensing of the assembled implementation is reviewed. The
repository's existing license is preserved; upstream notices apply to their code.

Agent directions and supporting work live in `/work/dev/image/vkdemosaic/ai/`.

## Build and use

Requires Rust 1.89 or newer. All packages have publishing disabled.

```sh
cargo build --release --locked
cargo run --release -- convert frame.DNG --output frame.exr
cargo run --release -- convert --glob 'sequence/*.DNG' --out-dir renders \
  --memory-limit 4GiB --max-inflight 4
cargo run --release -- convert --files-from frames.txt --compression piz
cargo run --release -- convert frame.DNG --output comparison.exr \
  --demosaic-transfer linear --highlight off --compression zips
cargo run --release -- list
```

Positional files, repeatable `--glob`, and repeatable `--files-from` are combined,
canonicalized where possible, deduplicated, and naturally sorted. File-list
paths are relative to the list's directory. Quote globs to let the application
expand them. Defaults write `<input-stem>.exr` in the current directory.
Colliding output names are rejected before processing; use separate output
folders for inputs with identical stems. `--overwrite` and `--skip-existing`
are mutually exclusive. Frame failures continue the batch and produce a failing
exit status; `--fail-fast` stops subsequent work. Ctrl-C cancels between stages.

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

Default GDWI demosaics camera-native samples inside a signed, extended sRGB
wrapper. The curve is applied to Bayer samples, then inverted on all RGB planes.
Negative samples and values above one survive. Select `--demosaic-transfer linear`
for the supplied GDWI reference behavior. Curves are independent Rust registrations,
and interpolation-domain types cannot enter linear color stages accidentally.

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

Custom gamut files specify exactly one of `primaries` or a nine-element,
row-major `rgb_to_xyz` matrix. The latter must map RGB white to the declared XYZ
white with Y=1. Virtual primaries are allowed.

```toml
name = "My gamut"
white_point = [0.3127, 0.3290]
primaries = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]
```

## EXR and resources

EXR always uses finite half-float channels and scene-linear output. Samples beyond
half's finite range (65504) are rejected. DWAA level 45 is the default; set
`--dwa-level` to tune its lossy compression. DWAA can change grain and fine detail.
PIZ, ZIPS (one scanline ZIP), and ZIP (16 scanlines) are lossless alternatives.
Metadata records camera, algorithm, interpolation curve/revision, gains, highlights,
gamut, matrix, crop, orientation, and compression. Defined RGB gamuts carry
standard EXR chromaticities. Temporary files live beside their destinations and
are atomically persisted after encoding and file synchronization. Existing files
are protected without `--overwrite`; failed writes remove temporary files.

Decode, processing, and encoding overlap through bounded queues. A frame's
reservation lasts until writing completes. Both the 4 GiB default memory budget
and four-frame default limit apply together. Estimates cover source storage,
decoder samples, planar processing buffers, algorithm scratch, and codec allowances.
Unknown dimensions reserve the whole budget exclusively; oversized processing
sets are rejected. The budget measures reserved pipeline storage, not a strict RSS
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
half copy is created. CLI reports stage timings,
peak reserved bytes, and peak admitted frames; peak RSS is measured externally.

## Development and validation

Run `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`,
and `cargo test --workspace --locked`. CI defines Linux, Windows, and macOS jobs.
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

The default build includes a separate `vkdemosaic-vulkan` package. Select
`--backend auto` (default), `cpu`, or `vulkan`. Automatic mode chooses a Vulkan
compute adapter, falls back when none is available, and retries a frame on CPU
if GPU execution or buffer limits fail. After a runtime failure it keeps using
CPU for the batch. Explicit `vulkan` reports failures instead of falling back.
A CPU-only CLI build is available with
`cargo build --release -p vkdemosaic --no-default-features --locked`.

Vulkan executes GDWI's green, diagonal chroma, and axial chroma passes on planar
f32 buffers. The same core transfer wrapper surrounds either backend. Transfer
encoding/inversion, white balance, highlights, gamut conversion and EXR encoding
currently run on CPU. Pipeline reservations also cover device buffers and readback.
Driver memory and shader compilation remain external allocation overhead.

Linux and Windows require a Vulkan-capable driver. macOS requires a Vulkan
loader and MoltenVK; otherwise automatic mode selects CPU. CI checks software
Vulkan on Linux; hardware parity was exercised on an NVIDIA RTX 3060. GPU
interpolated values allow normal f32 rounding differences, while measured
photosites retain the same transfer round-trip tolerance. Set
`VKDEMOSAIC_REQUIRE_VULKAN=1` to make missing adapters fail parity tests.
