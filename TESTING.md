# Testing vkdemosaic

All automated tests, their Python helper, and reference fixtures are tracked in
this repository. They do not require the author's `ai/` directory, camera footage,
or upstream source checkouts. Rust dependencies are pinned by `Cargo.lock`.
Use Rust 1.89 or newer and run commands from the repository root.

## Local checks

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo check -p vkdemosaic --no-default-features --locked
```

The workspace suite includes CPU processing, CLI integration, and Vulkan tests.
A missing Vulkan adapter normally skips hardware checks; the optional native
OpenEXR checks require the Python setting below. Run with `-- --nocapture` to see
skip messages. A passing default suite alone does not certify either external
check. This precision revision passed the full release suite with both checks enabled,
plus the final all-algorithm half/HDR fallback library regression.

For a machine where only CPU support is needed:

```sh
cargo test -p vkdemosaic-core -p vkdemosaic --no-default-features --locked
cargo build --release -p vkdemosaic --no-default-features --locked
```

For a focused test, select its package and integration-test filename. For example:

```sh
cargo test -p vkdemosaic-core --test dwi_reference --locked
cargo test -p vkdemosaic-core --test mlri_reference --locked
cargo test -p vkdemosaic-core --test residual_reference --release --locked
cargo test -p vkdemosaic-core --test ari2_reference --release --locked
cargo test -p vkdemosaic-core --test tiling --release --locked
cargo test -p vkdemosaic-core --test raw_export --locked
cargo test -p vkdemosaic-core --test color_processing --test color_reference --test art_reference --release --locked
cargo test -p vkdemosaic --test cli --locked
```

## ARI/ARI2 float32 fine-line regressions

These focused required-device checks catch cancellation and iterative divergence
that broad scene-RMS gates can miss. They generate steep/shallow neutral lines
for all Bayer phases, odd/even sizes and both host/device linear/sRGB transfer
paths, checking maximum CPU error <1e-5 and RMS <1e-6. The constant-guide
arithmetic test requests a device without shader-f64 and also covers signed/HDR
values. They are included in the complete Vulkan suite below.

```sh
VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --lib --release --locked paired_flat_guide_statistics -- --nocapture
VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --test parity --release --locked float32_ari_fine_lines -- --nocapture
```

See [ARI2 audit](docs/ARI2_AUDIT.md) for before/after measurements and the exact
bright-window crop procedure.

## Required Vulkan validation

Linux and Windows need a working Vulkan driver. macOS needs a Vulkan loader and
MoltenVK. The suite exercises all four Bayer patterns, both interpolation curves,
small/odd images, borders, measured photosites, flat/ramp images and nearly
singular guided-filter windows, diagonal edges, checkerboards, dark detail and
clipped channels. Unit tests force storage-limit failure for each new method
and disable shader f64 to check FP32 GPU support and CPU fallback when FP64 is requested.

```sh
VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --release --locked -- --nocapture --test-threads=1
```

Setting `VKDEMOSAIC_REQUIRE_VULKAN` makes unavailable adapters or required
reference-mode shader-f64 support fail rather than skip. Hardware validation has used an
NVIDIA RTX 3060; CI's Linux job also
requires a software Vulkan adapter. This Vulkan algorithm revision has been
validated locally on the RTX 3060; its remote cross-platform run is deferred to
conserve Actions usage.

Interpolated-value tolerances, after inverse transfer, are
`1e-5 * max(1, |reference|)` for MHC/DWI/GDWI/RI and `3e-4 * max(1, |reference|)`
for MLRI/ARI/ARI2.
The additional guided-filter numerical stress test uses `1e-4`. Measured samples
must survive the transfer round trip within `1e-6 * max(1, |sample|)`.
CPU guided filters retain their existing f64 reference statistics. GPU float64
retains the original RI/ARI/ARI2 numerical gates above and the stress gate
`1e-4 * max(1, |reference|)`. Its MHC/DWI/GDWI/MLRI calculations also use native
FP64 while retaining FP32 image stage boundaries. FP32 is now the GPU default.

Reduced modes are tested across every algorithm, CFA phase, tiny/odd dimensions,
borders, linear and signed sRGB processing. They must preserve measured samples
within `1e-6 * max(1, |sample|)` and produce finite output. Scene/stress scaled RMS
limits are 0.03 for both reduced modes; constant/near-flat stress cases also
have scaled maximum limits 0.003 and 0.01 respectively. These are separate
reduced-mode gates, not the former reference pixel-error gates. Local differences
can exceed the RMS bound. Photographic MSE and maximum differences are reported
in [GPU precision](docs/GPU_PRECISION.md) and [ARI2 performance](docs/ARI2_PERFORMANCE.md).

An independent GPU product/600-term sum checks compensated rounding residuals.
Reuse tests compare retained buffers with fresh allocations in the same precision
mode across shape, CFA and algorithm changes, then test eviction under pressure.
Wide HDR FP32 tests retain the requested arithmetic and measured samples; half
inputs above magnitude 32 use FP32. Required-device tests also check missing-f64
CPU fallback and failed allocation admission.

## Independent OpenEXR validation

Use the reference OpenEXR Python package, independently of the Rust EXR crate.
For this workspace, keep the Python environment under `../ai/`; another checkout
can use any external environment location.

```sh
python3 -m venv ../ai/tools/test-venv
../ai/tools/test-venv/bin/python -m pip install OpenEXR==3.5.2 numpy==2.5.3
export VKDEMOSAIC_OPENEXR_PYTHON="$(pwd)/../ai/tools/test-venv/bin/python"
cargo test -p vkdemosaic-core --test openexr --test raw_export --locked -- --nocapture
```

`tests/openexr_reference.py` is invoked by the Rust tests; it does not need to be
run separately. ZIP, ZIPS and PIZ require exact half-sample recovery. DWAA is
independently decoded and checked against a lossy error bound, with compression
and metadata checks. Raw export checks both normalized/sensor modes and
half/float channel types through the native reader as well as the Rust reader.
Setting `VKDEMOSAIC_OPENEXR_PYTHON` to an invalid Python installation fails these
checks instead of silently skipping them.

## Opt-in performance profiling

For MHC's full CLI demosaic interval, including transfer conversion:

```sh
cargo run --release --locked -p vkdemosaic-vulkan --example mhc_stages -- cpu /path/to/frame.DNG 5 32 srgb
cargo run --release --locked -p vkdemosaic-vulkan --example mhc_stages -- vulkan /path/to/frame.DNG 5 32 srgb
```

This prints cold and warm forward/backend/inverse timings and GPU timestamp,
mapping and copy measurements. Vulkan defaults to device transfer in the same
submission as demosaic; append `host float32` or `device float64` to compare
transfer execution or explicit precision. GPU timestamps separate forward,
stencil and inverse passes. The CPU mode requires no Vulkan adapter.
See the [MHC audit](docs/MHC_PERFORMANCE.md) for timing boundaries and measured
results. Large-copy regression checks run with
`cargo test -p vkdemosaic-vulkan --release --locked downloads_preserve_sample_bits`
and `VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --test parity --release --locked mhc_large_download`.
`tests/benchmark_batch.py --backend cpu` enables matched CPU batches; its default
remains explicit Vulkan. Error limits default to exact equality; when changing
precision, set all of `--max-absolute-error`, `--max-scaled-error` and
`--max-rms-error` and retain the reported errors. Run measurements sequentially.

Shared GPU transfer checks (including all algorithms, actual halo seams, custom
curve fallback, dense signed/boundary values and explicit FP64) run with:

```sh
VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --release --locked transfer -- --nocapture --test-threads=1
```

See [demosaic transfer](docs/DEMOSAIC_TRANSFER.md) for the single curve definition
and the one-upload/one-readback execution path.

```sh
cargo run --release -p vkdemosaic-vulkan --example benchmark -- mhc,mlri synthetic 5 --profile
cargo run --release -p vkdemosaic-vulkan --example benchmark -- ari,ari2 /path/to/frame.DNG 5 --profile
```

The first frame is reported separately from warm repetitions. CSV includes CPU
and GPU wall time, maximum scene-linear RGB error and admitted workspace bytes.
Profiling prints host allocation/upload preparation, encoding/submission,
mapping/wait, and copying intervals. Mapping/wait includes waiting for GPU
completion, so do not add it to the GPU timestamp intervals. Frame preparation
includes parameter and binding construction; MLRI's per-filter bindings are
constructed during encoding and charged to allocation/preparation. Cold residual initialization includes shader
compilation. Optional timestamps separate GPU execution and output copies, and report each ARI/ARI2
pass by reconstruction phase, filter kind, direction, iteration and color.
For full-size GPU experiments, add `--gpu-only` to avoid CPU renders and
`--dump /external/path/rgb.f32` to retain the cold scene-linear planar RGB result.
In this mode the reported error compares warm output against the cold GPU output;
it does not certify CPU parity. Run the required-device tests separately.
`None` explicitly means the adapter lacks the relevant timestamp capability.
Basic timestamp-only adapters report execution and leave copy time unavailable.
Normal processing requests no timestamp features and creates no query buffers.
The benchmark accepts `--gpu-precision float32|float64|half`, `--gpu-only` and
`--dump /outside/repo/output.f32`. GPU-only errors measure repeatability against
the cold GPU output; compare dumps against an independent reference for accuracy.
Dumps are planar scene-linear RGB f32, before colour development. Stage profiles
include effective precision, processed pixels and workspace allocation/reuse
counts. Run GPU benchmarks sequentially, outside any required-device tests.

Use an external RSS monitor for observed peak memory; admission is a bound,
not a measurement. Fixed uniforms, tiny dummy bindings and profiling buffers
are also reserved, including on tiny images. Keep camera frames and
benchmark outputs outside Git. See [local measurements](docs/PERFORMANCE.md).

The Vulkan arithmetic regressions reproduce the original 6064×4042 RI frame
estimate and admit a 46 MP frame under 4 GiB for every algorithm using native
tiling, including CPU fallback. They also cover fixed buffers on tiny residual
frames. The required-device suite compares full versus tiled Vulkan output and
forces the GPU cap while checking that automatic mode stays on GPU. Run
`VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --lib tiling --release --locked -- --nocapture`.
See [tiling validation and bounds](docs/TILING.md).

Core tiling parity covers every algorithm in both transfer domains, odd phases,
image borders, adaptive-filter chains, signed/HDR and near-flat data, exact
photosites, workspace bounds and bounded allocation retries. The CLI test uses
an internally generated 201×199 DNG to compare full-frame and memory-constrained
float/PIZ EXRs, including orientation, and rejects an impossible host budget.

On Windows, use the environment's `Scripts/python.exe` and PowerShell settings:

```powershell
$env:VKDEMOSAIC_OPENEXR_PYTHON = 'C:\path\to\test-venv\Scripts\python.exe'
$env:VKDEMOSAIC_REQUIRE_VULKAN = '1'
cargo test --workspace --locked -- --nocapture
```

## Test inventory and fixture provenance

| Tracked location | Coverage |
| --- | --- |
| `crates/core/tests/{gdwi,dwi,mlri}_reference.rs` | Independent supplied interpolation results, ramps, CFA patterns, borders, signed headroom, measured samples |
| `crates/core/tests/data/{gdwi,dwi,mlri}-linear.csv` | Checked-in golden interpolation values; sRGB bypassed for upstream parity |
| `crates/core/tests/residual_reference.rs`, `data/{mhc,ri,ari}-linear.csv` | Independent MHC/RI/ARI defaults, cache-band boundaries, affine ramps, flat fields, measured samples and signed headroom |
| `crates/core/tests/ari2_reference.rs`, `data/ari2-linear.csv`, `reference/ari2.py` | Independent adapted MATLAB/IPOL Extended ARI, all patterns, tiny/odd, band boundaries, flat/near-flat, ramps, diagonal/checker, signed/HDR, exact photosites; CPU absolute error 2e-5 |
| `crates/core/tests/tiling.rs`, `crates/cli/tests/cli.rs` | All-algorithm halo/seam parity, CFA phases, both transfer domains, bounded memory/retries and whole-CLI EXR equivalence |
| `crates/core/tests/art_reference.rs`, `data/art-blend.csv` | ART Blend golden results and degenerate behavior |
| `crates/core/tests/color_reference.rs` | Independent NumPy-derived DNG matrix result, WB metadata and custom gamut behavior |
| `crates/core/tests/color_processing.rs` | Fused/materialized color bit parity, clipping transitions, signed/HDR pixels, custom image-wide highlight fallback, parallel/fused nonfinite detection in every plane |
| `crates/core/tests/raw_dng.rs`, `tests/support/dng.rs` | Generated tiny DNG, linearization, black levels, full sensor/active crop and orientation metadata |
| `crates/core/tests/raw_export.rs` | RGB-stage bypass without calibration/GPU, sensor versus normalized samples, CFA crop origin, precision, half overflow |
| `crates/core/tests/openexr.rs`, `tests/openexr_reference.py` | Lossless half bits, native DWAA decode, crop/orientation and atomic output behavior |
| `crates/core/tests/progress.rs` | Prompt completion callbacks, arrival order and exactly-once success/failure reporting |
| `crates/cli/tests/cli.rs` | Help/defaults/removed switches, synthetic-DNG conversions, source-tree output and raw modes |
| `crates/cli/src/inputs/{discovery,output}_tests.rs` | Globs/literal paths, mixed-case recursive inputs, natural sorting, overlap deduplication, collisions and output inference |
| `crates/vulkan/tests/parity.rs`, `crates/vulkan/src/lib.rs` | CPU/GPU parity for all seven algorithms, guided-filter numerical stress, missing-f64 fallback and forced binding failures |
| `#[cfg(test)]` modules beside production code | Transfers, gamut/WB/highlights, resource admission/backpressure/cancellation, timing boundaries, encoding concurrency |

Golden DWI/MLRI values come from the supplied demosaic-rs implementation,
using `dwi:post=0` and `mlri` reference defaults. Their CSV headers describe the
deterministic Bayer input; rows contain pattern, width, height, x, y, R, G, B.
The DWI/MLRI input is `((x*17 + y*31) % 97)/63 - 0.3`, in f32, for 5x5 and
33x31 images of all four Bayer patterns. MLRI uses sigma 1, directional radius 3
and chroma radius 5. GDWI fixtures cover the supplied equations. ART fixtures
come from the original Blend implementation, not the Rust port. Attribution and
upstream revision information are in [THIRD_PARTY.md](THIRD_PARTY.md).
MHC/RI/ARI fixtures use the same deterministic input at 5x5, 33x31 and 137x133
for all patterns; the last shape crosses CPU row-cache bands. They come from
supplied demosaic-rs revision `00cf31927529735d9f27b23fac46b3bfc892580b`, with
fixed MHC gains; RI sigma/radii 1/5/5; ARI 11 iterations, quirk off,
epsilon 1e-4 (in 0..255 units), and chroma radius 5. CPU reference tolerance is
`2e-5` absolute. No generator, local upstream checkout, or camera dataset is
required to run these tests.
These checked-in values remain runnable without those upstream repositories.

## Performance measurements and CI

Performance measurements depend on real camera data and hardware; they are
separate from correctness tests. Build in release mode, record CPU worker count,
backend, input dimensions, interpolation curve, WB/highlights, sample precision
and compression. Compare CPU/GPU outputs using float PIZ (lossless) with WB and
highlights disabled; compare in linear RGB after inverse transfer. Demosaic stage
time includes transfer operations and GPU readback; process wall time also
includes backend setup and shader compilation. Record peak RSS separately from
the scheduler's conservative reserved-byte budget. Use multiple frames and
repetitions before making throughput claims.

For example, compare these two conversions of the same frame:

```sh
vkdemosaic frame.DNG -o cpu.exr --algorithm mlri --backend cpu \
  --demosaic-transfer srgb --white-balance none --highlight off \
  --sample-type float --compression piz --threads 32
vkdemosaic frame.DNG -o gpu.exr --algorithm mlri --backend vulkan \
  --demosaic-transfer srgb --white-balance none --highlight off \
  --sample-type float --compression piz --threads 32
```

Workspace benchmark logs and footage-dependent helper tools stay under `ai/`,
outside Git; they are not needed to run any correctness test.

`.github/workflows/ci.yml` retains Linux, Windows and macOS checks. Development
pushes and draft PRs do not trigger Actions; run local checks before pushing.
The workflow enables automatic `main` checks and manual dispatch once present on
the default branch. Keep optional remote runs to essential validation, without
repeated duplicate push/PR runs.

## Automatic budgets and retained workspaces

`--memory-limit auto` is the default: the initial host/pipeline ceiling leaves
20% available-memory headroom and admissions recheck pressure. Linux fixtures
cover nested v1/v2 cgroups, namespace roots and ancestor limits. Numeric values
remain hard caps. Optional NVML telemetry sizes NVIDIA device admission with
10% total-VRAM headroom; missing telemetry uses the 4 GiB fallback.

The scheduler tests shared pending workspaces, idle cache charges/eviction,
backpressure and changing availability. Regression checks cover a decoder waiting
when the last active frame finishes: the idle cache must be released and both
known-size and exclusive unknown-size admissions must resume. Exclusive unknown
reservations also cover newly retained cache without exceeding the ceiling.
Metadata regressions distinguish preview/sensor IFDs, CR3 raw-track selection,
CR2 JPEG headers and double-line layouts, NEF D100 rows and ARW1's extra rows.
They do not need camera data or allocate full sensor samples. A metadata-only DNG
with its pixel strip removed also verifies content-based decoder selection.
Unknown decode leases must release unused bytes/exclusivity, retain cache charges,
wake blocked admissions and preserve frame/memory caps. A gated pipeline test
requires later frames to decode while an initially unknown frame is processing.
Run these checks with
`cargo test -p vkdemosaic-core --lib scheduling --release --locked`.
Run metadata fixtures with
`cargo test -p vkdemosaic-core --lib raw::dimensions --release --locked`
and `cargo test -p vkdemosaic-core --test raw_dng --release --locked`.
Optionally audit an external camera directory against full decoded dimensions:

```sh
VKDEMOSAIC_RAW_DATASET=/path/to/raw-dataset \
  cargo test -p vkdemosaic-core --test raw_dimensions --release --locked -- --nocapture
```

The camera audit is opt-in and fails for missing data, decode errors or probe
mismatches. Camera inputs and benchmark EXRs remain outside Git. For throughput
checks, compare repeated identical Vulkan batches with `--max-inflight 1` and `8`
under the same numeric budget, algorithm, worker count and EXR settings. Require
an actual Vulkan adapter, compare lossless float EXR pixels, and record wall time,
peak RSS and the final reserved bytes/frame count; completion lines alone do not
establish overlap or GPU throughput.
`tests/benchmark_batch.py` automates three rotated-order repetitions of a retained
baseline at eight in flight, the candidate at one, and the candidate at eight.
It requires Linux `wait4`, native Python OpenEXR/numpy, explicit Vulkan execution
and identical pixels/processing metadata (float PIZ by default). Optional
`--compression dwaa --sample-type half` uses the normal CLI output settings.
It records executable hashes,
commands, stage timings, wall-time medians, peak RSS and reservations in its output
directory, which must be outside Git. Example:

```sh
python tests/benchmark_batch.py \
  --baseline /path/to/previous-vkdemosaic --candidate /path/to/new-vkdemosaic \
  --output-dir /path/to/benchmark-output \
  /path/to/raw1.cr3 /path/to/raw2.nef /path/to/raw3.arw /path/to/raw4.cr2
```

GPU tests alternate shapes, CFA patterns
and algorithms, verify allocation-free compatible reuse and explicit eviction,
and preserve constrained tile/CPU-fallback checks. MHC reuses compatible capacity
across shapes. The geometry test rejects the former 2048-pixel interior ceiling.
Profiling reports actual frame allocations/reuses and retained bytes.
