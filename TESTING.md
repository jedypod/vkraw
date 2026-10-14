# Testing vkdemosaic

Automated tests, reference fixtures and Python helpers are committed. They need
no camera footage or upstream checkout. Dependencies are pinned by `Cargo.lock`.
Run from the repository root with Rust 1.89 or newer.

## Local checks

Spatial highlight clipping tests cover all Bayer phases, noisy upper plateaus,
partial clipping, disagreeing greens, dark/flat/ramp fallback, defects, masked
borders, compression overshoots and higher supported plateaus. Pipeline tests
check that reconstruction sees the estimate before white balance while sensor
normalization metadata and the CFA remain unchanged:

```sh
cargo test -p vkdemosaic-core --release --locked --test highlight_clipping --test minrest_pipeline --test opposed_pipeline --test gainmatch_pipeline
```

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
RAYON_NUM_THREADS=8 cargo test --workspace --release --locked
cargo check -p vkdemosaic --no-default-features --locked
```

Default tests may skip unavailable GPU/native OpenEXR checks. A passing default
suite therefore does not prove hardware execution or external interoperability.
For CPU-only builds:

```sh
cargo test -p vkdemosaic-core -p vkdemosaic --no-default-features --locked
cargo build --release -p vkdemosaic --no-default-features --locked
```

## Required GPU and independent OpenEXR checks

Linux/Windows need a Vulkan driver. macOS requires a Vulkan loader and MoltenVK.
`VKDEMOSAIC_REQUIRE_VULKAN=1` makes unavailable adapters fail. GPU devices need
float32 shader arithmetic only. Tests cover every algorithm, Bayer phase,
small/odd dimensions, true borders, signed/HDR samples, flat and nearly singular
guides, lines, ramps, edges, checkerboards, retained scratch, admission, tiling,
allocation failure and CPU fallback.

Use the reference OpenEXR Python reader independently of the Rust codec:

```sh
python3 -m venv ../ai/tools/test-venv
../ai/tools/test-venv/bin/python -m pip install OpenEXR==3.5.2 numpy==2.5.3
export VKDEMOSAIC_OPENEXR_PYTHON="$(pwd)/../ai/tools/test-venv/bin/python"
RAYON_NUM_THREADS=8 VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test --workspace --release --locked -- --test-threads=1
```

The Python path can point to any environment containing those packages. An
invalid configured environment fails; it is not silently skipped. Native checks
cover DWAA/PIZ/ZIP/ZIPS decoding and Bayer half/float channel storage. GPU tests
must run with actual device access; sandbox visibility may differ from the host.
No remote Actions run is required for local development.

## Regression inventory

| Tests | Coverage |
| --- | --- |
| Core `dwi_reference`, `gdwi_reference`, `mlri_reference`, `residual_reference` | Independent interpolation references, signed data and exact photosites |
| Core `ari_reference`, `data/ari-linear.csv`, `reference/ari.py` | Extended Sensors 2017 ARI, adapted MATLAB/IPOL oracle, all Bayer phases, flat/near-flat/detail/HDR input; CPU maximum error 2e-5 |
| Core `art_reference`, `color_reference`, `color_processing` | ART C++ goldens, independent DNG matrix references, fused colour pixel equality and nonfinite rejection |
| Core `opposed_reference`, `opposed_pipeline` | Retained darktable C oracle, all Bayer phases, chrominance, borders/odd sizes, HDR/signed/threshold samples, deterministic workers, pre-transfer host/device stage order and scratch admission |
| Core `highlight::gainmatch` unit tests, `gainmatch_pipeline` | Pointwise Nuke-kernel parity on uniform colour for all Bayer phases, gain orders and per-channel clipping; bit-identical unmasked samples; clipped white to the lead gain; borders/small sizes; invalid inputs; pre-demosaic stage metadata and scratch admission |
| Core `metadata` | Source EXIF in RGB/Bayer EXRs, camera/output chromaticities and actual conversion matrix, distinct post-demosaic crop rectangles |
| Gamut unit test and CLI `davinci_wide_gamut_matches_custom_primaries_and_records_metadata` | Blackmagic's published DWG forward/inverse matrices, D65 neutral mapping, built-in/custom pixel equality and saved EXR chromaticities |
| Core `raw_dng`, `raw_dimensions`, raw unit tests | Linearization, black subtraction/deltas, normalization, CFA geometry, RAW dimension probes and orientation |
| Core `raw_export`, `openexr`, encoding unit tests | CFA bypass with oriented output and pattern metadata, white-level-scaled raw/normalized/white-balanced/gamut levels, independent half/float storage, codec recovery, crop/orientation, atomic writes and overflow rejection |
| Core `tiling`, scheduling/progress tests | Odd tile phase, finite halos, full/tiled pixel agreement, admission/cache eviction, exclusive decode resolution, automatic unknown-size admission under falling availability before decode/after waits and cache eviction, granted-allowance encoder/tiling plans, cancellation and completion reporting |
| Core `scheduling::planning` and `planned_processing_keeps_shared_scratch_cache_order_and_encoder_metadata` | Known/unknown frame plans, encoder caps/overlap budgets, changed dimensions/backend estimates, one-block versus resolved shared attribution, CFA scratch bypass, public estimate compatibility, overflow/admission failures, processing allowances, positive shared scratch, cache ordering on success/error/panic and saved encoder metadata |
| CLI tests and input-planning tests | Short switches, camera/none/gains/Kelvin white balance and tint, saved gain/temperature pixels, common RGB/Bayer ZIPS default and overrides, standalone algorithm guide, warning-and-continue failures, removed options, custom gamut forms, all crops, discovery/output trees, default skip, `-O`, deterministic overwrite collisions, `|`-separated statistics with total, `--cfa` levels 1-4 and Unix umask |
| Vulkan `parity` | All-algorithm float32 image tests, measured-sample bounds, GPU transfer and custom-curve fallback, large readback and worker-count determinism |
| Vulkan `paired_flat_guide_statistics`, `float32_ari_fine_lines` | Compensated covariance cancellation and neutral detail under host/device transfers |
| Vulkan library tests | Full/tiled GPU pixels, constrained admission, automatic fallback, retained buffer reuse/eviction, wide HDR and profiling |

The flat-guide arithmetic regression checks signed/HDR cancellation against
independent wider reference calculations. Fine-line image cases require maximum
CPU error below 1e-5 and RMS below 1e-6. Broad float32 scene/stress gates require
finite output, scaled RMS below 0.03, constant/near-flat scaled maximum below
0.003, and measured photosites within `1e-6 * max(1, abs(sample))`. Those broad
RMS gates alone do not establish fine-detail accuracy. CPU guided-filter statistics
retain wider reductions; GPU uses compensated float32.

Focused commands:

```sh
cargo test -p vkdemosaic-core --lib scheduling --release --locked
cargo test -p vkdemosaic-core --test metadata --test raw_export --release --locked
cargo test -p vkdemosaic --test cli --release --locked
VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --lib --release --locked paired_flat_guide_statistics
VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --test parity --release --locked float32_ari_fine_lines
```

Fixture/oracle source notices remain in the committed helpers and
[THIRD_PARTY.md](THIRD_PARTY.md). The synthetic DNG builder in `tests/support/dng.rs`
includes separate ActiveArea/default-crop geometry, nontrivial linearization and
black levels, colour calibration, orientation and EXIF fields.

Opposed highlight checks and fixture regeneration (the C compiler is needed
only to regenerate the committed fixture):

```sh
cargo test -p vkdemosaic-core --test opposed_reference --test opposed_pipeline --release --locked
cc -std=c99 -O2 -ffp-contract=off crates/core/tests/reference/darktable_opposed.c -lm -o ../ai/tmp/darktable-opposed-oracle
../ai/tmp/darktable-opposed-oracle > crates/core/tests/data/darktable-opposed.csv
```

The oracle preserves darktable's separate channel masks and FP32 sums, with
the documented mask safety corrections. Its fixture checks a `5e-6` relative
tolerance with an absolute floor of `5e-6`. Rust uses deterministic FP64 global
statistics. Neither fixture parity nor finite synthetic EXRs prove quality on
camera footage; real highlight quality remains scene dependent.

## Profiling and camera batches

```sh
cargo run --release --locked -p vkdemosaic-vulkan --example mhc_stages -- cpu /path/to/frame.DNG 5 32 srgb
cargo run --release --locked -p vkdemosaic-vulkan --example mhc_stages -- gpu /path/to/frame.DNG 5 32 srgb device
cargo run --release --locked -p vkdemosaic-vulkan --example benchmark -- ari /path/to/frame.DNG 5 --profile
```

Append `host` in `mhc_stages` to compare transfer placement. Calculation precision
is fixed. GPU timestamps distinguish forward transfer, stencil, inverse transfer
and readback. Mapping/wait includes GPU completion, so do not add it to GPU time.
The benchmark reports cold and warm runs, host intervals, stages and allocation
reuse. `--gpu-only` compares repeated GPU output against its cold result, measuring
determinism rather than CPU parity. `--dump /external/output.f32` retains planar
scene-linear RGB before colour processing. Unsupported timestamp fields are `None`.

`tests/benchmark_batch.py` compares repeated same-CLI baseline/candidate builds,
records adapter, wall time, stage totals, peak RSS/admitted frames, and compares
native-reader EXR pixels. Its default GPU algorithms are GDWI and ARI. Use builds
with this CLI for both sides; archived pre-simplification binaries require their
archived benchmark helper. Keep RAW footage, renders, reports and environments
outside Git. Run measurements sequentially. Admission reservations are not RSS
measurements; external decoder/driver/allocator overhead remains possible.

Validate feature/fix branches locally, then open a focused PR against `main`.
GitHub CI is manual-only to control runner costs. Pushes, merges and PRs do not
start it. When requested, it runs Linux/Windows/macOS formatting, Clippy, a native
release build with CPU/Vulkan support, CPU tests, independent OpenEXR checks,
and CPU-only compilation. Tests
use the optimized release profile and run serially. Hosted runners validate
builds and CPU behavior; required GPU tests above must run on actual hardware.
The software Vulkan runner reported failures in compensated arithmetic and
profiling checks, so software rendering is not used as a GPU quality gate.
Start it explicitly from Actions → Rust → Run workflow, or with
`gh workflow run ci.yml --ref main`. Only start a hosted run when the owner
requests it. Superseded manual runs are cancelled automatically. Merge after
owner authorization and passing local checks, then delete the merged branch.

The separate [release workflow](.github/workflows/release.yml) is the authorized
exception: version-tag pushes build and package native binaries, smoke-test their
version/help output, and publish assets after all platforms succeed. It does not
replace the CPU, independent-reader or actual-device GPU checks above. Run those
locally before tagging. See [RELEASING.md](RELEASING.md) for the release procedure.

Release validation/packaging regression tests need Python 3.12+, Git and Rust:

```sh
python3 -B -m unittest discover -s .github/scripts -p 'test_release.py' -v
```

## Minrest highlight reconstruction

```
cargo test -p vkdemosaic-core --test minrest --test minrest_pipeline
cargo test -p vkdemosaic
VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --test minrest -- --nocapture
```

`crates/core/tests/reference/minrest.txt` freezes accepted C++ CPU results
(eight steps, .0001 tolerance, **.02 edge floor**, no median) for synthetic Bayer fixtures. Tests
check float32 parity within 1e-4 normalized error, fixed measurements, negative samples, nonpositive MIN, no-donor
fallback, WB independence, channel clipping, configurable caps, placement before
host/device demosaic transfer, RGB bypass, metadata and admission. Actual Vulkan
tests check 0/1/8/20-step parity for all Bayer layouts without CPU fallback.
The default edge floor is .01; tests of frozen .02 references select it explicitly.
Internal tests check that windowed MIN and field assembly match full-frame evaluation
bit for bit, bound sparse disconnected graph hierarchies and exercise reservation
growth while other frames finish. CLI tests cover completion averages and failures.
Camera verification tools/captures and timing logs stay under `ai`, outside Git.

Regenerate the synthetic fixture when deliberately updating the accepted C++
reference, using the Nuke experiment root containing `build/libshared_green_test.so`:

```sh
python3 crates/core/tests/reference/generate_minrest.py /path/to/highlight-reconstruction
```

The generator requires NumPy; it writes only synthetic reference values.
