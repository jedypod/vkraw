# Testing vkraw

Run the commands from the repository root with Rust 1.95 or newer.
The repository includes reference data, synthetic inputs and Python test
helpers. The default tests require no camera footage or separate upstream
checkout. `Cargo.lock` pins the dependencies.

## Local checks

Hot/cold pixel tests cover every Bayer phase and border, quincunx neighbours,
green-supported detail, threshold validation, raw bypass, scheduler admission
and pre-highlight ordering. X-Trans tests cover every site, border and tile
phase, exact one-photosite lines in four directions at every phase, and parity
with the Python reference over five layouts
(`crates/core/tests/data/hot-pixels-xtrans.csv` from
`crates/core/tests/reference/generate_hot_pixels_xtrans.py`). The prepass always
runs on the CPU:

```sh
cargo test -p vkraw-core --release --locked --test hot_pixels
```

Spatial highlight clipping tests cover all Bayer phases, noisy upper plateaus,
partial clipping, disagreeing greens, dark/flat/ramp fallback, defects, masked
borders, compression overshoots and higher supported plateaus. Pipeline tests
check that reconstruction sees the estimate before white balance while sensor
normalization metadata and the CFA remain unchanged:

```sh
cargo test -p vkraw-core --release --locked --test highlight_clipping --test rhi_pipeline --test gainmatch_pipeline
```

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
RAYON_NUM_THREADS=8 cargo test --workspace --release --locked
cargo check -p vkraw --no-default-features --locked
```

By default, tests skip unavailable GPU and independent OpenEXR checks.
Use the required checks below to verify hardware execution and file
compatibility. For a CPU-only build, disable the default features.

```sh
cargo test -p vkraw-core -p vkraw --no-default-features --locked
cargo build --release -p vkraw --no-default-features --locked
```

## Required GPU and independent OpenEXR checks

Linux and Windows use Vulkan. macOS uses Metal by default. If you have
MoltenVK installed, `VKRAW_GPU_API=vulkan` selects it for comparison.
Metal does not report per-stage GPU timings.

Set `VKRAW_REQUIRE_VULKAN=1` to fail the tests if the GPU is unavailable.
The shaders require 32-bit floating-point arithmetic. The tests exercise
all algorithms and Bayer patterns, including small images, odd dimensions,
edges, signed values and high dynamic range. They also cover nearly flat
guide images, buffer reuse, memory limits, tiling and recovery from
allocation failures.

Use the reference OpenEXR Python reader independently of the Rust codec:

```sh
python3 -m venv ../ai/tools/test-venv
../ai/tools/test-venv/bin/python -m pip install OpenEXR==3.5.2 numpy==2.5.3
export VKRAW_OPENEXR_PYTHON="$(pwd)/../ai/tools/test-venv/bin/python"
RAYON_NUM_THREADS=8 VKRAW_REQUIRE_VULKAN=1 cargo test --workspace --release --locked -- --test-threads=1
```

The Python path can point to any environment containing those packages. An
invalid configured environment fails; it is not silently skipped. Native checks
cover DWAA/PIZ/ZIP/ZIPS decoding and Bayer half/float channel storage. GPU tests
must run with actual device access; sandbox visibility may differ from the host.
No remote Actions run is required for local development.

MLV clips: synthetic clips are written by `tests/support/mlv.rs` (no camera
data needed). To also decode the first and last frame of every clip in a folder
of real clips:

```sh
VKRAW_MLV_DATASET=/path/to/mlv/clips cargo test -p vkraw-core --release --locked --test mlv_source
```

ProRes RAW clips: synthetic clips are written by `tests/support/prores_raw.rs`
from proresraw_rs's frame generator through vkraw's own MOV writer (no camera
footage needed). To also decode the first and last frame of every clip in a
folder of real clips (one level of subfolders is searched):

```sh
VKRAW_PRORES_RAW_DATASET=/path/to/prores-raw/clips cargo test -p vkraw-core --release --locked --test prores_raw_source
```

The QuickTime reader belongs to proresraw_rs (`proresraw_rs::mov`), and its
sample-table, edit-list and display-matrix tests run in that crate; its footage
test reads the same folder from `PRORES_RAW_FOOTAGE`. vkraw checks that the
reader finds what vkraw's MOV writer writes.

Blackmagic RAW clips: braw_rs has no frame generator, so the tests use its
fixture frames (`BRAW_FIXTURES`, a directory of `<name>.frame` samples cut from
real clips, described by `braw_rs::fixtures`) written into movies by
`tests/support/braw.rs` through vkraw's own MOV writer, with each source
clip's metadata added. Every `braw_source` test skips, saying so, without the
variable:

```sh
BRAW_FIXTURES=/path/to/braw_rs/fixtures cargo test -p vkraw-core --locked --test braw_source
```

`VKRAW_BRAW_DATASET` names a tree of real clips (every `.braw` below it, links
followed; run in release, about four minutes for 147 clips). `dataset_clips_decode`
opens every clip and decodes its first and last frames, or checks that a clip
braw_rs cannot read, or whose camera it has no parameters for, fails to open
saying so. `dataset_wide_gamut_matches_braw_rs` develops one frame of each
camera and codec layout with its as-shot white balance into Blackmagic Wide
Gamut, highlight reconstruction off, and compares it with braw_rs's white
balance, conversion and linear encode of the same reconstruction, scaled to
vkraw's range. The bound is 1e-6 where the frame's temperature lies between
the camera's two calibration illuminants (measured at most 4.5e-7) and a
looser 1e-3 outside them, where braw_rs extrapolates the matrix blend and vkraw
holds the nearer illuminant's matrices (measured 4.7e-4 on an EVA1 clip at
5600 K against its 5500 K calibration):

```sh
VKRAW_BRAW_DATASET=/path/to/braw/clips cargo test -p vkraw-core --release --locked --test braw_source dataset
```

The Blackmagic RAW GPU decode is checked in the Vulkan crate (skipped without
an adapter, or without `BRAW_FIXTURES`): every fixture frame reconstructs on
the GPU bit for bit as on the host, lattice frames also in forced short bands,
along with a cut sample, the memory limit's band halving and decline, and a
refused frame that leaves the GPU usable. With `VKRAW_BRAW_DATASET` the first
frame of one clip per camera and codec layout must decode through the source to
the same `RgbFrame` on the Vulkan and CPU backends:

```sh
VKRAW_REQUIRE_VULKAN=1 BRAW_FIXTURES=/path/to/braw_rs/fixtures \
VKRAW_BRAW_DATASET=/path/to/braw/clips cargo test -p vkraw-vulkan --release --locked --lib braw::
```

## Regression inventory

| Tests | Coverage |
| --- | --- |
| Core `dmod_reference`, `data/dmod-linear.csv`, `reference/generate_dmod.py`, `postfilter` unit tests, Vulkan `dmod` | DMOD against its float64 Python reference (diag on/off and the default post-filter; maximum error 7e-7), post-filter taps and Bayer-grid zero, CPU/GPU parity for every setting, tiled and half output |
| Core `dwi_reference`, `gdwi_reference`, `mlri_reference`, `residual_reference` (which also holds MHC against `data/mhc-linear.csv` and affine colour ramps) | Independent interpolation references, signed data and exact photosites |
| Core `color_reference`, `color_processing` | Independent DNG matrix references, fused colour pixel equality and nonfinite rejection |
| Core `highlight::gainmatch` unit tests, `gainmatch_pipeline` | Pointwise Nuke-kernel parity on uniform colour for all Bayer phases and all 36 X-Trans tile phases (frame-edge windows lacking a colour stay bit-identical), an X-Trans develop to the lead gain, gain orders and per-channel clipping; bit-identical unmasked samples; clipped white to the lead gain; borders/small sizes; invalid inputs; pre-demosaic stage metadata and scratch admission |
| Core `log_curves`, `data/log-curves.csv`, `reference/generate_log_curves.py`, `color::curve` and `color::colorspace` unit tests | Every output log curve against mucolor within 1e-12 relative, vendor mid-grey codes, continuity at segment breaks (N-Log's specified 1.27e-4 gap allowed), monotonicity, the 65537-entry f32 curve table within 3e-5 (2e-4 across N-Log's gap) and its NaN/infinity handling, colorspace registry resolution and new gamut primaries against mucolor |
| Core `color::cube` unit tests | `.cube` parsing (comments, TITLE, DOMAIN_MIN/MAX), affine LUTs exact, tetrahedral interpolation against the axis walk in every tetrahedron, domain clamping, rejected 1D tables, unknown keywords and malformed or nonfinite entries with line context, GPU-upload accessors |
| Core `prores::mov` unit tests | Streaming QuickTime writer: atom layout, frames written out of order listed in frame order (stts/stsz/co64 point at each frame's bytes), timescale and duration, colr nclc tags, duplicate/out-of-range/missing frames, no file published on error, no-clobber versus overwrite; `ffprobe` (skipped when not installed) reads fourcc, size, rational rate, frame count, colour tags and per-frame pts/size |
| Core `prores::encode` unit tests | Developed RGB to ProRes through the curve table, optional cube and BT.709 video-range YCbCr, decoded back with oxideav-prores: grey codes for 4:2:2 HQ and 4:4:4 XQ, a cropped odd-width ramp from f32 and half input, 4:2:2 chroma width, cube on log codes, black frames for every profile, profile names/fourccs, invalid crops |
| Core `prores_movie` | One sequence to one movie through the shared scheduler with frames completing out of order: a numbering gap and an undecodable member become black frames (reported failures, batch still published), nothing left beside the movie, no movie when no frame develops; `ffprobe`/`ffmpeg` (skipped when not installed) check codec, fourcc, rate, frame count and black versus image luma |
| Core `jpeg` unit tests, `jpeg_output` | Developed RGB to 8-bit codes through the curve table (crop, clipping, NaN as 0), decoded back with jpeg-decoder (not zune-jpeg, which misreads optimized-table baseline files): within 3 codes at quality 100, and every subsampling, scan and Huffman-table variant decodes to the same pixels within its bound; strips coded in parallel splice into the exact bytes of one encoder with their restart interval and decode to the serial file's pixels, for every subsampling and odd sizes, and the 16-bit interval caps strip height; the JFIF density declares the pixel aspect ratio; a DNG batch writes one file per frame with failures reported, no temporary files left and existing files kept |
| Core `framing` unit tests, `framing_output` | Crop aspect on the displayed shape (anamorphic and offset crops), sizes from a scale or a long edge, square-pixel stretch; filter weights normalised and Blackman-Harris equal to `oiiotool --resize:filter=blackman-harris` at 1e-6, enlarging and shrinking; a resample reads only its crop; EXR, JPEG and ProRes outputs at the framed size, with EXR metadata, square pixels recording 1:1 and a JPEG crop copying rows |
| App `framing_reaches_every_format_and_never_redevelops`, CLI `resize_is_a_scale_up_to_four_and_a_long_edge_above`, GUI `the_viewer_reports_the_output_size_after_crop_and_resize` | Framing settings in every format, export key only, ignored by CFA export, validated per field; `--resize` scale versus long edge and the flags' checks; the info bar's output size without a new develop |
| App `settings` `jpeg_is_display_referred_and_validated_against_its_own_fields`, `format_decides_which_output_fields_apply` and persist migration tests, coordinator `jpeg_exports_one_file_per_frame_named_like_exr_frames`, CLI `a_clip_converts_every_frame_to_numbered_jpegs` and `movie_options_are_rejected_where_they_do_not_apply`, GUI `a_dropped_cube_keeps_jpeg_output_as_it_is` | JPEG through the app: shared colorspace and LUT (moved from saved `prores` settings on load), the format's extension on every output name, per-field validation, which settings apply under each format, and the CLI flags' checks |
| App `settings` ProRes/persist tests, `movie` planning, coordinator `prores_exports_one_movie_per_sequence_and_skips_other_frames`, CLI `prores_makes_one_movie_per_sequence_through_a_lut` and `movie_options_are_rejected_where_they_do_not_apply` | ProRes settings resolve (colorspace gamut replaces the output gamut, only the colorspace changes the processing key, LUT and tags change the export key, issues per field, CFA export stays EXR), presets round-trip and old presets export EXR, one movie per sequence named by its prefix (or folder), standalone frames skipped with a note, existing movies kept or replaced, shared movie names rejected, black-frame notes, CLI rate ratios, LUT colour tags via `ffprobe`, inactive movie options rejected |
| App `display::a_lut_replaces_the_tonescale_and_keeps_an_adjustable_gamma`, GUI `presented_lut_values_follow_the_lut_formula` (required-device Vulkan) | The viewer LUT contract (channel select, exposure, curve table, tetrahedral LUT, clamp, adjustable gamma; gamma set to 1 on load and restored on clear; old sessions) and the shader against it within one 8-bit code on Unorm and sRGB targets, over a domain wider than [0, 1], HDR and negative samples, with the NaN marker |
| Core `mlv_source`, `scheduling::frames_decode_concurrently` | MLV through the public decoding interface: frame geometry from the VIDF crop position (active area, crop and CFA phase), normalized and raw-code levels, camera/WBAL/matrix metadata and `mlv/*` keys, shot info, stored bytes, out-of-range frames, clips named as stills, chunk companions, the clip cache reopening a changed file, a full batch; real clips with `VKRAW_MLV_DATASET`; several frames decoding at once |
| Core `prores_raw_source`, `source::prores_raw` unit tests and the MOV writer's reader round trip | ProRes RAW through the public decoding interface on synthetic clips: decoded frames equal to the crate's linearized sensels, normalized and raw-code levels, every Bayer pattern, the recommended crop as camera crop, the inverted header matrix as a D65 colour matrix and the header white balance as as-shot gains, the track's display matrix turning frames and crop (and ignored on request), `prores-raw/*` keys, invalid tiles reported as frame warnings, out-of-range frames, other movies (`apch`) unsupported and named, the clip cache reopening a changed file, several frames decoding at once, a full batch; each decoder downscale level equal to the crate's reduced samples with the crop divided, MLV clips giving their mosaic whatever is asked, downscaled RGB developed and batched with its `demosaic` and `decoder-downscale` metadata; proresraw_rs's QuickTime reader on movies the MOV writer writes, vendor makes; real clips with `VKRAW_PRORES_RAW_DATASET` (decode) |
| Vulkan `half_output_packs_every_orientation_as_the_host_turns_the_planes`, `unfused_colour_matches_the_host_exactly` (required-device Vulkan) | The RGB develop tail the GPU-resident decode route will use: the half pack in every orientation equals the CPU's turn and rounding; the unfused colour stages equal the CPU's samples exactly (the fused ones do not on the RTX 3060) |
| Core `braw_source` `deferral_needs_a_willing_backend_and_no_host_stage`, `deferred_frames_*`, `batches_hand_deferred_frames_to_the_develop`; Vulkan `braw` `deferred_develops_match_the_host_develop`, `a_deferred_develop_beyond_the_memory_limit_is_declined` and `tests/deferred.rs` (required-device Vulkan, `BRAW_FIXTURES`) | Deferred clip frames: only a willing backend with no host stage on the RGB (not with RHI, axial CA, a CFA export) defers; a deferred Blackmagic RAW frame carries the decoded frame's geometry and metadata, levels never defer; a declined frame develops exactly as the host develops it, a taken one gets the host metadata but for the backend and "(GPU)" with incomplete tiles warned about; batches hand deferred frames to the develop, and not with RHI. On the adapter: every fixture frame decoded and developed in one submission equals the host's decode, normalization and colour within 1e-6 relative (half within one binary16 step) in three orientations; a develop beyond the GPU memory limit is declined; end to end on the Vulkan and auto backends equal to the CPU develop, metadata included, at full size and every decoder downscale level; deferred level frames carry the host level frame's size, metadata, clips and crop |
| Vulkan `tests/prores_raw.rs` (required-device Vulkan) | ProRes RAW mosaics decoded on the GPU: through `source::decode_on` on the Vulkan and auto backends, equal to the host decode sample for sample with the same pattern, geometry, levels and metadata, in all eight orientations and four Bayer patterns, with and without invalid tiles, and parked; such a frame develops bit for bit as the host-decoded one (defaults, active-area crop, hot pixel repair; f32 and half), the demosaic claiming the parked copy except after hot pixel repair; deferred decoder downscale levels (`deferred_levels_develop_as_on_the_cpu`) equal the CPU decode and develop bit for bit, with its geometry and metadata, at every level in four orientations, f32 and half |
| Core `braw_source`, `source::braw` unit tests, `source::read_at` | Blackmagic RAW through the public decoding interface on fixture frames in vkraw-written movies: braw_rs reads those movies back (track, frame order, timescale, typed metadata); every request yields RGB of the crop equal to braw_rs's reconstruction, normalized and as raw codes, on a luma-guided and a colour-ratio fixture; the probe's size; `braw/*` keys and shot information; a clip without a crop delivering the coded picture with a warning; unknown cameras and mixed codec layouts refused with their reasons; the clip cache reopening a changed file; concurrent frames; blown highlights at exactly the reported clip level and no level on a lattice sensor; colour tags and as-shot gains from braw_rs's calibration, a develop, a CFA export written as RGB with its warning and a two-frame batch; decoder downscale levels per codec layout (1/2, 1/4, 1/8 classic; 1/2, 1/4 banded and four-colour; 2/3, 1/3, 1/6 large-block), a missing level giving the smallest, probed sizes and the coarsest level equal to braw_rs's scaled decode; the anamorphic squeeze as the recorded pixel aspect ratio, with no warning. Unit tests: frame rates, shutter (fraction and angle), f-number (not T-stops) and focal length parsing, illuminant codes, forward matrices of all 168 braw_rs calibrations mapping a neutral to D50 and giving braw_rs's Blackmagic Wide Gamut matrix to 2e-5, the analog balance of cameras that record balanced data, the baseline exposure against braw_rs's pipeline, positional reads. Real clips with `VKRAW_BRAW_DATASET` (decode or a named refusal; Wide Gamut against braw_rs) |
| Core `full_size_frames_ask_the_backend`, `gpu_incomplete_tiles_are_warned_about`, Vulkan `braw` unit tests (required-device Vulkan, `BRAW_FIXTURES`, `VKRAW_BRAW_DATASET`) | Blackmagic RAW decode on the GPU: full-size frames go to the backend with the frame's parameters and the clip's crop and come out as the CPU's, marked "(GPU)"; declines and reduced decodes take the host path; every fixture frame and one dataset clip per camera and codec layout bit for bit against the host, short bands, the memory limit's halving and decline, a cut sample's incomplete tiles, a refused frame that keeps the GPU |
| Core `source` and `raw` unit tests, `rgb_source`, planning `decoder_downscaled_clips_are_planned_as_the_rgb_they_deliver`, app `settings`/`stages`/`clip_solves`/`persist` tests, CLI `decoder_downscale_reaches_the_develop_options` | Decode requests (`DecodeRequest::for_options` with and without CFA export), what each clip layout yields at each decoder downscale level (a missing level gives the smallest; a ProRes RAW clip without levels gives its mosaic), decoder clip levels used instead of the RGB estimate, lateral CA corrected on RGB sources and presolved from a downscaled clip's first frame, the post-demosaic correction centred on the sensor, no replan after a downscaled decode, the `decoder-downscale` setting's keys, stage, greyed settings, presets (old `decoder-demosaic` values migrated) and command line |
| App `sequence`, `sequence_name`, discovery/import clip tests, `persist` project files, `movie` clip plan, CLI `a_clip_converts_every_frame_to_numbered_exrs` and `sequence_names_and_clip_movies_follow_their_settings` | Clips as one sequence numbered by index, chunk files skipped or rejected, session frame indices and older sessions, template parsing/validation/rendering, placement (a clip's file, a file sequence's folder), start frames and selections named as their whole sequence, flatten-sequence presets migrated, clip movies at the clip's place and rate |
| Core `metadata` | Source EXIF in RGB/Bayer EXRs, camera/output chromaticities and actual conversion matrix, distinct post-demosaic crop rectangles |
| Core `pixel_aspect`, `image` and `encoding` unit tests, `braw_source::anamorphic_clips_declare_their_squeeze_in_the_exr` (`BRAW_FIXTURES`), `mlv_source::the_sensor_readout_is_the_pixel_aspect_ratio`, `source::braw` unit tests, `openexr` (`VKRAW_OPENEXR_PYTHON`), app `settings`/`persist`/`view` tests, CLI `pixel_aspect_is_auto_or_a_custom_ratio` and `pixel_aspect_reaches_the_exr_header`, GUI `render::tests::layout_stretches_tiles_across_by_the_pixel_aspect` and `the_viewer_stretches_by_the_pixel_aspect_ratio_and_reports_it` | Pixel aspect ratio: Auto takes the recorded ratio (1 without one) and Custom overrides it, quarter turns (EXIF 5-8) take the reciprocal in all eight orientations; DNG DefaultScale ratios (and an invalid tag ignored), Blackmagic RAW squeeze strings (`2x`, `1.33x`, `1.6X`, `2:1`, rejected forms), MLV RAWC readouts (1x3 gives 1/3); `pixelAspectRatio` written by the writer and the batch and read back with exrs and native OpenEXR, nonpositive ratios rejected, the stored size unchanged, `pixel-aspect`/`pixel-aspect-mode`/`source-pixel-aspect` metadata, the 2x cc6k_c116 fixture exported at 2; settings resolution, export key only (for EXR and ProRes), ProRes `pasp` spacing (core `prores::movie` and `prores::mov` tests, ffprobe's `sample_aspect_ratio`), validation, preset and session round trips and older presets as Auto; `--pixel-aspect` parsing; the viewer's stretched layout and level choice, inspector mapping to stored pixels, fit on the stretched width, the info bar's `PAR` for EXR and ProRes output alike, live custom changes without a develop |
| Core `color::exposure` unit tests, `clip_exposure` integration tests, `raw` (DNG BaselineExposure), `braw_source` and `prores_raw_source` (recorded exposure), app `clip_exposure`, `settings`, `stages`, `live_color` and `persist` tests, CLI `exposure_is_metadata_off_or_stops` and `exposure_scales_the_developed_output_and_is_recorded`, GUI `the_clip_exposure_row_follows_the_viewed_clip_and_its_drag_and_reset` | Clip exposure: sources report the exposure they record (ProRes RAW gain 8 is +3, the BRAW value equals its recorded entry, DNG tag rules); a scalar scaled into the output matrix equals the gain after it from -6 to +6 stops; Bayer and RGB sources scale by the exposure and record `clip-exposure-ev`/`clip-exposure-source`; CFA exports are unchanged; a per-clip override reaches only its clip's frames; settings resolve, validate and record only for developed output, classify in the develop stage and live colour, round-trip in presets and sessions (older files use the metadata); the live correction between exposures and for a clip with its own; the viewed clip's row, Shift+E drag clamped to the range, Reset and the CFA case |
| Gamut unit test and CLI `davinci_wide_gamut_matches_custom_primaries_and_records_metadata` | Blackmagic's published DWG forward/inverse matrices, D65 neutral mapping, built-in/custom pixel equality and saved EXR chromaticities |
| Core `raw_dng`, `raw_dimensions`, raw unit tests | Exact DNG `LinearizationTable` lookup (zero bias on unit-step regions), black subtraction/deltas, normalization, CFA geometry, RAW dimension probes, orientation applied at normalize for every EXIF value and `--ignore-orientation` |
| Core `dng::quantize` unit tests, `dng_recompress` integration tests, App `sidecars`, `settings`/`persist`/`coordinator` DNG tests, CLI `recompress_subcommand_writes_dngs_with_baseline_exposure_and_sidecars`, GUI `dng_format_keeps_developed_preview_and_clip_exposure_live_while_disabling_process_controls` | `XLog Lin Ext` 3-zone LUT construction (exact 1:1 shadow band, zero duplicate codes, monotonicity, super-white handling), LJ92 / lossless JXL / lossy JXL / uncompressed DNG round-trips (set `RAWLER_LIBJXL` if `libjxl` uses a non-default soname such as `libjxl.so.0.13`), `OpcodeList1` application and stripping, `BaselineExposure` updates, MLV and ProRes RAW clip transcoding to DNG, positive-allowlist sidecar planning/copying, root CLI `--format dng` rejection, and GUI `Format::Dng` preview/exposure continuity |
| Core `dmodx_reference` (float64 fixture from `tests/reference/generate_dmodx.py`, flat colour, measured samples, shift invariance) and the X-Trans case of `orientation` | X-Trans DMOD parity within 2e-6 over five layouts (the reference's `dmodx:fdc=0`); crops exact away from their borders; exact flip/rotation equivariance within 1e-5 |
| Vulkan `dmodx` | X-Trans DMOD CPU/GPU parity within 2e-5 relative after the inverse transfer (measured samples within 4e-6), five phases of the Fujifilm layout, 6x6 to 137x133 frames, linear and log transfers, device tiles against the whole frame within 1e-6, fused half output |
| Core `xtrans_selection`, X-Trans `raw_dng` and raw unit tests, Vulkan `xtrans_mosaics_run_on_the_xtrans_kernel_or_the_host` | 6x6 X-Trans patterns from rawler and a synthetic DNG, joint black/CFA statistics, per-frame substitution of X-Trans DMOD with the configured post-filter and of highlights, with metadata; Bayer-only errors (an X-Trans algorithm on a Bayer frame, `--cfa-layout`), X-Trans hot-pixel repair and its metadata, X-Trans CFA export, scheduler planning, the device kernel's CFA kind, host fallback |
| Core `orientation` | Rotate-first versus rotate-after development for all eight orientations, every algorithm and crop (exact geometry and metadata; orientation 1 bit-identical; scene-linear tolerance otherwise), CFA exports and conformed layouts |
| Core `raw_export`, `openexr`, encoding unit tests | CFA bypass with oriented output and pattern metadata, `--cfa-layout` trims for every layout, `--cfa-clip-normalize` divisor with and without white balance, white-level-scaled raw/normalized/white-balanced/gamut levels, independent half/float storage, codec recovery, crop/orientation, atomic writes and overflow rejection |
| Core `tiling`, scheduling/progress tests | Odd tile phase, finite halos, full/tiled pixel agreement, admission/cache eviction, exclusive decode resolution, automatic unknown-size admission under falling availability before decode/after waits and cache eviction, granted-allowance encoder/tiling plans, cancellation and completion reporting |
| Core `scheduling::planning` and `planned_processing_keeps_shared_scratch_cache_order_and_encoder_metadata` | Known/unknown frame plans, encoder caps/overlap budgets, changed dimensions/backend estimates, one-block versus resolved shared attribution, CFA scratch bypass, public estimate compatibility, overflow/admission failures, processing allowances, positive shared scratch, cache ordering on success/error/panic and saved encoder metadata |
| CLI tests and input-planning tests | Short switches, camera/none/gains/Kelvin white balance and tint, saved gain/temperature pixels, common RGB/Bayer ZIPS default and overrides, standalone algorithm guide, warning-and-continue failures, removed options, custom gamut forms, all crops, discovery/output trees, default skip, `-O`, deterministic overwrite collisions, `|`-separated statistics with total, `--cfa` levels 1-4, `--cfa-layout` and `--cfa-clip-normalize` parsing and Unix umask |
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
cargo test -p vkraw-core --lib scheduling --release --locked
cargo test -p vkraw-core --test metadata --test raw_export --release --locked
cargo test -p vkraw --test cli --release --locked
VKRAW_REQUIRE_VULKAN=1 cargo test -p vkraw-vulkan --lib --release --locked paired_flat_guide_statistics
```

Fixture/oracle source notices remain in the committed helpers and
[THIRD_PARTY.md](THIRD_PARTY.md). The synthetic DNG builder in `tests/support/dng.rs`
includes separate ActiveArea/default-crop geometry, nontrivial linearization and
black levels, colour calibration, orientation and EXIF fields.

## Profiling and camera batches

```sh
cargo run --release --locked -p vkraw-vulkan --example benchmark -- ri /path/to/frame.DNG 5 --profile
```

The benchmark reports the first run separately from later runs, along
with CPU and GPU timings and buffer reuse. Time spent waiting for a
mapped buffer includes GPU execution. Adding the two times would count
some work twice.

Use `--gpu-only` to compare repeated GPU results with the first run.
This checks repeatability. To inspect the scene-linear RGB planes before
colour processing, use `--dump /external/output.f32`. Unsupported timing
fields appear as `None`.

Run `tests/benchmark_batch.py` to compare two builds with the same command-line
interface. For older binaries, use the matching version of the benchmark
script. The default GPU algorithms are GDWI and RI. Run the builds one at a
time and keep footage, renders, reports and test environments outside Git.

The script compares EXR pixels using an independent reader. It reports the
GPU, elapsed time, time per stage, peak resident memory and peak number of
active frames. Resident memory can exceed the scheduler’s reservation because
the decoder, driver and system allocator also use memory.

## Continuous integration

Validate changes locally before merging with approval. The Rust workflow
runs only on request. With the owner’s authorization, select
**Actions → Rust → Run workflow** or run `gh workflow run ci.yml --ref main`.
Starting a new run cancels superseded runs.

The hosted checks cover formatting, Clippy, native release builds, CPU
tests, independent OpenEXR checks and CPU-only builds on Linux, Windows
and macOS. Tests run serially in the release profile. Run the required
GPU checks on physical hardware. Software Vulkan has produced failures
in the compensated arithmetic and profiling tests.

The separate [release workflow](.github/workflows/release.yml) is the authorized
exception: version-tag pushes build and package native binaries, smoke-test their
version/help output, and publish assets after all platforms succeed. It does not
replace the CPU, independent-reader or actual-device GPU checks above. Run those
locally before tagging. See [RELEASING.md](RELEASING.md) for the release procedure.

Release validation/packaging regression tests need Python 3.12+, Git and Rust:

```sh
python3 -B -m unittest discover -s .github/scripts -p 'test_release.py' -v
```

## RHI highlight reconstruction

```
cargo test -p vkraw-core --test rhi --test rhi_pipeline --test rhi_memory
cargo test -p vkraw-core --lib -- rhi laplacian
cargo test -p vkraw
VKRAW_REQUIRE_VULKAN=1 cargo test -p vkraw-vulkan --test rhi -- --nocapture
```

Tests check fixed measurements, negative samples, nonpositive MIN, no-donor
fallback, rejected donors, the threshold, WB independence, channel clipping,
configurable caps, exact small-region solves against a converged iterative
solve, placement before
host/device demosaic transfer, RGB bypass, metadata and admission. Actual Vulkan
tests check 0/1/8/20-step parity for all Bayer layouts without CPU fallback.
Internal tests check that windowed MIN and field assembly match full-frame evaluation
bit for bit, bound sparse disconnected graph hierarchies and exercise reservation
growth while other frames finish. CLI tests cover completion averages and failures.
Camera verification tools/captures and timing logs stay under `ai`, outside Git.

X-Trans: the layout tables are checked at all 36 tile phases of all eight
orientations (injective lattice coordinates, every same-colour neighbour within
the graph radius in the slot of its distinct king step, symmetric relation,
unique compact columns) and malformed layouts are refused. Repairs run at every
tile phase on odd and even sizes with lights on every border and on frames
smaller than the notch's reach; measured samples stay bit-identical, repairs
never lower a sample, and exact regions agree with a converged solve. Windowed
X-Trans fields match full-frame assembly bit for bit and are symmetric. The
directional Laplacian solves a king-lattice ramp and keeps coarse edges king
moves, and with random conductances its coarse matrices are exactly symmetric.
The tile notch removes a small tile pattern, keeps texture larger than its
0.01-stop clamp, ignores zero MIN and equals a whole-frame notch where MIN is
read; the saturation ceiling finds a plateau below the reference despite a hot
pixel or a sparse tail above it, never exceeds the reference and stays at it
for spread, sparse or minority clusters. An X-Trans
develop records `linear-xtrans` and `highlight-saturation`, and a test-only
Bayer-only method keeps the X-Trans substitution path covered. Actual Vulkan
tests compare directional X-Trans solves with the CPU at five tile phases.

`rhi_memory` measures the heap peak of each restore with a counting global
allocator (`peak_alloc`) and asserts it stays below the admission bound for
Bayer and X-Trans fixtures. It runs on one worker thread, so the per-worker
exact-solve allowance cannot hide under-counting. To check real frames as well:

```sh
VKRAW_RHI_MEMORY_RAWS=a.RAF:b.CR2 cargo test --release -p vkraw-core --test rhi_memory -- --nocapture
```

## GUI and application services

The desktop application and command line share `vkraw-app`. It manages
settings, file discovery, output paths, the queue, projects and presets.
It also coordinates exports and previews. These tests use synthetic DNGs.

```sh
cargo test -p vkraw-app --release --locked
cargo test -p vkraw --release --locked --test gui_parity
cargo test -p vkraw-core --release --locked --test shared_resources
```

The tests cover five areas.

- **Settings** tests check defaults, inactive controls, validation errors,
  serialization and the registration of a test algorithm in `tests/extensibility.rs`.
- **Import** tests cover overlapping folders, symbolic link cycles, unreadable
  folders, wildcards, non-UTF-8 filenames and cancellation during large scans.
- **Queue** tests check item identity, moving items between folders, removal,
  undo and filtering. Sequence tests cover padding, separators, gaps,
  duplicates and grouping after queue edits.
- **Export** tests check for path collisions before any files are written.
  They also check that active batches retain their original settings,
  single-frame exports work and skipped and cancelled frames are counted.
- **Preview and project** tests reject stale results, check exposure and
  display calculations, and compare preview pixels with a 32-bit floating-point
  EXR. They verify that projects and presets preserve paths and that desktop
  and command-line exports agree on EXR pixels and metadata.

Core tests check that previews and exports take turns, share memory safely
and account for retained buffers when settings change.

`raw::dng_probe::tests` checks DNG sensor-IFD selection against rawler and
uses a guarded seekable reader to reject full-file/pixel-payload reads during
metadata probing. Malformed and non-DNG TIFF data retain decoder fallback.

The GUI tests run the real application headlessly (egui_kittest) on a wgpu
device and read back the image shader's output:

```sh
VKRAW_REQUIRE_VULKAN=1 cargo test -p vkraw-gui --locked
cargo test --release -p vkraw-gui --locked -- --ignored --nocapture   # 10,000-frame queue timing
```

`render::tests` sends known values through the viewer, including negative
values, 0.001, 0.18, HDR values and NaN. It checks `Rgba8Unorm`, `Bgra8Unorm`
and sRGB targets at gamma values of 0.2, 1, 2.2 and 4. At several exposures,
it compares the framebuffer with the [display formula](docs/src/usage/gui.md#viewer-and-display-controls)
with the tone curve on and off. It also checks channel isolation and
downsampling in linear light.

`ui_tests` exercises import, viewer selection, changing algorithms,
rendering collapsed rows, skipping existing outputs, undoing removal and
entering invalid values. Adjusting display exposure, tone curve or gamma
must leave the processing queue unchanged.

Sequence tests scrub across gaps, toggle grouping without losing selection
and check exported filenames. Viewer tests check that the previous frame
remains visible while a new frame loads or fails. They also cover zoom and
pan across resolution changes, stepping one or ten frames with the slider
focused, and correct display of non-square pixels.

Snapshot tests cover saved settings and image data, keyboard repeat and
focus changes, navigation, the **Process Settings** button and GPU readback.
A 20-tile checkerboard verifies the first comparison frame both with a warm
cache and after eviction. Ordinary previews can still load progressively.

A glyph test checks that every
interface symbol exists in egui's bundled fonts. Without a GPU adapter these
tests skip unless `VKRAW_REQUIRE_VULKAN=1`. Native drag-and-drop, dialogs,
multi-monitor/DPI behaviour and non-Linux platforms need manual checks.
On each supported desktop, drop a folder, preview a frame, move the viewer
between monitors, then save and reopen a [project](docs/src/usage/projects.md).
Verify the queue, trim points and output destination survive the round trip.

## Manual checks for the documentation

Build the book with mdBook, mdbook-mermaid and mdbook-katex installed.
The link check runs on the generated HTML so heading fragments and assets
are checked as readers see them.

```sh
mdbook build docs
python3 .github/scripts/check_book.py docs/book
cargo test --locked -p vkraw-core --test descriptor_docs
cargo test --locked -p vkraw --test cli
```
