# RAW pipeline overlap validation

This report records an earlier configuration whose default RGB highlight
method has since been removed. Current highlight methods run on Bayer data, with
a separate timer; see [HIGHLIGHTS.md](HIGHLIGHTS.md).


Historical measurements from before the CLI and algorithm simplification.
The ARI timings below refer to the retired 2015 implementation. Current `ari`
uses the extended Sensors 2017 algorithm, so these timings do not describe it.

Measured on 2026-10-08 using the actual NVIDIA GeForce RTX 3060, 32 CPU workers,
FP32 Vulkan demosaicing, signed sRGB transfer, as-shot white balance, the
then-default RGB highlight method and EGamut 2. These are whole-process batch times, including initialization,
decode, demosaic/readback, color, compression and publication. GPU kernel timing
was not measured. The interactive workstation was not claimed to be idle.

The previous executable reserved the entire 16 GiB budget exclusively for each
CR3/CR2/NEF/ARW frame, even after decoding revealed its dimensions. Metadata probes
now allow those frames to queue within their actual estimates. Other unknown
layouts retain exclusive decode admission, then shrink their lease before
processing. The GPU still processes one frame at a time with a shared workspace;
decode and EXR output overlap it.

## Normal half/DWAA output

Eight inputs, two of each format: `bird-branch.cr3`, `hummingbird2.cr3`,
`bridge-morning.arw`, `swan-wide.arw`, `moire-portraight-2.nef`,
`moire-portraight-3.nef`, `morning-wire-city-vista.cr2` and `macbeth-balcony.cr2`.
The CLI naturally sorts the identical input list for each run. Three process
repetitions rotate the order of the baseline and both candidate variants.

| GDWI variant | Median batch time | Peak admitted frames | Peak reserved MiB |
| --- | ---: | ---: | ---: |
| Previous, admission cap 8 | 8.644 s | 1 | 16384.0 |
| New, admission cap 1 | 8.604 s | 1 | 2491.4 |
| New, admission cap 8 | 6.699 s | 8 | 11106.4 |

The new overlapping batch reduced median wall time by **22.5%** versus the
previous executable. Maximum observed process RSS across the three repetitions
was 1923.4 MiB for the overlapping batch, versus 1299.3 MiB for the previous
executable. All 16 native OpenEXR comparisons (eight frames for each candidate
variant) have exactly matching decoded half pixels, zero nonfinite values and
matching algorithm/backend/gamut/transfer metadata. DWAA level is 45.
This is a measured eight-frame batch, not a guarantee for other cameras or loads.

## Lossless float/PIZ output

Four inputs, one of each format: `bird-branch.cr3`, `bridge-morning.arw`,
`moire-portraight-2.nef` and `morning-wire-city-vista.cr2`. Each variant runs three
times with rotated ordering and the same 16 GiB cap.

| Algorithm | Previous, admission cap 8 | New, admission cap 1 | New, admission cap 8 | Wall-time reduction vs previous |
| --- | ---: | ---: | ---: | ---: |
| GDWI | 7.508 s | 6.902 s | 4.597 s | 38.8% |
| ARI | 28.875 s | 28.588 s | 25.923 s | 10.2% |

Both algorithms reach four admitted frames with the new eight-frame setting;
both single-frame controls and the previous executable remain at one. New peak
reservations are 5821.5 MiB for GDWI and 10467.2 MiB for ARI. Maximum observed
process RSS across the three repetitions is 1728.8 MiB and 1659.8 MiB respectively.
Reservations cover planned host, codec and shared device storage and are not RSS.
More queueing uses additional host storage to hide decode and encoding time;
benefits are smaller when demosaicing dominates, as in ARI.

All 16 float EXR comparisons have exactly matching pixels, zero nonfinite values
and matching processing metadata. The shaders, precision and processing formulas
are unchanged. No parallel GPU-frame speedup is claimed.

## Reproduction and checks

The committed [batch benchmark helper](../tests/benchmark_batch.py) now requires
both compared binaries to support the current CLI. It records
executable SHA256 hashes, complete commands, actual adapters, per-frame stage
timings, raw repetitions, medians, peak reservations/in-flight counts, process RSS
and native OpenEXR comparisons. See [TESTING.md](../TESTING.md) for invocation.
Add `--algorithms gdwi --compression dwaa --sample-type half --repeats 3` before
the input paths for a normal-output comparison. Original commands and binaries
remain with the archived evidence below.

Local evidence is retained outside Git at
`ai/review/pipeline-overlap-{benchmark,defaults}/results.json`, their per-run logs
and EXRs. The baseline executable SHA256 is
`c6b6b5c2c73e2fa21ae28bd2fa89ac115ce4ef701892d2ad0192373f829f306e`;
the tested candidate is
`40994cc175572b80391375d93bbe8caa9deadf71e075133912c448a75bcfdc61`.

All 64 supported camera files in the local dataset have probes exactly matching
fully decoded sensor dimensions. Five synthetic metadata fixtures cover sensor
selection, CR3 track bounds, CR2 header-only dimensions, NEF D100 rows, ARW1 rows
and camera bit-depth overrides. Scheduler regressions cover atomic lease
resolution, retained-cache charges, caps, wakeups and later-frame decode while an
initially unknown frame is still processing. The full 130-test workspace suite
passes with required Vulkan and native OpenEXR, as do strict Clippy, formatting,
CPU-only compilation and the release build.
