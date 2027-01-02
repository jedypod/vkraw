# Performance records

These measurements show how specific changes affected processing time
on the hardware and footage listed below. Use `--trace` to measure each
stage on your own system.

## CPU versus GPU demosaicing (2026-10-05)

Measured on an 8 MP Sigma fp DNG (`3464×2304`) comparing a 32-thread AMD EPYC
7302P against an NVIDIA GeForce RTX 3060.

| Algorithm | CPU demosaic | GPU demosaic | Observation |
| --- | ---: | ---: | --- |
| `dwi` | `578 ms` | `304 ms` | PCIe transfer is a large share of GPU time |
| `gdwi` | `779 ms` | `323 ms` | Compact local stencil |
| `mlri` | `6.8 s` | `0.45 s` | Guided filtering gains roughly `15×` on GPU |

## Fused CPU colour pass (2026-10-07)

The CPU applied the inverse transfer, white balance and gamut conversion
and checked for nonfinite values in one pass. The output was byte-for-byte
identical to the result from separate passes. Each range covers two rounds
on the 32-thread EPYC 7302P. Each round reports the median of five runs
after warm-up.

| Frame size | Separate passes | Fused CPU pass |
| --- | ---: | ---: |
| `3464×2304` (8 MP) | `33.3–35.0 ms` | `9.2–9.3 ms` |
| `6064×4042` (24.5 MP) | `105.9–114.3 ms` | `23.4–25.5 ms` |
| `7128×4732` (33.7 MP) | `132.1–142.6 ms` | `31.5–33.0 ms` |

Copying a 24.5 MP frame to the GPU and back took `532–535 ms` even
without running a shader. For this reason, vkraw performs colour conversion
on the GPU when it can use the image already there after demosaicing.

## Pipeline overlap and metadata probing (2026-10-08)

The test compared sequential processing with a pipeline that decoded,
processed and encoded different frames at the same time. Both runs used
a mix of CR3, ARW, NEF and CR2 files, GDWI, a `16 GiB` memory limit,
an RTX 3060 and a 32-thread CPU.

| Workload | Sequential baseline | Overlapped (`--parallel 8`) | Wall-time reduction |
| --- | ---: | ---: | ---: |
| 8 frames, 16-bit floating-point EXR with DWAA compression | `8.644 s` | `6.699 s` | `22.5%` |
| 4 frames, 32-bit floating-point EXR with PIZ compression | `7.508 s` | `4.597 s` | `38.8%` |

## GPU memory reuse and parallel encoding (2026-10-26)

Measured on the 8 MP Sigma fp DNG (`3464×2304`) with an RTX 3060 and 32 host
threads.

- Caching stencil tiles in 16×16 workgroup memory cut GPU execution time from
  `23.0 ms` to `3.4 ms` on `dwi` and from `30.5 ms` to `4.5 ms` on `gdwi` with
  bit-identical output.
- Processing the next frame while reading back the previous one increased
  throughput in the processing stage by a factor of `1.70` for `dwi`,
  `1.73` for `gdwi`, `1.76` for `dmod` and `1.35` for `mlri`.
- Encoding several EXR files at once reduced the median time for a batch
  of eight frames by `7.8%` for `dwi`, `5.9%` for `gdwi`, `15.0%` for
  `dmod` and `19.7%` for `mlri`.

## Clip GPU decoding (2026-11-06)

Measured on the RTX 3060 and 32-thread CPU (medians across frames 1 to 6 after
warm-up, single frame at a time).

### Blackmagic RAW CPU versus GPU decode

Full-size Blackmagic RAW entropy decode runs on the CPU while inverse
transforms, deblocking, and reconstruction run on the GPU when available.

| Clip and codec layout | CPU decoding (elapsed / CPU time) | GPU decoding (elapsed / CPU time) |
| --- | ---: | ---: |
| Pocket Cinema Camera 4K (`4096×2160`, classic) | `102 ms` / `1310 ms` | `86 ms` / `730 ms` |
| Cinema Camera 6K (`6048×4032`, banded) | `258 ms` / `4030 ms` | `251 ms` / `2160 ms` |
| URSA Mini Pro 12K (`7680×4320`, four-colour) | `451 ms` / `5270 ms` | `346 ms` / `2980 ms` |
| URSA Cine 12K LF (`12288×8040`, large-block) | `1162 ms` / `15510 ms` | `1030 ms` / `8320 ms` |
| URSA Cine 17K 65 (`17520×8040`, large-block) | `1833 ms` / `23570 ms` | `1376 ms` / `10880 ms` |

With `--highlight off`, vkraw could decode and process URSA Cine 17K 65
frames in a single GPU submission. This took `1200–1212 ms` per frame.
Copying the decoded image back to the CPU for processing took
`1769–2013 ms` per frame including decoding.

### Decoding ProRes RAW on the GPU

These measurements cover decoding and processing 12 frames with RHI
enabled and half-precision output. They exclude file encoding. Each
pair gives elapsed time followed by total CPU time across all threads.

| Clip | CPU decoding | GPU decoding |
| --- | ---: | ---: |
| Sony a7S III (`4264×2408`) | `153–216 ms` / `988–1047 ms` | `143–167 ms` / `477–486 ms` |
| Panasonic Lumix S5 (`5888×3312`) | `272–298 ms` / `1601–1665 ms` | `257–258 ms` / `828–892 ms` |
| iPhone 17 (`4224×3024`, rotated) | `192–210 ms` / `1143–1165 ms` | `177–185 ms` / `567–618 ms` |

In these tests, decoding on the GPU roughly halved CPU time per frame.
The mosaic stayed on the GPU for demosaicing.
