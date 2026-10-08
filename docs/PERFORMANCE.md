# Extended ARI and performance validation

The latest [MHC stage audit](MHC_PERFORMANCE.md) separates the CLI transfer and
GPU readback costs, records the shared device transfer/FP32 default and CPU
interior/parallel-download changes, and
supersedes the historical MHC timings below.

The current FP32-default, selectable FP64/half implementation is measured in
[ARI2 performance and precision validation](ARI2_PERFORMANCE.md). Its matched
24.5 MP warm ARI2 runs take 8.5–8.7 seconds in FP32 and 21.3–21.6 seconds in
FP64. Those measurements supersede the historical Vulkan timings below.

Earlier local measurements: AMD EPYC 7302P, 32 Rayon workers, NVIDIA RTX 3060,
Vulkan native-f64 shaders. These are examples from this machine; a separate interactive
Nuke session remained active. No claim of an otherwise idle machine is made.
Camera data, raw measurements, profiling logs, RSS records and comparison images
are retained under `../ai/benchmarks/ari2-*` rather than committed to Git.

## Repeated optimization comparisons

Two matched baseline/optimized rounds, each with five warm repetitions of the
same 1024×768 synthetic Bayer input and signed sRGB wrapper:

| Change | Baseline medians | Optimized medians | Reduction |
| --- | --- | --- | --- |
| MLRI CPU running sums | 805 / 750 ms | 638 / 599 ms | 21% / 20% |
| Shared reciprocal ARI GPU moments | 1428 / 1457 ms | 1237 / 1259 ms | 13% / 14% |
| Retained MHC GPU workspace | 12.33 / 11.17 ms | 6.83 / 7.52 ms | 45% / 33% |

At the time, CPU MHC used a fused loop with direct interior indexing and
reflected borders. Its GPU stencil was retained after two seven-repetition 8MP
rounds per candidate. Direct-addressing and cooperative-halo variants did not
establish an improvement: GPU stencil medians were about 0.501 ms for the
original, 0.541 ms for direct indexing and 0.532–0.847 ms for halo loading.
Rejected experiments and measurements are preserved under `ai`.

## Cold and warm full-frame processing

3464×2304 DNG, signed sRGB interpolation. The committed benchmark example reports
one cold CPU/GPU frame followed by three warm repetitions. Times include Bayer
upload, processing, readback and RGB host materialization. Transfer encoding is
before the timed interpolation; inverse transfer is after it. The cold GPU frame
includes lazy residual shader compilation. Decode/EXR output are outside these
intervals.

| Algorithm | CPU cold | CPU warm median | Vulkan cold | Vulkan warm median | Peak process RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| MHC | 49.5 ms | 40.3 ms | 214.9 ms | 161.3 ms | 517 MiB |
| MLRI | 8.63 s | 8.31 s | 682 ms | 541 ms | 1481 MiB |
| ARI | 47.68 s | 45.47 s | 10.62 s | 10.09 s | 2955 MiB |
| ARI2 | 67.99 s | 56.92 s | 12.81 s | 12.61 s | 3786 MiB |

The table precedes the final CPU cache-lifetime fix. Releasing the RI statistics
before MLRI lowered a fresh ARI2 process's peak RSS to **3416 MiB**, about
370 MiB less. That follow-up used one cold and one warm frame: CPU times were
72.8 / 72.6 s and Vulkan times 12.10 / 11.97 s. Runtime varied across runs;
this cache change establishes a storage reduction, not a CPU latency gain.

RSS is measured with `wait4` for the complete benchmark process, which runs both
CPU and GPU routes. It includes driver/compiler and retained allocator memory;
it is not the live image workspace admission or a GPU memory measurement.
ARI2's logical GPU frame/readback storage is 220 bytes/pixel; admission also
includes host image storage, fixed uniform arenas and sequential CPU fallback.
Do not interpret admission as a physical process-RSS ceiling.

Maximum scene-linear CPU/GPU differences on this camera frame were `1.19e-7`
(MHC), `1.77e-6` (MLRI), `1.79e-7` (ARI) and `3.07e-5` (ARI2), all within their
required gates. The full workspace also passes independent native OpenEXR
checks, including CLI algorithm metadata. A separate 3464×2304 ARI2 CLI
conversion produced float PIZ EXRs on CPU and explicit Vulkan; the native
OpenEXR comparison found maximum difference `3.07e-5`, RMS `1.01e-8`, matching
`ari2`/backend metadata and no nonfinite values. Cold demosaic stages were
65.3 s CPU and 12.8 s Vulkan in that run.

## Why MHC can remain faster on CPU

The 8MP MHC GPU stencil took approximately **0.48 ms**. In the same warm run,
median host allocation/upload preparation took 20.7 ms, mapping/wait took
33.2 ms (including completion), GPU output copies took 20.5 ms, and copying
mapped RGB to host vectors took 87.1 ms. These GPU intervals overlap the host
wait and must not be added twice. Other retained-workspace 8MP rounds measured
91–107 ms overall, illustrating transfer/host-copy variability.

Retaining one compatible frame removes repeated GPU allocation, but cannot remove
the PCIe round trip needed by this host-output pipeline. The CPU produces its RGB
planes directly in host memory, so its 35–40 ms processing remains faster on this
machine. GPU execution alone does not predict end-to-end performance.

Opt in with `VulkanBackend::new_profiled()` or the benchmark's `--profile` flag.
Unsupported timestamp measurements are reported as `None`. Host preparation
includes allocations made during command encoding; mapping time includes GPU
wait. The normal backend requests no profiling features/query buffers.

## ARI versus ARI2 quality

The independent comparison mosaics six 256×192 photographic center crops from
the supplied IMAX/Kodak benchmark data, plus seven 128×96 synthetic scenes, in
all four Bayer patterns. Photographs are treated as display sRGB and decoded to
scene linear; the source profiles were not used. Evaluate linear and signed-sRGB
interpolation separately. PSNR below is scene-linear RGB, excluding a 16-pixel
border, averaged across Bayer patterns. This is an adapted floating-raw comparison,
not a reproduction of published benchmark scores.

| Photograph | ARI sRGB PSNR | ARI2 sRGB PSNR | Difference |
| --- | ---: | ---: | ---: |
| IMAX 1 | 26.29 dB | 26.48 dB | +0.19 dB |
| IMAX 7 | 41.08 dB | 41.31 dB | +0.23 dB |
| IMAX 12 | 40.12 dB | 40.18 dB | +0.06 dB |
| Kodak 1 | 43.59 dB | 43.51 dB | −0.08 dB |
| Kodak 5 | 43.25 dB | 42.71 dB | −0.54 dB |
| Kodak 10 | 37.08 dB | 37.23 dB | +0.15 dB |

ARI2 improves four photographic crops on average, but does not universally
improve ARI. ARI2 also improves the near-flat and ramp synthetic cases, while
ARI is substantially better on the constructed diagonal/colour edges,
checkerboards and signed/HDR step edges. Comparison images show the remaining
chroma error along those edges. Both implementations match their independently
adapted reference behavior; preserving `ari` is useful for these tradeoffs.

The comparison has 104 algorithm pairs / 208 output records. Raw metrics, source
crop manifest, oracle/generation helpers and RGGB sRGB comparison images are in
`ai/benchmarks/ari2-quality*` and `ai/tools/ari2-quality`.
