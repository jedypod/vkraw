# ARI / ARI2 GPU reductions

The optimized reference path retains eleven green refinements, two diagonal and
two cardinal chroma refinements, signed/HDR samples and measured photosites.
It uses native f64 statistics with paired-f32 materialization between passes.
The numerical gates remain unchanged; floating reductions can change rounding.

Green moments, fitting, model averaging and evaluation process four adjacent
outputs per invocation. A shared reflected-source tile is loaded before a
barrier, then a box sum slides by subtracting outgoing and adding incoming terms.
This removes repeated overlapping reductions without an additional image buffer.
RI specializes to five moment fields; MLRI needs nine. Workgroup zero initialization
is disabled only where every consumed shared entry is explicitly written before
the barrier. Read-only storage declarations match each stage's access pattern.

The green evaluation pass also generates errors after the second color's estimate
plane is materialized. Its auxiliary buffer is distinct from the evaluation input
rows. This removes 44 dispatches without reading estimates across a missing
barrier or changing the f32 estimate boundary.

ARI2 chroma fitting and model averaging use separable window reductions.
Intermediate centers extend six pixels in both dimensions: the first pass
reflects original samples at real borders, and the second reads those extended
centers. Reflecting intermediate sums would produce different border results.
The row buffers reuse dead green scratch; persistent chroma state, best candidates
and accumulated weights remain distinct. Diagonal fitting skips masked green
sites. The diagonal Gaussian mask normalization is the Bayer-phase constant.

The resulting frame has 642 dispatches, compared with the previous 622: extra
separable chroma dispatches outweigh the fused green dispatches, but replace
expensive two-dimensional scans. Dispatch count alone does not predict time.
ARI2 device/readback storage is 236 bytes/pixel plus
`64 * (6 * (width + height) + 36)` padded-row bytes and fixed uniforms.
The previous implementation needed 220 bytes/pixel. At 6064x4042 this is about
5.39 GiB rather than 5.02 GiB, before driver overhead.

Use the opt-in benchmark stage timestamps to compare complete frames, including
upload, readback and host RGB materialization. The benchmark excludes raw decode,
colour development and transfer encoding/decoding from its timed interpolation.
GPU-only repeat errors check determinism; they do not establish CPU parity.
For numerical checks use the committed required-device and independent reference
fixtures in [TESTING.md](../TESTING.md). Compare lossless scene-linear float output
against the original reference, including tile seams, before accepting changes.
