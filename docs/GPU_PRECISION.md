# GPU precision

`--gpu-precision float32` is the default. `float64` and `half` are opt-in and
apply to every Vulkan demosaicing algorithm. Aliases `fp32`, `fp64`, `fp16`, and
`float16` are accepted; `reference` aliases `float64`. CPU processing keeps its
existing arithmetic. EXR `--sample-type` is independent.

| Algorithm | Float32 | Float64 | Half |
|---|---|---|---|
| MHC | FP32 fixed stencil | FP64 fixed stencil, FP32 stage/output storage | Native FP16 fixed stencil, FP32 measured samples/output |
| DWI, GDWI | FP32 weights, reductions and image fields | FP64 weights/reductions, FP32 stage storage | FP16 diagonal image fields, rounded interpolated green, FP32 weights/reductions/output |
| MLRI | Compensated FP32 fitting and FP32 image fields | FP64 fitting/reductions with FP32 stage storage | Packed FP16 guide/sample fields while fitting; FP32 statistics/models/weights and final output |
| RI, ARI, ARI2 | Paired FP32 cancellation-sensitive statistics, fitted coefficients and model averages | Existing native FP64 reference statistics/fitting | FP32 guides and fitting; packed half ARI green/ARI2 chroma interpolation estimates; RI/legacy chroma estimates half-rounded in FP32 scratch |

Paired FP32 uses two FP32 components and fused rounding residuals. It improves
accuracy without executing FP64 instructions, but retains the existing scratch
formats and has a computation cost. Float64 also uses FP32 image materialization
boundaries and paired FP32 storage between stages; it is not a wholly double
image pipeline. All modes retain iteration counts and reflected Bayer borders.

The compensated arithmetic uses explicit FP32 rounding barriers and retains
low components through residual refinement. The 2026-10-08 fine-line regressions
require maximum CPU error below 1e-5 for ARI/ARI2 across Bayer phases and transfer
paths; see the [paper audit and float32 correction](ARI2_AUDIT.md).

FP32 is not guaranteed to meet the original per-pixel FP64 reference gates on
every scene. Small changes to
nearly tied criteria can select a different directional estimate, giving larger
isolated errors than the whole-image RMS suggests. Half can increase these
differences. The reduced-mode tests require finite output, preserved measured
samples and bounded scene RMS; they do not establish universal visual equivalence.
The photographic and synthetic measurements in the linked report document this
tradeoff. Select FP64 to retain the original numerical acceptance criteria.

Iterative guide state remains FP32: experimental half guide storage failed the
random-pattern and high-contrast stress tests. Half prediction storage was selected
instead. Measured guide samples remain FP32 too.

Half fields never contain the regression epsilon (`1.54e-9`), criterion guard
(`6.03e-18`) or maximum inverse-RMS weight (`255000`): those underflow or overflow
binary16. Half is a mixed image-storage/arithmetic mode, with FP32 guided
filtering. It can change selected directions and produce local differences.
It automatically uses FP32 if native half is unavailable or a raw interpolation
input exceeds magnitude 32; no HDR clamping is performed. Float64 requires native
shader-f64 support; the automatic backend can use the CPU reference instead.

Raw input, measured photosites and RGB readback stay FP32 in all modes. Packed
half guide buffers that later hold model sums retain their full allocation; half
is not a twofold reduction in total workspace. Resource admission is conservative
and charges the full-precision estimate.

Performance and accuracy measurements are recorded in
[ARI2 performance](ARI2_PERFORMANCE.md). Use float64 when reproducing the original
reference is the priority. Reduced modes have separate documented numerical gates.
