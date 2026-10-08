# Native demosaic tiling

The scheduler automatically tiles demosaic work when a complete frame cannot
fit its remaining memory reservation, a Vulkan binding/dispatch limit, or the
optional `--gpu-memory-limit`. Small frames that fit continue using the complete
frame path. Processing precision, transfer curves, colour processing and output
sample type are unchanged.

```sh
vkdemosaic --backend vulkan --algorithm ri --gamut egamut2 \
  --memory-limit 4GiB --gpu-memory-limit 1GiB \
  -o renders /path/to/raw-dataset
```

Both budgets default to `auto`. Host sizing leaves 20% of available memory as
headroom and observes Linux cgroup v1/v2 limits, including ancestor limits.
Admissions recheck pressure before committing another frame. NVIDIA VRAM sizing
uses optional, safely loaded NVML telemetry for the matching adapter and leaves
10% of total VRAM as headroom. When telemetry is unavailable the conservative
4 GiB fallback applies. Explicit numeric limits remain hard caps; estimates cannot
account for every allocation made by drivers or other programs.

The GPU cap covers device buffers, readback and fixed allocations. CPU-only builds
reject it. `--backend auto` preserves CPU fallback when the GPU or minimum useful
halo is unavailable. Runtime allocation failures release retained storage and retry
smaller tiles before CPU fallback. GPU processing remains serialized.

wgpu's native 90% allocation guard is enabled for integrated/software adapters.
The pinned Vulkan implementation checks every eligible heap: on this RTX 3060,
its small PCI BAR heap rejected allocations despite ample device-local VRAM.
Discrete adapters therefore use telemetry admission and bounded allocation retries
instead of that guard.

## Halo geometry and support

Full frames are preferred. When constrained, candidate column counts and strip
heights are evaluated against the limits, selecting geometry with the least
repeated halo work. There is no fixed 2048-pixel ceiling. Allocation retries
strictly shrink the padded source area. The source rectangle is
clipped only at the true image boundary. Each tile uses the Bayer pattern shifted
to its source origin, including odd offsets. Algorithms apply their existing
reflections at true borders; internal tile borders are outside the dependency
radius of every copied interior pixel. Only interiors are stitched into RGB.

| Algorithm | Halo on each side | Bound |
| --- | ---: | --- |
| MHC | 2 | Direct stencil |
| DWI | 6 | Directional interpolation chain |
| GDWI | 7 | Green, chroma and median chain |
| MLRI | 27 | Guided filters, residuals and GBTF/chroma reconstruction |
| RI | 28 | Guided filters, residuals and GBTF/chroma reconstruction |
| ARI | 256 | Eleven refinements, criterion selection and cubic chroma |
| ARI2 | 320 | ARI green followed by diagonal and axial chroma refinement |

ARI and ARI2 retain their historical `Requirements::local = false` classification,
but explicitly declare their proven finite `tiling_radius`. Their selections and
blending are per-pixel rather than whole-image reductions. New algorithms default
to their local declared radius; an algorithm without a proven bound remains
untiled. Do not assume a single-pass window radius covers chained filters.

ARI green starts at radius 1. An MLRI iteration at index `k` adds at most
`2*(4+k) + 2 + 1`: two window reductions, a two-pixel Laplacian and residual
neighbours. Eleven iterations reach radius 232. The final criterion's gradient
and Gaussian smoothing reach 234; chroma adds at most `2 + 2*5 + 3 = 15`.
The 256-pixel halo covers this 249-pixel bound. ARI2's diagonal and axial chroma
stages conservatively add 26 and 19 to the green bound, reaching 279; its
320-pixel halo leaves further margin.

## Reservation and limitations

For a tiled frame, admission includes the full host mosaic and three RGB planes
(`16 * full_frame_pixels` bytes), plus the backend's complete maximum halo-tile
workspace. The latter includes transient tile input/output, device buffers,
readback and fixed allocations. Automatic mode covers both GPU execution and
sequential CPU fallback. Raw storage, compressed-source allowances, transfer and
highlight scratch, codec blocks and metadata are reserved separately.

Host storage for each queued frame is charged separately; the single processing
workspace is charged once at the maximum admitted requirement. Idle retained
storage stays charged after output completion. Compatible GPU frames reuse
scratch, upload, uniform, bind-group and readback allocations. A larger or
incompatible workspace releases the old cache before replacement. Accumulators
and estimates are explicitly initialized; pressure can evict idle storage.
Admission rechecks idle-cache eviction after waiting for active frames to finish.
Unknown-size frames release the previous idle cache before reserving the whole
budget exclusively for decoding. After decode the lease is atomically reduced
to the resolved host/codec bytes and shared workspace, allowing following
known-size frames to overlap processing and encoding. Its frame count remains
charged until output completes. Another unknown-size decode still waits for all
active frames, since its allocation cannot be predicted safely.
ARI2 compatibility checks both image-pixel and extended-row capacities. Changing
from a square frame to a wider, shorter frame can increase `(width+6)*(height+6)`
even when pixel count and total reserved bytes decrease. Such a change releases
the old workspace before allocating the larger row buffers.

The processing worker uses the allowance left by its own lease, including its
resolved encoder block count. It never expands a tile beyond that reservation.
Allocation retries strictly reduce the maximum padded source pixel count and
stop when the halo cannot shrink. Failed attempts are discarded before retrying;
the final EXR still uses the existing atomic publication path.

Tiling does not stream raw decode, colour processing or EXR output: full-size host
mosaic/RGB planes remain necessary. Extremely large images or very small budgets
can still fail admission. DNG/CR3/CR2/NEF/ARW sensor dimensions are probed from
metadata, including decoder row-layout corrections, without dummy decoding or
preview estimates. Legacy/unhandled raw layouts still reserve the entire budget
exclusively during decode. Larger adaptive halos repeat more work; small tile
budgets can cost substantial throughput. These costs require measurement on the
target GPU and camera frames.

## Validation

`crates/core/tests/tiling.rs` compares full versus tiled CPU results for every
algorithm and Bayer pattern, linear/sRGB transfer, odd tile phases, true borders,
near-flat windows, signed/HDR input and diagonal detail. ARI/ARI2 seam tests use
wide and tall frames exceeding their halos. Encoded photosites must be exact;
scene-linear RGB must agree within `1e-5 * max(1, abs(reference))`.

Simulated-device tests cover binding limits, workspace limits, allocation retries,
and exhaustion at the minimum halo. A CLI integration test compares complete
float/PIZ EXRs for a 201×199 RI DNG under 4 GiB and 16 MiB budgets, including
orientation. It also verifies that an impossible host budget creates no output.
Vulkan arithmetic tests admit a 46 MP frame under 4 GiB for all algorithms with
and without CPU fallback. Required-device tests compare full/tiled Vulkan results,
force the GPU cap, verify automatic mode stays on GPU, and cover minimum-halo CPU
fallback. See [TESTING.md](../TESTING.md) for commands and hardware requirements.
