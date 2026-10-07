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

Omit `--gpu-memory-limit` to use the pipeline budget and device binding/dispatch
limits. This flag caps the estimated device buffers, readback and fixed
allocations for each GPU operation. It does not query free VRAM; other programs
and driver allocations remain external overhead. CPU-only builds reject the
flag. `--backend auto` preserves CPU fallback when the GPU or the minimum useful
halo is unavailable. Runtime GPU allocation failures first retry smaller tiles;
other device errors follow the existing automatic CPU fallback policy.

## Halo geometry and support

Tiles begin with at most 2048×2048 interior pixels and shrink along their larger
axis until their complete source halo fits the limits. The source rectangle is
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

The processing worker uses the allowance left by its own lease, including its
resolved encoder block count. It never expands a tile beyond that reservation.
Allocation retries strictly reduce the maximum padded source pixel count and
stop when the halo cannot shrink. Failed attempts are discarded before retrying;
the final EXR still uses the existing atomic publication path.

Tiling does not stream raw decode, colour processing or EXR output: full-size host
mosaic/RGB planes remain necessary. Extremely large images or very small budgets
can still fail admission. Unknown raw dimensions still reserve the entire budget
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
