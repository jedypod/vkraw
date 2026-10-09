# Performance records

Processing uses float32 image buffers and fixed float32 GPU pipelines. Wider
CPU guided-filter statistics and colour-matrix preparation remain where required.
EXR sample type is independently selectable and defaults to half-float.

These existing measurements describe particular machines and datasets; they are
not new measurements of this simplification revision:

- [Colour processing](COLOR_PERFORMANCE.md): fused CPU white balance, highlights,
  gamut conversion and finite checks, with preserved image results.
- [Pipeline overlap](PIPELINE_PERFORMANCE.md): bounded RAW decode/process/encode
  overlap with shared workspace accounting and mixed camera formats.

Earlier experimental algorithm/precision comparisons are retained in the local
supporting archive `ai/review/production-simplifications/prior-docs/`. They are
excluded from current usage documentation because their selectable modes and
algorithm names no longer describe this CLI. Validate current throughput on the
intended camera frames and device.
