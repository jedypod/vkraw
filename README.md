# vkdemosaic

Rust RAW-to-linear-EXR development with CPU and Vulkan GPU backends.

```sh
cargo build --release --locked
vkdemosaic frame.DNG --backend gpu --algorithm ari --gamut egamut2 -o frame.exr
```

Calculation uses fixed float32 pixel buffers, GPU arithmetic and demosaic
transfer evaluation. Guided-filter CPU statistics retain wider reductions,
and colour matrix preparation uses f64. EXR storage remains half-float by
default; `--sample-type float` selects float32 channels independently.

Algorithms are `dwi` (default), `gdwi`, `mhc`, `ri`, `mlri`, and `ari`.
`ari` is the extended Sensors 2017 algorithm previously named ARI2;
the legacy 2015 chroma path has been removed. See [ARI notes](docs/ARI.md),
[transfer notes](docs/DEMOSAIC_TRANSFER.md), and [attribution](THIRD_PARTY.md).

`--backend auto` uses GPU when available with CPU fallback. Explicit `gpu`
requires Vulkan; `cpu` uses host processing. Memory admission and halo tiling
remain enabled. Run `vkdemosaic --help` for current CLI choices.

See [TESTING.md](TESTING.md) for reference, CPU/GPU parity and OpenEXR checks.
Development uses retained draft PRs and owner review before merging.
