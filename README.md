# vkraw

vkraw develops RAW stills and cinema footage for compositing, grading and
photography. One executable provides a desktop viewer and a command line
for batch processing. It runs on Linux, Windows and macOS.

[Install](docs/src/usage/install.md) · [Develop your first image](docs/src/usage/first-run.md) · [Manual](docs/src/SUMMARY.md)

![vkraw showing a synthetic resolution chart and a trimmed sequence](docs/src/assets/gui-main.jpg)

## AI Usage Disclaimer

vkraw was developed with assistance from the **A**ssembling **S**tatistical **S**equencer helpers: Fable, Opus, Neon, Carbon, Astra and Sol.

## Supported formats

You can open individual files, search folders recursively or use a filename
pattern such as `'shots/*.DNG'`. vkraw groups numbered stills into sequences
and treats each RAW video clip as a sequence.

| Role | Formats |
| --- | --- |
| Still RAW inputs | DNG, CR3, CR2, NEF, ARW, RAF (Bayer and X-Trans), RW2, ORF, and other `rawler` formats |
| Cinema RAW clips | Magic Lantern `.MLV`, Apple ProRes RAW `.mov`, Blackmagic RAW `.braw`, CinemaDNG sequences |
| Scene-linear EXR output | 16-bit or 32-bit floating-point OpenEXR (ZIPS, ZIP, PIZ, HTJ2K, DWAA, DWAB, LJ2K) in the camera’s native gamut or a built-in output gamut, plus an option to export the sensor mosaic |
| ProRes and JPEG output | Apple ProRes QuickTime (Proxy through 4444 XQ) and 8-bit JPEG, with a choice of camera log encoding or a display transform supplied as a 3D LUT |
| Raw archival output | Recompressed DNG (`vkraw recompress`) with lossless LJ92 or lossless/lossy JPEG XL and sidecar copying |

## Core processing

vkraw processes images in 32-bit floating point. By default it estimates
missing colour information in [clipped highlights](docs/src/processing/highlights.md)
with Ratio Harmonic Infill (RHI). It then uses [DMOD](docs/src/processing/dmod.md)
to reconstruct RGB from a Bayer or X-Trans mosaic. A low-pass filter
suppresses the repeating grid patterns that can appear along edges.

You can correct hot and cold pixels, reduce chromatic aberration, adjust
white balance and exposure, and choose the output gamut. If a frame exceeds
the available memory, vkraw can [process it in tiles](docs/src/performance/memory.md).

## Install and run

Build from source with Rust 1.95 or newer and a C/C++ toolchain.

```sh
cargo build --release --locked
./target/release/vkraw gui
```

The default build includes Vulkan processing on Linux and Windows and native
Metal on macOS. Run `./build` on macOS to create `dist/vkraw.app`.

With `vkraw` on your `PATH`, run these examples with your own input files.

```sh
vkraw frame.DNG -o frame.exr
vkraw 'sequence/*.DNG' -o renders --backend gpu --parallel 4
vkraw A001.MLV -o renders
vkraw A001.braw -o log_dailies --format prores --colorspace bmdwg5-film5
vkraw A001.mov -o review --format prores --colorspace egamut2-tlog --lut look.cube
vkraw recompress /media/raw/A002_001 -o compact -c lj92 -b 10
vkraw gui /media/raw/2026 --output renders
```

## Documentation

The [vkraw manual](docs/src/SUMMARY.md) covers installation,
workflows, the desktop interface, algorithms, CLI options, metadata, and
architecture. Install `mdbook`, `mdbook-mermaid` and `mdbook-katex`, then
run `mdbook serve docs` to read it locally.

- [Install vkraw](docs/src/usage/install.md) and [Use vkraw on macOS](docs/src/usage/macos.md)
- [Develop your first image](docs/src/usage/first-run.md) and [Desktop interface](docs/src/usage/gui.md)
- [DMOD demosaic and post-filter](docs/src/processing/dmod.md) and [Highlight reconstruction and RHI](docs/src/processing/highlights.md)
- [ProRes movies and JPEG files](docs/src/usage/prores-jpeg.md) and [Recompress RAW to DNG](docs/src/usage/recompress.md)
- [Command-line options](docs/src/reference/cli.md) and [Architecture](docs/src/internals/architecture.md)

## License

`vkraw` is dual-licensed under the [Apache License, Version 2.0](LICENSE-APACHE)
or the [MIT license](LICENSE-MIT), at your option. Third-party attribution and
dependency licenses are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
