# Publishing a release

Ordinary CI stays manual. Only pushing a `v` version tag starts the release
workflow automatically. Manual dispatch accepts an existing tag for retry.
Pushing a tag deliberately starts hosted runners; GitHub account billing/spending
limits must allow the run. No additional credentials are required: the workflow
uses GitHub's built-in token, with release write access only in the publish job.

## Release packages

| Target | Archive | Build environment |
| --- | --- | --- |
| Linux x64 | `vkraw-vVERSION-x86_64-unknown-linux-gnu.tar.xz` | `quay.io/pypa/manylinux_2_28_x86_64` on Ubuntu 24.04; glibc 2.28 or newer |
| Windows x64 | `vkraw-vVERSION-x86_64-pc-windows-msvc.zip` | Windows Server 2025, native MSVC |
| macOS Intel | `vkraw-vVERSION-x86_64-apple-darwin.tar.xz` | macOS 15 Intel, deployment target 13.0 |
| macOS Apple silicon | `vkraw-vVERSION-aarch64-apple-darwin.tar.xz` | macOS 15 ARM64, deployment target 13.0 |

The default build includes CPU and GPU support. CPU use needs no driver. GPU mode
needs a Vulkan driver on Linux and Windows, and uses Metal on macOS.

Every binary archive contains a versioned directory with the command-line tool and
the GUI, README, documentation, existing attribution/license files, Cargo.lock and
BUILD.json (version, commit, target and compiler).

- Linux: `vkraw`, plus `vkraw.desktop` and `vkraw.png` for the menu entry.
- Windows: `vkraw.exe` (GUI-subsystem binary) and `vkraw.com` (console-subsystem launcher stub).
- macOS: `vkraw.app` containing `vkraw`, and `README-macOS.txt`
  ([docs/MACOS.md](docs/MACOS.md)), which says how to clear the quarantine flag and
  run the command-line tool. The application is signed ad hoc, not with a Developer
  ID, and is not notarized.

SHA256SUMS covers all four binary archives and the source archive.

The `vkraw-vVERSION-source.tar.gz` asset contains the tagged tracked source,
Cargo.lock, dependency sources and their notices under `vendor/`, plus Cargo's
source replacement configuration. With Rust and the platform's build toolchain
installed, it builds without fetching dependencies:

```sh
cargo build -p vkraw --profile optimized --locked --offline
```

## Create a version tag

1. Update `[workspace.package].version` in Cargo.toml and the workspace entries
   in Cargo.lock together. Run the local checks in TESTING.md, including required
   GPU/independent-reader checks on available hardware. Merge the version change
   onto main after owner review.
2. From clean, updated main, create an annotated version tag that exactly matches
   Cargo's version, including any prerelease suffix:

   ```sh
   git switch main
   git pull --ff-only
   git tag -a v0.1.0 -m 'vkraw 0.1.0'
   git push origin v0.1.0
   ```

   Substitute the intended version. A tag such as `v0.2.0-rc.1` requires Cargo
   version `0.2.0-rc.1` and produces a GitHub prerelease. Invalid/mismatched tags
   or commits outside main history fail before the four builds start.
3. Watch Actions → Release. The workflow builds each platform on its own runner
   with `./build --optimized`, checks that both executables start, packages them, bundles locked source dependencies and generates checksums. It
   creates a draft, uploads every asset, then publishes the release with
   generated release notes. If any platform fails, no release is published.
   Temporary Actions artifacts expire after one day; the release assets remain
   available.

## Dry-run and retry

To test all four platform builds (including `manylinux_2_28` glibc verification)
without publishing a release or requiring a tag:

```sh
gh workflow run release.yml --ref main
```

To publish or retry from an existing tag, set `publish=true` (and optionally
`tag` if different from `v<Cargo.toml version>`):

```sh
gh workflow run release.yml --ref main -f publish=true -f tag=v0.1.0
```

A retry may replace assets on an incomplete draft and publish when complete.
Already published releases are refused before rebuilding. Use a new version tag
for a correction; do not move a published tag. If only the publish job failed and
the build artifacts have not expired, re-run failed jobs to reuse the builds.

Workflow syntax is checked locally with `actionlint`. Packaging regressions run
with `python3 -B -m unittest discover -s .github/scripts -p 'test_release.py' -v`.
Version/help smoke tests check executable startup; CPU image tests and actual
Vulkan image quality remain part of the pre-tag validation in TESTING.md.
