# Publishing a release

Ordinary CI stays manual. Only pushing a `v` version tag starts the release
workflow automatically. Manual dispatch accepts an existing tag for retry.
Pushing a tag deliberately starts hosted runners; GitHub account billing/spending
limits must allow the run. No additional credentials are required: the workflow
uses GitHub's built-in token, with release write access only in the publish job.

## Release packages

| Target | Archive | Build environment |
| --- | --- | --- |
| Linux x64 | `vkdemosaic-vVERSION-x86_64-unknown-linux-gnu.tar.gz` | Ubuntu 22.04; glibc 2.35 or newer |
| Windows x64 | `vkdemosaic-vVERSION-x86_64-pc-windows-msvc.zip` | Windows Server 2022, native MSVC |
| macOS Intel | `vkdemosaic-vVERSION-x86_64-apple-darwin.tar.gz` | macOS 15 Intel, deployment target 13.0 |
| macOS Apple silicon | `vkdemosaic-vVERSION-aarch64-apple-darwin.tar.gz` | macOS 15 ARM64, deployment target 13.0 |

The default build includes CPU and Vulkan support. No Vulkan library is needed
for CPU use; GPU mode needs a system driver, with MoltenVK/loader installation on
macOS as described in the README. The macOS executables are not Developer ID
signed or notarized. After checking the archive checksum, macOS may require
allowing the downloaded executable in Privacy & Security or clearing its
quarantine attribute with `xattr -d com.apple.quarantine /path/to/vkdemosaic`.

Every binary archive contains a versioned directory with the executable, README,
documentation, existing attribution/license files, Cargo.lock and BUILD.json
(version, commit, target and compiler). Extract it and put the executable on PATH.
SHA256SUMS covers all four binary archives and the source archive.

The `vkdemosaic-vVERSION-source.tar.gz` asset contains the tagged tracked source,
Cargo.lock, dependency sources and their notices under `vendor/`, plus Cargo's
source replacement configuration. With Rust and the platform's build toolchain
installed, it builds without fetching dependencies:

```sh
cargo build -p vkdemosaic --release --locked --offline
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
   git tag -a v0.1.0 -m 'vkdemosaic 0.1.0'
   git push origin v0.1.0
   ```

   Substitute the intended version. A tag such as `v0.2.0-rc.1` requires Cargo
   version `0.2.0-rc.1` and produces a GitHub prerelease. Invalid/mismatched tags
   or commits outside main history fail before the four builds start.
3. Watch Actions → Release. The workflow builds each native executable with
   `cargo build --release --locked`, checks its version/help output, packages it,
   bundles locked source dependencies and generates checksums. It creates a draft,
   uploads every asset, then publishes the release with generated release notes.
   If any platform fails, no release is published. Temporary Actions artifacts
   expire after one day; the release assets remain available.

## Retry

Use Actions → Release → Run workflow, choose main and enter the existing tag, or:

```sh
gh workflow run release.yml --ref main -f tag=v0.1.0
```

A retry may replace assets on an incomplete draft and publish when complete.
Already published releases are refused before rebuilding. Use a new version tag
for a correction; do not move a published tag. If only the publish job failed and
the build artifacts have not expired, re-run failed jobs to reuse the builds.

Workflow syntax is checked locally with `actionlint`. Packaging regressions run
with `python3 -B -m unittest discover -s .github/scripts -p 'test_release.py' -v`.
Version/help smoke tests check executable startup; CPU image tests and actual
Vulkan image quality remain part of the pre-tag validation in TESTING.md.
