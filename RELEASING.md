# Publishing a release

Pushing a version tag beginning with `v` starts the release workflow
automatically. You can also retry an existing tag manually. Other CI checks
run only on request.

A release uses hosted runners, so check the account’s spending limit before
pushing a tag. The workflow uses GitHub’s built-in token. Only the publish
job can write releases.

## Release packages

The workflow builds four binary archives and one source archive.

| Target | Archive | Build environment |
| --- | --- | --- |
| Linux x64 | `vkraw-vVERSION-x86_64-unknown-linux-gnu.tar.xz` | `quay.io/pypa/manylinux_2_28_x86_64` on Ubuntu 24.04; glibc 2.28 or newer |
| Windows x64 | `vkraw-vVERSION-x86_64-pc-windows-msvc.zip` | Windows Server 2025, native MSVC |
| macOS Intel | `vkraw-vVERSION-x86_64-apple-darwin.tar.xz` | macOS 15 Intel, deployment target 13.0 |
| macOS Apple silicon | `vkraw-vVERSION-aarch64-apple-darwin.tar.xz` | macOS 15 ARM64, deployment target 13.0 |

The default build supports CPU and GPU processing. Linux and Windows use
Vulkan for GPU processing. macOS uses Metal.

Each binary archive contains a versioned directory with the application,
README, manual, attribution and licence files, `Cargo.lock` and `BUILD.json`.
The build record lists the version, commit, target and compiler.

- Linux includes `vkraw`, the desktop entry `vkraw.desktop` and the icon `vkraw.png`.
- Windows includes `vkraw.exe` and the console launcher `vkraw.com`.
- macOS includes `vkraw.app` and [the installation guide](docs/src/usage/macos.md)
  as `README-macOS.txt`. The application uses an ad hoc signature and has
  no Apple notarization.

`SHA256SUMS` covers all five archives.

The `vkraw-vVERSION-source.tar.gz` archive contains the source at the tagged commit,
Cargo.lock, dependency sources and their notices under `vendor/`, plus Cargo's
source replacement configuration. With Rust and the platform's build toolchain
installed, it builds without fetching dependencies:

```sh
cargo build -p vkraw --profile optimized --locked --offline
```

## Create a version tag

The tag must match the Cargo version, including any prerelease suffix.

1. Update `[workspace.package].version` in Cargo.toml and the workspace entries
   in Cargo.lock together. Run the local checks in TESTING.md, including required
   GPU/independent-reader checks on available hardware. Merge the version change
   onto main after owner review.
2. Start with a clean checkout of `main`. Replace `0.1.0` in this example
   with the version you intend to release.

   ```sh
   git switch main
   git pull --ff-only
   git tag -a v0.1.0 -m 'vkraw 0.1.0'
   git push origin v0.1.0
   ```

   A tag such as `v0.2.0-rc.1` requires Cargo
   version `0.2.0-rc.1` and produces a GitHub prerelease. Invalid/mismatched tags
   or commits outside main history fail before the four builds start.
3. Follow the run under **Actions → Release**. Each runner builds with
   `./build --optimized` and checks that both the command line and desktop
   interface respond to help requests. The workflow packages the builds
   and dependency sources, generates checksums and uploads the assets
   to a draft release. It publishes only if all four builds succeed.

Temporary workflow artifacts expire after one day. Published assets remain
available on the release page.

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

A retry can replace assets in an incomplete draft. If only the publish job
failed and the artifacts are still available, rerun the failed jobs to
reuse those builds. For a published release, make corrections under a new
version tag.

Check the workflow syntax locally with `actionlint`. Run the packaging
tests with `python3 -B -m unittest discover -s .github/scripts -p 'test_release.py' -v`.
The version and help checks verify startup. Run the [image processing
tests](TESTING.md) on CPU and GPU before tagging.
