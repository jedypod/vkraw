# Install vkraw

Build vkraw from source during development. One executable supports desktop
and command-line workflows. GPU processing uses Vulkan on Linux and Windows
and [native Metal on macOS](macos.md).

## Build from source

Install Rust 1.95 or newer and the C/C++ toolchain for your platform.
From the repository root, build the default executable with Cargo.

```sh
cargo build --release --locked
./target/release/vkraw --help
```

On Linux and macOS, `./build` copies the executable to `dist/`. On macOS it
also creates an ad hoc signed `dist/vkraw.app`. Run `./dist/vkraw gui` or
put the executable on your `PATH` to use the commands in this manual.

| Build command | Result |
| --- | --- |
| `./build --optimized` | Smaller binary with full link-time optimization |
| `./build --no-gui` | Command-line application only |
| `./build --no-vulkan` | CPU-only image processing, including on macOS |
| `./build --compress` | Additional compressed archive |

For Metal support, use the default build. Despite its name, `--no-vulkan`
disables GPU image processing on every platform.

## Release archives

When binaries are available on [GitHub Releases](https://github.com/jedypod/vkraw/releases),
choose the archive for your platform and verify it against `SHA256SUMS`.

| Platform | Archive | Minimum runtime |
| --- | --- | --- |
| Linux x64 | `vkraw-vVERSION-x86_64-unknown-linux-gnu.tar.xz` | glibc 2.28 or newer, Vulkan driver for GPU mode |
| Windows x64 | `vkraw-vVERSION-x86_64-pc-windows-msvc.zip` | Windows 10 or newer, Vulkan driver for GPU mode |
| macOS Intel | `vkraw-vVERSION-x86_64-apple-darwin.tar.xz` | macOS 13 or newer (Metal built in) |
| macOS Apple silicon | `vkraw-vVERSION-aarch64-apple-darwin.tar.xz` | macOS 13 or newer (Metal built in) |

On Linux, extract with `tar -xf` and put `vkraw` on your `PATH`.
On Windows, keep `vkraw.exe` and the console launcher `vkraw.com` together.
Open the executable from Explorer or run `vkraw` in a terminal.
On macOS, follow the [application bundle instructions](macos.md).

## Install the Linux desktop entry

On Windows the application icon is embedded in `vkraw.exe`. On Linux,
install the icon and desktop entry once so application launchers and Wayland
compositors display the window icon.

1. Copy the icon to your user icon directory:

   ```sh
   install -Dm644 crates/gui/assets/vkraw.png ~/.local/share/icons/hicolor/256x256/apps/vkraw.png
   ```

2. Copy the desktop file to your applications directory:

   ```sh
   install -Dm644 crates/gui/assets/vkraw.desktop ~/.local/share/applications/vkraw.desktop
   ```

When installing from a prebuilt Linux archive, use the `vkraw.png` and
`vkraw.desktop` files included at the top level of the archive.

## Verify GPU support

Process one frame with `--backend gpu` to check that vkraw can use your GPU.

```sh
vkraw --backend gpu frame.DNG -o gpu-test.exr --trace
```

Look for the adapter name and the stages labelled GPU in the trace.
See [backend selection](../performance/backends.md) for fallback behaviour.
