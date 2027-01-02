# Use vkraw on macOS

The same executable inside `vkraw.app` runs the desktop application and the
command line. On macOS 13 or newer, vkraw uses Metal directly. You do not
need a Vulkan SDK, MoltenVK or a separate GPU driver.

If you [build from source](install.md#build-from-source), run `./build`
and open `dist/vkraw.app`. The download instructions below apply to
release archives.

## Install vkraw.app

The macOS application is signed ad hoc without an Apple Developer ID, so macOS
blocks downloaded copies until you clear the quarantine attribute.

1. Compare the archive checksum with `SHA256SUMS` from the release.
   Substitute the downloaded filename for the Apple silicon example below.

   ```sh
   shasum -a 256 vkraw-vVERSION-aarch64-apple-darwin.tar.xz
   ```

2. If the checksum matches and you trust the source, extract the archive
   and move `vkraw.app` to `/Applications`.

3. Remove the download quarantine flag in Terminal:

   ```sh
   xattr -dr com.apple.quarantine /Applications/vkraw.app
   ```

4. Open `vkraw.app` from Applications.

Repeat step 3 after replacing `vkraw.app` with a newer release.

## Run the command-line tool

The `vkraw` binary lives inside the application bundle. Invoke it directly or
create a symbolic link on your `PATH`.

```sh
/Applications/vkraw.app/Contents/MacOS/vkraw --help
/Applications/vkraw.app/Contents/MacOS/vkraw photo.NEF -o ~/Pictures/developed/
```

To run `vkraw` without typing the bundle path, link it once into
`/usr/local/bin`:

```sh
sudo mkdir -p /usr/local/bin
sudo ln -sf /Applications/vkraw.app/Contents/MacOS/vkraw /usr/local/bin/vkraw
```

The symbolic link continues to work after you replace `/Applications/vkraw.app`
with a newer version.

## Launch the desktop application from Terminal

To open the desktop application with files already in the queue, add their
paths after `gui`. This example adds a folder.

```sh
/Applications/vkraw.app/Contents/MacOS/vkraw gui ~/Pictures/shoot
```

> **Note:** Finder's **Open With** menu does not pass files into the queue.
> Drag files or folders onto the window instead.
