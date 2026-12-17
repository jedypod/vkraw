# vkraw for macOS

This folder contains `vkraw.app`, the graphical application. The command-line
tool, `vkraw`, is inside it. Both need macOS 13 or newer and have nothing else to
install: GPU processing uses Metal.

## Install

1. Move `vkraw.app` to your Applications folder.

2. Clear the quarantine flag. vkraw is not signed with an Apple Developer ID, so
   macOS refuses to open a downloaded copy until you do. In Terminal:

   ```sh
   xattr -dr com.apple.quarantine /Applications/vkraw.app
   ```

   This tells macOS that you trust this copy. Check the download against the
   release's SHA256SUMS first: `shasum -a 256 FILE.tar.xz`.

3. Open vkraw as usual.

Repeat step 2 after each update.

## Use the command-line tool

Run it from inside the application:

```sh
/Applications/vkraw.app/Contents/MacOS/vkraw --help
/Applications/vkraw.app/Contents/MacOS/vkraw photo.NEF -o ~/Pictures/developed/
```

To type just `vkraw`, link it into a folder on your PATH once:

```sh
sudo mkdir -p /usr/local/bin
sudo ln -sf /Applications/vkraw.app/Contents/MacOS/vkraw /usr/local/bin/vkraw
```

The link keeps working when you replace the application with a newer version.
README.md describes the options.

## Start the application from Terminal

```sh
/Applications/vkraw.app/Contents/MacOS/vkraw-gui ~/Pictures/shoot
```

This opens files or folders directly. "Open With" in Finder does not; drag files
onto the window instead.
