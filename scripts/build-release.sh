#!/bin/sh
# Build optimised release binaries and copy them into an output folder.
#
#   scripts/build-release.sh [--cli | --gui] [--no-vulkan] [--compress] [OUTPUT_DIR]
#
# Builds vkraw and vkraw-gui by default into OUTPUT_DIR (default: dist in the
# repository root), replacing any binaries already there. --compress also
# writes NAME.tar.xz next to each binary. Uses the workspace release profile
# (fat LTO, stripped, size-optimised except the per-pixel crates), the same
# profile the release workflow uses. Respects CARGO_TARGET_DIR.
set -eu

usage() {
    echo "usage: $0 [--cli | --gui] [--no-vulkan] [--compress] [OUTPUT_DIR]" >&2
    exit 2
}

binaries="vkraw vkraw-gui"
features=""
compress=false
output=""
for arg in "$@"; do
    case $arg in
        --cli) binaries="vkraw" ;;
        --gui) binaries="vkraw-gui" ;;
        --no-vulkan) features="--no-default-features" ;;
        --compress) compress=true ;;
        -h|--help) usage ;;
        -*) echo "unknown option: $arg" >&2; usage ;;
        *) [ -z "$output" ] || usage; output=$arg ;;
    esac
done

root=$(cd "$(dirname "$0")/.." && pwd)
# Resolve the output folder before leaving the caller's directory.
mkdir -p "${output:=$root/dist}"
output=$(cd "$output" && pwd)

cd "$root"
# One cargo invocation per binary: building both together unifies features,
# which would give the CLI the GUI's extra wgpu backends.
for name in $binaries; do
    # shellcheck disable=SC2086 # features is deliberately split
    cargo build --release --locked -p "$name" $features
done

target_dir=${CARGO_TARGET_DIR:-$root/target}
for name in $binaries; do
    binary="$target_dir/release/$name"
    [ -f "$binary" ] || binary="$binary.exe"
    file=$(basename "$binary")
    # Copy then rename, so an existing binary is replaced even while it runs.
    cp "$binary" "$output/.$file.tmp"
    mv -f "$output/.$file.tmp" "$output/$file"
    echo "$output/$file  $(wc -c < "$output/$file" | tr -d " ") bytes"
    if $compress; then
        tar -C "$output" -cf - "$file" | xz -9 > "$output/.$file.tar.xz.tmp"
        mv -f "$output/.$file.tar.xz.tmp" "$output/$file.tar.xz"
        echo "$output/$file.tar.xz  $(wc -c < "$output/$file.tar.xz" | tr -d " ") bytes"
    fi
done
