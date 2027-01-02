"""Version validation and portable release packaging; requires Python 3.12+."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
TARGETS = {
    "x86_64-unknown-linux-gnu": "tar.xz",
    "x86_64-pc-windows-msvc": "zip",
    "x86_64-apple-darwin": "tar.xz",
    "aarch64-apple-darwin": "tar.xz",
}
# What `./build` makes for each platform (the command-line entry point first),
# and the tracked files shipped beside it (source path: name in the archive).
UNIX = (["vkraw"], {
    "crates/gui/assets/vkraw.desktop": "vkraw.desktop",
    "crates/gui/assets/vkraw.png": "vkraw.png",
})
LINUX_ALLOWED_LIBS = frozenset({
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "librt.so.1",
    "libgcc_s.so.1",
    "ld-linux-x86-64.so.2",
})
LINUX_MAX_GLIBC = (2, 28)
WINDOWS = (["vkraw.com", "vkraw.exe"], {})
MACOS = (["vkraw.app/Contents/MacOS/vkraw"],
         {"docs/src/usage/macos.md": "README-macOS.txt"})
NUMBER = r"(?:0|[1-9][0-9]*)"
IDENTIFIERS = r"[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*"
TAG = re.compile(
    rf"v{NUMBER}\.{NUMBER}\.{NUMBER}"
    rf"(?:-(?P<prerelease>{IDENTIFIERS}))?(?:\+{IDENTIFIERS})?"
)


def cargo_version(root=ROOT):
    with (root / "Cargo.toml").open("rb") as manifest:
        return tomllib.load(manifest)["workspace"]["package"]["version"]


def version_from_tag(tag, root=ROOT):
    match = TAG.fullmatch(tag)
    if match is None:
        raise ValueError("release tag must be v followed by a semantic version")
    prerelease = match["prerelease"]
    if prerelease and any(
        part.isdigit() and len(part) > 1 and part.startswith("0")
        for part in prerelease.split(".")
    ):
        raise ValueError("numeric prerelease identifiers cannot have leading zeros")
    version = cargo_version(root)
    if tag != f"v{version}":
        raise ValueError(f"tag {tag} does not match Cargo workspace version {version}")
    return version, bool(prerelease)


def git(*args, root=ROOT):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def metadata(tag=None, root=ROOT, dry_run=False):
    if dry_run:
        tag = tag or f"v{cargo_version(root)}"
        version, prerelease = version_from_tag(tag, root)
        sha = git("rev-parse", "HEAD", root=root)
        return {"tag": tag, "version": version, "sha": sha,
                "prerelease": str(prerelease).lower()}
    if not tag:
        raise ValueError("release tag is required unless --dry-run is set")
    version, prerelease = version_from_tag(tag, root)
    sha = git("rev-parse", "HEAD", root=root)
    if git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}", root=root) != sha:
        raise ValueError("the checked-out commit does not match the release tag")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "origin/main"],
        cwd=root,
        check=True,
    )
    return {"tag": tag, "version": version, "sha": sha,
            "prerelease": str(prerelease).lower()}


def archive_stem(tag, target):
    platform = "linux-x86_64" if target == "x86_64-unknown-linux-gnu" else target
    return f"vkraw-{tag}-{platform}"


def archive_name(tag, target):
    return f"{archive_stem(tag, target)}.{TARGETS[target]}"


def contents(target):
    if "apple-darwin" in target:
        return MACOS
    return WINDOWS if "windows" in target else UNIX


def smoke(cli, version):
    actual = subprocess.check_output([str(cli), "--version"], text=True).strip()
    if actual != f"vkraw {version}":
        raise ValueError(f"binary version is {actual!r}, expected vkraw {version}")
    # Both CLI and GUI help print and leave before needing a GPU or a display.
    subprocess.run([str(cli), "--help"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([str(cli), "gui", "--help"], check=True, stdout=subprocess.DEVNULL)


def check_host(target):
    """`./build` compiles for the host, so the archive's name must match it."""
    rustc = subprocess.check_output(["rustc", "-vV"], text=True)
    if f"host: {target}\n" not in rustc:
        raise ValueError(f"this machine does not build {target}")


def package(tag, target, output, built=None, root=ROOT):
    """Archive what `./build --optimized BUILT` made (default: target/built)."""
    version, _ = version_from_tag(tag, root)
    extension = TARGETS[target]
    executables, extras = contents(target)
    built = built or root / "target" / "built"
    output.mkdir(parents=True, exist_ok=True)
    stem = archive_stem(tag, target)
    with tempfile.TemporaryDirectory() as scratch:
        payload = Path(scratch) / stem
        payload.mkdir()
        for filename in ("README.md", "RELEASING.md", "TESTING.md", "THIRD_PARTY.md", "LICENSE-MIT", "LICENSE-APACHE", "Cargo.lock"):
            shutil.copy2(root / filename, payload / filename)
        for directory in ("docs", "licenses"):
            shutil.copytree(
                root / directory,
                payload / directory,
                ignore=shutil.ignore_patterns("book") if directory == "docs" else None,
            )
        for source_path, name in extras.items():
            shutil.copy2(root / source_path, payload / name)
        # A bundle is copied whole: its signature covers every file.
        for name in dict.fromkeys(Path(exe).parts[0] for exe in executables):
            if (built / name).is_dir():
                shutil.copytree(built / name, payload / name)
            else:
                shutil.copy2(built / name, payload / name)
        info = {
            "version": version,
            "tag": tag,
            "commit": git("rev-parse", "HEAD", root=root),
            "target": target,
            "features": ["vulkan"],
            "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
            "macos_deployment_target": os.environ.get("MACOSX_DEPLOYMENT_TARGET")
            if "apple-darwin" in target else None,
        }
        (payload / "BUILD.json").write_text(json.dumps(info, indent=2) + "\n")
        smoke(payload / executables[0], version)
        if extension == "zip":
            shutil.make_archive(str(output / stem), "zip", scratch, stem)
        else:
            with tarfile.open(output / archive_name(tag, target), "w:xz", preset=9) as archive:
                archive.add(payload, arcname=stem)
    return output / archive_name(tag, target)


def source(tag, output, root=ROOT):
    version_from_tag(tag, root)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"vkraw-{tag}-source"
    with tempfile.TemporaryDirectory() as scratch:
        payload = Path(scratch) / stem
        payload.mkdir()
        tracked = Path(scratch) / "tracked.tar"
        subprocess.run(
            ["git", "archive", "--format=tar", f"--output={tracked}", "HEAD"],
            cwd=root, check=True,
        )
        with tarfile.open(tracked) as archive:
            archive.extractall(payload, filter="data")
        config = subprocess.check_output(
            ["cargo", "vendor", "--locked", "--versioned-dirs", "vendor"],
            cwd=payload, text=True,
        )
        (payload / ".cargo").mkdir(exist_ok=True)
        with (payload / ".cargo/config.toml").open("a") as file:
            file.write("\n" + config)
        subprocess.run(
            ["cargo", "metadata", "--locked", "--offline", "--format-version=1"],
            cwd=payload, check=True, stdout=subprocess.DEVNULL,
        )
        (payload / "SOURCE_COMMIT").write_text(git("rev-parse", "HEAD", root=root) + "\n")
        with tarfile.open(output / f"{stem}.tar.gz", "w:gz") as archive:
            archive.add(payload, arcname=stem)
    return output / f"{stem}.tar.gz"


def checksums(tag, output, root=ROOT):
    version_from_tag(tag, root)
    expected = {archive_name(tag, target) for target in TARGETS}
    expected.add(f"vkraw-{tag}-source.tar.gz")
    actual = {path.name for path in output.iterdir() if path.name != "SHA256SUMS"}
    if actual != expected:
        raise ValueError(f"release assets differ: missing={expected - actual}, extra={actual - expected}")
    lines = []
    for name in sorted(expected):
        with (output / name).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        lines.append(f"{digest}  {name}\n")
    (output / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


def verify_linux_elf(binary, dynamic_out, version_out,
                     allowed_libs=LINUX_ALLOWED_LIBS,
                     max_glibc=LINUX_MAX_GLIBC):
    needed = re.findall(r"Shared library: \[([^\]]+)\]", dynamic_out)
    unexpected = sorted(set(needed) - set(allowed_libs))
    if unexpected:
        raise ValueError(f"{binary}: unexpected shared libraries: {', '.join(unexpected)}")
    tags = re.findall(r"Name:\s+(GLIBC_\S+)", version_out)
    if not tags:
        raise ValueError(f"{binary}: no GLIBC version tags found")
    versions = []
    for tag in tags:
        match = re.fullmatch(r"GLIBC_([0-9]+(?:\.[0-9]+)*)", tag)
        if not match:
            raise ValueError(f"{binary}: unexpected GLIBC version tag: {tag}")
        versions.append(tuple(int(part) for part in match.group(1).split(".")))
    highest = max(versions)
    if highest > max_glibc:
        got = ".".join(map(str, highest))
        limit = ".".join(map(str, max_glibc))
        raise ValueError(f"{binary}: requires GLIBC_{got} > GLIBC_{limit}")
    return needed, highest


def verify_linux(binaries, allowed_libs=LINUX_ALLOWED_LIBS,
                 max_glibc=LINUX_MAX_GLIBC):
    results = []
    for binary in binaries:
        dynamic_out = subprocess.check_output(["readelf", "-dW", str(binary)], text=True)
        version_out = subprocess.check_output(["readelf", "-VW", str(binary)], text=True)
        needed, highest = verify_linux_elf(binary, dynamic_out, version_out,
                                           allowed_libs, max_glibc)
        results.append((str(binary), needed, highest))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["metadata", "package", "source", "checksums", "verify-linux"],
    )
    parser.add_argument("--tag")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--target", choices=TARGETS)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    parser.add_argument("binaries", nargs="*", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "metadata":
            values = metadata(args.tag, dry_run=args.dry_run)
            print(json.dumps(values))
            if output := os.environ.get("GITHUB_OUTPUT"):
                with open(output, "a", encoding="utf-8") as file:
                    for key, value in values.items():
                        file.write(f"{key}={value}\n")
        elif args.command == "verify-linux":
            if not args.binaries:
                parser.error("verify-linux requires at least one binary path")
            for binary, needed, highest in verify_linux(args.binaries):
                print(f"{binary}: NEEDED={needed}, max GLIBC={'.'.join(map(str, highest))}")
        elif args.command == "package":
            if not args.tag:
                parser.error("package requires --tag")
            if args.target is None:
                parser.error("package requires --target")
            check_host(args.target)
            print(package(args.tag, args.target, args.output.resolve()))
        elif args.command == "source":
            if not args.tag:
                parser.error("source requires --tag")
            print(source(args.tag, args.output.resolve()))
        else:
            if not args.tag:
                parser.error("checksums requires --tag")
            checksums(args.tag, args.output.resolve())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"release: {error}\n")


if __name__ == "__main__":
    main()
