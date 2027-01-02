"""Release regressions without GitHub calls, tags in the real repo or GPU access."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.version = "1.2.3"
        self.manifest()
        for filename in ("README.md", "RELEASING.md", "TESTING.md", "THIRD_PARTY.md", "LICENSE-MIT", "LICENSE-APACHE", "Cargo.lock"):
            (self.root / filename).write_text(filename + "\n")
        for directory in ("docs", "licenses"):
            (self.root / directory).mkdir()
            (self.root / directory / "notice.txt").write_text("retained notice\n")
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Release test")
        self.git("config", "user.email", "release-test@example.invalid")
        for target in release.TARGETS:
            for path in release.contents(target)[1]:
                (self.root / path).parent.mkdir(parents=True, exist_ok=True)
                (self.root / path).write_text(path + "\n")
        self.commit()
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("tag", "-a", "v1.2.3", "-m", "Release test")

    def git(self, *args):
        return release.git(*args, root=self.root)

    def manifest(self):
        (self.root / "Cargo.toml").write_text(
            f'[workspace.package]\nversion = "{self.version}"\n'
        )

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-q", "-m", "test fixture")

    def test_annotated_tag_matches_version_and_main(self):
        values = release.metadata("v1.2.3", self.root)
        self.assertEqual(values["sha"], self.git("rev-parse", "HEAD"))
        self.assertEqual(values["version"], "1.2.3")
        self.assertEqual(values["prerelease"], "false")

    def test_prerelease_and_build_metadata(self):
        self.version = "1.2.3-rc.1+build.7"
        self.manifest()
        self.assertEqual(release.version_from_tag(f"v{self.version}", self.root),
                         (self.version, True))

    def test_invalid_or_mismatched_versions(self):
        for tag in ("1.2.3", "v1", "v01.2.3", "v1.2.4", "v1.2.3-rc.01",
                    "v1.2.3/unsafe", "v1.2.3\ntag=other", "v1.2.3-"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                release.version_from_tag(tag, self.root)

    def test_unmerged_commit_is_rejected(self):
        (self.root / "unmerged").write_text("new commit")
        self.commit()
        self.git("tag", "-f", "v1.2.3")
        with self.assertRaises(subprocess.CalledProcessError):
            release.metadata("v1.2.3", self.root)

    def test_wrong_checkout_is_rejected(self):
        (self.root / "later").write_text("another commit")
        self.commit()
        with self.assertRaisesRegex(ValueError, "checked-out commit"):
            release.metadata("v1.2.3", self.root)

    def test_missing_tag_is_rejected(self):
        self.git("tag", "-d", "v1.2.3")
        with self.assertRaises(subprocess.CalledProcessError):
            release.metadata("v1.2.3", self.root)

    def built(self, target):
        # Script fixtures allow startup/version failure tests on Unix without Rust.
        built = self.root / "built"
        for name in release.contents(target)[0]:
            self.fixture_binary(built / name)
        return built

    def fixture_binary(self, binary):
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then\n'
                          '  echo "vkraw 1.2.3"\n'
                          'elif [ "$1" = "--help" ] || [ "$1 $2" = "gui --help" ]; then\n  exit 0\n'
                          'else\n  exit 1\nfi\n')
        binary.chmod(0o755)
        return binary

    @unittest.skipIf(os.name == "nt", "Unix executable fixture")
    @unittest.skipUnless(os.name == "posix", "requires a POSIX shell")
    def test_build_recognizes_windows_exe_even_when_both_names_resolve(self):
        # Git Bash resolves a test for vkraw to vkraw.exe as well.
        target = self.root / "target"
        profile = target / "optimized"
        profile.mkdir(parents=True)
        (profile / "vkraw.exe").write_bytes(b"gui")
        (profile / "vkraw").symlink_to("vkraw.exe")
        cargo = self.root / "cargo"
        cargo.write_text(
            '#!/bin/sh\nif [ "$6" = vkraw-win-stub ]; then\n'
            '    printf stub > "$CARGO_TARGET_DIR/optimized/vkraw-com.exe"\nfi\n'
        )
        cargo.chmod(0o755)
        output = self.root / "built"
        subprocess.run(
            ["sh", release.ROOT / "build", "--optimized", output],
            env=dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}",
                     CARGO_TARGET_DIR=str(target)),
            check=True, capture_output=True,
        )
        self.assertEqual((output / "vkraw.exe").read_bytes(), b"gui")
        self.assertEqual((output / "vkraw.com").read_bytes(), b"stub")

    def test_tar_preserves_executable_docs_notices_and_metadata(self):
        target = "x86_64-unknown-linux-gnu"
        output = self.root / "dist"
        (self.root / "docs/book").mkdir()
        (self.root / "docs/book/index.html").write_text("local preview")
        archive_path = release.package("v1.2.3", target, output, self.built(target), self.root)
        stem = "vkraw-v1.2.3-linux-x86_64"
        self.assertEqual(archive_path.name, f"{stem}.tar.xz")
        with tarfile.open(archive_path, "r:xz") as archive:
            self.assertEqual(archive.getmember(f"{stem}/vkraw").mode & 0o777, 0o755)
            archive.extractall(self.root / "extracted", filter="data")
        payload = self.root / "extracted" / stem
        release.smoke(payload / "vkraw", "1.2.3")
        self.assertTrue((payload / "vkraw.desktop").is_file())
        self.assertFalse((payload / "docs/book").exists())
        self.assertTrue((payload / "docs/src/usage/macos.md").is_file())
        self.assertFalse((payload / "README-macOS.txt").exists())
        self.assertEqual((payload / "licenses/notice.txt").read_text(), "retained notice\n")
        self.assertTrue((payload / "RELEASING.md").is_file())
        info = json.loads((payload / "BUILD.json").read_text())
        self.assertEqual(info["commit"], self.git("rev-parse", "HEAD"))
        self.assertEqual(info["target"], target)
        self.assertEqual(info["features"], ["vulkan"])

    @unittest.skipIf(os.name == "nt", "Unix executable fixture")
    def test_macos_archives_hold_the_whole_application_and_its_readme(self):
        for target in ("x86_64-apple-darwin", "aarch64-apple-darwin"):
            built = self.built(target)
            (built / "vkraw.app/Contents/Info.plist").write_text("plist fixture\n")
            archive_path = release.package("v1.2.3", target, self.root / "dist", built, self.root)
            stem = f"vkraw-v1.2.3-{target}"
            with tarfile.open(archive_path, "r:xz") as archive:
                names = archive.getnames()
                readme = archive.extractfile(f"{stem}/README-macOS.txt").read()
                self.assertEqual(readme, (self.root / "docs/src/usage/macos.md").read_bytes())
                member = archive.getmember(f"{stem}/vkraw.app/Contents/MacOS/vkraw")
                self.assertEqual(member.mode & 0o777, 0o755)
            self.assertIn(f"{stem}/vkraw.app/Contents/Info.plist", names)
            self.assertIn(f"{stem}/README-macOS.txt", names)
            self.assertNotIn(f"{stem}/vkraw", names)

    def test_windows_zip_has_exes_and_notices(self):
        target = "x86_64-pc-windows-msvc"
        # Inspect the Windows archive on any host; real startup is checked on Windows.
        with patch("release.smoke"):
            archive_path = release.package("v1.2.3", target, self.root / "dist",
                                           self.built(target), self.root)
        stem = f"vkraw-v1.2.3-{target}"
        with zipfile.ZipFile(archive_path) as archive:
            for name in ("vkraw.exe", "vkraw.com"):
                self.assertEqual(archive.read(f"{stem}/{name}"),
                                 (self.root / "built" / name).read_bytes())
            self.assertEqual(archive.read(f"{stem}/licenses/notice.txt"), b"retained notice\n")
            self.assertEqual(json.loads(archive.read(f"{stem}/BUILD.json"))["target"], target)

    @unittest.skipIf(os.name == "nt", "Unix executable fixture")
    def test_wrong_binary_version_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "binary version"):
            fixture = self.fixture_binary(self.root / "fixture")
            release.smoke(fixture, "1.2.4")

    def test_missing_binary_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            release.package("v1.2.3", "x86_64-unknown-linux-gnu", self.root / "dist",
                            self.root / "missing", self.root)

    def release_assets(self):
        output = self.root / "dist"
        output.mkdir()
        for target in release.TARGETS:
            (output / release.archive_name("v1.2.3", target)).write_bytes(target.encode())
        (output / "vkraw-v1.2.3-source.tar.gz").write_bytes(b"source fixture")
        return output

    def test_checksums_cover_all_assets_and_are_repeatable(self):
        output = self.release_assets()
        release.checksums("v1.2.3", output, self.root)
        manifest = (output / "SHA256SUMS").read_text()
        self.assertEqual(len(manifest.splitlines()), 5)
        self.assertIn("  vkraw-v1.2.3-linux-x86_64.tar.xz\n", manifest)
        for line in manifest.splitlines():
            digest, name = line.split("  ")
            self.assertEqual(digest, hashlib.sha256((output / name).read_bytes()).hexdigest())
        release.checksums("v1.2.3", output, self.root)
        self.assertEqual((output / "SHA256SUMS").read_text(), manifest)

    def test_missing_platform_prevents_checksum_publication(self):
        output = self.release_assets()
        (output / release.archive_name("v1.2.3", "aarch64-apple-darwin")).unlink()
        with self.assertRaisesRegex(ValueError, "missing="):
            release.checksums("v1.2.3", output, self.root)
        self.assertFalse((output / "SHA256SUMS").exists())

    def test_unexpected_asset_is_rejected(self):
        output = self.release_assets()
        (output / "unexpected.zip").write_bytes(b"wrong asset")
        with self.assertRaisesRegex(ValueError, "extra="):
            release.checksums("v1.2.3", output, self.root)

    def test_dry_run_metadata_does_not_require_tag(self):
        self.git("tag", "-d", "v1.2.3")
        values = release.metadata(root=self.root, dry_run=True)
        self.assertEqual(values["tag"], "v1.2.3")
        self.assertEqual(values["version"], "1.2.3")
        self.assertEqual(values["sha"], self.git("rev-parse", "HEAD"))
        self.assertEqual(values["prerelease"], "false")

    def test_verify_linux_elf_accepts_manylinux_2_28_binary(self):
        dynamic = (
            " 0x0000000000000001 (NEEDED) Shared library: [libgcc_s.so.1]\n"
            " 0x0000000000000001 (NEEDED) Shared library: [libm.so.6]\n"
            " 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]\n"
            " 0x0000000000000001 (NEEDED) Shared library: [ld-linux-x86-64.so.2]\n"
        )
        version = (
            "  0x0020:   Name: GLIBC_2.17  Flags: none  Version: 3\n"
            "  0x0030:   Name: GLIBC_2.28  Flags: none  Version: 4\n"
        )
        needed, highest = release.verify_linux_elf("vkraw", dynamic, version)
        self.assertEqual(needed, ["libgcc_s.so.1", "libm.so.6", "libc.so.6", "ld-linux-x86-64.so.2"])
        self.assertEqual(highest, (2, 28))

    def test_verify_linux_elf_rejects_newer_glibc(self):
        dynamic = " 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]\n"
        version = "  0x0020:   Name: GLIBC_2.35  Flags: none  Version: 3\n"
        with self.assertRaisesRegex(ValueError, "GLIBC_2.35 > GLIBC_2.28"):
            release.verify_linux_elf("vkraw", dynamic, version)

    def test_verify_linux_elf_rejects_unexpected_shared_library(self):
        dynamic = (
            " 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]\n"
            " 0x0000000000000001 (NEEDED) Shared library: [libX11.so.6]\n"
        )
        version = "  0x0020:   Name: GLIBC_2.28  Flags: none  Version: 3\n"
        with self.assertRaisesRegex(ValueError, "unexpected shared libraries: libX11.so.6"):
            release.verify_linux_elf("vkraw-gui", dynamic, version)


if __name__ == "__main__":
    unittest.main()
