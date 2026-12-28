"""Regression tests for scripts/check-release-docs.sh."""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check-release-docs.sh"

FIXTURE_FILES = (
    "Cargo.toml",
    "pyproject.toml",
    "README.md",
    "CHANGELOG.md",
    "docs/runbooks/current-status.md",
    "docs/guide/getting-started.md",
    "docs/guide/install.md",
    "docs/guide/engines.md",
    "docs/guide/codecs-and-tuning.md",
    "docs/guide/security-and-isolation.md",
    "docs/guide/benchmarks.md",
)


def _current_workspace_version() -> str:
    raw = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    in_pkg = False
    for line in raw.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_pkg = stripped == "[workspace.package]"
            continue
        if in_pkg:
            m = re.match(r'^version\s*=\s*"([^"]+)"\s*$', stripped)
            if m:
                return m.group(1)
    raise AssertionError("could not find [workspace.package].version in Cargo.toml")


CURRENT_VERSION = _current_workspace_version()
STALE_VERSION = "0.0.1" if CURRENT_VERSION != "0.0.1" else "0.0.2"


class CheckReleaseDocsTests(unittest.TestCase):
    def _make_copy(self) -> pathlib.Path:
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="shardiokv-docs-check-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        for rel in FIXTURE_FILES:
            src = REPO_ROOT / rel
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        for notes in (REPO_ROOT / "docs" / "operations").glob("release-notes-*.md"):
            dst = tmp / "docs" / "operations" / notes.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(notes, dst)
        return tmp

    def _run(self, root: pathlib.Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SCRIPT), str(root)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_repo_passes(self) -> None:
        res = self._run(REPO_ROOT)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("check-release-docs: OK", res.stdout)

    def test_catches_stale_download_directory(self) -> None:
        tmp = self._make_copy()
        readme = tmp / "README.md"
        original = readme.read_text(encoding="utf-8")
        mutated = original.replace(
            f"releases/download/v{CURRENT_VERSION}/install.sh",
            f"releases/download/v{STALE_VERSION}/install.sh",
        )
        self.assertNotEqual(mutated, original)
        readme.write_text(mutated, encoding="utf-8")
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("install_url", res.stderr)

    def test_catches_additional_stale_version_flag(self) -> None:
        tmp = self._make_copy()
        readme = tmp / "README.md"
        readme.write_text(
            readme.read_text(encoding="utf-8")
            + f"\n# stale example: --version v{STALE_VERSION}\n",
            encoding="utf-8",
        )
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("version_flag", res.stderr)

    def test_catches_mismatched_docker_run_tag(self) -> None:
        tmp = self._make_copy()
        install = tmp / "docs" / "guide" / "install.md"
        original = install.read_text(encoding="utf-8")
        needle = f"ghcr.io/shardiolabs/shardiokv:v{CURRENT_VERSION}"
        idx = original.rfind(needle)
        self.assertGreater(idx, 0)
        mutated = (
            original[:idx]
            + f"ghcr.io/shardiolabs/shardiokv:v{STALE_VERSION}"
            + original[idx + len(needle) :]
        )
        self.assertNotEqual(mutated, original)
        install.write_text(mutated, encoding="utf-8")
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("ghcr_tag", res.stderr)

    def test_catches_version_suffix_typo(self) -> None:
        tmp = self._make_copy()
        gs = tmp / "docs" / "guide" / "getting-started.md"
        original = gs.read_text(encoding="utf-8")
        mutated = original.replace(
            f"--version v{CURRENT_VERSION}",
            f"--version v{CURRENT_VERSION}1",
        )
        self.assertNotEqual(mutated, original)
        gs.write_text(mutated, encoding="utf-8")
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("version_flag", res.stderr)

    def test_catches_commented_pyproject_version(self) -> None:
        tmp = self._make_copy()
        py = tmp / "pyproject.toml"
        original = py.read_text(encoding="utf-8")
        mutated = original.replace(
            f'version = "{CURRENT_VERSION}"',
            f'version = "{STALE_VERSION}"\n# version = "{CURRENT_VERSION}"',
            1,
        )
        self.assertNotEqual(mutated, original)
        py.write_text(mutated, encoding="utf-8")
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("pyproject.toml", res.stderr)

    def test_catches_stale_pins_in_other_public_guides(self) -> None:
        tmp = self._make_copy()
        engines = tmp / "docs" / "guide" / "engines.md"
        engines.write_text(
            engines.read_text(encoding="utf-8")
            + f"\n# stale wheel: releases/download/v{STALE_VERSION}/shardiokv-{STALE_VERSION}-py3-none-any.whl\n",
            encoding="utf-8",
        )
        benchmarks = tmp / "docs" / "guide" / "benchmarks.md"
        benchmarks.write_text(
            benchmarks.read_text(encoding="utf-8")
            + f"\n# stale installer: --version v{STALE_VERSION}\n",
            encoding="utf-8",
        )
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("docs/guide/engines.md", res.stderr)
        self.assertIn("docs/guide/benchmarks.md", res.stderr)

    def test_catches_missing_guide_and_phase_jargon(self) -> None:
        tmp = self._make_copy()
        (tmp / "docs" / "guide" / "benchmarks.md").unlink()
        engines = tmp / "docs" / "guide" / "engines.md"
        engines.write_text(
            engines.read_text(encoding="utf-8") + "\nPhase 2 offload details.\n",
            encoding="utf-8",
        )
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("docs/guide/benchmarks.md", res.stderr)
        self.assertIn("Phase 1/2", res.stderr)


if __name__ == "__main__":
    unittest.main()
