"""Regression tests for scripts/check-release-docs.sh."""

from __future__ import annotations

import pathlib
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
        readme.write_text(
            readme.read_text(encoding="utf-8").replace(
                "releases/download/v0.5.0/install.sh",
                "releases/download/v0.4.0/install.sh",
            ),
            encoding="utf-8",
        )
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("install_url", res.stderr)

    def test_catches_additional_stale_version_flag(self) -> None:
        tmp = self._make_copy()
        readme = tmp / "README.md"
        readme.write_text(
            readme.read_text(encoding="utf-8") + "\n# stale example: --version v0.4.0\n",
            encoding="utf-8",
        )
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("version_flag", res.stderr)

    def test_catches_mismatched_docker_run_tag(self) -> None:
        tmp = self._make_copy()
        install = tmp / "docs" / "guide" / "install.md"
        text = install.read_text(encoding="utf-8")
        # Replace only the second occurrence (docker run) while leaving docker pull at v0.5.0
        idx = text.rfind("ghcr.io/shardiolabs/shardiokv:v0.5.0")
        self.assertGreater(idx, 0)
        mutated = (
            text[:idx]
            + "ghcr.io/shardiolabs/shardiokv:v0.4.0"
            + text[idx + len("ghcr.io/shardiolabs/shardiokv:v0.5.0") :]
        )
        install.write_text(mutated, encoding="utf-8")
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("ghcr_tag", res.stderr)

    def test_catches_version_suffix_typo(self) -> None:
        tmp = self._make_copy()
        gs = tmp / "docs" / "guide" / "getting-started.md"
        gs.write_text(
            gs.read_text(encoding="utf-8").replace("--version v0.5.0", "--version v0.5.01"),
            encoding="utf-8",
        )
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("version_flag", res.stderr)

    def test_catches_commented_pyproject_version(self) -> None:
        tmp = self._make_copy()
        py = tmp / "pyproject.toml"
        py.write_text(
            py.read_text(encoding="utf-8").replace(
                'version = "0.5.0"',
                'version = "0.4.0"\n# version = "0.5.0"',
                1,
            ),
            encoding="utf-8",
        )
        res = self._run(tmp)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("pyproject.toml", res.stderr)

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
