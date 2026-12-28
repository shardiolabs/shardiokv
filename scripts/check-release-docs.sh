#!/usr/bin/env bash
# Verify that user-facing docs, release notes, and packaging manifests match
# the workspace version in Cargo.toml, and catch stale version pins or internal
# jargon in public guides.
#
# Usage: scripts/check-release-docs.sh [repo_root]
set -euo pipefail

root="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

python3 - "$root" <<'PY'
import pathlib
import re
import sys

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    tomllib = None

root = pathlib.Path(sys.argv[1]).resolve()
failures: list[str] = []


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    failures.append(msg)


def parse_toml_version(path: pathlib.Path, section_path: tuple[str, ...]) -> str | None:
    if not path.is_file():
        fail(f"{path.relative_to(root)} is missing")
        return None
    raw = path.read_text(encoding="utf-8")
    if tomllib is not None:
        try:
            data = tomllib.loads(raw)
        except Exception as exc:
            fail(f"{path.relative_to(root)}: invalid TOML ({exc})")
            return None
        node = data
        for key in section_path:
            if not isinstance(node, dict) or key not in node:
                fail(f"{path.relative_to(root)}: missing [{'.'.join(section_path)}].version")
                return None
            node = node[key]
        val = node.get("version") if isinstance(node, dict) else None
        if not isinstance(val, str) or not val:
            fail(f"{path.relative_to(root)}: missing [{'.'.join(section_path)}].version")
            return None
        return val

    target = ".".join(section_path)
    in_section = False
    for line in raw.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_section = stripped[1:-1].strip() == target
            continue
        if in_section:
            m = re.match(r'^version\s*=\s*"([^"]+)"\s*$', stripped)
            if m:
                return m.group(1)
    fail(f"{path.relative_to(root)}: missing [{target}].version")
    return None


ver = parse_toml_version(root / "Cargo.toml", ("workspace", "package"))
if not ver:
    sys.exit(1)

py_ver = parse_toml_version(root / "pyproject.toml", ("project",))
if py_ver and py_ver != ver:
    fail(f"pyproject.toml [project].version is {py_ver!r}, expected {ver!r}")

# Regexes matching pinned release artifacts / flags (capture full token after v
# so suffixes like v0.5.01 are caught as mismatches).
VER_TOKEN = r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+.][0-9A-Za-z.-]+|[0-9A-Za-z]+)*"
PATTERNS = {
    "install_url": re.compile(
        rf"releases/download/v({VER_TOKEN})/install\.sh(?![0-9A-Za-z._-])"
    ),
    "version_flag": re.compile(
        rf"--version\s+v({VER_TOKEN})(?![0-9A-Za-z._-])"
    ),
    "wheel_url": re.compile(
        rf"releases/download/v({VER_TOKEN})/shardiokv-({VER_TOKEN})-py3-none-any\.whl(?![0-9A-Za-z._-])"
    ),
    "ghcr_tag": re.compile(
        rf"ghcr\.io/shardiolabs/shardiokv:v({VER_TOKEN})(?![0-9A-Za-z._-])"
    ),
    "support_matrix": re.compile(
        rf"^##\s+`v({VER_TOKEN})`\s+Support Matrix\b", re.MULTILINE
    ),
}


def check_doc_pins(rel: str, required: tuple[str, ...]) -> None:
    path = root / rel
    if not path.is_file():
        fail(f"{rel} is missing")
        return
    text = path.read_text(encoding="utf-8")
    counts = {k: 0 for k in PATTERNS}

    for kind, regex in PATTERNS.items():
        for match in regex.finditer(text):
            counts[kind] += 1
            groups = match.groups()
            if any(g != ver for g in groups):
                found = ", ".join(f"v{g}" for g in groups)
                fail(f"{rel}: stale/mismatched {kind} ({found}; expected v{ver}): {match.group(0)}")

    for req in required:
        if counts[req] == 0:
            fail(f"{rel}: missing required {req} pin for v{ver}")


# 1. Exact version parity across user-facing docs, guides, and current release notes
check_doc_pins("README.md", ("install_url", "version_flag", "wheel_url", "support_matrix"))
check_doc_pins("docs/guide/install.md", ("install_url", "version_flag", "wheel_url", "ghcr_tag"))
check_doc_pins("docs/guide/getting-started.md", ("install_url", "version_flag", "wheel_url"))
for extra_guide in (
    "docs/guide/engines.md",
    "docs/guide/codecs-and-tuning.md",
    "docs/guide/security-and-isolation.md",
    "docs/guide/benchmarks.md",
):
    check_doc_pins(extra_guide, ())

notes_rel = f"docs/operations/release-notes-{ver}.md"
notes_path = root / notes_rel
if not notes_path.is_file() or notes_path.stat().st_size == 0:
    fail(f"{notes_rel} is missing or empty")
else:
    check_doc_pins(notes_rel, ())

# 2. Exact CHANGELOG and status runbook headings
changelog = root / "CHANGELOG.md"
if not changelog.is_file():
    fail("CHANGELOG.md is missing")
elif not re.search(rf"^## \[{re.escape(ver)}\](?:\s|$)", changelog.read_text(encoding="utf-8"), re.MULTILINE):
    fail(f"CHANGELOG.md: missing heading '## [{ver}]'")

status_doc = root / "docs/runbooks/current-status.md"
if not status_doc.is_file():
    fail("docs/runbooks/current-status.md is missing")
elif not re.search(rf"^## {re.escape(ver)}(?:\s|$)", status_doc.read_text(encoding="utf-8"), re.MULTILINE):
    fail(f"docs/runbooks/current-status.md: missing heading '## {ver} ...'")

# 3. Every expected public guide must exist and stay free of internal jargon/hostnames
public_guides = (
    "README.md",
    "docs/guide/getting-started.md",
    "docs/guide/install.md",
    "docs/guide/engines.md",
    "docs/guide/codecs-and-tuning.md",
    "docs/guide/security-and-isolation.md",
    "docs/guide/benchmarks.md",
)
phase_re = re.compile(r"\bphase\s+[12]\b", re.IGNORECASE)
host_re = re.compile(r"\bspark-[0-9a-f]{4}\b")

for rel in public_guides:
    path = root / rel
    if not path.is_file():
        fail(f"expected public guide {rel} is missing")
        continue
    text = path.read_text(encoding="utf-8")
    if phase_re.search(text):
        fail(f"{rel} contains internal 'Phase 1/2' phrasing; describe the feature in user terms instead")
    if host_re.search(text):
        fail(f"{rel} contains an internal lab hostname")

if failures:
    print(f"check-release-docs: {len(failures)} error(s) found for v{ver}.", file=sys.stderr)
    print(
        "See docs/operations/releasing.md for the full release & labs.shardio.ai sync checklist.",
        file=sys.stderr,
    )
    sys.exit(1)

print(f"check-release-docs: OK (v{ver} docs, manifests, release notes, and public guides in sync)")
PY
