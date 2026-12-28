#!/usr/bin/env bash
# Verify that user-facing docs, release notes, and packaging manifests match
# the workspace version in Cargo.toml, and catch internal jargon in public guides.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

ver="$(awk '
  /^\[workspace\.package\]/ { in_pkg = 1; next }
  /^\[/ { in_pkg = 0 }
  in_pkg && /^version[[:space:]]*=/ {
    gsub(/^[^"]*"|".*$/, "")
    print
    exit
  }
' Cargo.toml)"

if [ -z "$ver" ]; then
  echo "FAIL: could not extract [workspace.package].version from Cargo.toml" >&2
  exit 1
fi

failures=0
fail() {
  echo "FAIL: $*" >&2
  failures=$((failures + 1))
}

require_match() {
  local file="$1" needle="$2" desc="$3"
  if [ ! -f "$file" ]; then
    fail "$file is missing (expected $desc)"
    return
  fi
  if ! grep -Fq -- "$needle" "$file"; then
    fail "$file is out of sync with v$ver: missing $desc ($needle)"
  fi
}

# 1. Version parity across manifests and user-facing docs
require_match "pyproject.toml" "version = \"$ver\"" "pyproject.toml version"
require_match "README.md" "--version v$ver" "README installer pinned version"
require_match "README.md" "shardiokv-${ver}-py3-none-any.whl" "README wheel URL"
require_match "README.md" "## \`v$ver\` Support Matrix" "README support matrix heading"
require_match "docs/guide/install.md" "--version v$ver" "install guide pinned version"
require_match "docs/guide/install.md" "shardiokv-${ver}-py3-none-any.whl" "install guide wheel URL"
require_match "docs/guide/install.md" "ghcr.io/shardiolabs/shardiokv:v$ver" "install guide GHCR tag"
require_match "docs/guide/getting-started.md" "--version v$ver" "getting-started installer pinned version"
require_match "docs/guide/getting-started.md" "shardiokv-${ver}-py3-none-any.whl" "getting-started wheel URL"
require_match "CHANGELOG.md" "## [$ver]" "CHANGELOG entry"
require_match "docs/runbooks/current-status.md" "$ver" "current-status runbook entry"

notes="docs/operations/release-notes-${ver}.md"
if [ ! -s "$notes" ]; then
  fail "$notes is missing or empty"
fi

# 2. Keep internal milestone labels and lab hostnames out of new-user guides
public_guides=(
  "README.md"
  "docs/guide/getting-started.md"
  "docs/guide/install.md"
  "docs/guide/engines.md"
  "docs/guide/codecs-and-tuning.md"
  "docs/guide/security-and-isolation.md"
)
for guide in "${public_guides[@]}"; do
  [ -f "$guide" ] || continue
  if grep -Eni '\bphase[[:space:]]+[12]\b' "$guide" >/dev/null; then
    fail "$guide contains internal 'Phase 1/2' phrasing; describe the feature in user terms instead"
  fi
  if grep -En 'spark-[0-9a-f]{4}' "$guide" >/dev/null; then
    fail "$guide contains an internal lab hostname"
  fi
done

if [ "$failures" -gt 0 ]; then
  echo "check-release-docs: $failures error(s) found for v$ver." >&2
  echo "See docs/operations/releasing.md for the full release & labs.shardio.ai sync checklist." >&2
  exit 1
fi

echo "check-release-docs: OK (v$ver docs, manifests, release notes, and public guides in sync)"
