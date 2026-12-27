#!/usr/bin/env bash
# Local, CI-free verification of the shardiokv release tarball and installer.
#
#   scripts/verify-packaging.sh [TARBALL]
#
# 1. shellcheck over packaging and release scripts (if available; set
#    SHELLCHECK to override or SHARDIOKV_VERIFY_STRICT=1 to fail if absent).
# 2. Build twice with packaging/release.sh and compare archive bytes (or inspect
#    the TARBALL argument).
# 3. Verify exact tarball entries, 0/0 ownership, file modes, no symlinks or
#    bytecode, .tar.gz.sha256, release SHA256SUMS, and inner SHA256SUMS.
# 4. Verify shardiokv-daemon --version matches BUILDINFO, BUILDINFO's glibc
#    versions match `objdump -p` across all shipped ELF binaries, all ELFs are
#    stripped, and shardiokv-llamacpp-slot resolves libshardiokv_client.so via
#    its $ORIGIN/../lib RPATH.
# 5. Verify no builder-identifying paths ($HOME, $CARGO_HOME, checkout, target
#    dir) leak into any shipped binary.
# 6. Exercise packaging/install.sh against a file:// release holding the tarball
#    (install, verify binary execution, and verify --uninstall cleans every
#    installed file).
set -euo pipefail

root=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)
cd "$root"

failures=0
skipped=()
fail() { echo "FAIL: $*" >&2; failures=$((failures + 1)); }
pass() { echo "ok:   $*"; }
skip() { echo "SKIP: $*" >&2; skipped+=("$*"); }

work=$(mktemp -d "${TMPDIR:-/tmp}/shardiokv-verify-packaging.XXXXXX")
trap 'rm -rf "$work"' EXIT

# --- 1. shellcheck -----------------------------------------------------------
shellcheck_bin=${SHELLCHECK:-$(command -v shellcheck || true)}
if [ -n "$shellcheck_bin" ]; then
  shell_targets=(packaging/release.sh packaging/install.sh scripts/verify-packaging.sh)
  if [ -f scripts/ci-local.sh ]; then
    shell_targets+=(scripts/ci-local.sh)
  fi
  if "$shellcheck_bin" "${shell_targets[@]}"; then
    pass "shellcheck"
  else
    fail "shellcheck"
  fi
else
  skip "shellcheck not found (set SHELLCHECK)"
fi

# --- 2. build or take the tarball --------------------------------------------
if [ $# -ge 1 ]; then
  tarball=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
  reproducible=unchecked
else
  export SHARDIOKV_RELEASE_ALLOW_DIRTY=1
  tarball=$(packaging/release.sh "$work/out1" | tail -n 1)
  second=$(packaging/release.sh "$work/out2" | tail -n 1)
  if cmp -s "$tarball" "$second"; then
    reproducible=yes
    pass "two builds produced identical tarballs"
  else
    reproducible=no
    fail "two builds of the same tree produced different tarballs"
  fi
fi
name=$(basename "$tarball" .tar.gz)
tar -xzf "$tarball" -C "$work"
pkg="$work/$name"

# --- 3. tarball contents, modes, checksums -----------------------------------
expected="$work/expected"
actual="$work/actual"
{
  printf '%s\n' \
    bin/shardiokv \
    bin/shardiokv-daemon \
    bin/shardiokv-llamacpp-slot \
    lib/libshardiokv_client.so \
    include/shardiokv.h \
    LICENSE \
    NOTICE \
    BUILDINFO \
    SHA256SUMS
  git ls-files -- packaging/systemd
} >"$work/files"
{
  echo "$name/"
  while IFS= read -r path; do
    echo "$name/$path"
    dir=$(dirname "$path")
    while [ "$dir" != . ]; do
      echo "$name/$dir/"
      dir=$(dirname "$dir")
    done
  done <"$work/files"
} | LC_ALL=C sort -u >"$expected"
tar -tzf "$tarball" | LC_ALL=C sort >"$actual"
if diff -u "$expected" "$actual" >"$work/contents.diff"; then
  pass "tarball entries match the expected set ($(wc -l <"$actual") entries)"
else
  fail "tarball entries differ from the expected set (- expected, + actual):"
  cat "$work/contents.diff" >&2
fi

mode_problems=$(tar --numeric-owner -tvzf "$tarball" | awk -v pkg="$name/" '
  {
    perms = $1; owner = $2; path = $6
    rel = substr(path, length(pkg) + 1)
    if (owner != "0/0") print "owner " owner ": " path
    if (perms ~ /^l/ || perms ~ /^h/) print "link: " path
    if (path ~ /__pycache__|\.py[co]$/) print "bytecode: " path
    if (rel == "bin/shardiokv" || rel == "bin/shardiokv-daemon" || rel == "bin/shardiokv-llamacpp-slot" || rel == "lib/libshardiokv_client.so") {
      want = "-rwxr-xr-x"
    } else {
      want = (perms ~ /^d/) ? "drwxr-xr-x" : "-rw-r--r--"
    }
    if (perms != want) print "mode " perms " (want " want "): " path
  }')
if [ -z "$mode_problems" ]; then
  pass "owners 0/0, expected modes, no links or bytecode"
else
  fail "owner/mode problems:"
  echo "$mode_problems" >&2
fi

if (cd "$(dirname "$tarball")" && sha256sum -c --quiet "$name.tar.gz.sha256"); then
  pass "$name.tar.gz.sha256"
else
  fail "$name.tar.gz.sha256 does not verify"
fi
release_dir=$(dirname "$tarball")
if [ -f "$release_dir/SHA256SUMS" ]; then
  if (cd "$release_dir" && sha256sum -c --quiet SHA256SUMS) &&
    grep -q "  $name.tar.gz\$" "$release_dir/SHA256SUMS" && grep -q '  install.sh$' "$release_dir/SHA256SUMS"; then
    pass "release SHA256SUMS covers the tarball and install.sh"
  else
    fail "release SHA256SUMS does not verify or misses the tarball or install.sh"
  fi
fi
if (cd "$pkg" && sha256sum -c --quiet SHA256SUMS); then
  pass "inner SHA256SUMS"
else
  fail "inner SHA256SUMS does not verify"
fi
listed=$(cd "$pkg" && find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort)
if [ "$listed" = "$(awk '{print $2}' "$pkg/SHA256SUMS" | LC_ALL=C sort)" ]; then
  pass "inner SHA256SUMS covers every shipped file"
else
  fail "inner SHA256SUMS does not list exactly the shipped files"
fi

# --- 4. binaries, glibc floor, strip, RPATH ----------------------------------
version=$(sed -n 's/^version: //p' "$pkg/BUILDINFO")
if [ "$("$pkg/bin/shardiokv" --version)" = "shardiokv $version" ] &&
  [ "$("$pkg/bin/shardiokv-daemon" --version)" = "shardiokv $version" ]; then
  pass "bin/shardiokv and compat alias report $version"
else
  fail "bin/shardiokv --version does not report BUILDINFO version $version"
fi

elfs=(
  "$pkg/bin/shardiokv"
  "$pkg/lib/libshardiokv_client.so"
  "$pkg/bin/shardiokv-llamacpp-slot"
)

glibc_required=$(sed -n 's/^glibc_required: //p' "$pkg/BUILDINFO")
glibc_warns_below=$(sed -n 's/^glibc_warns_below: //p' "$pkg/BUILDINFO")
if command -v objdump >/dev/null; then
  glibc_refs=""
  for elf in "${elfs[@]}"; do
    glibc_refs+=$(LC_ALL=C objdump -p "$elf" |
      awk '$1 ~ /^0x[0-9a-f]+$/ && $4 ~ /^GLIBC_/ { print substr($4, 7), ($2 == "0x02" ? "weak" : "hard") }')
    glibc_refs+=$'\n'
  done
  need_hard=$(printf '%s\n' "$glibc_refs" | awk '$2 == "hard" { print $1 }' | sort -V | tail -n 1)
  need_any=$(printf '%s\n' "$glibc_refs" | awk 'NF > 0 { print $1 }' | sort -V | tail -n 1)
  if [ -n "$need_hard" ] && [ "$glibc_required" = "$need_hard" ] && [ "$glibc_warns_below" = "$need_any" ]; then
    pass "BUILDINFO records glibc floor (required $glibc_required, warns below $glibc_warns_below)"
  else
    fail "BUILDINFO glibc_required '$glibc_required' / glibc_warns_below '$glibc_warns_below' differ from ELFs ${need_hard:-none} / ${need_any:-none}"
  fi
else
  skip "objdump not found; BUILDINFO glibc versions not checked"
fi

if command -v readelf >/dev/null; then
  unstripped=()
  for elf in "${elfs[@]}"; do
    if readelf -S "$elf" | grep -q '\.symtab'; then
      unstripped+=("$(basename "$elf")")
    fi
  done
  if [ "${#unstripped[@]}" -eq 0 ]; then
    pass "all shipped ELFs are stripped"
  else
    fail "unstripped ELFs: ${unstripped[*]}"
  fi
else
  skip "readelf not found; strip not checked"
fi

if command -v ldd >/dev/null; then
  resolved=$(ldd "$pkg/bin/shardiokv-llamacpp-slot" | awk '$1 == "libshardiokv_client.so" && $2 == "=>" { print $3; exit }')
  if [ -n "$resolved" ] && [ "$(realpath -m "$resolved")" = "$(realpath -m "$pkg/lib/libshardiokv_client.so")" ]; then
    pass "shardiokv-llamacpp-slot resolves libshardiokv_client.so via \$ORIGIN/../lib"
  else
    fail "shardiokv-llamacpp-slot resolved libshardiokv_client.so to '${resolved:-none}', expected $pkg/lib/libshardiokv_client.so"
  fi
else
  skip "ldd not found; RPATH resolution not checked"
fi

# --- 5. no builder paths leaked ----------------------------------------------
cargo_home_check=${CARGO_HOME:-$HOME/.cargo}
target_dir_check=$(realpath -m "${CARGO_TARGET_DIR:-$root/target}")
target_home_remap=$target_dir_check
case "$target_dir_check" in
  "$HOME"/*) target_home_remap="/home/${target_dir_check#"$HOME"/}" ;;
esac
bin_leaks=()
for elf in "${elfs[@]}"; do
  for pattern in "$HOME" "$cargo_home_check" "$root" "$target_dir_check" "$target_home_remap"; do
    [ -n "$pattern" ] || continue
    if strings "$elf" | grep -F -- "$pattern" >/dev/null; then
      bin_leaks+=("$(basename "$elf"):$pattern")
    fi
  done
done
if [ "${#bin_leaks[@]}" -eq 0 ]; then
  pass "shipped ELFs contain no builder \$HOME, \$CARGO_HOME, checkout, or target paths"
else
  fail "shipped ELFs leak builder paths: ${bin_leaks[*]}"
fi

# --- 6. systemd unit invariants + install.sh roundtrip -----------------------
service_value() {
  awk -v key="$2" '
    /^\[/ { section = $0; next }
    section == "[Service]" && index($0, key "=") == 1 { value = substr($0, length(key) + 2) }
    END { print value }' "$1"
}
for kind in user system; do
  unit="packaging/systemd/$kind/shardiokv.service"
  if [ ! -f "$unit" ]; then
    fail "$unit missing"
    continue
  fi
  unit_ok=1
  [ "$(service_value "$unit" Type)" = simple ] || { fail "$unit: Type != simple"; unit_ok=0; }
  [ "$(service_value "$unit" Restart)" = on-failure ] || { fail "$unit: Restart != on-failure"; unit_ok=0; }
  [ "$(service_value "$unit" UMask)" = 0077 ] || { fail "$unit: UMask != 0077"; unit_ok=0; }
  [ "$(service_value "$unit" NoNewPrivileges)" = yes ] || { fail "$unit: NoNewPrivileges != yes"; unit_ok=0; }
  [ "$(service_value "$unit" RuntimeDirectoryMode)" = 0700 ] || { fail "$unit: RuntimeDirectoryMode != 0700"; unit_ok=0; }
  [ "$(service_value "$unit" StateDirectoryMode)" = 0700 ] || { fail "$unit: StateDirectoryMode != 0700"; unit_ok=0; }
  [ "$unit_ok" = 1 ] && pass "$unit invariants"
done

prefix="$work/install-prefix"
unit_out="$work/units"
if SHARDIOKV_INSTALL_BASE_URL="file://$release_dir" PREFIX="$prefix" UNIT_DIR="$unit_out" SYSTEMCTL=true \
  sh packaging/install.sh --version "$version" --systemd >"$work/install.log" 2>&1; then
  if [ "$("$prefix/bin/shardiokv" --version)" = "shardiokv $version" ] &&
    [ "$("$prefix/bin/shardiokv-daemon" --version)" = "shardiokv $version" ] &&
    [ -f "$prefix/lib/libshardiokv_client.so" ] &&
    [ -f "$prefix/include/shardiokv.h" ] &&
    [ -x "$prefix/bin/shardiokv-llamacpp-slot" ] &&
    [ -f "$unit_out/shardiokv.service" ] &&
    grep -q "^ExecStart=$prefix/bin/shardiokv " "$unit_out/shardiokv.service"; then
    pass "install.sh --systemd installs working shardiokv CLI, compat alias, C-ABI, slot adapter, and rewritten unit"
  else
    fail "install.sh --systemd finished but expected installed files or unit ExecStart check failed"
    cat "$work/install.log" >&2
  fi
else
  fail "install.sh failed:"
  cat "$work/install.log" >&2
fi

if PREFIX="$prefix" UNIT_DIR="$unit_out" SYSTEMCTL=true sh packaging/install.sh --uninstall >"$work/uninstall.log" 2>&1; then
  leftovers=()
  for p in \
    "$prefix/bin/shardiokv" \
    "$prefix/bin/shardiokv-daemon" \
    "$prefix/bin/shardiokv-llamacpp-slot" \
    "$prefix/lib/libshardiokv_client.so" \
    "$prefix/include/shardiokv.h" \
    "$prefix/share/shardiokv" \
    "$unit_out/shardiokv.service"; do
    [ -e "$p" ] && leftovers+=("$p")
  done
  if [ "${#leftovers[@]}" -eq 0 ]; then
    pass "install.sh --uninstall cleanly removes all installed files and systemd unit"
  else
    fail "install.sh --uninstall left files behind: ${leftovers[*]}"
  fi
else
  fail "install.sh --uninstall failed:"
  cat "$work/uninstall.log" >&2
fi

echo
echo "reproducible: $reproducible"
if [ "${#skipped[@]}" -gt 0 ]; then
  echo "skipped: ${#skipped[@]}"
  if [ "${SHARDIOKV_VERIFY_STRICT:-0}" = 1 ]; then
    fail "skipped checks under SHARDIOKV_VERIFY_STRICT=1"
  fi
fi
if [ "$failures" -gt 0 ]; then
  echo "packaging verification FAILED ($failures)" >&2
  exit 1
fi
echo "packaging verification passed"
