#!/usr/bin/env bash
# Build the shardiokv release tarball for the current Linux architecture.
#
#   packaging/release.sh [OUT_DIR]        (default OUT_DIR: dist/)
#   packaging/release.sh --sums OUT_DIR   (re)write OUT_DIR/SHA256SUMS only
#
# Produces OUT_DIR/shardiokv-<version>-linux-<arch>.tar.gz and its .sha256,
# copies packaging/install.sh beside it, and rewrites OUT_DIR/SHA256SUMS over
# every shardiokv-*.tar.gz, shardiokv-*.whl, and install.sh in OUT_DIR. Build
# each architecture into its own directory, gather the tarballs and wheel into
# one directory, and run `--sums` there: that SHA256SUMS is the release asset
# install.sh verifies against.
#
# The archive unpacks into one directory, shardiokv-<version>-linux-<arch>/:
#
#   bin/shardiokv                stripped unified CLI & KV-cache daemon
#   bin/shardiokv-daemon         POSIX compatibility shim -> bin/shardiokv
#   bin/shardiokv-llamacpp-slot  stripped C++17 llama.cpp slot adapter
#                                (RPATH $ORIGIN/../lib -> ../lib/libshardiokv_client.so)
#   lib/libshardiokv_client.so   stripped C-ABI client shared library
#   include/shardiokv.h          C-ABI public header
#   packaging/systemd/           user and system systemd service units
#   LICENSE                      Apache-2.0 license
#   NOTICE                       attribution and third-party notices
#   BUILDINFO                    version, commit, target, toolchain, build time,
#                                and glibc requirements (read from built ELFs)
#   SHA256SUMS                   digest of every file above
#
# Entries are sorted, owned by 0:0, and stamped with the commit time
# (SOURCE_DATE_EPOCH), and gzip omits its own timestamp, so rebuilding the same
# commit with the same toolchain gives byte-identical output.
#
# A dirty worktree is refused unless SHARDIOKV_RELEASE_ALLOW_DIRTY=1, in which
# case BUILDINFO records dirty: true. Honours CARGO_TARGET_DIR and CXX.
set -euo pipefail

root=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)
cd "$root"

# Release-level checksum file: every tarball, pure-Python wheel, and installer.
write_sums() {
  (cd "$1" && find . -maxdepth 1 -type f \
    \( -name 'shardiokv-*.tar.gz' -o -name 'shardiokv-*.whl' -o -name install.sh \) \
    -printf '%P\n' | LC_ALL=C sort | xargs -r -d '\n' sha256sum) >"$1/SHA256SUMS.tmp"
  mv "$1/SHA256SUMS.tmp" "$1/SHA256SUMS"
}

# Read GLIBC_ version references (.gnu.version_r) across one or more ELF files,
# outputting `<required> <warns_below>` (the highest hard and overall GLIBC_
# versions across all supplied binaries).
glibc_requirements() {
  local entries required warns f
  entries=""
  for f in "$@"; do
    entries+=$(LC_ALL=C readelf -V "$f" | awk '
      $2 == "Name:" && $3 ~ /^GLIBC_/ { print substr($3, 7), ($5 == "WEAK" ? "weak" : "hard") }')
    entries+=$'\n'
  done
  entries=$(printf '%s' "$entries" | awk 'NF > 0')
  if [ -z "$entries" ]; then
    echo "no GLIBC_ version reference found; packaging/install.sh checks glibc" >&2
    return 1
  fi
  if printf '%s\n' "$entries" | awk '$1 !~ /^[0-9]+(\.[0-9]+)*$/ { bad = 1 } END { exit !bad }'; then
    echo "binary references a non-numeric GLIBC_ version; extend glibc_requirements:" >&2
    printf '%s\n' "$entries" >&2
    return 1
  fi
  required=$(printf '%s\n' "$entries" | awk '$2 == "hard" { print $1 }' | sort -V | tail -n 1)
  warns=$(printf '%s\n' "$entries" | awk '{ print $1 }' | sort -V | tail -n 1)
  if [ -z "$required" ]; then
    echo "binaries have only weak GLIBC_ version references" >&2
    return 1
  fi
  printf '%s %s\n' "$required" "$warns"
}

if [ "${1:-}" = --sums ]; then
  [ -d "${2:-}" ] || { echo "usage: $0 --sums OUT_DIR" >&2; exit 2; }
  write_sums "$2"
  cat "$2/SHA256SUMS"
  exit 0
fi

out_dir=${1:-dist}
mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)

dirty=false
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  dirty=true
  if [ "${SHARDIOKV_RELEASE_ALLOW_DIRTY:-0}" != 1 ]; then
    echo "worktree has uncommitted changes; commit them or set SHARDIOKV_RELEASE_ALLOW_DIRTY=1" >&2
    exit 1
  fi
fi

commit=$(git rev-parse HEAD)
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct HEAD)}
version=$(sed -n '/^\[workspace.package\]/,/^\[/s/^version *= *"\(.*\)"/\1/p' Cargo.toml)
if [ -z "$version" ]; then
  echo "cannot read the workspace version from Cargo.toml" >&2
  exit 1
fi
arch=$(uname -m)
case "$(uname -s)" in
  Linux) os=linux ;;
  *) echo "unsupported build OS: $(uname -s)" >&2; exit 1 ;;
esac
name="shardiokv-${version}-${os}-${arch}"
target_dir=${CARGO_TARGET_DIR:-target}
mkdir -p "$target_dir"
target_dir=$(cd "$target_dir" && pwd)
export CARGO_TARGET_DIR="$target_dir"

# Remap builder paths so two builders (or two directories) produce identical ELFs.
cargo_home=${CARGO_HOME:-$HOME/.cargo}
toolchain_dir=$(rustc --print sysroot)
remap_flags="--remap-path-prefix=$HOME=/home --remap-path-prefix=$cargo_home=/cargo --remap-path-prefix=$toolchain_dir=/rustc --remap-path-prefix=$root=/shardiokv --remap-path-prefix=$target_dir=/shardiokv/target"
if [ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]; then
  sep=$(printf '\x1f')
  encoded=$(printf '%s' "$remap_flags" | tr ' ' "$sep")
  export CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS}${sep}${encoded}"
elif [ -n "${RUSTFLAGS:-}" ]; then
  export RUSTFLAGS="${RUSTFLAGS} ${remap_flags}"
else
  export RUSTFLAGS="$remap_flags"
fi

cargo build --release --locked -p shardiokv-daemon -p shardiokv-capi

stage=$(mktemp -d "${TMPDIR:-/tmp}/shardiokv-release.XXXXXX")
trap 'rm -rf "$stage"' EXIT
pkg="$stage/$name"
umask 022
mkdir -p "$pkg/bin" "$pkg/lib" "$pkg/include"

install -m 0755 "$target_dir/release/shardiokv" "$pkg/bin/shardiokv"
strip --strip-all "$pkg/bin/shardiokv"
if ! "$pkg/bin/shardiokv" --version >/dev/null; then
  echo "stripped shardiokv binary does not run" >&2
  exit 1
fi

# Backwards-compatible wrapper for scripts/orchestrators invoking shardiokv-daemon.
cat >"$pkg/bin/shardiokv-daemon" <<'EOF'
#!/bin/sh
exec "$(dirname "$0")/shardiokv" "$@"
EOF
chmod 0755 "$pkg/bin/shardiokv-daemon"

install -m 0755 "$target_dir/release/libshardiokv_client.so" "$pkg/lib/libshardiokv_client.so"
strip --strip-unneeded "$pkg/lib/libshardiokv_client.so"

cxx=${CXX:-g++}
# shellcheck disable=SC2016  # $ORIGIN is expanded by the dynamic linker, not the shell
"$cxx" -O2 -std=c++17 -Wall -Wextra \
  -ffile-prefix-map="$HOME=/home" \
  -ffile-prefix-map="$root=/shardiokv" \
  -I"$root/include" \
  -o "$pkg/bin/shardiokv-llamacpp-slot" \
  "$root/cpp/shardiokv_llamacpp/slot_adapter.cpp" \
  -L"$pkg/lib" -lshardiokv_client \
  -Wl,-rpath,'$ORIGIN/../lib' \
  -Wl,--build-id=none
chmod 0755 "$pkg/bin/shardiokv-llamacpp-slot"
strip --strip-all "$pkg/bin/shardiokv-llamacpp-slot"

copy_tracked() {
  local mode=$1 path
  shift
  while IFS= read -r -d '' path; do
    install -D -m "$mode" "$path" "$pkg/$path"
  done < <(git ls-files -z -- "$@")
}

copy_tracked 0644 LICENSE NOTICE include/shardiokv.h packaging/systemd

if find "$pkg" \( -name __pycache__ -o -name '*.pyc' -o -name '*.pyo' -o -type l \) -print -quit | grep -q .; then
  echo "staged tree contains bytecode or symlinks" >&2
  exit 1
fi

toolchain=$(rustc --version)
glibc=$(glibc_requirements \
  "$pkg/bin/shardiokv" \
  "$pkg/lib/libshardiokv_client.so" \
  "$pkg/bin/shardiokv-llamacpp-slot")
read -r glibc_required glibc_warns_below <<<"$glibc"
build_time=$(date -u -d "@$SOURCE_DATE_EPOCH" +%Y-%m-%dT%H:%M:%SZ)
cat >"$pkg/BUILDINFO" <<EOF
name: shardiokv
version: $version
commit: $commit
dirty: $dirty
os: $os
arch: $arch
toolchain: $toolchain
source_date: $build_time
glibc_required: $glibc_required
glibc_warns_below: $glibc_warns_below
EOF
chmod 0644 "$pkg/BUILDINFO"

(cd "$pkg" && find . -type f -printf '%P\n' | LC_ALL=C sort |
  xargs -d '\n' sha256sum) >"$stage/SHA256SUMS"
install -m 0644 "$stage/SHA256SUMS" "$pkg/SHA256SUMS"
find "$pkg" -exec touch -h -d "@$SOURCE_DATE_EPOCH" {} +

tarball="$out_dir/$name.tar.gz"
tar --sort=name --owner=0 --group=0 --numeric-owner --format=gnu \
  --mtime="@$SOURCE_DATE_EPOCH" -C "$stage" -cf - "$name" | gzip -9 -n >"$tarball.tmp"
mv "$tarball.tmp" "$tarball"
(cd "$out_dir" && sha256sum "$name.tar.gz" >"$name.tar.gz.sha256")
install -m 0755 packaging/install.sh "$out_dir/install.sh"
write_sums "$out_dir"

echo "$tarball"
