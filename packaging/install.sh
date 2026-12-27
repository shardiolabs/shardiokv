#!/bin/sh
# Install shardiokv (shardiokv CLI/daemon, libshardiokv_client.so, shardiokv.h,
# shardiokv-llamacpp-slot, and optional systemd unit) from a GitHub release.
#
#   curl -fsSL <install URL> | sh                      # latest release
#   curl -fsSL <install URL> | sh -s -- [OPTIONS]      # with options
#   sh install.sh [OPTIONS]                            # a downloaded copy
#
# Downloads shardiokv-<version>-linux-<arch>.tar.gz and the release's SHA256SUMS
# with curl, refuses on any checksum mismatch, checks BUILDINFO's glibc floor,
# verifies shardiokv-daemon runs on this machine, and installs into PREFIX.
# Engines, Python environments, model weights, and GPU drivers are never touched.
#
# Options:
#   --version V     release to install, e.g. 0.1.0 (a leading "v" is accepted).
#                   Default: the latest published release.
#   --system        install under /usr/local and /etc/systemd/system (needs root).
#                   Default: this user only, under ~/.local and ~/.config/systemd/user.
#   --systemd       also install shardiokv.service and reload systemd.
#                   The unit is not enabled or started automatically.
#   --repo R        GitHub repository, OWNER/NAME (default: shardiolabs/shardiokv).
#   --uninstall     remove every file this script installed under PREFIX.
#   -h, --help      this text.
#
# Fallbacks, for a private repository or a local mirror:
#   gh                          used when the GitHub CLI is installed and logged in.
#   GITHUB_TOKEN                used with the GitHub API when set.
#   SHARDIOKV_INSTALL_BASE_URL  a directory holding the release assets (https://
#                               or file://), used as is; requires --version.
#
# Environment: PREFIX overrides the install prefix (default ~/.local, or
# /usr/local with --system), UNIT_DIR the systemd unit directory, SYSTEMCTL the
# systemctl binary (for tests).
# POSIX sh; shellcheck-clean.
set -eu

repo=shardiolabs/shardiokv
version=
scope=user
install_systemd=0
action=install

say() { printf '%s\n' "$*"; }
die() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }
usage() {
  if [ -r "$0" ] && head -n 2 "$0" | grep -q 'Install shardiokv'; then
    sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'
  else
    say "usage: install.sh [--version V] [--system] [--systemd] [--repo OWNER/NAME] | --uninstall [--system]"
  fi
}

while [ $# -gt 0 ]; do
  case $1 in
    --version) [ $# -ge 2 ] || die "--version needs a value"; version=$2; shift 2 ;;
    --version=*) version=${1#*=}; shift ;;
    --system) scope=system; shift ;;
    --systemd) install_systemd=1; shift ;;
    --repo) [ $# -ge 2 ] || die "--repo needs a value"; repo=$2; shift 2 ;;
    --repo=*) repo=${1#*=}; shift ;;
    --uninstall) action=uninstall; shift ;;
    -h | --help) usage; exit 0 ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
done

version=${version#v}

if [ "$scope" = system ]; then
  prefix=${PREFIX:-/usr/local}
  unit_dir=${UNIT_DIR:-/etc/systemd/system}
  systemctl_scope=
else
  [ -n "${HOME:-}" ] || die "HOME is not set"
  prefix=${PREFIX:-$HOME/.local}
  unit_dir=${UNIT_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user}
  systemctl_scope=--user
fi
bin_dir=$prefix/bin
lib_dir=$prefix/lib
inc_dir=$prefix/include
share_dir=$prefix/share/shardiokv
record=$share_dir/installed-files

systemctl_bin=${SYSTEMCTL:-systemctl}
reload_systemd() {
  if command -v "$systemctl_bin" >/dev/null 2>&1; then
    # shellcheck disable=SC2086  # scope flag is empty or one word
    "$systemctl_bin" $systemctl_scope daemon-reload ||
      say "warning: systemctl daemon-reload failed; run it yourself"
  fi
}

if [ "$action" = uninstall ]; then
  [ -f "$record" ] || die "nothing installed by install.sh under $prefix ($record missing)"
  had_unit=0
  while IFS= read -r path; do
    case $path in
      "$bin_dir"/shardiokv | "$bin_dir"/shardiokv-daemon | "$bin_dir"/shardiokv-llamacpp-slot | \
      "$lib_dir"/libshardiokv_client.so | "$inc_dir"/shardiokv.h)
        rm -f "$path" && say "removed $path" ;;
      "$unit_dir"/shardiokv.service | "$unit_dir"/shardiokv-daemon.service)
        rm -f "$path" && say "removed $path"
        had_unit=1 ;;
      *) say "skipped unexpected entry: $path" ;;
    esac
  done <"$record"
  rm -rf "$share_dir"
  say "removed $share_dir"
  if [ "$had_unit" = 1 ]; then
    reload_systemd
  fi
  say "state directories (for example ~/.local/state/shardiokv or /var/lib/shardiokv) were kept"
  exit 0
fi

case $(uname -s) in
  Linux) os=linux ;;
  *) die "unsupported OS $(uname -s); releases are built for Linux" ;;
esac
case $(uname -m) in
  x86_64 | amd64) arch=x86_64 ;;
  aarch64 | arm64) arch=aarch64 ;;
  *) die "unsupported architecture $(uname -m)" ;;
esac

if command -v sha256sum >/dev/null 2>&1; then
  sha256() { sha256sum "$1" | cut -c1-64; }
elif command -v shasum >/dev/null 2>&1; then
  sha256() { shasum -a 256 "$1" | cut -c1-64; }
else
  die "neither sha256sum nor shasum is available; cannot verify the download"
fi

is_version() { printf '%s\n' "$1" | grep -Eq '^[0-9]+(\.[0-9]+)+$'; }
detect_libc() {
  libc_kind=unknown
  libc_version=
  out=$(getconf GNU_LIBC_VERSION 2>/dev/null) || out=
  case $out in
    "glibc "*)
      if is_version "${out#glibc }"; then libc_kind=glibc; libc_version=${out#glibc }; return 0; fi ;;
  esac
  command -v ldd >/dev/null 2>&1 || return 0
  out=$(ldd --version 2>&1 | head -n 1) || out=
  case $out in
    *musl*) libc_kind=musl ;;
    *)
      if printf '%s\n' "$out" | grep -Eq '^ldd \(([^)]*(GNU libc|GNU C Library|GLIBC)[^)]*|Gentoo [0-9].*)\) [0-9]+(\.[0-9]+)+$'; then
        libc_kind=glibc
        libc_version=${out##* }
      fi ;;
  esac
}

version_lt() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    na = split(a, x, /[.]/); nb = split(b, y, /[.]/); n = na > nb ? na : nb
    for (i = 1; i <= n; i++) {
      if (x[i] + 0 < y[i] + 0) exit 0
      if (x[i] + 0 > y[i] + 0) exit 1
    }
    exit 1 }'
}

have_gh() { command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; }

tmp=$(mktemp -d "${TMPDIR:-/tmp}/shardiokv-install.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM

asset_api_url() { # $1 release JSON, $2 asset name
  tr ',' '\n' <"$1" | tr '{' '\n' | tr '}' '\n' | awk -v want="\"name\":\"$2\"" '
    { gsub(/^[ \t]+|[ \t]+$/, ""); gsub(/": "/, "\":\"") }
    index($0, "\"url\":\"") == 1 && index($0, "/releases/assets/") { url = substr($0, 8, length($0) - 8) }
    $0 == want && url != "" { print url; exit }'
}

curl_get() { # $1 url, $2 output, [$3 accept header]
  if [ -n "${GITHUB_TOKEN:-}" ] && [ "${1#https://api.github.com/}" != "$1" ]; then
    curl -fsSL --proto '=https' -H "Authorization: Bearer $GITHUB_TOKEN" \
      -H "Accept: ${3:-application/vnd.github+json}" -o "$2" "$1"
  else
    curl -fsSL -o "$2" "$1"
  fi
}

no_latest="GitHub's latest release skips pre-releases and drafts; pass --version (for example --version v0.1.0)"
if [ -z "$version" ]; then
  if [ -n "${SHARDIOKV_INSTALL_BASE_URL:-}" ]; then
    die "--version is required with SHARDIOKV_INSTALL_BASE_URL"
  elif have_gh; then
    tag=$(gh release view -R "$repo" --json tagName --jq .tagName) ||
      die "no latest release found in $repo: $no_latest"
  else
    if [ -n "${GITHUB_TOKEN:-}" ]; then
      access="or GITHUB_TOKEN cannot read $repo"
    else
      access="or $repo is private: run \`gh auth login\` or set GITHUB_TOKEN"
    fi
    curl_get "https://api.github.com/repos/$repo/releases/latest" "$tmp/latest.json" ||
      die "cannot read the latest release of $repo: $no_latest; $access"
    tag=$(tr ',' '\n' <"$tmp/latest.json" | sed -n 's/^[{ ]*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)
  fi
  [ -n "$tag" ] || die "could not determine the latest release; pass --version"
  version=${tag#v}
fi
tag=v$version
name=shardiokv-$version-$os-$arch
tarball=$name.tar.gz

say "installing shardiokv $version ($os-$arch) from $repo"
if [ -n "${SHARDIOKV_INSTALL_BASE_URL:-}" ]; then
  base=${SHARDIOKV_INSTALL_BASE_URL%/}
  curl -fsSL -o "$tmp/$tarball" "$base/$tarball" || die "cannot download $base/$tarball"
  curl -fsSL -o "$tmp/SHA256SUMS" "$base/SHA256SUMS" || die "cannot download $base/SHA256SUMS"
elif have_gh; then
  gh release download "$tag" -R "$repo" -D "$tmp" -p "$tarball" -p SHA256SUMS ||
    die "cannot download $tarball from release $tag of $repo"
elif [ -n "${GITHUB_TOKEN:-}" ]; then
  curl_get "https://api.github.com/repos/$repo/releases/tags/$tag" "$tmp/release.json" ||
    die "release $tag not found in $repo (or the token cannot read it)"
  for asset in "$tarball" SHA256SUMS; do
    url=$(asset_api_url "$tmp/release.json" "$asset")
    [ -n "$url" ] || die "release $tag has no asset $asset"
    curl_get "$url" "$tmp/$asset" application/octet-stream || die "cannot download $asset"
  done
else
  base=https://github.com/$repo/releases/download/$tag
  for asset in "$tarball" SHA256SUMS; do
    curl -fsSL -o "$tmp/$asset" "$base/$asset" ||
      die "cannot download $base/$asset (private repository? set GITHUB_TOKEN or log in with gh)"
  done
fi

want=$(awk -v f="$tarball" '$2 == f || $2 == "*" f { print $1; exit }' "$tmp/SHA256SUMS")
[ -n "$want" ] || die "SHA256SUMS lists no $tarball; refusing to install"
got=$(sha256 "$tmp/$tarball")
[ "$got" = "$want" ] || die "checksum mismatch for $tarball (expected $want, got $got); refusing to install"
say "verified $tarball sha256:$got"

umask 022
tar -xzf "$tmp/$tarball" -C "$tmp" --no-same-owner
pkg=$tmp/$name
{
  [ -f "$pkg/bin/shardiokv" ] &&
  [ -f "$pkg/bin/shardiokv-daemon" ] &&
  [ -f "$pkg/bin/shardiokv-llamacpp-slot" ] &&
  [ -f "$pkg/lib/libshardiokv_client.so" ] &&
  [ -f "$pkg/include/shardiokv.h" ] &&
  [ -f "$pkg/SHA256SUMS" ]
} || die "$tarball is incomplete; refusing to install"

buildinfo_verified=false
while read -r sum path; do
  [ "$(sha256 "$pkg/$path")" = "$sum" ] || die "$path in $tarball does not match its SHA256SUMS; refusing to install"
  [ "$path" != BUILDINFO ] || buildinfo_verified=true
done <"$pkg/SHA256SUMS"
[ "$buildinfo_verified" = true ] ||
  die "$tarball does not list BUILDINFO in its SHA256SUMS; refusing to install"

detect_libc
libc_desc=$libc_kind
if [ "$libc_kind" = glibc ]; then libc_desc="glibc $libc_version"; fi
buildinfo=$(cat "$pkg/BUILDINFO") || die "cannot read BUILDINFO in $tarball; refusing to install"
glibc_required=$(printf '%s\n' "$buildinfo" | sed -n 's/^glibc_required: *//p' | head -n 1)
glibc_warns_below=$(printf '%s\n' "$buildinfo" | sed -n 's/^glibc_warns_below: *//p' | head -n 1)
if [ -n "$glibc_required" ]; then
  is_version "$glibc_required" || die "$tarball records glibc_required '$glibc_required', not a version; refusing to install"
  : "${glibc_warns_below:=$glibc_required}"
  is_version "$glibc_warns_below" || die "$tarball records glibc_warns_below '$glibc_warns_below', not a version; refusing to install"
  case $libc_kind in
    musl) die "this machine uses musl libc, and shardiokv release binaries need glibc $glibc_required or newer; refusing to install" ;;
    glibc)
      if version_lt "$libc_version" "$glibc_required"; then
        die "this machine has glibc $libc_version, and shardiokv $version needs glibc $glibc_required or newer; refusing to install"
      elif version_lt "$libc_version" "$glibc_warns_below"; then
        say "warning: this machine has glibc $libc_version and shardiokv $version was built for glibc $glibc_warns_below or newer; it starts, but the loader prints a weak version warning"
      fi ;;
    *) say "warning: cannot determine C library; going on, but shardiokv $version needs glibc $glibc_required or newer" ;;
  esac
fi

reported=$("$pkg/bin/shardiokv" --version) ||
  die "the downloaded binary does not run on this machine (C library: $libc_desc)"
[ "$reported" = "shardiokv $version" ] ||
  die "the downloaded binary reports '$reported', not shardiokv $version"

mkdir -p "$bin_dir" "$lib_dir" "$inc_dir" "$share_dir"

install_atomic() { # $1 src, $2 dst, $3 mode
  src=$1 dst=$2 mode=$3
  dst_dir=$(dirname "$dst")
  dst_base=$(basename "$dst")
  tmp_dst="$dst_dir/.$dst_base.new.$$"
  cp "$src" "$tmp_dst"
  chmod "$mode" "$tmp_dst"
  mv -f "$tmp_dst" "$dst"
}

install_atomic "$pkg/bin/shardiokv" "$bin_dir/shardiokv" 0755
install_atomic "$pkg/bin/shardiokv-daemon" "$bin_dir/shardiokv-daemon" 0755
install_atomic "$pkg/bin/shardiokv-llamacpp-slot" "$bin_dir/shardiokv-llamacpp-slot" 0755
install_atomic "$pkg/lib/libshardiokv_client.so" "$lib_dir/libshardiokv_client.so" 0755
install_atomic "$pkg/include/shardiokv.h" "$inc_dir/shardiokv.h" 0644
cp "$pkg/BUILDINFO" "$share_dir/BUILDINFO"
if [ -f "$pkg/LICENSE" ]; then cp "$pkg/LICENSE" "$share_dir/LICENSE"; fi
if [ -f "$pkg/NOTICE" ]; then cp "$pkg/NOTICE" "$share_dir/NOTICE"; fi
if [ -d "$pkg/packaging/systemd" ]; then
  rm -rf "$share_dir/packaging"
  mkdir -p "$share_dir/packaging"
  cp -R "$pkg/packaging/systemd" "$share_dir/packaging/"
fi

{
  printf '%s\n' "$bin_dir/shardiokv"
  printf '%s\n' "$bin_dir/shardiokv-daemon"
  printf '%s\n' "$bin_dir/shardiokv-llamacpp-slot"
  printf '%s\n' "$lib_dir/libshardiokv_client.so"
  printf '%s\n' "$inc_dir/shardiokv.h"
} >"$record.tmp"
if [ -f "$record" ]; then
  grep -x "$unit_dir/shardiokv\\.service" "$record" >>"$record.tmp" || true
fi

if [ "$install_systemd" = 1 ]; then
  source_unit=$share_dir/packaging/systemd/$scope/shardiokv.service
  [ -f "$source_unit" ] || die "tarball does not ship systemd unit $source_unit"
  mkdir -p "$unit_dir"
  sed -e "s#^ExecStart=[^ ]*/bin/shardiokv #ExecStart=$bin_dir/shardiokv #" \
    "$source_unit" >"$unit_dir/.shardiokv.service.new.$$"
  chmod 0644 "$unit_dir/.shardiokv.service.new.$$"
  mv -f "$unit_dir/.shardiokv.service.new.$$" "$unit_dir/shardiokv.service"
  printf '%s\n' "$unit_dir/shardiokv.service" >>"$record.tmp"
  say "installed $unit_dir/shardiokv.service (not enabled)"
  reload_systemd
fi

sort -u "$record.tmp" >"$record"
rm -f "$record.tmp"

say "installed $bin_dir/shardiokv ($reported)"
say "installed $bin_dir/shardiokv-daemon (compatibility alias)"
say "installed $lib_dir/libshardiokv_client.so and $inc_dir/shardiokv.h"
say "installed $bin_dir/shardiokv-llamacpp-slot"
case ":${PATH:-}:" in
  *":$bin_dir:"*) ;;
  *) say "note: $bin_dir is not on PATH" ;;
esac
say "next: https://github.com/shardiolabs/shardiokv/blob/main/docs/guide/install.md"
