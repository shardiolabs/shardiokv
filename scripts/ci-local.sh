#!/usr/bin/env bash
# Run Shardio KV CI checks locally in CI's shape (4 cores, 16 GiB when
# systemd-run is usable, pinned shellcheck v0.11.0, separate target-ci dir).
#
# Usage: scripts/ci-local.sh [--no-limits] [--only STEP] [--list]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

SHELLCHECK_VERSION=v0.11.0
SHELLCHECK_SHA_X86_64=8c3be12b05d5c177a04c29e3c78ce89ac86f1595681cab149b65b97c4e227198
SHELLCHECK_SHA_AARCH64=12b331c1d2db6b9eb13cfca64306b1b157a86eb69db83023e261eaa7e7c14588

STEPS=(fmt clippy unit capi python docs shellcheck packaging)
SHELL_FILES=(
  packaging/release.sh
  packaging/install.sh
  scripts/check-release-docs.sh
  scripts/verify-packaging.sh
  scripts/ci-local.sh
  examples/vllm/start-vllm-with-shardiokv.sh
  examples/sglang/start-sglang-with-shardiokv.sh
)

cache_dir="${XDG_CACHE_HOME:-$HOME/.cache}/shardiokv-ci"
ORIG_TARGET_DIR="${CARGO_TARGET_DIR:-}"
export CARGO_TERM_COLOR=always
export PYTHONDONTWRITEBYTECODE=1

use_limits=1
list=0
only=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-limits) use_limits=0 ;;
    --only) only="${2:?--only needs a step name}"; shift ;;
    --list) list=1 ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

if [ "$list" = 1 ]; then
  printf '%s\n' "${STEPS[@]}"
  exit 0
fi

if [ -n "$only" ]; then
  found=0
  for s in "${STEPS[@]}"; do [ "$s" = "$only" ] && found=1; done
  [ "$found" = 1 ] || { echo "unknown step: $only (see --list)" >&2; exit 2; }
fi

limit_prefix=()
limit_desc="none"
if [ "$use_limits" = 1 ]; then
  parts=()
  if command -v taskset >/dev/null 2>&1 && taskset -c 0-3 true 2>/dev/null; then
    limit_prefix+=(taskset -c 0-3)
    parts+=("cpus 0-3")
  fi
  if command -v systemd-run >/dev/null 2>&1 \
    && systemd-run --user --scope --quiet -p MemoryMax=16G true 2>/dev/null; then
    limit_prefix=(systemd-run --user --scope --quiet -p MemoryMax=16G "${limit_prefix[@]}")
    parts+=("memory 16G")
  fi
  if [ "${#parts[@]}" -gt 0 ]; then
    limit_desc="$(IFS=,; echo "${parts[*]}")"
  fi
fi
echo "ci-local: limits: $limit_desc"

limited() { "${limit_prefix[@]}" "$@"; }

fetch_verified() { # url sha256 dest
  local url="$1" sha="$2" dest="$3"
  mkdir -p "$(dirname "$dest")"
  if [ ! -f "$dest" ]; then
    curl --fail --location --retry 3 --silent --show-error --output "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  if ! printf '%s  %s\n' "$sha" "$dest" | sha256sum --check --quiet -; then
    echo "checksum mismatch for $dest; refusing to use it" >&2
    rm -f "$dest"
    return 1
  fi
}

pinned_shellcheck() {
  local arch sha archive bin
  case "$(uname -m)" in
    x86_64) arch=x86_64; sha=$SHELLCHECK_SHA_X86_64 ;;
    aarch64|arm64) arch=aarch64; sha=$SHELLCHECK_SHA_AARCH64 ;;
    *) echo "no pinned shellcheck for $(uname -m)" >&2; return 1 ;;
  esac
  archive="$cache_dir/shellcheck-$SHELLCHECK_VERSION.linux.$arch.tar.xz"
  bin="$cache_dir/shellcheck-$SHELLCHECK_VERSION-$arch/shellcheck"
  fetch_verified \
    "https://github.com/koalaman/shellcheck/releases/download/$SHELLCHECK_VERSION/shellcheck-$SHELLCHECK_VERSION.linux.$arch.tar.xz" \
    "$sha" "$archive" >&2
  if [ ! -x "$bin" ]; then
    mkdir -p "$(dirname "$bin")"
    tar -xJf "$archive" -C "$(dirname "$bin")" --strip-components=1 "shellcheck-$SHELLCHECK_VERSION/shellcheck"
  fi
  echo "$bin"
}

step_fmt() { limited cargo fmt --all --check; }
step_clippy() { limited cargo clippy --workspace --all-targets --locked -- -D warnings; }
step_unit() { limited cargo test --workspace --locked --no-fail-fast; }
step_capi() {
  limited cargo build --release --locked -p shardiokv-daemon -p shardiokv-capi
  "$CARGO_TARGET_DIR/release/shardiokv" --version
  "$CARGO_TARGET_DIR/release/shardiokv" --help >/dev/null
  "$CARGO_TARGET_DIR/release/shardiokv" run --help >/dev/null
  "$CARGO_TARGET_DIR/release/shardiokv" proxy --help >/dev/null
  "$CARGO_TARGET_DIR/release/shardiokv" doctor --help >/dev/null
  "$CARGO_TARGET_DIR/release/shardiokv" serve --help >/dev/null
  "$CARGO_TARGET_DIR/release/shardiokv" status --help >/dev/null
  "$CARGO_TARGET_DIR/release/shardiokv" purge --help >/dev/null
  limited make -C cpp/shardiokv_llamacpp clean all
  make -C cpp/shardiokv_llamacpp clean
}
step_python() {
  local tmp_venv
  tmp_venv=$(mktemp -d "${TMPDIR:-/tmp}/shardiokv-py-ci.XXXXXX")
  # shellcheck disable=SC2064
  trap "rm -rf '$tmp_venv'" RETURN
  python3 -m venv "$tmp_venv"
  limited "$tmp_venv/bin/pip" install --quiet --no-deps .
  (
    cd "$tmp_venv"
    SHARDIOKV_PYTHON="$tmp_venv/bin/python" "$CARGO_TARGET_DIR/release/shardiokv" calibrate --help >/dev/null
    "$tmp_venv/bin/python" -c "import shardiokv_vllm.client, shardiokv_vllm.hisparse_adapter, shardiokv_sglang.hicache, shardiokv_trtllm, shardiokv_llamacpp, shardiokv_tensorfold, shardiokv_mlx, shardiokv_calibrate; print('python wheel OK')"
    SHARDIOKV_DAEMON_BIN="$CARGO_TARGET_DIR/release/shardiokv" "$tmp_venv/bin/python" -m unittest discover -s "$root/python/tests" -p 'test_multi_engine_*.py' -v
    SHARDIOKV_DAEMON_BIN="$CARGO_TARGET_DIR/release/shardiokv" "$tmp_venv/bin/python" -m unittest discover -s "$root/python/tests" -p 'test_run_proxy_doctor_*.py' -v
    SHARDIOKV_DAEMON_BIN="$CARGO_TARGET_DIR/release/shardiokv" "$tmp_venv/bin/python" -m unittest discover -s "$root/python/tests" -p 'test_swa_sink_len_connector.py' -v
    SHARDIOKV_DAEMON_BIN="$CARGO_TARGET_DIR/release/shardiokv" "$tmp_venv/bin/python" -m unittest discover -s "$root/python/tests" -p 'test_vllm_kernel_block_splitting.py' -v
  )
}
step_docs() {
  bash scripts/check-release-docs.sh
  python3 -m unittest discover -s "$root/python/tests" -p 'test_check_release_docs.py' -v
}
step_shellcheck() {
  local sc
  sc="$(pinned_shellcheck)"
  "$sc" --version | sed -n '2p'
  "$sc" "${SHELL_FILES[@]}"
}
step_packaging() {
  local sc
  sc="$(pinned_shellcheck)"
  SHELLCHECK="$sc" SHARDIOKV_VERIFY_STRICT=1 limited scripts/verify-packaging.sh
}

names=() results=() durations=()
failed=""
for s in "${STEPS[@]}"; do
  if [ -n "$only" ] && [ "$s" != "$only" ]; then continue; fi
  echo "== ci-local: $s"
  export CARGO_TARGET_DIR="${ORIG_TARGET_DIR:-$root/target-ci}"
  start=$SECONDS
  if "step_$s"; then r=pass; else r=FAIL; fi
  names+=("$s"); results+=("$r"); durations+=("$((SECONDS - start))s")
  if [ "$r" = FAIL ]; then
    failed="$s"
    echo "ci-local: step failed: $s" >&2
    break
  fi
done

echo "== ci-local summary"
for i in "${!names[@]}"; do
  printf '%-12s %-4s %s\n' "${names[$i]}" "${results[$i]}" "${durations[$i]}"
done
[ -z "$failed" ] || exit 1
