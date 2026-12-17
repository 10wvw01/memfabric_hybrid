#!/usr/bin/env bash
set -euo pipefail

usage() { echo "Usage: bash $0 [--build] DEST"; }
fail() { echo "Error: $*" >&2; exit 1; }

build=0
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ ${1:-} == --build ]]; then build=1; shift; fi
[[ $# == 1 && -n $1 ]] || { usage >&2; exit 2; }

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$here/upstream.env"
patch="$here/patches/0001-smem-mm-310p3.patch"
dest=$(realpath -m -- "$1")
[[ -s $patch ]] || fail "Missing patch: $patch"
if (( build )); then
    [[ -n ${ASCEND_HOME_PATH:-} ]] || fail 'Source the CANN 9.1.0 GA set_env.sh before using --build.'
fi

if [[ ! -e $dest || ( -d $dest && -z $(ls -A -- "$dest") ) ]]; then
    git -c http.version=HTTP/1.1 clone --no-checkout --single-branch --branch "${UPSTREAM_REF#refs/heads/}" \
        -- "${VLLM_ASCEND_UPSTREAM_URL:-$UPSTREAM_URL}" "$dest"
    git -C "$dest" checkout --detach "$UPSTREAM_COMMIT"
fi

root=$(git -C "$dest" rev-parse --show-toplevel 2>/dev/null) || fail 'Destination is not a Git worktree.'
[[ $root == "$dest" ]] || fail 'Destination must be the root of the Git worktree.'
repo=(git -C "$dest")
[[ $("${repo[@]}" rev-parse HEAD) == "$UPSTREAM_COMMIT" ]] || fail "Expected HEAD at $UPSTREAM_COMMIT. Use a new directory."
"${repo[@]}" diff --quiet --ignore-submodules=none -- || fail 'Destination has unstaged changes.'
[[ -z $("${repo[@]}" ls-files --others --exclude-standard) ]] || fail 'Destination has untracked files.'

# Compare the full index tree, not just whether the patch can be reversed.
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/index"; rmdir -- "$tmp"' EXIT
expected=$(
    export GIT_INDEX_FILE="$tmp/index"
    "${repo[@]}" read-tree "$UPSTREAM_COMMIT"
    "${repo[@]}" apply --cached --check "$patch"
    "${repo[@]}" apply --cached "$patch"
    "${repo[@]}" write-tree
)
actual=$("${repo[@]}" write-tree)
base=$("${repo[@]}" rev-parse 'HEAD^{tree}')
if [[ $actual == "$expected" ]]; then
    echo "Patch already applied: $dest"
elif [[ $actual == "$base" ]]; then
    "${repo[@]}" apply --index --check "$patch"
    "${repo[@]}" apply --index "$patch"
    echo "Patch applied and staged: $dest"
else
    fail 'Destination has staged changes other than the exact deployment patch.'
fi

if (( build )); then
    "${repo[@]}" submodule update --init --recursive
    (cd "$dest" && python -m pip install -e . --no-build-isolation)
fi
