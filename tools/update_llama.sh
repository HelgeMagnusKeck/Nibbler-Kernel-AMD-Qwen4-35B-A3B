#!/bin/bash
# update_llama.sh - copies the parts of llama.cpp this kernel is built from to third_party/llama.cpp, unchanged: the
# library, ggml with its processor and Vulkan backends, and the picture encoder (mtmd).
#
# usage: tools/update_llama.sh <a clone of llama.cpp at the wanted commit>
set -euo pipefail
from=$(cd "${1:?usage: update_llama.sh <clone of llama.cpp>}" && pwd)
to=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/third_party/llama.cpp
[ -z "$(git -C "$from" status --porcelain --untracked-files=no)" ] || { echo "$from has changes of its own" >&2; exit 1; }
rm -rf "$to"
mkdir -p "$to"
git -C "$from" archive HEAD CMakeLists.txt LICENSE AUTHORS cmake include src vendor ggml tools/mtmd |
    tar -x -C "$to" --exclude='vendor/cpp-httplib/httplib.*' --exclude='tools/mtmd/tests*' --exclude='*.md' \
        --exclude='tools/mtmd/legacy-models' --exclude='*.mp3' --exclude='*.jpeg' --exclude='*.png'
for backend in "$to"/ggml/src/ggml-*/; do
    case $(basename "$backend") in ggml-cpu | ggml-vulkan) ;; *) rm -rf "$backend" ;; esac
done
git -C "$from" rev-parse HEAD >"$to/COMMIT"
echo "third_party/llama.cpp is $(cat "$to/COMMIT")"
