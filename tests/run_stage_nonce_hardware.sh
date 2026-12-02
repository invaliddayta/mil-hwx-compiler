#!/bin/bash
set -euo pipefail

repo_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo_dir"
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    echo "stage nonce test requires arm64 macOS" >&2
    exit 2
fi

make build/test_stage_nonce -j4
./build/test_stage_nonce tests/fixtures/matmul_gelu_256.mil
echo "stage nonce test: COMPLETE"
