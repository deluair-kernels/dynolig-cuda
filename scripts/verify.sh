#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print)" ]]; then
    echo "Hosted workflows forbidden" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|\.github/workflows/.*\.ya?ml)$'; then
    echo "Tracked runner or workflow files" >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked
clang -O3 -ffp-contract=off -pthread benchmarks/reference.c -o target/reference
export OPENBLAS_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
uv run --cache-dir "$PWD/target/uv" --with numpy --with scipy python benchmarks/check.py
