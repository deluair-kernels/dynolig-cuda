#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print)" ]]; then
    echo "Hosted workflows forbidden" >&2
    exit 1
fi
if git ls-files | grep -Ei '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.(DONE|log|dta)|\.github/workflows/.*\.ya?ml)$|(^|/)(target|__pycache__)/'; then
    echo "Tracked runner, build, or workflow files" >&2
    exit 1
fi
for file in .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md x.DONE target/ __pycache__/ x.log temp.dta; do
    git check-ignore --quiet "$file"
done
git diff --check
git diff --cached --check
cargo fmt --all --check
export RUSTFLAGS="-C target-cpu=native"
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked
case "$(uname -m)" in
    arm64|aarch64) cpu=-mcpu=native ;;
    *) cpu=-march=native ;;
esac
export CFLAGS="-O3 $cpu -ffp-contract=off -pthread"
clang -O3 "$cpu" -ffp-contract=off -pthread benchmarks/reference.c -lm -o target/reference
export OPENBLAS_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python_bin="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
"$python_bin" benchmarks/check.py
