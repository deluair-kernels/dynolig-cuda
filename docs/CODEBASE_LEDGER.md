# Codebase ledger

## 2026-12-30 · local release verification (America/New_York)

- `crates/dynolig-cuda-core/src/entry.rs` implements count likelihoods, pure equilibrium bounds, grid sweeps and subsampling inversion. Tests cover probability normalization, multiplicity and a pure-equilibrium failure.
- `game.rs` evaluates linear policy bases and logit entropy, then computes best responses, MPE, NPL and two-step distances. Closed-form tests check an odds ratio of three and a two-state entry decision with strategic substitution.
- `industry.rs` builds sparse quality transitions, remaps joint actions by owner and solves continuous-time jump games. Tests verify shared depreciation, internalization of business stealing and the Poisson HJB.
- `bbl.rs` pairs policy paths and scores deviations. Tests compare 10,000 paths across one and four requested workers and check a partial cache block against scalar arithmetic.
- `crates/dynolig-cuda-cli/src/main.rs` reads numeric files. `benchmarks/kernel.rs` times in process. `reference.c` uses pthreads. `check.py` checks SciPy logistic probabilities and exact BBL score vectors.
- `scripts/verify.sh` exited 0 on macOS arm64. Nine release integration tests passed. All 2,048 scores matched across Rust, C and SciPy. [Timing receipt](../benchmarks/results.json) uses UTC. No hosted workflow.
- Scope limits are documented in the [README](../README.md). No empirical dataset or end-to-end estimation benchmark is included.
