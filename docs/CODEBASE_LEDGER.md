# Codebase ledger

## 2026-12-30 · local release verification (America/New_York)

- `crates/dynolig-cuda-core/src/entry.rs` implements count likelihoods, pure equilibrium bounds, grid sweeps and subsampling inversion. Tests cover probability normalization, multiplicity and a pure-equilibrium failure.
- `game.rs` evaluates linear policy bases and logit entropy, then computes best responses, MPE, NPL and two-step distances. Closed-form tests check an odds ratio of three and a two-state entry decision with strategic substitution.
- `industry.rs` builds sparse quality transitions, remaps joint actions by owner and solves continuous-time jump games. Tests verify shared depreciation, internalization of business stealing and the Poisson HJB.
- `bbl.rs` pairs policy paths and scores deviations. Tests compare 10,000 paths across one and four requested workers and check a partial cache block against scalar arithmetic.
- `crates/dynolig-cuda-cli/src/main.rs` reads numeric files. `benchmarks/kernel.rs` times in process. `reference.c` uses pthreads. `check.py` checks SciPy logistic probabilities and exact BBL score vectors.
- `scripts/verify.sh` exited 0 on macOS arm64. Nine release integration tests passed. All 2,048 scores matched across Rust, C and SciPy. [Timing receipt](../benchmarks/results.json) uses UTC. No hosted workflow.
- Scope limits are documented in the [README](../README.md). No empirical dataset or end-to-end estimation benchmark is included.

## 2026-12-31 · empirical release (America/New_York)

**VERIFIED** against the [pinned PyBLP CSV](../data/MANIFEST.md), [measured receipt](../benchmarks/results.json) and local release build.

- The original throughput example used a dyadic lattice and excluded real markets. The replacement applies the negative-part criterion to 110,578 actual cross-firm pairs and 1,024 cost scenarios. The 2,217 products are observations. Joint withdrawals and multiproduct diversion are assumptions. Rust and Clang share packed inputs, 512-row blocks, eight-candidate tiles and coefficient reuse. Nine timed calls exclude preparation and process launch. NumPy is the reference. Both native maximum absolute differences are below 1e-10.
- The CLI now projects numeric CSV and JSON fields. Incomplete product panels fail closed. Regression reports complete-case losses and uses a rank-revealing SVD. A duplicated regressor and two missing entries exercised the minimum-norm path. Statsmodels and NumPy reproduced HC0–HC3, CRV1–CRV3 and Bartlett time-score HAC. The seeded firm bootstrap produced 499 full-rank draws. Its draw count and positive SEs were checked, without independent RNG replication.
- The annual panel has 494 firm transitions. IDs 4 and 20 cover all joint profiles. No point on the specified static grid satisfies every inequality. CPU and OpenCL losses agreed exactly for all 153 candidates on the M5 Max. The kernel compares binary64 order keys, including ties at signed zero. CPU counts now avoid ranked sorts when only one count is needed. Profile frequencies divide once and unused scratch entries cannot invalidate later markets.
- Fixed-policy systems of up to 128 states use pivoted LU and residual checks. Sparse evaluation remains available for larger games. Shifted utility normalization guards extreme scales. Ladder transitions coalesce duplicate destinations. Exact BBL returns include entropy. Independent Python calculations reproduced static minima, PSD, NPL, separate-owner policies and the exact BBL tie count. Finite-horizon simulations and infinite-horizon solutions need not select the same set.
- Local gate `./scripts/verify.sh` passed with nine release integration tests, GPU parity and all candidate checks. New runs write `target/results.json`. The tracked receipt and README record one dated run. The verifier checks the published timing rows against the receipt. Runner files and hosted workflows are excluded.
- **COULD NOT CONFIRM** R and Stata performance on this host. Neither executable was on PATH. OpenCL outside macOS is unverified. No NVIDIA CUDA implementation, structural standard error guarantee, full-suite speed comparison or empirical merger forecast is claimed.
