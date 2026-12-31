# dynolig-cuda

Finite entry and investment games in dependency-free Rust. The backend uses scoped CPU threads, sparse transition rows and blocked numerical loops. The catalog name retains `-cuda`. There is no CUDA runtime, GPU kernel or dependency on rust-silicon.

## Run

```sh
cargo build --release
target/release/dynolig-cuda br 2 profits.txt
target/release/dynolig-cuda berry draws.txt costs.txt
target/release/dynolig-cuda bbl 3 contrasts.txt grid.txt
scripts/verify.sh
```

Files contain whitespace-separated numbers without headers. Supply descending profits by entrant count for `br` (returns negative log likelihood), one firm index per cost threshold per draw for `berry` (returns probabilities from zero entrants upward), and three coefficients plus an intercept per contrast and three coefficients per candidate for the displayed `bbl` command (returns zero-based minimizing index and loss). The CLI accepts any positive BBL dimension. Dynamic models use the library.

Add `dynolig-cuda-core` as a path dependency from `crates/dynolig-cuda-core`. Given a calibrated ladder, parameters and initial conditional choice probabilities (CCPs), this function solves a counterfactual with common ownership.

```rust
use dynolig_cuda_core::{game::{Controls, Fit}, industry::Ladder, Result};

fn counterfactual(ladder: Ladder<'_>, owners: &[usize],
                  start: &[f64], theta: &[f64]) -> Result<Fit> {
    let merged = ladder.build()?.ownership(owners)?;
    merged.mpe(start, theta, Controls { threads: 8, ..Controls::default() })
}
```

## Static entry

- **Bresnahan–Reiss.** With common logistic uncertainty, the probability of exactly n entrants is the difference between successive logistic probabilities of profitable entry. Boundary probabilities use one tail. `entry::bresnahan_reiss` evaluates log differences without subtracting nearly equal CDFs.
- **Berry.** `entry::berry` ranks each draw of heterogeneous indices and counts ranks clearing nondecreasing competition costs. Ties enter. `entry::likelihood` fits both count models over a row-major parameter grid. Each market supplies one feature row per rank or firm. Ranked models add the supplied shock draws before sorting. Zero simulated probability gives infinite loss.
- **[Ciliberto–Tamer](https://www.its.caltech.edu/~mshum/gradio/papers/ecta5368.pdf).** `Market::bounds` enumerates binary profiles for each joint shock draw. Entry gain is the feature dot product plus the firm's shock. Features are indexed by rival mask, firm, coefficient. Firm zero occupies the low bit. Both actions are optimal at zero gain. Lower probability counts unique equilibria, upper probability counts all draws supporting the profile. A draw without a pure equilibrium invalidates that candidate.
- `entry::sweep` sums market-weighted squared distances from observed profile frequencies to those intervals. Zero loss defines the feasible grid. `region` instead uses a scaled excess over the minimum. `subsample_critical` takes the empirical quantile of the supremum of that statistic over a supplied pilot set. Sampling units, normalization, pilot set and coverage justification belong to the research design.

## Dynamic games

`game::Game` stores feature rows in state, joint action, firm, coefficient order. Joint actions use mixed radix with firm zero varying fastest. Supply one sparse list of (next state, probability) pairs per state and joint action. Policies and counts concatenate each firm's actions within each state.

For policy P, evaluate each firm's conditional return Q by averaging current linear payoff plus discounted next value over independent opponent actions. The policy value is the P-weighted average of Q plus shock scale times Shannon entropy. Evaluating each coefficient and the entropy intercept separately lets all parameter candidates reuse one continuation calculation.

- **Ericson–Pakes / Pakes–McGuire.** `mpe` alternates policy evaluation and damped best responses until the largest undamped CCP discrepancy meets tolerance. Positive scale gives softmax of Q divided by scale under independent centered extreme-value shocks. Zero scale selects the first maximizing action. Returned values are best-response values at the reported policy.
- **Investment and repositioning.** `industry::Ladder` uses quality zero for inactivity. Action zero exits or stays out. Other actions invest x with success probability ax/(1+ax), where a is productivity. Entrants start at level one. Add success, subtract a common Bernoulli depreciation event and clamp to active levels. Features are incumbent operating profit if retained, negative investment, negative entry indicator and exit indicator. State digits use the same low-order convention as actions. `ownership` sums payoffs and lets each owner choose its facilities' joint action. Supply contiguous owner IDs from zero. A merged owner gets one shock per joint option. Specify demand changes or synergies through the payoff table.
- **Doraszelski–Judd continuous time.** `industry::Continuous::solve` maximizes flow plus own event rates times value differences. Rival and external jumps enter the HJB residual at the chosen policies. The damped update divides this residual by the discount rate plus a uniform upper bound on total event intensity. Controls are discrete and rival actions affect continuation through event rates.
- **[Aguirregabiria–Mira NPL](https://www.its.caltech.edu/~mshum/gradio/papers/aguirregabiria-mira.pdf).** Start with `frequencies` using optional additive smoothing. At each iteration `npl` maximizes count-weighted log response probabilities over the supplied grid, then updates CCPs. Use positive scale. **Pesendorfer–Schmidt-Dengler** two-step `psd` holds first-stage CCPs fixed and returns squared norms of L times the response discrepancy. Supply a row-major weight factor L or an empty slice for identity. Use `minimum` to select a finite minimizer.
- **Bajari–Benkard–Levin.** `contrasts` pairs baseline and unilateral policy paths using common Gumbel shocks and transition uniforms. A deviation supplies only the selected player's action probabilities by state. Each side chooses the largest log CCP plus shock. Fixed path blocks make reductions independent of worker count. `bbl::score` returns the sum of squared negative parts of baseline minus deviation discounted returns, including the selected shock difference as intercept.

## Measured kernel

[Raw timings and toolchain](benchmarks/results.json) on Apple M5 Max, macOS arm64. One warmup and nine timed calls per process, eight native workers and BLAS thread limit eight. The BBL criterion evaluates 16,384 contrasts against 2,048 three-parameter candidates. The deterministic dyadic lattice tests arithmetic and throughput without representing observed markets.

| Backend | Median (ms) | Backend time / Rust time |
|---|---:|---:|
| Rust release | 1.8825 | 1.000× |
| Apple Clang -O3 | 2.5750 | 1.368× |
| Python, NumPy and SciPy BLAS | 29.3596 | 15.596× |

Every candidate matched exactly. The sum was `0x1.4d7d133ba5b20p+23` in all three implementations. Native timing includes thread creation. SciPy materializes the contrast matrix. Input generation, process startup, reporting and checksum reduction are excluded. These measurements cover scoring alone, excluding Monte Carlo and equilibrium solution.

## Limits and verification

Joint tables grow exponentially. Static enumeration caps the firm count at 20. The solvers can fail to converge, and different starts can select different equilibria. Grid resolution, finite simulation horizons and draws affect estimates. No automatic equilibrium selection, optimal weighting, standard errors or guaranteed confidence coverage are supplied.

Run `scripts/verify.sh` locally with Rust, rustfmt, Clippy, Clang and uv. It checks for hosted workflows and tracked runner files, runs release tests, compares every score and regenerates the timing JSON. MIT licensed.
