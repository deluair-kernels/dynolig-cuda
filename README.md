# dynolig-cuda

Finite entry, investment and ownership games in Rust. The CLI estimates a two-firm listing game from annual automobile records. The library accepts custom payoff tables, transition laws, observed counts and grids. CPU kernels use scoped threads. The GPU path enumerates static pure equilibria with OpenCL. There is no NVIDIA CUDA backend or dependency on rust-silicon.

## Run locally

```sh
cargo build --release --locked
bin=target/release/dynolig-cuda
data=data/blp_products.csv
"$bin" panel "$data" 2 499
"$bin" pair "$data" 4 20
"$bin" pair-gpu "$data" 4 20
"$bin" ols "$data" shares prices,hpwt firm_ids market_ids 2 499
./scripts/verify.sh
```

Use `pair-gpu` on macOS with an OpenCL GPU. On other platforms the optional build flag is `--features opencl` and requires OpenCL headers, a loader and a GPU. Only macOS was exercised. The GPU command fails explicitly if unavailable. Both pair commands return JSON including the full static inequality loss grid.

The empirical commands read CSV with headers or a `.json` array of objects. `panel` and `pair` require integer `market_ids` (years), `firm_ids`, `car_ids` and positive `shares`, `prices`, `hpwt`. They reject incomplete rows, duplicate car-year keys and markets without a positive outside share. `pair` requires consecutive years. `ols FILE Y X1,X2 CLUSTER TIME LAGS DRAWS` adds an intercept and uses complete cases for selected numeric fields. Empty cells, absent JSON fields, null, NA, N/A, NaN and a single dot count as missing. Other malformed values fail. Supply integer cluster and time codes. The last two arguments for both regression commands specify Bartlett lags and bootstrap draws. Zero draws disables resampling.

## Automobile listings, 1971–1990

**VERIFIED on 2026-12-31** using the [PyBLP product panel](data/MANIFEST.md) and the [stored estimates](benchmarks/results.json). The file covers 2,217 products in 20 markets. The 26 firm IDs observed at least once form a fixed comparison set. A firm is listed when at least one product appears that year. Inside HHI sums squared firm shares after dividing each by the year's total listed share.

| Year | Products | Listed firms | Listed share | Inside HHI (0–1) |
|---|---:|---:|---:|---:|
| 1971 | 92 | 18 | 11.9894% | 0.306194 |
| 1982 | 110 | 19 | 8.1129% | 0.229880 |
| 1990 | 131 | 20 | 9.2199% | 0.216080 |

Across 494 consecutive firm-year transitions, 18 moved from absent to listed and 16 moved from listed to absent. The remaining 348 stayed listed and 112 stayed absent. These are changes in file coverage. Firm births, shutdowns and the actual set of potential entrants are unobserved.

### Linear probability of listing

The dependent variable is current listing. Regressors use the preceding year. The design has rank 4 and 490 residual degrees of freedom. The bootstrap resamples whole firm histories, with 499 usable draws and seed 17. Its large standard error on lagged share makes that coefficient particularly sensitive to the set of firms sampled.

| Term | Coefficient | HC3 SE | Firm CRV1 SE | HAC SE, 2 lags | Cluster bootstrap SE |
|---|---:|---:|---:|---:|---:|
| Constant | 0.367755 | 0.160356 | 0.141150 | 0.107898 | 0.139814 |
| Listed | 0.800371 | 0.034539 | 0.045391 | 0.043013 | 0.049640 |
| Listed rivals | -0.012147 | 0.008026 | 0.006686 | 0.005954 | 0.006642 |
| Firm share | 1.708876 | 0.458299 | 0.700522 | 0.455283 | 4.390417 |

`inference::linear` uses the minimum-norm SVD solution with cutoff `max(n,k) × machine epsilon × largest singular value`. The report includes retained condition number, leverage, RSS, rank, HC0–HC3 and CRV1–CRV3. CRV1 scales by G/(G−1) × (n−1)/(n−rank). CRV2 and CRV3 apply inverse square root and inverse cluster residual-maker adjustments. CRV3 also scales by (G−1)/G. Singular leverage corrections return null. HAC sums scores by period before applying Bartlett weights to actual time gaps. Bootstrap draws that lose rank are excluded and counted through `valid_draws`. These standard errors apply only to the linear regression. Aliased coefficients lack separate identification.

### Two-firm example

Firm IDs 4 and 20 exhibit all four joint profiles. In bit-mask order (neither, 4 only, 20 only, both), their frequencies are 5%, 20%, 5% and 70%. The static specification uses a common listing intercept and subtracts a penalty for a listed rival. The dynamic specification also subtracts an entry cost if absent last year. The intercept ranges from −4 to 4, penalties from 0 to 4, all in steps of 0.5. Berry and the equilibrium bounds use a Cartesian grid of 32 midpoint logistic quantiles per firm. Dynamic choices use unit shock scale, discount 0.9, and half a count of smoothing per action. Today's joint choice becomes tomorrow's state.

| Method | Minimizer (intercept, rival penalty, entry cost if used) | Criterion |
|---|---|---:|
| Bresnahan–Reiss | (3, 2) | 14.970563 negative log likelihood |
| Berry | (1.5, 0) | 15.104198 simulated negative log likelihood |
| Ciliberto–Tamer | (1.5, 0) | 0.014553 squared violation |
| Two-step PSD | (1, 0, 0) | 0.659162 squared distance |
| NPL | (1, 0, 1.5) | 16.242591 negative log pseudo-likelihood |

**No grid point satisfies all static bounds.** The minimizer only describes the smallest violation. NPL converged in 31 iterations. The CLI solves separate and common ownership at its selected parameters. With a zero rival penalty, these estimates give little basis for inferring strategic effects of a merger.

BBL compares the smoothed policy with always-list and never-list deviations for either firm from each state. Among 1,377 grid points, 122 achieved zero loss with infinite-horizon evaluation and 121 with 20,000 paired paths per deviation, horizon 80 and seed 17. The maximum absolute contrast difference was 0.035815. It includes simulation and truncation error. The first minimizer has no special economic status. The example uses only 19 annual transitions and omits other firms' choices, demand shocks and changes in product definitions.

## Library and numeric CLI

`br COUNT PROFITS`, `berry DRAWS COSTS` and `bbl K CONTRASTS GRID` retain the whitespace-separated numeric format. They return a count loss, probabilities from zero entrants upward, and a zero-based minimizing index with loss, respectively. BBL takes K coefficients followed by an intercept per contrast, and K coefficients per grid point.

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
- **Ciliberto–Tamer.** `Market::bounds` enumerates binary profiles for each joint shock draw. Entry gain is the feature dot product plus the firm's shock. Features are indexed by rival mask, firm, coefficient. Firm zero occupies the low bit. Both actions are optimal at zero gain. Lower probability counts unique equilibria, upper probability counts all draws supporting the profile. A draw without a pure equilibrium invalidates that candidate.
- `entry::sweep` sums market-weighted squared distances from observed profile frequencies to those intervals. Zero loss defines the feasible grid. `region` instead uses a scaled excess over the minimum. `subsample_critical` takes the empirical quantile of the supremum of that statistic over a supplied pilot set. Sampling units, normalization, pilot set and coverage justification belong to the research design.

## Dynamic games

`game::Game` stores feature rows in state, joint action, firm, coefficient order. Joint actions use mixed radix with firm zero varying fastest. Supply one sparse list of (next state, probability) pairs per state and joint action. Policies and counts concatenate each firm's actions within each state.

For policy P, evaluate each firm's conditional return Q by averaging current linear payoff plus discounted next value over independent opponent actions. The policy value is the P-weighted average of Q plus shock scale times Shannon entropy. Games with up to 128 states use a pivoted LU solve with multiple right-hand sides followed by a Bellman residual check. Larger systems use sparse fixed-policy evaluation. Evaluating each coefficient and the entropy intercept separately lets all parameter candidates reuse one continuation calculation.

- **Ericson–Pakes / Pakes–McGuire.** `mpe` alternates policy evaluation and damped best responses until the largest undamped CCP discrepancy meets tolerance. Positive scale gives softmax of Q divided by scale under independent centered extreme-value shocks. Zero scale selects the first maximizing action. Returned values are best-response values at the reported policy.
- **Investment and repositioning.** `industry::Ladder` uses quality zero for inactivity. Action zero exits or stays out. Other actions invest x with success probability ax/(1+ax), where a is productivity. Entrants start at level one. Add success, subtract a common Bernoulli depreciation event and clamp to active levels. Features are incumbent operating profit if retained, negative investment, negative entry indicator and exit indicator. State digits use the same low-order convention as actions. `ownership` sums payoffs and lets each owner choose its facilities' joint action. Supply contiguous owner IDs from zero. A merged owner gets one shock per joint option. Specify demand changes or synergies through the payoff table.
- **Doraszelski–Judd continuous time.** `industry::Continuous::solve` maximizes flow plus own event rates times value differences. Rival and external jumps enter the HJB residual at the chosen policies. The damped update divides this residual by the discount rate plus a uniform upper bound on total event intensity. Controls are discrete and rival actions affect continuation through event rates.
- **Aguirregabiria–Mira NPL.** Start with `frequencies` using optional additive smoothing. At each iteration `npl` maximizes count-weighted log response probabilities over the supplied grid, then updates CCPs. Use positive scale. **Pesendorfer–Schmidt-Dengler** two-step `psd` holds first-stage CCPs fixed and returns squared norms of L times the response discrepancy. Supply a row-major weight factor L or an empty slice for identity. Use `minimum` to select a finite minimizer.
- **Bajari–Benkard–Levin.** `contrasts` pairs baseline and unilateral policy paths using common Gumbel shocks and transition uniforms. A deviation supplies only the selected player's action probabilities by state. Each side chooses the largest log CCP plus shock. Fixed path blocks make reductions independent of worker count. `bbl::score` returns the sum of squared negative parts of baseline minus deviation discounted returns, including the selected shock difference as intercept.

## Same-host criterion benchmark

**VERIFIED on 2026-12-31.** The [receipt](benchmarks/results.json) records nine in-process calls after one warmup on an Apple M5 Max. Rust used native CPU targeting, release optimization level 3, fat LTO and one codegen unit. Clang used `-O3 -mcpu=native -ffp-contract=off -pthread`. Both use explicit fused multiply-add, eight workers, 512-row blocks and eight-candidate tiles that share common coefficients. Native thread startup is timed. NumPy uses blocked matrix multiplication and in-place clipping and squaring with a BLAS thread limit of eight. Loading, pair construction, packing, process startup, output checks and reporting are outside the timer.

The workload asks how much a hypothetical combined owner would lose by dropping two products, one from each original firm. It holds prices fixed and redistributes removed share proportionally across all remaining options, including the outside option. For a product with share s, define its exposure vector as s × (price, 1, hpwt). Let F be total exposure of the two firms, D exposure of the dropped products, and q their combined share. Net exposure is F − (F − D)/(1 − q). The keep-minus-drop contrast is net revenue less net quantity times a unit cost, less net hpwt exposure times a slope, less twice a fixed cost. Unit cost and slope each range over integers 0–7. Fixed cost ranges from 0.000125 to 0.002 in steps of 0.000125 in source revenue units per potential buyer.

Each call scores 110,578 distinct within-year cross-firm pairs at 1,024 candidate triples using the BBL squared-negative-part kernel. This is a hypothetical withdrawal screen. Pair rows overlap, costs are scenario inputs, and the timing excludes simulation, estimation and equilibrium solution.

| Engine | Median ms | Engine time / Rust | Sum of scores | Absolute sum error | Max absolute score error |
|---|---:|---:|---:|---:|---:|
| Rust | 2.446708 | 1.0000× | 558.2145645986167 | 1.13687e-13 | 8.88178e-15 |
| Clang C | 2.533000 | 1.0353× | 558.2145645986167 | 1.13687e-13 | 8.88178e-15 |
| Python / NumPy | 78.283458 | 31.9954× | 558.2145645986168 | 0 | 0 |

Errors use NumPy as reference and a 1e-10 absolute limit on every candidate and on the accurately summed checksum. The native medians are close. The comparison covers this kernel on this host. Rscript and Stata were unavailable. The verifier runs the base R implementation when Rscript is on PATH. Separately, OpenCL returned exactly the CPU losses at all 153 static parameter points. No GPU speedup was measured.

## Verification and limits

Run `./scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and Python with NumPy, SciPy, pandas and statsmodels. Set `PYTHON` to the interpreter path if needed. The script checks the data digest, runs release tests and cross-checks the empirical estimates, covariance formulas, withdrawal rows and all scores. Fresh timings go to `target/results.json` so verification preserves the published receipt. No hosted CI runs.

Joint tables grow exponentially. CPU bounds support up to 20 firms and GPU bounds up to 10. Equilibrium iteration can fail or converge to different solutions from different starts. Grid spacing, pilot sets, smoothing, finite horizons and draws affect results. The library supplies no automatic equilibrium selection, optimal weights or confidence guarantees for structural estimates. The Rust code is MIT licensed. See the [manifest](data/MANIFEST.md) for data provenance.
