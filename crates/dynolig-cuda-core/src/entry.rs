//! Static market likelihoods and equilibrium probability inequalities.
use super::*;
fn softplus(x: f64) -> f64 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}

/// Negative log likelihood of an ordered entry count under a shared logistic shock.
pub fn bresnahan_reiss(profits: &[f64], count: usize) -> Result<f64> {
    let n = profits.len();
    require(n > 0 && count <= n && finite(profits) && profits.windows(2).all(|x| x[0] >= x[1]))?;
    if count == 0 {
        return Ok(softplus(profits[0]));
    }
    if count == n {
        return Ok(softplus(-profits[n - 1]));
    }
    let (a, b) = (profits[count - 1], profits[count]);
    Ok(softplus(-a) + softplus(b) - (-(b - a).exp_m1()).ln())
}

/// Simulated count probabilities. Each row contains a draw of firm profit indices.
pub fn berry(draws: &[f64], cost: &[f64]) -> Result<Vec<f64>> {
    let n = cost.len();
    require(
        n > 0
            && !draws.is_empty()
            && draws.len().is_multiple_of(n)
            && finite(draws)
            && finite(cost)
            && cost.windows(2).all(|x| x[0] <= x[1]),
    )?;
    let mut sorted = vec![0.; n];
    let mut counts = vec![0.; n + 1];
    for d in draws.chunks_exact(n) {
        sorted.copy_from_slice(d);
        sorted.sort_unstable_by(f64::total_cmp);
        let k = sorted
            .iter()
            .rev()
            .zip(cost)
            .take_while(|(x, c)| x >= c)
            .count();
        counts[k] += 1.;
    }
    for c in &mut counts {
        *c /= (draws.len() / n) as f64
    }
    Ok(counts)
}

/// Rows index rival masks (own bit cleared), columns index firms.
pub struct Market<'a> {
    pub firms: usize,
    pub features: &'a [f64],
    pub shocks: &'a [f64],
    pub observed: &'a [f64],
    pub weight: f64,
}
impl Market<'_> {
    fn check(&self, k: usize) -> Result<usize> {
        let n = self.firms;
        require((1..=20).contains(&n) && k > 0)?;
        let m = 1usize << n;
        require(
            self.features.len().is_multiple_of(k)
                && self.features.len() / k == m * n
                && finite(self.features)
                && !self.shocks.is_empty()
                && self.shocks.len().is_multiple_of(n)
                && finite(self.shocks)
                && self.observed.len() == m
                && probability(self.observed)
                && self.weight.is_finite()
                && self.weight > 0.,
        )?;
        Ok(m)
    }
    fn simulate(
        &self,
        b: &[f64],
        profits: &mut [f64],
        lo: &mut [f64],
        hi: &mut [f64],
    ) -> Result<()> {
        let n = self.firms;
        for (j, (v, x)) in profits
            .iter_mut()
            .zip(self.features.chunks_exact(b.len()))
            .enumerate()
        {
            if (j / n) & (1 << (j % n)) == 0 {
                *v = dot(x, b);
                require(v.is_finite())?;
            }
        }
        lo.fill(0.);
        hi.fill(0.);
        for shock in self.shocks.chunks_exact(n) {
            let mut last = 0;
            let mut count = 0;
            for (mask, h) in hi.iter_mut().enumerate() {
                if (0..n).all(|i| {
                    let bit = 1 << i;
                    let gain = profits[(mask & !bit) * n + i] + shock[i];
                    if mask & bit != 0 {
                        gain >= 0.
                    } else {
                        gain <= 0.
                    }
                }) {
                    *h += 1.;
                    last = mask;
                    count += 1;
                }
            }
            match count {
                0 => return Err("draw has no pure equilibrium"),
                1 => lo[last] += 1.,
                _ => (),
            }
        }
        let draws = (self.shocks.len() / n) as f64;
        for v in lo.iter_mut().chain(hi) {
            *v /= draws
        }
        Ok(())
    }
    pub fn bounds(&self, b: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let m = self.check(b.len())?;
        let (mut lo, mut hi) = (vec![0.; m], vec![0.; m]);
        self.simulate(b, &mut vec![0.; m * self.firms], &mut lo, &mut hi)?;
        Ok((lo, hi))
    }
}
/// Weighted squared violations, in parameter grid order. No-equilibrium points get infinity.
pub fn sweep(markets: &[Market], grid: &[f64], k: usize, threads: usize) -> Result<Vec<f64>> {
    require(
        !markets.is_empty()
            && k > 0
            && !grid.is_empty()
            && grid.len().is_multiple_of(k)
            && finite(grid),
    )?;
    let mut size = 0;
    let mut rows = 0;
    for market in markets {
        let m = market.check(k)?;
        size = size.max(m);
        rows = rows.max(m * market.firms)
    }
    let mut out = vec![0.; grid.len() / k];
    parallel(&mut out, threads, |start, chunk| {
        let (mut p, mut lo, mut hi) = (vec![0.; rows], vec![0.; size], vec![0.; size]);
        for (j, v) in chunk.iter_mut().enumerate() {
            let off = (start + j) * k;
            for market in markets {
                let m = market.observed.len();
                if market
                    .simulate(
                        &grid[off..off + k],
                        &mut p[..m * market.firms],
                        &mut lo[..m],
                        &mut hi[..m],
                    )
                    .is_err()
                {
                    *v = f64::INFINITY;
                    break;
                }
                for (i, &y) in market.observed.iter().enumerate() {
                    let d = (lo[i] - y).max(y - hi[i]).max(0.);
                    *v += market.weight * d * d
                }
            }
        }
    });
    Ok(out)
}
/// Invert the scaled criterion using a supplied critical value.
pub fn region(loss: &[f64], scale: f64, critical: f64) -> Result<Vec<usize>> {
    require(scale.is_finite() && scale > 0. && critical.is_finite() && critical >= 0.)?;
    require(loss.iter().all(|&v| v.is_finite() || v == f64::INFINITY))?;
    let best = loss[minimum(loss)?];
    Ok(loss
        .iter()
        .enumerate()
        .filter_map(|(i, x)| ((x - best) * scale <= critical).then_some(i))
        .collect())
}

/// Ordered profits or heterogeneous firm indices, with additive simulation draws.
pub enum CountModel<'a> {
    Ordered,
    Ranked { shocks: &'a [f64], cost: &'a [f64] },
}
pub struct CountMarket<'a> {
    pub features: &'a [f64],
    pub count: usize,
    pub model: CountModel<'a>,
}
/// Joint negative log likelihood for independent markets on a parameter grid.
pub fn likelihood(
    markets: &[CountMarket],
    grid: &[f64],
    k: usize,
    threads: usize,
) -> Result<Vec<f64>> {
    require(
        !markets.is_empty()
            && k > 0
            && !grid.is_empty()
            && grid.len().is_multiple_of(k)
            && finite(grid),
    )?;
    let mut max_n = 0;
    for m in markets {
        let n = m.features.len() / k;
        require(n > 0 && m.features.len().is_multiple_of(k) && finite(m.features) && m.count <= n)?;
        if let CountModel::Ranked { shocks, cost } = &m.model {
            require(
                cost.len() == n
                    && finite(cost)
                    && cost.windows(2).all(|w| w[0] <= w[1])
                    && !shocks.is_empty()
                    && shocks.len().is_multiple_of(n)
                    && finite(shocks),
            )?
        }
        max_n = max_n.max(n);
    }
    let mut out = vec![0.; grid.len() / k];
    parallel(&mut out, threads, |start, chunk| {
        let mut profit = vec![0.; max_n];

        for (loss, b) in chunk.iter_mut().zip(grid[start * k..].chunks_exact(k)) {
            for m in markets {
                let n = m.features.len() / k;
                for (x, row) in profit.iter_mut().zip(m.features.chunks_exact(k)) {
                    *x = dot(row, b)
                }
                if !finite(&profit[..n]) {
                    *loss = f64::INFINITY;
                    break;
                }
                match &m.model {
                    CountModel::Ordered => {
                        *loss += bresnahan_reiss(&profit[..n], m.count).unwrap_or(f64::INFINITY)
                    }
                    CountModel::Ranked { shocks, cost } => {
                        let mut matches = 0;
                        for draw in shocks.chunks_exact(n) {
                            let (mut lower, mut upper) = (0, 0);
                            for i in 0..n {
                                let index = profit[i] + draw[i];
                                if !index.is_finite() {
                                    *loss = f64::INFINITY;
                                    break;
                                }
                                lower += usize::from(m.count > 0 && index >= cost[m.count - 1]);
                                upper += usize::from(m.count < n && index >= cost[m.count]);
                            }
                            matches += usize::from(lower >= m.count && upper <= m.count);
                        }
                        *loss -= (matches as f64 / (shocks.len() / n) as f64).ln();
                    }
                }
                if !loss.is_finite() {
                    break;
                }
            }
        }
    });
    Ok(out)
}

/// Subsample critical value for the supremum over a pilot set of grid indices.
/// Each row is a full sweep on a separately drawn subsample.
pub fn subsample_critical(
    sweeps: &[f64],
    width: usize,
    pilot: &[usize],
    scale: f64,
    coverage: f64,
) -> Result<f64> {
    require(
        width > 0
            && !pilot.is_empty()
            && pilot.iter().all(|&i| i < width)
            && !sweeps.is_empty()
            && sweeps.len().is_multiple_of(width)
            && scale > 0.
            && scale.is_finite()
            && coverage > 0.
            && coverage <= 1.,
    )?;
    let mut stats = Vec::new();
    for row in sweeps.chunks_exact(width) {
        require(row.iter().all(|&v| v.is_finite() || v == f64::INFINITY))?;
        let best = row[minimum(row)?];
        let mut sup = 0f64;
        for &i in pilot {
            require(row[i].is_finite())?;
            sup = sup.max(scale * (row[i] - best))
        }
        require(sup.is_finite())?;
        stats.push(sup)
    }
    stats.sort_unstable_by(f64::total_cmp);
    Ok(stats[(coverage * stats.len() as f64).ceil() as usize - 1])
}

/// Enumerate candidate/draw pairs on an OpenCL GPU. Host reduction follows CPU order.
#[cfg(any(target_os = "macos", feature = "opencl"))]
pub fn sweep_gpu(markets: &[Market], grid: &[f64], k: usize) -> Result<Vec<f64>> {
    unsafe extern "C" {
        fn dynolig_bounds(
            source: *const std::ffi::c_char,
            profit: *const u64,
            cutoff: *const u64,
            counts: *mut u32,
            firms: u32,
            draws: u32,
            candidates: usize,
        ) -> i32;
    }
    fn key(v: f64) -> u64 {
        if v < 0. {
            !v.to_bits()
        } else {
            v.abs().to_bits() | (1 << 63)
        }
    }
    require(
        !markets.is_empty()
            && k > 0
            && !grid.is_empty()
            && grid.len().is_multiple_of(k)
            && finite(grid),
    )?;
    let mut out = vec![0.; grid.len() / k];
    for market in markets {
        let m = market.check(k)?;
        let n = market.firms;
        let draws = market.shocks.len() / n;
        require(n <= 10 && draws <= u32::MAX as usize)?;
        let cutoff = market.shocks.iter().map(|v| key(-v)).collect::<Vec<_>>();
        let batch = (1_048_576 / (m * n)).min(out.len());
        let mut profits = vec![0; batch * m * n];
        let mut counts = vec![0; batch * (2 * m + 1)];
        for (chunk, losses) in out.chunks_mut(batch).enumerate() {
            counts.fill(0);
            for (j, row) in profits
                .chunks_exact_mut(m * n)
                .take(losses.len())
                .enumerate()
            {
                let start = (chunk * batch + j) * k;
                for (idx, x) in market.features.chunks_exact(k).enumerate() {
                    if (idx / n) & (1 << (idx % n)) == 0 {
                        let v = dot(x, &grid[start..start + k]);
                        require(v.is_finite())?;
                        row[idx] = key(v);
                    }
                }
            }
            // SAFETY: buffers cover the entire candidate batch, all draws and all profile
            // counts. The blocking read finishes before returning to the Rust caller.
            let status = unsafe {
                dynolig_bounds(
                    concat!(include_str!("bounds.cl"), "\0").as_ptr().cast(),
                    profits.as_ptr(),
                    cutoff.as_ptr(),
                    counts.as_mut_ptr(),
                    n as u32,
                    draws as u32,
                    losses.len(),
                )
            };
            if status != 0 {
                return Err("OpenCL GPU enumeration failed");
            }
            for (loss, c) in losses.iter_mut().zip(counts.chunks_exact(2 * m + 1)) {
                if c[2 * m] != 0 {
                    *loss = f64::INFINITY;
                    continue;
                }
                for (i, &y) in market.observed.iter().enumerate() {
                    let d = (c[i] as f64 / draws as f64 - y)
                        .max(y - c[m + i] as f64 / draws as f64)
                        .max(0.);
                    *loss += market.weight * d * d;
                }
            }
        }
    }
    Ok(out)
}
