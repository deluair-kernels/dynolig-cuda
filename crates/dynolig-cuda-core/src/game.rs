//! Simultaneous finite Markov games with independent centered extreme-value shocks.
use super::*;

pub struct Game {
    pub states: usize,
    pub actions: Vec<usize>,
    pub discount: f64,
    pub scale: f64,
    pub k: usize,
    pub features: Vec<f64>,
    pub transitions: Vec<Vec<(usize, f64)>>,
}
#[derive(Clone, Copy)]
pub struct Controls {
    pub tolerance: f64,
    pub max_iterations: usize,
    pub damping: f64,
    pub threads: usize,
}
impl Default for Controls {
    fn default() -> Self {
        Self {
            tolerance: 1e-9,
            max_iterations: 5000,
            damping: 0.5,
            threads: 1,
        }
    }
}
pub struct Fit {
    pub parameters: Vec<f64>,
    pub policy: Vec<f64>,
    pub values: Vec<f64>,
    pub iterations: usize,
    pub residual: f64,
    pub loss: f64,
}
impl Controls {
    pub(crate) fn check(self) -> Result<()> {
        require(
            self.tolerance.is_finite()
                && self.tolerance > 0.
                && self.max_iterations > 0
                && self.damping > 0.
                && self.damping <= 1.,
        )
    }
}
fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
}
impl Game {
    pub(crate) fn check(&self) -> Result<()> {
        require(
            self.states > 0
                && !self.actions.is_empty()
                && self.k > 0
                && (0. ..1.).contains(&self.discount)
                && self.scale >= 0.
                && self.scale.is_finite(),
        )?;
        let m = self
            .actions
            .iter()
            .try_fold(self.states, |v, &a| v.checked_mul(a))
            .ok_or("profile overflow")?;
        require(
            m > 0
                && m == self.transitions.len()
                && finite(&self.features)
                && self.features.len().is_multiple_of(self.k)
                && self.features.len() / self.k / self.actions.len() == m
                && (self.features.len() / self.k).is_multiple_of(self.actions.len()),
        )?;
        for row in &self.transitions {
            require(
                row.iter().all(|&(s, p)| s < self.states && p >= 0.)
                    && (row.iter().map(|x| x.1).sum::<f64>() - 1.).abs() < 1e-10,
            )?;
        }
        Ok(())
    }
    pub(crate) fn width(&self) -> usize {
        self.actions.iter().sum()
    }
    pub(crate) fn profiles(&self) -> usize {
        self.transitions.len() / self.states
    }
    pub(crate) fn policy_check(&self, p: &[f64]) -> Result<()> {
        self.check()?;
        require(self.states.checked_mul(self.width()) == Some(p.len()))?;
        for row in p.chunks_exact(self.width()) {
            let mut off = 0;
            for &a in &self.actions {
                require(probability(&row[off..off + a]))?;
                off += a
            }
        }
        Ok(())
    }
    pub fn frequencies(&self, counts: &[f64], prior: f64) -> Result<Vec<f64>> {
        self.check()?;
        require(
            self.states.checked_mul(self.width()) == Some(counts.len())
                && finite(counts)
                && counts.iter().all(|&x| x >= 0.)
                && prior >= 0.,
        )?;
        let mut p = counts.to_vec();
        for row in p.chunks_exact_mut(self.width()) {
            let mut off = 0;
            for &a in &self.actions {
                let r = &mut row[off..off + a];
                let total = r.iter().sum::<f64>() + prior * a as f64;
                require(total > 0. && total.is_finite())?;
                for x in r {
                    *x = (*x + prior) / total
                }
                off += a
            }
        }
        Ok(p)
    }
    // Evaluate every payoff basis and the entropy intercept simultaneously.
    pub(crate) fn basis(&self, p: &[f64], c: Controls) -> Result<Vec<f64>> {
        let n = self.actions.len();
        let d = self.k + 1;
        let w = self.width();
        let size = self.states * n * d;
        let mut v = vec![0.; size];
        let mut next = v.clone();
        let mut q = vec![0.; p.len() * d];
        let mut mass = vec![0.; self.transitions.len() * n];
        for (r, m) in mass.chunks_exact_mut(n).enumerate() {
            let mut j = r % self.profiles();
            let mut off = r / self.profiles() * w;
            m.fill(1.);
            for (i, &a) in self.actions.iter().enumerate() {
                let prob = p[off + j % a];
                j /= a;
                off += a;
                for (l, x) in m.iter_mut().enumerate() {
                    if l != i {
                        *x *= prob
                    }
                }
            }
        }
        // Small games share the same transition operator across all payoff bases.
        let direct = self.states <= 128;
        if direct {
            use nalgebra::DMatrix;
            let mut lhs = DMatrix::<f64>::identity(self.states, self.states);
            let mut rhs = DMatrix::<f64>::zeros(self.states, n * d);
            for (r, row) in self.transitions.iter().enumerate() {
                let s = r / self.profiles();
                let mut j = r % self.profiles();
                let mut off = s * w;
                let mut prob = 1.;
                for (i, &a) in self.actions.iter().enumerate() {
                    let z = p[off + j % a];
                    if r.is_multiple_of(self.profiles()) {
                        for &pi in &p[off..off + a] {
                            if pi > 0. {
                                rhs[(s, i * d + self.k)] -= self.scale * pi * pi.ln();
                            }
                        }
                    }
                    prob *= z;
                    j /= a;
                    off += a;
                }
                for &(t, pt) in row {
                    lhs[(s, t)] -= self.discount * prob * pt;
                }
                for i in 0..n {
                    for h in 0..self.k {
                        rhs[(s, i * d + h)] += prob * self.features[(r * n + i) * self.k + h];
                    }
                }
            }
            let solution = lhs.lu().solve(&rhs).ok_or("singular policy system")?;
            v.copy_from_slice(solution.transpose().as_slice());
            require(finite(&v))?;
        }
        for _ in 0..c.max_iterations {
            // Keep the small problems serial to avoid spawning per Bellman step.
            let threads = if size < 4096 { 1 } else { c.threads };
            parallel(&mut q, threads, |start, chunk| {
                for (idx, x) in chunk.iter_mut().enumerate() {
                    let pos = start + idx;
                    let h = pos % d;
                    let s = pos / d / w;
                    let mut action = pos / d % w;
                    let mut i = 0;
                    let mut stride = 1;
                    while action >= self.actions[i] {
                        action -= self.actions[i];
                        stride *= self.actions[i];
                        i += 1
                    }
                    let period = stride * self.actions[i];
                    let mut sum = 0.;
                    for block in (s * self.profiles()..(s + 1) * self.profiles()).step_by(period) {
                        let base = block + action * stride;
                        for r in base..base + stride {
                            let payoff = if h == self.k {
                                0.
                            } else {
                                self.features[(r * n + i) * self.k + h]
                            };
                            let ev: f64 = self.transitions[r]
                                .iter()
                                .map(|&(t, prob)| prob * v[(t * n + i) * d + h])
                                .sum();
                            sum += mass[r * n + i] * (payoff + self.discount * ev);
                        }
                    }
                    *x = sum
                }
            });
            next.fill(0.);
            let mut off = 0;
            for (i, value) in next.chunks_exact_mut(d).enumerate() {
                for _ in 0..self.actions[i % n] {
                    let prob = p[off];
                    if prob > 0. {
                        for h in 0..d {
                            value[h] += prob * q[off * d + h]
                        }
                        value[self.k] -= self.scale * prob * prob.ln()
                    }
                    off += 1
                }
            }
            require(finite(&next) && finite(&q))?;
            let residual = distance(&next, &v);
            let roundoff = if direct {
                64. * f64::EPSILON * v.iter().fold(1_f64, |m, x| m.max(x.abs()))
            } else {
                0.
            };
            if residual <= (c.tolerance * (1. - self.discount)).max(roundoff) {
                return Ok(q);
            }
            std::mem::swap(&mut v, &mut next);
        }
        Err("policy evaluation did not converge")
    }
    fn response(
        &self,
        q: &[f64],
        b: &[f64],
        p: &mut [f64],
        values: &mut [f64],
        counts: Option<&[f64]>,
    ) -> Result<f64> {
        require(b.len() == self.k && finite(b))?;
        let mut loss = 0.;
        let mut off = 0;
        for (i, value) in values.iter_mut().enumerate() {
            let a = self.actions[i % self.actions.len()];
            let row = &mut p[off..off + a];
            if self.scale == 0. {
                require(counts.is_none())?;
                let mut best = 0;
                *value = f64::NEG_INFINITY;
                for j in 0..a {
                    let base = (off + j) * (self.k + 1);
                    let payoff = dot(b, &q[base..base + self.k]) + q[base + self.k];
                    require(payoff.is_finite())?;
                    if payoff > *value {
                        best = j;
                        *value = payoff
                    }
                }
                row.fill(0.);
                row[best] = 1.;
                off += a;
                continue;
            }
            let mut max = f64::NEG_INFINITY;
            for (j, x) in row.iter_mut().enumerate() {
                let base = (off + j) * (self.k + 1);
                *x = dot(b, &q[base..base + self.k]) + q[base + self.k];
                require(x.is_finite())?;
                max = max.max(*x)
            }
            for x in row.iter_mut() {
                let gap = *x - max;
                *x = if gap.is_finite() {
                    gap / self.scale
                } else {
                    *x / self.scale - max / self.scale
                };
            }
            let logsum = row.iter().map(|x| x.exp()).sum::<f64>().ln();
            *value = max + logsum * self.scale;
            for (j, x) in row.iter_mut().enumerate() {
                let lp = *x - logsum;
                if let Some(y) = counts {
                    if y[off + j] > 0. {
                        loss -= y[off + j] * lp
                    }
                }
                *x = lp.exp()
            }
            off += a
        }
        require(finite(values) && finite(p) && loss.is_finite())?;
        Ok(loss)
    }
    /// Evaluate a fixed CCP vector and return its logit best response.
    pub fn best_response(&self, p: &[f64], b: &[f64], c: Controls) -> Result<(Vec<f64>, Vec<f64>)> {
        c.check()?;
        self.policy_check(p)?;
        let q = self.basis(p, c)?;
        let mut next = p.to_vec();
        let mut v = vec![0.; self.states * self.actions.len()];
        self.response(&q, b, &mut next, &mut v, None)?;
        Ok((next, v))
    }
    pub fn mpe(&self, start: &[f64], b: &[f64], c: Controls) -> Result<Fit> {
        self.iterate(start, b, None, c)
    }
    /// Nested pseudo-likelihood with a finite parameter sieve.
    pub fn npl(&self, start: &[f64], counts: &[f64], grid: &[f64], c: Controls) -> Result<Fit> {
        require(
            counts.len() == start.len()
                && finite(counts)
                && counts.iter().all(|&x| x >= 0.)
                && counts.iter().any(|&x| x > 0.),
        )?;
        self.iterate(start, grid, Some(counts), c)
    }
    fn iterate(
        &self,
        start: &[f64],
        grid: &[f64],
        counts: Option<&[f64]>,
        c: Controls,
    ) -> Result<Fit> {
        self.policy_check(start)?;
        c.check()?;
        require(
            finite(grid)
                && !grid.is_empty()
                && grid.len().is_multiple_of(self.k)
                && (counts.is_some() || grid.len() == self.k),
        )?;
        let mut p = start.to_vec();
        let mut br = p.clone();
        let mut v = vec![0.; self.states * self.actions.len()];
        let mut losses = vec![0.; grid.len() / self.k];
        for iterations in 1..=c.max_iterations {
            let q = self.basis(&p, c)?;
            if losses.len() > 1 {
                parallel(&mut losses, c.threads, |base, chunk| {
                    let mut prob = vec![0.; p.len()];
                    let mut val = vec![0.; v.len()];
                    for (x, b) in chunk
                        .iter_mut()
                        .zip(grid[base * self.k..].chunks_exact(self.k))
                    {
                        *x = self
                            .response(&q, b, &mut prob, &mut val, counts)
                            .unwrap_or(f64::INFINITY)
                    }
                });
            }
            let j = minimum(&losses)? * self.k;
            let b = &grid[j..j + self.k];
            let loss = self.response(&q, b, &mut br, &mut v, counts)?;
            let residual = distance(&p, &br);
            if residual <= c.tolerance {
                return Ok(Fit {
                    parameters: b.to_vec(),
                    policy: p,
                    values: v,
                    iterations,
                    residual,
                    loss,
                });
            }
            for (x, y) in p.iter_mut().zip(&br) {
                *x += c.damping * (y - *x)
            }
        }
        Err("CCP iteration did not converge")
    }
    /// Pesendorfer-Schmidt-Dengler distance, W = L' L, empty L denotes identity.
    pub fn psd(&self, first: &[f64], grid: &[f64], l: &[f64], c: Controls) -> Result<Vec<f64>> {
        self.policy_check(first)?;
        c.check()?;
        require(
            finite(grid)
                && !grid.is_empty()
                && grid.len().is_multiple_of(self.k)
                && finite(l)
                && l.len().is_multiple_of(first.len()),
        )?;
        let q = self.basis(first, c)?;
        let mut out = vec![0.; grid.len() / self.k];
        parallel(&mut out, c.threads, |start, chunk| {
            let mut p = first.to_vec();
            let mut v = vec![0.; self.states * self.actions.len()];
            for (x, b) in chunk
                .iter_mut()
                .zip(grid[start * self.k..].chunks_exact(self.k))
            {
                if self.response(&q, b, &mut p, &mut v, None).is_err() {
                    *x = f64::INFINITY;
                    continue;
                }
                for (a, y) in p.iter_mut().zip(first) {
                    *a -= y
                }
                *x = if l.is_empty() {
                    dot(&p, &p)
                } else {
                    l.chunks_exact(p.len()).map(|r| dot(r, &p).powi(2)).sum()
                }
            }
        });
        Ok(out)
    }
}
