//! Common-random-number comparisons under alternative Markov policies.
use super::{
    game::{Controls, Game},
    *,
};
pub struct Deviation<'a> {
    pub state: usize,
    pub player: usize,
    pub policy: &'a [f64],
}
pub struct Simulation {
    pub paths: usize,
    pub horizon: usize,
    pub seed: u64,
    pub threads: usize,
}
struct Stream(u64);
impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    }
}
impl Game {
    /// Infinite-horizon policy differences, including the expected Gumbel terms.
    pub fn exact_contrasts(
        &self,
        base: &[f64],
        dev: &[Deviation],
        c: Controls,
    ) -> Result<Vec<f64>> {
        self.policy_check(base)?;
        c.check()?;
        require(!dev.is_empty())?;
        let q = self.basis(base, c)?;
        let mut policy = base.to_vec();
        let d = self.k + 1;
        let mut rows = vec![0.; dev.len() * d];
        for (row, alt) in rows.chunks_exact_mut(d).zip(dev) {
            require(alt.state < self.states && alt.player < self.actions.len())?;
            let a = self.actions[alt.player];
            require(
                alt.policy.len() == self.states * a && alt.policy.chunks_exact(a).all(probability),
            )?;
            policy.copy_from_slice(base);
            let start = self.actions[..alt.player].iter().sum::<usize>();
            for (s, values) in alt.policy.chunks_exact(a).enumerate() {
                let pos = s * self.width() + start;
                policy[pos..pos + a].copy_from_slice(values);
            }
            let qa = self.basis(&policy, c)?;
            let off = alt.state * self.width() + start;
            for (sign, p, values) in [(1., base, &q), (-1., policy.as_slice(), &qa)] {
                for j in off..off + a {
                    let prob = p[j];
                    if prob > 0. {
                        for h in 0..d {
                            row[h] += sign * prob * values[j * d + h];
                        }
                        row[self.k] -= sign * self.scale * prob * prob.ln();
                    }
                }
            }
        }
        require(finite(&rows))?;
        Ok(rows)
    }

    /// Return mean baseline minus deviation features, followed by the shock difference.
    pub fn contrasts(&self, base: &[f64], dev: &[Deviation], sim: Simulation) -> Result<Vec<f64>> {
        self.policy_check(base)?;
        require(!dev.is_empty() && sim.paths > 0 && sim.horizon > 0)?;
        let profiles = self.profiles();
        let w = self.width();
        let d = self.k + 1;
        for alt in dev {
            require(alt.state < self.states && alt.player < self.actions.len())?;
            let a = self.actions[alt.player];
            require(
                alt.policy.len() == self.states * a && alt.policy.chunks_exact(a).all(probability),
            )?;
        }
        let blocks = sim.paths.div_ceil(256).min(128);
        let mut partial =
            vec![vec![0.; d]; dev.len().checked_mul(blocks).ok_or("too many deviations")?];
        let logp: Vec<_> = base.iter().map(|x| x.ln()).collect();
        let logdev: Vec<Vec<_>> = dev
            .iter()
            .map(|a| a.policy.iter().map(|x| x.ln()).collect())
            .collect();
        parallel(&mut partial, sim.threads, |start, chunk| {
            for (j, out) in chunk.iter_mut().enumerate() {
                let index = (start + j) / blocks;
                let alt = &dev[index];
                let block = (start + j) % blocks;
                for path in (block..sim.paths).step_by(blocks) {
                    let mut seed = Stream(sim.seed.wrapping_add(path as u64));
                    let mut rng = Stream(seed.next());
                    let mut state = [alt.state; 2];
                    let mut discount = 1.;
                    for _ in 0..sim.horizon {
                        let mut profile = [0; 2];
                        let mut stride = 1;
                        let mut off = 0;
                        for (i, &a) in self.actions.iter().enumerate() {
                            let mut best = [f64::NEG_INFINITY; 2];
                            let mut choice = [0; 2];
                            let mut shock = [0.; 2];
                            for action in 0..a {
                                let g = -(-rng.uniform().ln()).ln();
                                for side in 0..2 {
                                    let log = if side == 1 && i == alt.player {
                                        logdev[index][state[side] * a + action]
                                    } else {
                                        logp[state[side] * w + off + action]
                                    };
                                    if log + g > best[side] {
                                        best[side] = log + g;
                                        choice[side] = action;
                                        shock[side] = g
                                    }
                                }
                            }
                            if i == alt.player {
                                out[self.k] += discount * self.scale * (shock[0] - shock[1])
                            }
                            for side in 0..2 {
                                profile[side] += stride * choice[side]
                            }
                            off += a;
                            stride *= a;
                        }
                        let u = rng.uniform();
                        let index = |side: usize| state[side] * profiles + profile[side];
                        let r0 = index(0);
                        let r1 = index(1);
                        let begin = |r: usize| (r * self.actions.len() + alt.player) * self.k;
                        for (h, x) in out[..self.k].iter_mut().enumerate() {
                            *x += discount
                                * (self.features[begin(r0) + h] - self.features[begin(r1) + h]);
                        }
                        for (side, r) in [r0, r1].into_iter().enumerate() {
                            let row = &self.transitions[r];
                            let mut left = u;
                            state[side] = row.last().unwrap().0;
                            for &(s, p) in row {
                                left -= p;
                                if left < 0. {
                                    state[side] = s;
                                    break;
                                }
                            }
                        }
                        discount *= self.discount;
                    }
                }
            }
        });
        let mut result = vec![0.; d * dev.len()];
        for (row, parts) in result.chunks_exact_mut(d).zip(partial.chunks_exact(blocks)) {
            for part in parts {
                for (x, y) in row.iter_mut().zip(part) {
                    *x += y
                }
            }
            for x in row {
                *x /= sim.paths as f64
            }
        }
        require(finite(&result))?;
        Ok(result)
    }
}

/// Row-major contrasts [payoff coefficients..., intercept]. Sum squared negative parts.
pub fn score(rows: &[f64], grid: &[f64], k: usize, out: &mut [f64], threads: usize) -> Result<()> {
    require(
        k > 0
            && k < usize::MAX
            && !rows.is_empty()
            && rows.len().is_multiple_of(k + 1)
            && !grid.is_empty()
            && grid.len().is_multiple_of(k)
            && grid.len() / k == out.len()
            && finite(rows)
            && finite(grid),
    )?;
    if k == 3 {
        return Packed::new(rows)?.score(grid, out, threads);
    }
    parallel(out, threads, |start, chunk| {
        for (loss, b) in chunk.iter_mut().zip(grid[start * k..].chunks_exact(k)) {
            *loss = 0.;
            for r in rows.chunks_exact(k + 1) {
                let z = dot(b, r) + r[k];
                if !z.is_finite() {
                    *loss = f64::INFINITY;
                    break;
                }
                if z < 0. {
                    *loss += z * z;
                }
            }
        }
    });
    require(finite(out))
}

/// Reusable structure-of-arrays representation for three-parameter sweeps.
pub struct Packed {
    columns: [Vec<f64>; 4],
    max_abs: [f64; 4],
}
impl Packed {
    pub fn new(rows: &[f64]) -> Result<Self> {
        require(!rows.is_empty() && rows.len().is_multiple_of(4) && finite(rows))?;
        Ok(Self {
            max_abs: std::array::from_fn(|i| {
                rows.as_chunks::<4>()
                    .0
                    .iter()
                    .fold(0_f64, |m, r| m.max(r[i].abs()))
            }),
            columns: std::array::from_fn(|i| {
                rows.as_chunks::<4>().0.iter().map(|r| r[i]).collect()
            }),
        })
    }
    pub fn score(&self, grid: &[f64], out: &mut [f64], threads: usize) -> Result<()> {
        require(!out.is_empty() && out.len().checked_mul(3) == Some(grid.len()) && finite(grid))?;
        require(grid.as_chunks::<3>().0.iter().all(|v| {
            let [a, b, c, d] = self.max_abs;
            (d + a * v[0].abs() + b * v[1].abs() + c * v[2].abs()).is_finite()
        }))?;
        let [a, b, c, d] = &self.columns;
        let n = a.len();
        parallel(out, threads, |start, chunk| {
            for (block, tile) in chunk.chunks_mut(8).enumerate() {
                let base = (start + block * 8) * 3;
                let mut beta = [[0.; 8]; 3];
                for (i, row) in grid[base..base + 3 * tile.len()]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .enumerate()
                {
                    for k in 0..3 {
                        beta[k][i] = row[k];
                    }
                }
                // Factor the shared prefix of Cartesian grids once per row.
                let shared = beta[..2]
                    .iter()
                    .all(|r| r[..tile.len()].iter().all(|&v| v == r[0]));
                tile.fill(0.);
                for j in (0..n).step_by(512) {
                    let mut sum = [0.; 8];
                    if shared {
                        for t in j..(j + 512).min(n) {
                            let offset = a[t].mul_add(beta[0][0], b[t].mul_add(beta[1][0], d[t]));
                            for (i, v) in sum.iter_mut().enumerate() {
                                let u = c[t].mul_add(beta[2][i], offset).min(0.);
                                *v = u.mul_add(u, *v);
                            }
                        }
                    } else {
                        for t in j..(j + 512).min(n) {
                            for (i, v) in sum.iter_mut().enumerate() {
                                let offset =
                                    a[t].mul_add(beta[0][i], b[t].mul_add(beta[1][i], d[t]));
                                let u = c[t].mul_add(beta[2][i], offset).min(0.);
                                *v = u.mul_add(u, *v);
                            }
                        }
                    }
                    for (x, v) in tile.iter_mut().zip(sum) {
                        *x += v;
                    }
                }
            }
        });
        require(finite(out))
    }
}
