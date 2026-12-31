//! Common-random-number comparisons under alternative Markov policies.
use super::{game::Game, *};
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
    /// Return mean baseline minus deviation features, followed by the shock difference.
    pub fn contrasts(&self, base: &[f64], dev: &[Deviation], sim: Simulation) -> Result<Vec<f64>> {
        self.policy_check(base)?;
        require(!dev.is_empty() && sim.paths > 0 && sim.horizon > 0)?;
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
                        let index = |side: usize| state[side] * self.profiles() + profile[side];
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
    parallel(out, threads, |start, chunk| {
        for (block, tile) in chunk.chunks_mut(32).enumerate() {
            tile.fill(0.);
            let base = (start + block * 32) * k;
            for stripe in rows.chunks((k + 1).saturating_mul(256)) {
                if k == 3 && stripe.len() == 1024 {
                    let mut cols = [[0.; 256]; 4];
                    for (j, r) in stripe.as_chunks::<4>().0.iter().enumerate() {
                        for h in 0..4 {
                            cols[h][j] = r[h]
                        }
                    }
                    for (i, x) in tile.iter_mut().enumerate() {
                        let b = &grid[base + i * 3..base + i * 3 + 3];
                        let mut lanes = [0.; 16];
                        for j in (0..256).step_by(16) {
                            for (l, y) in lanes.iter_mut().enumerate() {
                                let t = j + l;
                                let z = cols[0][t] * b[0]
                                    + cols[1][t] * b[1]
                                    + cols[2][t] * b[2]
                                    + cols[3][t];
                                let v = if z > 0. { 0. } else { z };
                                *y += v * v;
                            }
                        }
                        *x += lanes.iter().sum::<f64>();
                    }
                    continue;
                }
                for (i, x) in tile.iter_mut().enumerate() {
                    let b = &grid[base + i * k..base + (i + 1) * k];
                    let mut sum = *x;
                    for r in stripe.chunks_exact(k + 1) {
                        let v = (dot(b, r) + r[k]).min(0.);
                        sum += v * v
                    }
                    *x = sum
                }
            }
        }
    });
    require(finite(out))
}
