//! Independent facility transitions, joint ownership and continuous-time investment.
use super::{
    game::{Controls, Game},
    *,
};
/// Product distribution over next quality levels. Level zero can represent inactivity.
pub fn product(laws: &[&[f64]]) -> Result<Vec<(usize, f64)>> {
    require(!laws.is_empty())?;
    let mut row = vec![(0, 1.)];
    let mut stride = 1usize;
    for law in laws {
        require(probability(law))?;
        let size = stride.checked_mul(law.len()).ok_or("state overflow")?;
        let mut next = Vec::new();
        for (j, &p) in law.iter().enumerate() {
            if p > 0. {
                for &(s, q) in &row {
                    next.push((s + j * stride, p * q))
                }
            }
        }
        row = next;
        stride = size
    }
    Ok(row)
}
impl Game {
    /// Combine facilities under contiguous owner IDs, preserving all joint choices.
    pub fn ownership(&self, owner: &[usize]) -> Result<Self> {
        self.check()?;
        require(owner.len() == self.actions.len() && owner.iter().all(|&i| i < owner.len()))?;
        let n = owner.iter().max().unwrap() + 1;
        let mut actions = vec![1; n];
        let mut strides = Vec::new();
        for (&i, &a) in owner.iter().zip(&self.actions) {
            strides.push(actions[i]);
            actions[i] *= a
        }
        require((0..n).all(|i| owner.contains(&i)))?;
        let mut features = vec![0.; self.transitions.len() * n * self.k];
        let mut transitions = vec![Vec::new(); self.transitions.len()];
        let m = self.profiles();
        for r in 0..self.transitions.len() {
            let mut old = r % m;
            let mut new = r - old;
            for (i, &id) in owner.iter().enumerate() {
                new += old % self.actions[i] * strides[i] * actions[..id].iter().product::<usize>();
                old /= self.actions[i];
            }
            transitions[new] = self.transitions[r].clone();
            for (i, &id) in owner.iter().enumerate() {
                for k in 0..self.k {
                    features[(new * n + id) * self.k + k] +=
                        self.features[(r * owner.len() + i) * self.k + k]
                }
            }
        }
        require(finite(&features))?;
        Ok(Self {
            states: self.states,
            actions,
            discount: self.discount,
            scale: self.scale,
            k: self.k,
            features,
            transitions,
        })
    }
}

pub struct Control {
    pub flow: f64,
    pub rates: Vec<(usize, f64)>,
}
pub struct Continuous {
    pub players: usize,
    pub rho: f64,
    pub choices: Vec<Vec<Control>>,
    pub external: Vec<Vec<(usize, f64)>>,
}
pub struct Solution {
    pub policy: Vec<usize>,
    pub values: Vec<f64>,
    pub residual: f64,
    pub iterations: usize,
}
impl Continuous {
    /// Uniformized continuous-time HJB, own control affects own flow and event rates.
    pub fn solve(&self, start: &[f64], c: Controls) -> Result<Solution> {
        let n = self.players;
        let states = self.external.len();
        require(
            n > 0
                && states > 0
                && states.checked_mul(n) == Some(start.len())
                && self.choices.len() == start.len()
                && finite(start)
                && self.rho.is_finite()
                && self.rho > 0.
                && c.tolerance > 0.
                && c.tolerance.is_finite()
                && c.damping > 0.
                && c.damping <= 1.,
        )?;
        let rate = |events: &[(usize, f64)]| -> Result<f64> {
            require(events.iter().all(|&(s, h)| s < states && h >= 0.))?;
            Ok(events.iter().map(|x| x.1).sum())
        };
        let mut lambda = 0f64;
        for (s, ext) in self.external.iter().enumerate() {
            let mut total = rate(ext)?;
            for controls in &self.choices[s * n..(s + 1) * n] {
                require(!controls.is_empty())?;
                let mut highest = 0f64;
                for a in controls {
                    require(a.flow.is_finite())?;
                    highest = highest.max(rate(&a.rates)?)
                }
                total += highest
            }
            lambda = lambda.max(total)
        }
        let denom = self.rho + lambda;
        require(denom.is_finite())?;
        let mut v = start.to_vec();
        let mut policy = vec![0; v.len()];
        let mut change = vec![0.; v.len()];
        for iterations in 1..=c.max_iterations {
            let effect = |events: &[(usize, f64)], idx: usize| -> f64 {
                events
                    .iter()
                    .map(|&(s, r)| r * (v[s * n + idx % n] - v[idx]))
                    .sum()
            };
            parallel(&mut policy, c.threads, |start, chunk| {
                for (j, p) in chunk.iter_mut().enumerate() {
                    let idx = start + j;
                    let mut best = f64::NEG_INFINITY;
                    for (a, control) in self.choices[idx].iter().enumerate() {
                        let gain = control.flow + effect(&control.rates, idx);
                        if gain > best {
                            best = gain;
                            *p = a
                        }
                    }
                }
            });
            parallel(&mut change, c.threads, |start, chunk| {
                for (j, x) in chunk.iter_mut().enumerate() {
                    let i = start + j;
                    let state = i / n;
                    *x = self.choices[i][policy[i]].flow - self.rho * v[i]
                        + effect(&self.external[state], i);
                    for (r, &a) in policy.iter().enumerate().skip(state * n).take(n) {
                        *x += effect(&self.choices[r][a].rates, i)
                    }
                }
            });
            require(finite(&change))?;
            let residual = change.iter().map(|x| x.abs()).fold(0., f64::max);
            if residual <= c.tolerance {
                return Ok(Solution {
                    policy,
                    values: v,
                    residual,
                    iterations,
                });
            }
            for (x, y) in v.iter_mut().zip(&change) {
                *x += c.damping * (*y / denom)
            }
        }
        Err("HJB iteration did not converge")
    }
}

/// Symmetric quality ladder. Firm 0 is the low-order digit of the state.
pub struct Ladder<'a> {
    pub firms: usize,
    pub levels: usize,
    pub investment: &'a [f64],
    pub productivity: f64,
    pub depreciation: f64,
    pub operating: &'a [f64],
    pub discount: f64,
    pub scale: f64,
}
impl Ladder<'_> {
    /// Action 0 exits or stays out. Other actions enter or stay at a chosen investment.
    pub fn build(&self) -> Result<Game> {
        let n = self.firms;
        let l = self.levels;
        require(
            n > 0
                && n < usize::BITS as usize
                && l >= 2
                && !self.investment.is_empty()
                && finite(self.investment)
                && self.investment.iter().all(|&x| x >= 0.)
                && self.productivity >= 0.
                && self.productivity.is_finite()
                && (0. ..=1.).contains(&self.depreciation),
        )?;
        let states = l.checked_pow(n as u32).ok_or("state overflow")?;
        require(states.checked_mul(n) == Some(self.operating.len()) && finite(self.operating))?;
        let a = 1 + self.investment.len();
        let profiles = a.checked_pow(n as u32).ok_or("profile overflow")?;
        let rows = states.checked_mul(profiles).ok_or("row overflow")?;
        let mut features = Vec::new();
        let mut transitions = Vec::new();
        transitions
            .try_reserve_exact(rows)
            .map_err(|_| "transition table too large")?;
        features
            .try_reserve_exact(rows.checked_mul(4 * n).ok_or("feature overflow")?)
            .map_err(|_| "feature table too large")?;
        let mut laws = vec![vec![0.; l]; n];
        for state in 0..states {
            for profile in 0..profiles {
                let mut row = Vec::new();
                for (down, weight) in [(0, 1. - self.depreciation), (1, self.depreciation)] {
                    let mut s = state;
                    let mut j = profile;
                    for (i, law) in laws.iter_mut().enumerate() {
                        let q = s % l;
                        let action = j % a;
                        s /= l;
                        j /= a;
                        let active = q > 0;
                        let stay = action > 0;
                        let x = if stay {
                            self.investment[action - 1]
                        } else {
                            0.
                        };
                        if down == 0 {
                            features.extend([
                                if active && stay {
                                    self.operating[state * n + i]
                                } else {
                                    0.
                                },
                                -x,
                                -((!active && stay) as u8 as f64),
                                (active && !stay) as u8 as f64,
                            ]);
                        }
                        law.fill(0.);
                        if !stay {
                            law[0] = 1.;
                            continue;
                        }
                        let z = self.productivity * x;
                        require(z.is_finite())?;
                        let success = z / (1. + z);
                        let low = q.max(1).saturating_sub(down).max(1);
                        let high = (q.max(1) + 1 - down).min(l - 1);
                        law[low] += 1. - success;
                        law[high] += success;
                    }
                    if weight > 0. {
                        let refs: Vec<_> = laws.iter().map(Vec::as_slice).collect();
                        for (t, p) in product(&refs)? {
                            row.push((t, p * weight))
                        }
                    }
                }
                row.sort_unstable_by_key(|x| x.0);
                row.dedup_by(|a, b| {
                    if a.0 == b.0 {
                        b.1 += a.1;
                        true
                    } else {
                        false
                    }
                });
                transitions.push(row)
            }
        }
        let game = Game {
            states,
            actions: vec![a; n],
            discount: self.discount,
            scale: self.scale,
            k: 4,
            features,
            transitions,
        };
        game.check()?;
        Ok(game)
    }
}
