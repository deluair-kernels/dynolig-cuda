use dynolig_cuda_core::{
    bbl::{score, Deviation, Simulation},
    empirical::Panel,
    entry::{self, CountMarket, CountModel, Market},
    game::{Controls, Game},
    minimum, Result,
};
use serde_json::{json, Value};

pub fn estimate(panel: &Panel, ids: [i64; 2], threads: usize, gpu: bool) -> Result<Value> {
    let states = panel.pair(ids)?;
    let mut observed = [0.; 4];
    let mut counts = [0.; 16];
    for &s in &states {
        observed[s] += 1.;
    }
    for v in &mut observed {
        *v /= states.len() as f64;
    }
    for w in states.windows(2) {
        for i in 0..2 {
            counts[4 * w[0] + 2 * i + ((w[1] >> i) & 1)] += 1.;
        }
    }
    let mut grid = Vec::new();
    for alpha in -8..=8 {
        for rival in 0..=8 {
            grid.extend([alpha as f64 / 2., rival as f64 / 2.]);
        }
    }
    let mut shocks = vec![];
    let quantile = |i: usize| {
        let p = (i as f64 + 0.5) / 32.;
        (p / (1. - p)).ln()
    };
    for i in 0..32 {
        for j in 0..32 {
            shocks.extend([quantile(i), quantile(j)])
        }
    }
    let market = Market {
        firms: 2,
        features: &[
            1., 0., 1., 0., 0., 0., 1., -1., 1., -1., 0., 0., 0., 0., 0., 0.,
        ],
        shocks: &shocks,
        observed: &observed,
        weight: 1.,
    };
    let markets = std::slice::from_ref(&market);
    let ct = if gpu {
        #[cfg(any(target_os = "macos", feature = "opencl"))]
        {
            entry::sweep_gpu(markets, &grid, 2)?
        }
        #[cfg(not(any(target_os = "macos", feature = "opencl")))]
        {
            return Err("rebuild with --features opencl");
        }
    } else {
        entry::sweep(markets, &grid, 2, threads)?
    };
    let i = minimum(&ct)?;
    let bounds = market.bounds(&grid[i * 2..i * 2 + 2])?;
    let ordered = states
        .iter()
        .map(|s| CountMarket {
            features: &[1., 0., 1., -1.],
            count: s.count_ones() as usize,
            model: CountModel::Ordered,
        })
        .collect::<Vec<_>>();
    let br = entry::likelihood(&ordered, &grid, 2, threads)?;
    let mut berry = vec![];
    for b in grid.as_chunks::<2>().0.iter() {
        let p = entry::berry(&shocks, &[-b[0], b[1] - b[0]])?;
        berry.push(
            states
                .iter()
                .map(|s| -p[s.count_ones() as usize].ln())
                .sum(),
        );
    }
    let best = |loss: &[f64], grid: &[f64], k: usize| -> Result<Value> {
        let j = minimum(loss)?;
        Ok(
            json!({"theta":&grid[j*k..(j+1)*k],"loss":loss[j],"ties":loss.iter().filter(|&&v|v==loss[j]).count()}),
        )
    };
    let mut features = vec![];
    for s in 0..4 {
        for a in 0..4 {
            for i in 0..2 {
                let on = ((a >> i) & 1) as f64;
                features.extend([
                    on,
                    -on * ((a >> (1 - i)) & 1) as f64,
                    -on * (1 - ((s >> i) & 1)) as f64,
                ]);
            }
        }
    }
    let game = Game {
        states: 4,
        actions: vec![2, 2],
        discount: 0.9,
        scale: 1.,
        k: 3,
        features,
        transitions: (0..16).map(|i| vec![(i % 4, 1.)]).collect(),
    };
    let first = game.frequencies(&counts, 0.5)?;
    let sieve = grid
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|b| (0..=8).flat_map(|e| [b[0], b[1], e as f64 / 2.]))
        .collect::<Vec<_>>();
    let c = Controls {
        threads,
        ..Controls::default()
    };
    let psd = game.psd(&first, &sieve, &[], c)?;
    let npl = game.npl(&first, &counts, &sieve, c)?;
    let mpe = game.mpe(&first, &npl.parameters, c)?;
    let merged = game
        .ownership(&[0, 0])?
        .mpe(&[0.25; 16], &npl.parameters, c)?;
    let deviations = (0..4)
        .flat_map(|state| {
            (0..2).flat_map(move |player| {
                [
                    Deviation {
                        state,
                        player,
                        policy: &[1., 0., 1., 0., 1., 0., 1., 0.],
                    },
                    Deviation {
                        state,
                        player,
                        policy: &[0., 1., 0., 1., 0., 1., 0., 1.],
                    },
                ]
            })
        })
        .collect::<Vec<_>>();
    let exact = game.exact_contrasts(&first, &deviations, c)?;
    let paths = 20000;
    let horizon = 80;
    let mc = game.contrasts(
        &first,
        &deviations,
        Simulation {
            paths,
            horizon,
            threads,
            seed: 17,
        },
    )?;
    let mut loss = vec![0.; sieve.len() / 3];
    score(&exact, &sieve, 3, &mut loss, threads)?;
    let exact_fit = best(&loss, &sieve, 3)?;
    score(&mc, &sieve, 3, &mut loss, threads)?;
    let diff = mc
        .iter()
        .zip(&exact)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    Ok(json!({"firm_ids":ids,"profiles":states,"observed":observed,
        "br":best(&br,&grid,2)?,"berry":best(&berry,&grid,2)?,
        "ct":{"grid_loss":ct,"minimum":best(&ct,&grid,2)?,"bounds":bounds,"feasible":ct.iter().filter(|&&x|x==0.).count()},
        "first":first,"counts":counts,"psd":best(&psd,&sieve,3)?,
        "npl":{"theta":npl.parameters,"loss":npl.loss,"iterations":npl.iterations,"residual":npl.residual},
        "mpe":{"policy":mpe.policy,"residual":mpe.residual},
        "merged":{"policy":merged.policy,"residual":merged.residual},
        "bbl":{"paths":paths,"horizon":horizon,"deviations":deviations.len(),"exact":exact_fit,"simulated":best(&loss,&sieve,3)?,"max_contrast_difference":diff}}))
}
