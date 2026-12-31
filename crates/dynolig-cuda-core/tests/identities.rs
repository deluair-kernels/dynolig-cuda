use dynolig_cuda_core::{bbl::*, entry::*, game::*, industry::*, minimum};
fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-8, "{x} != {y}")
}
fn binary() -> Game {
    Game {
        states: 1,
        actions: vec![2, 2],
        discount: 0.5,
        scale: 1.,
        k: 1,
        features: vec![0., 0., 1., 0., 0., 1., 1., 1.],
        transitions: vec![vec![(0, 1.)]; 4],
    }
}
#[test]
fn counts() {
    let x = [800., 1., -1., -800.];
    near(
        (0..=4)
            .map(|k| (-bresnahan_reiss(&x, k).unwrap()).exp())
            .sum(),
        1.,
    );
    assert!(bresnahan_reiss(&[1., 2.], 1).is_err());
    let shocks = [-2., -1., 1., -1., 2., 3.];
    let cost = [0., 1.];
    assert_eq!(berry(&shocks, &cost).unwrap(), vec![1. / 3.; 3]);
    let markets = [
        CountMarket {
            features: &[1., -1.],
            count: 1,
            model: CountModel::Ordered,
        },
        CountMarket {
            features: &[0., 0.],
            count: 2,
            model: CountModel::Ranked {
                shocks: &shocks,
                cost: &cost,
            },
        },
    ];
    let loss = likelihood(&markets, &[-1., 1.], 1, 2).unwrap();
    assert!(loss[0].is_infinite());
    near(loss[1], bresnahan_reiss(&[1., -1.], 1).unwrap() + 3f64.ln())
}
#[test]
fn multiplicity() {
    let m = Market {
        firms: 2,
        features: &[1., 1., 0., -1., -1., 0., 0., 0.],
        shocks: &[0., 0., 2., 2.],
        observed: &[0., 0.25, 0.25, 0.5],
        weight: 1.,
    };
    let (lo, hi) = m.bounds(&[1.]).unwrap();
    assert_eq!(lo, [0., 0., 0., 0.5]);
    assert_eq!(hi, [0., 0.5, 0.5, 0.5]);
    let loss = sweep(&[m], &[1., -1.], 1, 2).unwrap();
    assert_eq!(region(&loss, 1., 0.).unwrap(), [0]);
    near(
        subsample_critical(&[0., 1., 2., 0.], 2, &[0, 1], 2., 0.75).unwrap(),
        4.,
    );
    let cycle = Market {
        firms: 2,
        features: &[1., -1., 0., 1., -1., 0., 0., 0.],
        shocks: &[0., 0.],
        observed: &[1., 0., 0., 0.],
        weight: 1.,
    };
    assert!(cycle.bounds(&[1.]).is_err());
}
#[test]
fn logit_fixed_point_and_estimation() {
    let g = binary();
    let c = Controls {
        threads: 2,
        ..Controls::default()
    };
    let b = 3f64.ln();
    let counts = [1., 3., 1., 3.];
    let first = g.frequencies(&counts, 0.).unwrap();
    let est = g.npl(&[0.5; 4], &counts, &[-b, 0., b], c).unwrap();
    near(est.parameters[0], b);
    near(est.values[0], 4f64.ln() * 2.);
    near(est.loss, -2. * (0.25f64.ln() + 3. * 0.75f64.ln()));
    let loss = g.psd(&first, &[-b, b], &[1., 0., 0., 0.], c).unwrap();
    near(loss[0], 0.25);
    near(loss[1], 0.);
    let fit = g.mpe(&first, &[b], c).unwrap();
    assert!(fit.residual < c.tolerance);
    assert!(g.mpe(&[0.; 4], &[b], c).is_err());
    assert!(g
        .mpe(
            &[0.5; 4],
            &[b],
            Controls {
                max_iterations: 1,
                ..c
            }
        )
        .is_err())
}
#[test]
fn merger_internalizes_business_stealing() {
    let mut g = binary();
    g.scale = 0.;
    g.features = vec![0., 0., 3., 0., 0., 4., 1., 1.];
    let c = Controls {
        damping: 1.,
        ..Controls::default()
    };
    let separate = g.mpe(&[0.5; 4], &[1.], c).unwrap();
    assert_eq!(separate.policy, [0., 1., 0., 1.]);
    let joint = g
        .ownership(&[0, 0])
        .unwrap()
        .mpe(&[0.25; 4], &[1.], c)
        .unwrap();
    assert_eq!(joint.policy, [0., 0., 1., 0.]);
    near(joint.values[0], 8.);
}
#[test]
fn investment_and_common_depreciation() {
    let g = Ladder {
        firms: 2,
        levels: 3,
        investment: &[0., 1.],
        productivity: 1.,
        depreciation: 0.5,
        operating: &[1.; 18],
        discount: 0.5,
        scale: 1.,
    }
    .build()
    .unwrap();
    let row = &g.transitions[4 * 9 + 8];
    near(row.iter().filter(|x| x.0 == 4).map(|x| x.1).sum(), 0.625);
    near(row.iter().filter(|x| x.0 == 8).map(|x| x.1).sum(), 0.125);
    assert_eq!(&g.features[16..20], &[0., -1., -1., 0.]);
    let fit = g
        .mpe(&[1. / 3.; 54], &[1., 1., 1., 1.], Controls::default())
        .unwrap();
    assert!(fit.policy[1] > fit.policy[2]);
}
#[test]
fn poisson_investment() {
    let g = Continuous {
        players: 1,
        rho: 1.,
        external: vec![vec![], vec![]],
        choices: vec![
            vec![
                Control {
                    flow: 0.,
                    rates: vec![],
                },
                Control {
                    flow: -1.,
                    rates: vec![(1, 1.)],
                },
            ],
            vec![Control {
                flow: 5.,
                rates: vec![],
            }],
        ],
    };
    let fit = g.solve(&[0.; 2], Controls::default()).unwrap();
    assert_eq!(fit.policy, [1, 0]);
    near(fit.values[0], 2.);
    near(fit.values[1], 5.);
}
#[test]
fn paired_paths() {
    let g = binary();
    let dev = [
        Deviation {
            state: 0,
            player: 0,
            policy: &[1., 0.],
        },
        Deviation {
            state: 0,
            player: 1,
            policy: &[0., 1.],
        },
    ];
    let run = |threads| {
        g.contrasts(
            &[0., 1., 0., 1.],
            &dev,
            Simulation {
                paths: 10000,
                horizon: 10,
                seed: 17,
                threads,
            },
        )
        .unwrap()
    };
    let a = run(1);
    assert_eq!(a, run(4));
    near(a[0], 2. * (1. - 0.5f64.powi(10)));
    assert!(a[1].abs() < 0.1);
    assert_eq!(&a[2..], &[0., 0.]);
    let mut out = [0.; 2];
    score(&a, &[-1., 1.], 1, &mut out, 2).unwrap();
    assert_eq!(minimum(&out).unwrap(), 1);
}
#[test]
fn blocked_tail() {
    let rows: Vec<_> = (0..257 * 4).map(|i| (i % 17) as f64 - 8.).collect();
    let grid: Vec<_> = (0..67 * 3).map(|i| (i % 9) as f64 - 5.).collect();
    let mut out = [0.; 67];
    score(&rows, &grid, 3, &mut out, 2).unwrap();
    for (y, b) in out.iter().zip(grid.as_chunks::<3>().0) {
        let expected: f64 = rows
            .as_chunks::<4>()
            .0
            .iter()
            .map(|r| {
                (r[0] * b[0] + r[1] * b[1] + r[2] * b[2] + r[3])
                    .min(0.)
                    .powi(2)
            })
            .sum();
        assert_eq!(*y, expected)
    }
}

#[test]
fn strategic_response_with_future_entry_cost() {
    let mut g = binary();
    g.states = 2;
    g.features = vec![
        0., 0., -1., 0., 0., 0., -3., 0., 2., 0., 2., 0., 2., 0., 2., 0.,
    ];
    g.transitions = (0..8)
        .map(|r| vec![(usize::from(r >= 4 || r % 2 == 1), 1.)])
        .collect();
    let (p, v) = g
        .best_response(
            &[1., 0., 0.25, 0.75, 1., 0., 1., 0.],
            &[1.],
            Controls::default(),
        )
        .unwrap();
    // Player zero gets -2.5 now and 0.5 * 4 in continuation if entering.
    near(p[1], 1. / (1. + 0.5f64.exp()));
    near(v[0], (-0.5f64).exp().ln_1p());
}
