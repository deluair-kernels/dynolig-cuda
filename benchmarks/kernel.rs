use dynolig_cuda_core::bbl::score;
use std::{hint::black_box, time::Instant};
fn main() {
    let threads = std::env::args().nth(1).unwrap().parse().unwrap();
    let lattice = |n: usize, m: usize, width: usize| {
        (0..n)
            .map(|i| {
                let r = i / width;
                let j = i % width + 1;
                let x = (r % 127 + j * (r / 127 % 127) + j * j * (r / 16129)) * (m + j) + j * m;
                ((x % 127) as f64 - 63.) / 64.
            })
            .collect::<Vec<_>>()
    };
    let rows = lattice(16384 * 4, 37, 4);
    let grid = lattice(2048 * 3, 19, 3);
    let mut out = vec![0.; 2048];
    for run in 0..10 {
        let start = Instant::now();
        score(black_box(&rows), black_box(&grid), 3, &mut out, threads).unwrap();
        let t = start.elapsed().as_secs_f64();
        if run > 0 {
            println!("{t} {}", black_box(&out).iter().sum::<f64>())
        }
    }
    for v in out {
        println!("{v}")
    }
}
