use dynolig_cuda_core::{bbl::Packed, empirical::Panel};
use std::{
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let threads = std::env::args().nth(1).ok_or("missing threads")?.parse()?;
    let rows = Panel::load("data/blp_products.csv")?.withdrawals();
    let mut grid = Vec::new();
    for x in 0..8 {
        for y in 0..8 {
            for z in 1..=16 {
                grid.extend([x as f64, y as f64, z as f64 / 8.]);
            }
        }
    }
    let mut inputs = BufWriter::new(File::create("target/benchmark.f64")?);
    for j in 0..4 {
        for row in rows.as_chunks::<4>().0.iter() {
            inputs.write_all(&row[j].to_le_bytes())?;
        }
    }
    for x in &grid {
        inputs.write_all(&x.to_le_bytes())?;
    }
    inputs.flush()?;
    let packed = Packed::new(&rows)?;
    let mut out = vec![0.; grid.len() / 3];
    let mut first = None;
    for _ in 0..10 {
        let start = Instant::now();
        packed.score(black_box(&grid), &mut out, threads)?;
        let elapsed = start.elapsed().as_secs_f64();
        if let Some(reference) = &first {
            assert_eq!(reference, black_box(&out));
            println!("{}", elapsed * 1000.);
        } else {
            first = Some(out.clone());
        }
    }
    for v in out {
        println!("{v}");
    }
    Ok(())
}
