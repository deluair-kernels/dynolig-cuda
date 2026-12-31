use dynolig_cuda_core::{bbl, entry, minimum};
use std::{env, fs, process::ExitCode};
fn read(path: &str) -> Result<Vec<f64>, String> {
    fs::read_to_string(path)
        .map_err(|e| e.to_string())?
        .split_whitespace()
        .map(|x| x.parse().map_err(|_| format!("invalid number {x}")))
        .collect()
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, count, path] if cmd == "br" => println!(
            "{}",
            entry::bresnahan_reiss(&read(path)?, count.parse().map_err(|_| "invalid count")?)?
        ),
        [cmd, draws, cost] if cmd == "berry" => {
            for p in entry::berry(&read(draws)?, &read(cost)?)? {
                println!("{p}")
            }
        }
        [cmd, k, rows, grid] if cmd == "bbl" => {
            let k: usize = k.parse().map_err(|_| "invalid dimension")?;
            let grid = read(grid)?;
            let mut out = vec![0.; grid.len().checked_div(k).ok_or("zero dimension")?];
            bbl::score(
                &read(rows)?,
                &grid,
                k,
                &mut out,
                std::thread::available_parallelism().map_or(1, usize::from),
            )?;
            let i = minimum(&out)?;
            println!("{} {}", i, out[i])
        }
        _ => {
            return Err(
                "usage: dynolig-cuda br COUNT PROFITS | berry DRAWS COSTS | bbl K CONTRASTS GRID"
                    .into(),
            )
        }
    }
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
