mod pair;
use dynolig_cuda_core::empirical::{self, Panel};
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
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    let number = |x: &str| x.parse::<usize>().map_err(|_| "invalid integer");
    match args.as_slice() {
        [cmd, path, lags, draws] if cmd == "panel" => {
            let panel = Panel::load(path)?;
            println!("{}", panel.report(number(lags)?, number(draws)?)?);
        }
        [cmd, path, y, x, g, t, lags, draws] if cmd == "ols" => {
            let fit = empirical::regression(path, y, x, g, t, number(lags)?, number(draws)?)?;
            println!("{fit}");
        }
        [cmd, path, a, b] if cmd == "pair" || cmd == "pair-gpu" => {
            let panel = Panel::load(path)?;
            let ids = [a.parse().map_err(|_|"invalid firm")?, b.parse().map_err(|_|"invalid firm")?];
            println!("{}", pair::estimate(&panel, ids, workers, cmd=="pair-gpu")?);
        }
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
                "usage: dynolig-cuda panel FILE LAGS DRAWS | ols FILE Y X1,X2 CLUSTER TIME LAGS DRAWS | pair[-gpu] FILE FIRM1 FIRM2 | br COUNT PROFITS | berry DRAWS COSTS | bbl K CONTRASTS GRID"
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
