//! Finite empirical games. Layouts and normalization are specified in the README.
pub mod bbl;
pub mod entry;
pub mod game;
pub type Result<T> = std::result::Result<T, &'static str>;
fn require(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err("invalid dimensions, probabilities or numerical inputs")
    }
}
fn finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}
fn probability(x: &[f64]) -> bool {
    x.iter().all(|&v| v >= 0.) && (x.iter().sum::<f64>() - 1.).abs() < 1e-10
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn parallel<T: Send>(out: &mut [T], threads: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let workers = threads
        .max(1)
        .min(out.len())
        .min(std::thread::available_parallelism().map_or(1, usize::from));
    if workers <= 1 {
        f(0, out);
        return;
    }
    let block = out.len().div_ceil(workers);
    std::thread::scope(|s| {
        for (i, slice) in out.chunks_mut(block).enumerate() {
            let f = &f;
            s.spawn(move || f(i * block, slice));
        }
    });
}
pub fn minimum(values: &[f64]) -> Result<usize> {
    values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|x| x.0)
        .ok_or("no finite criterion")
}
pub mod empirical;
pub mod industry;
pub mod inference;
