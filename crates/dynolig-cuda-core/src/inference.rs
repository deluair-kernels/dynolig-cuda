//! Inference for a linear first stage. Cluster corrections use the retained SVD subspace.
use super::*;
use nalgebra::{DMatrix as Matrix, DVector as Vector};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn decompose(x: Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>, f64)> {
    let tol = x.nrows().max(x.ncols()) as f64 * f64::EPSILON;
    let svd = x
        .try_svd(true, true, f64::EPSILON, 1000)
        .ok_or("SVD did not converge")?;
    let s = svd.singular_values;
    let r = s.iter().take_while(|&&a| a > tol * s[0]).count();
    require(r > 0 && finite(s.as_slice()))?;
    let u = svd.u.unwrap().columns(0, r).into_owned();
    let mut map = svd.v_t.unwrap().rows(0, r).transpose();
    for j in 0..r {
        map.column_mut(j).scale_mut(1. / s[j]);
    }
    Ok((u, map, s[0] / s[r - 1]))
}

fn outer(x: &Vector<f64>) -> Matrix<f64> {
    x * x.transpose()
}

/// Row-major design, including any intercept. Periods are integer time coordinates.
pub fn linear(
    x: &[f64],
    y: &[f64],
    cluster: &[i64],
    time: &[i64],
    lags: usize,
    draws: usize,
    seed: u64,
) -> Result<Value> {
    let n = y.len();
    require(
        n > 1
            && x.len().is_multiple_of(n)
            && !x.is_empty()
            && finite(x)
            && finite(y)
            && cluster.len() == n
            && time.len() == n
            && lags < n
            && draws != 1,
    )?;
    let k = x.len() / n;
    let design = Matrix::from_row_slice(n, k, x);
    let (u, map, condition) = decompose(design.clone())?;
    let r = u.ncols();
    require(n > r)?;
    let y = Vector::from_column_slice(y);
    let b = &map * (u.transpose() * &y);
    let e = &y - &design * &b;
    let mut groups = BTreeMap::new();
    let mut periods = BTreeMap::new();
    let mut hc = vec![Matrix::zeros(r, r); 4];
    let mut leverage = 0f64;
    for i in 0..n {
        groups.entry(cluster[i]).or_insert_with(Vec::new).push(i);
        let row = u.row(i).transpose();
        let h = row.norm_squared();
        leverage = leverage.max(h);
        let z = row * e[i];
        *periods.entry(time[i]).or_insert_with(|| Vector::zeros(r)) += &z;
        let m = outer(&z);
        hc[0] += &m;
        if h < 1. - 1e-12 {
            hc[2] += &m / (1. - h);
            hc[3] += &m / (1. - h).powi(2);
        }
    }
    hc[1] = &hc[0] * (n as f64 / (n - r) as f64);
    let g = groups.len();
    require(g > 1 && periods.len() > lags)?;
    let mut cr = vec![Matrix::zeros(r, r); 3];
    let mut invertible = true;
    for ids in groups.values() {
        let ug = u.select_rows(ids);
        let z = ug.transpose() * e.select_rows(ids);
        cr[0] += outer(&z);
        // U_g' f(I-H_gg) = f(I-U_g' U_g) U_g'. Only r by r eigenproblems.
        let eigen = (Matrix::identity(r, r) - ug.transpose() * ug).symmetric_eigen();
        if eigen.eigenvalues.min() <= 1e-12 {
            invertible = false;
            continue;
        }
        let q = eigen.eigenvectors;
        let a = q.transpose() * z;
        cr[1] += outer(&(&q * a.component_div(&eigen.eigenvalues.map(f64::sqrt))));
        cr[2] += outer(&(q * a.component_div(&eigen.eigenvalues)));
    }
    cr[0] *= (g as f64 / (g - 1) as f64) * ((n - 1) as f64 / (n - r) as f64);
    cr[2] *= (g - 1) as f64 / g as f64;
    let mut hac = Matrix::zeros(r, r);
    for (&t, z) in &periods {
        hac += outer(z);
        for lag in 1..=lags {
            if let Some(z0) = t.checked_sub(lag as i64).and_then(|key| periods.get(&key)) {
                let m = z * z0.transpose();
                hac += (&m + m.transpose()) * (1. - lag as f64 / (lags + 1) as f64);
            }
        }
    }
    let mut se = json!({});
    let errors = |m: &Matrix<f64>| -> Result<Value> {
        let d = (&map * m * map.transpose()).diagonal();
        require(finite(d.as_slice()) && d.min() >= -1e-12)?;
        Ok(json!(d.map(|v| v.max(0.).sqrt()).as_slice()))
    };
    for (i, m) in hc.iter().enumerate() {
        se[format!("HC{i}")] = if i >= 2 && leverage >= 1. - 1e-12 {
            Value::Null
        } else {
            errors(m)?
        };
    }
    for (i, m) in cr.iter().enumerate() {
        se[format!("CRV{}", i + 1)] = if i > 0 && !invertible {
            Value::Null
        } else {
            errors(m)?
        };
    }
    se["HAC"] = errors(&hac)?;
    let mut valid = 0;
    if draws > 0 {
        let groups: Vec<_> = groups.values().collect();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut mean = Vector::zeros(k);
        let mut ss = Vector::zeros(k);
        let mut sample = Vec::with_capacity(n);
        for _ in 0..draws {
            sample.clear();
            for _ in 0..g {
                sample.extend_from_slice(groups[rng.random_range(0..g)]);
            }
            let sampled = design.select_rows(&sample);
            if sampled.iter().all(|&x| x == 0.) {
                continue;
            }
            let (ub, mb, _) = decompose(sampled)?;
            if ub.ncols() != r {
                continue;
            }
            let est = mb * (ub.transpose() * y.select_rows(&sample));
            valid += 1;
            let delta = &est - &mean;
            mean += &delta / (valid as f64);
            ss += delta.component_mul(&(est - &mean));
        }
        require(valid >= 2 && finite(ss.as_slice()))?;
        se["cluster_bootstrap"] = json!(ss
            .map(|s| (s.max(0.) / (valid - 1) as f64).sqrt())
            .as_slice());
    }
    require(finite(b.as_slice()) && condition.is_finite() && e.norm_squared().is_finite())?;
    Ok(
        json!({"n":n,"columns":k,"rank":r,"residual_df":n-r,"rss":e.norm_squared(),
        "condition_retained":condition,"max_leverage":leverage,"clusters":g,"periods":periods.len(),
        "lags":lags,"draws":draws,"valid_draws":valid,"seed":seed,"coefficients":b.as_slice(),"se":se}),
    )
}
