//! Numeric projections and annual product-panel construction.
use super::{inference, Result};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::Path,
};

pub struct Table {
    pub rows: Vec<Vec<f64>>,
    pub dropped: usize,
}

fn cell(v: &str) -> std::result::Result<Option<f64>, String> {
    let v = v.trim();
    if matches!(
        v.to_ascii_lowercase().as_str(),
        "" | "na" | "nan" | "null" | "n/a" | "."
    ) {
        return Ok(None);
    }
    v.parse::<f64>()
        .ok()
        .filter(|a| a.is_finite())
        .map(Some)
        .ok_or_else(|| format!("invalid finite number: {v}"))
}

pub fn read(path: &str, names: &[&str]) -> std::result::Result<Table, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut table = Table {
        rows: vec![],
        dropped: 0,
    };
    let mut append = |fields: Vec<Option<f64>>| {
        if let Some(row) = fields.into_iter().collect::<Option<Vec<_>>>() {
            table.rows.push(row)
        } else {
            table.dropped += 1
        }
    };
    if Path::new(path)
        .extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("json"))
    {
        let rows: Vec<serde_json::Map<String, Value>> =
            serde_json::from_reader(file).map_err(|e| e.to_string())?;
        for &key in names {
            if !rows.iter().any(|r| r.contains_key(key)) {
                return Err(format!("missing column {key}"));
            }
        }
        for row in rows {
            append(
                names
                    .iter()
                    .map(|&key| match row.get(key) {
                        None | Some(Value::Null) => Ok(None),
                        Some(Value::String(s)) => cell(s),
                        Some(Value::Number(v)) => v
                            .as_f64()
                            .map(Some)
                            .ok_or_else(|| format!("invalid number in {key}")),
                        _ => Err(format!("invalid field {key}")),
                    })
                    .collect::<std::result::Result<_, _>>()?,
            );
        }
    } else {
        let mut data = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(file);
        let header = data.headers().map_err(|e| e.to_string())?;
        if header.iter().collect::<BTreeSet<_>>().len() != header.len() {
            return Err("duplicate CSV header".into());
        }
        let indices = names
            .iter()
            .map(|name| {
                header
                    .iter()
                    .position(|x| x == *name)
                    .ok_or_else(|| format!("missing column {name}"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for record in data.records() {
            let record = record.map_err(|e| e.to_string())?;
            append(
                indices
                    .iter()
                    .map(|&i| cell(&record[i]))
                    .collect::<std::result::Result<_, _>>()?,
            );
        }
    }
    if table.rows.is_empty() || names.is_empty() {
        return Err("no complete records".into());
    }
    Ok(table)
}

fn id(x: f64) -> Result<i64> {
    if x.fract() != 0. || x.abs() >= 9007199254740992. {
        Err("expected exact integer ID")
    } else {
        Ok(x as i64)
    }
}

pub fn regression(
    path: &str,
    y: &str,
    x: &str,
    cluster: &str,
    time: &str,
    lags: usize,
    draws: usize,
) -> std::result::Result<Value, String> {
    let mut names = vec![y, cluster, time];
    names.extend(x.split(','));
    let data = read(path, &names)?;
    let mut design = Vec::new();
    let (mut response, mut groups, mut periods) = (Vec::new(), Vec::new(), Vec::new());
    for row in data.rows {
        response.push(row[0]);
        groups.push(id(row[1])?);
        periods.push(id(row[2])?);
        design.push(1.);
        design.extend_from_slice(&row[3..]);
    }
    let mut report = inference::linear(&design, &response, &groups, &periods, lags, draws, 17)?;
    report["dropped"] = json!(data.dropped);
    report["terms"] = json!(std::iter::once("constant")
        .chain(x.split(','))
        .collect::<Vec<_>>());
    Ok(report)
}

#[derive(Clone, Copy)]
struct Product {
    firm: i64,
    share: f64,
    price: f64,
    hpwt: f64,
}
impl Product {
    fn exposure(self) -> [f64; 3] {
        [self.share * self.price, self.share, self.share * self.hpwt]
    }
}
#[derive(Default)]
struct Year {
    products: Vec<Product>,
    firms: BTreeMap<i64, [f64; 3]>,
}
pub struct Panel {
    years: BTreeMap<i64, Year>,
    firms: BTreeSet<i64>,
}

impl Panel {
    pub fn load(path: &str) -> std::result::Result<Self, String> {
        let data = read(
            path,
            &[
                "market_ids",
                "firm_ids",
                "car_ids",
                "shares",
                "prices",
                "hpwt",
            ],
        )?;
        if data.dropped > 0 {
            return Err(format!(
                "{} incomplete product rows would change market coverage",
                data.dropped
            ));
        }
        let mut panel = Panel {
            years: BTreeMap::new(),
            firms: BTreeSet::new(),
        };
        let mut seen = BTreeSet::new();
        for r in data.rows {
            let (year, firm, car) = (id(r[0])?, id(r[1])?, id(r[2])?);
            if !seen.insert((year, car)) {
                return Err("duplicate market and car".into());
            }
            let p = Product {
                firm,
                share: r[3],
                price: r[4],
                hpwt: r[5],
            };
            if p.share <= 0. || p.price <= 0. || p.hpwt <= 0. {
                return Err("nonpositive share, price or hpwt".into());
            }
            let market = panel.years.entry(year).or_default();
            market.products.push(p);
            panel.firms.insert(firm);
            for (total, v) in market
                .firms
                .entry(firm)
                .or_default()
                .iter_mut()
                .zip(p.exposure())
            {
                *total += v;
            }
        }
        for m in panel.years.values() {
            if m.firms.values().map(|v| v[1]).sum::<f64>() >= 1. {
                return Err("no outside share".into());
            }
        }
        Ok(panel)
    }

    /// Keep both products versus withdrawing both under hypothetical joint ownership.
    pub fn withdrawals(&self) -> Vec<f64> {
        let mut rows = Vec::new();
        for market in self.years.values() {
            for (i, &a) in market.products.iter().enumerate() {
                let x = a.exposure();
                for &b in &market.products[..i] {
                    if a.firm == b.firm {
                        continue;
                    }
                    let y = b.exposure();
                    let (f, g) = (market.firms[&a.firm], market.firms[&b.firm]);
                    let recapture = (a.share + b.share) / (1. - (a.share + b.share));
                    let net = |j: usize| x[j] + y[j] - recapture * (f[j] + g[j] - x[j] - y[j]);
                    rows.extend([-net(1), -net(2), -0.002, net(0)]);
                }
            }
        }
        rows
    }

    pub fn report(&self, lags: usize, draws: usize) -> Result<Value> {
        let mut markets = vec![];
        let (mut x, mut y, mut clusters, mut time) = (vec![], vec![], vec![], vec![]);
        let mut transitions = [0usize; 4];
        for (&year, m) in &self.years {
            let share: f64 = m.firms.values().map(|v| v[1]).sum();
            let hhi: f64 = m.firms.values().map(|v| (v[1] / share).powi(2)).sum();
            markets.push(json!({"year":year,"products":m.products.len(),"firms":m.firms.len(),"inside_share":share,"inside_hhi":hhi}));
            if let Some(prev) = self.years.get(&(year - 1)) {
                for &firm in &self.firms {
                    let active = usize::from(m.firms.contains_key(&firm));
                    let lag = usize::from(prev.firms.contains_key(&firm));
                    transitions[lag * 2 + active] += 1;
                    x.extend([
                        1.,
                        lag as f64,
                        (prev.firms.len() - lag) as f64,
                        prev.firms.get(&firm).map_or(0., |v| v[1]),
                    ]);
                    y.push(active as f64);
                    clusters.push(firm);
                    time.push(year);
                }
            }
        }
        let fit = inference::linear(&x, &y, &clusters, &time, lags, draws, 17)?;
        Ok(
            json!({"markets":markets,"firms":self.firms.len(),"transitions":transitions,
            "terms":["constant","lag_listed","lag_listed_rivals","lag_share"],"linear_probability":fit}),
        )
    }

    pub fn pair(&self, ids: [i64; 2]) -> Result<Vec<usize>> {
        super::require(ids[0] != ids[1] && ids.iter().all(|i| self.firms.contains(i)))?;
        let mut sequence = Vec::new();
        for (&year, m) in &self.years {
            if !sequence.is_empty() && !self.years.contains_key(&(year - 1)) {
                return Err("nonconsecutive pair panel");
            }
            sequence.push(
                usize::from(m.firms.contains_key(&ids[0]))
                    + 2 * usize::from(m.firms.contains_key(&ids[1])),
            );
        }
        super::require(sequence.len() > 1)?;
        Ok(sequence)
    }
}
