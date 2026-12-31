"""Validate the empirical pipeline and time prepacked three-coefficient sweeps."""
import datetime
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
import statsmodels
from statsmodels.regression.linear_model import OLS

DATA = Path("data/blp_products.csv")
SHA = "d203985e5caf6fbcf518ef4ca81748b06f749a3822277dddf8e77bc004859a01"
BINARY = "target/release/dynolig-cuda"
INPUTS = Path("target/benchmark.f64")
THREADS = min(8, os.cpu_count() or 1)
APPLE = platform.system() == "Darwin"
RUNS = 9
LIMIT = 1e-10


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=LIMIT, equal_nan=False)


def check_panel(df):
    report = json.loads(command(BINARY, "panel", DATA, "2", "499"))
    shares = df.groupby(["market_ids", "firm_ids"]).shares.sum().unstack(fill_value=0)
    active = (shares > 0).astype(int)
    for m in report["markets"]:
        s = shares.loc[m["year"]]
        close([m["firms"], m["products"], m["inside_share"], m["inside_hhi"]],
              [(s > 0).sum(), (df.market_ids == m["year"]).sum(), s.sum(), (s / s.sum()) @ (s / s.sum())])
    lag = active.to_numpy()[:-1].ravel()
    y = active.to_numpy()[1:].ravel()
    close(report["transitions"], np.bincount(lag * 2 + y))
    firms = np.tile(active.columns, len(active) - 1)
    years = np.repeat(active.index[1:], active.shape[1])
    rivals = np.repeat(active.sum(axis=1).to_numpy()[:-1], active.shape[1]) - lag
    x = np.column_stack([np.ones(len(y)), lag, rivals, shares.to_numpy()[:-1].ravel()])
    fit = report["linear_probability"]
    ref = OLS(y, x).fit()
    close(fit["coefficients"], ref.params)
    close(fit["rss"], ref.ssr)
    for code in ("HC0", "HC1", "HC2", "HC3"):
        close(fit["se"][code], ref.get_robustcov_results(cov_type=code).bse)
    close(fit["se"]["CRV1"], ref.get_robustcov_results(cov_type="cluster", groups=firms).bse)
    pinv = np.linalg.pinv(x)
    # Full cluster blocks, independent of Rust's reduced eigenproblem.
    for code, power in [("CRV2", -0.5), ("CRV3", -1)]:
        cov = np.zeros((4, 4))
        for g in active.columns:
            mask = firms == g
            a = pinv[:, mask]
            w, v = np.linalg.eigh(np.eye(mask.sum()) - x[mask] @ a)
            z = a @ (v * w**power) @ v.T @ ref.resid[mask]
            cov += np.outer(z, z)
        if code == "CRV3":
            cov *= (len(active.columns) - 1) / len(active.columns)
        close(fit["se"][code], np.sqrt(cov.diagonal()))
    weights = np.maximum(0, 1 - np.abs(np.subtract.outer(years, years)) / 3)
    score = pinv * ref.resid
    close(fit["se"]["HAC"], np.sqrt((score @ weights @ score.T).diagonal()))
    if fit["valid_draws"] != 499 or min(fit["se"]["cluster_bootstrap"]) <= 0:
        raise ValueError("invalid cluster bootstrap")
    # Exercise rank deficiency and complete-case projection on real records.
    path = Path("target/products.json")
    records = df[["market_ids", "firm_ids", "shares", "prices"]].to_dict("records")
    records[0]["shares"] = None
    records[1]["prices"] = "NaN"
    path.write_text(json.dumps(records))
    model = json.loads(command(BINARY, "ols", path, "shares", "prices,prices",
                               "firm_ids", "market_ids", "2", "0"))
    if (model["rank"], model["dropped"]) != (2, 2):
        raise ValueError(model)
    p = df.prices.to_numpy()[2:]
    close(model["coefficients"], np.linalg.lstsq(
        np.column_stack([np.ones_like(p), p, p]), df.shares.to_numpy()[2:], rcond=None)[0])
    return report, active


def check_dynamic(result):
    # Solve the 4-state policy system directly from product listing histories.
    states = np.array(result["profiles"])
    bits = np.array([[i & 1, i >> 1] for i in range(4)])
    counts = np.zeros((4, 2, 2))
    for s, t in zip(states, states[1:]):
        counts[s, [0, 1], bits[t]] += 1
    first = (counts + 0.5) / (counts.sum(axis=2, keepdims=True) + 1)
    close(first.ravel(), result["first"])
    payoff = np.zeros((4, 4, 2, 4))
    payoff[:, :, :, 0] = bits
    payoff[:, :, :, 1] = -(bits * bits[:, ::-1])
    payoff[:, :, :, 2] = -(1 - bits[:, None, :]) * bits
    grid = np.array(list(itertools.product(np.arange(-8, 9)/2, np.arange(9)/2, np.arange(9)/2)))
    grid = np.column_stack([grid, np.ones(len(grid))])

    def evaluate(policy):
        joint = policy[:, 0, bits[:, 0]] * policy[:, 1, bits[:, 1]]
        flow = np.einsum("sa,safk->sfk", joint, payoff)
        flow[:, :, 3] -= (policy * np.log(np.maximum(policy, 1e-300))).sum(axis=2)
        return np.linalg.solve(np.eye(4) - 0.9*joint, flow.reshape(4, -1)).reshape(4, 2, 4)

    def response(policy):
        q = payoff + 0.9*evaluate(policy)[None, :, :, :]
        expected = np.zeros((4, 2, 2, 4))
        for i in (0, 1):
            for a in range(4):
                weight = policy[:, 1-i, bits[a, 1-i]]
                expected[:, i, bits[a, i]] += weight[:, None]*q[:, a, i]
        util = grid @ expected.reshape(-1, 4).T
        util = util.reshape(-1, 4, 2, 2)
        return util - np.logaddexp.reduce(util, axis=-1, keepdims=True)

    losses = ((np.exp(response(first)) - first)**2).sum(axis=(1, 2, 3))
    close(losses.min(), result["psd"]["loss"])
    close(grid[losses.argmin(), :3], result["psd"]["theta"])
    policy = first.copy()
    for _ in range(5000):
        logp = response(policy)
        loss = -(counts * logp).sum(axis=(1, 2, 3))
        best = loss.argmin()
        update = np.exp(logp[best])
        if np.max(np.abs(update-policy)) <= 1e-9:
            break
        policy = (policy + update) / 2
    else:
        raise ValueError("NPL reference did not converge")
    close(grid[best, :3], result["npl"]["theta"])
    close(loss[best], result["npl"]["loss"])
    close(policy.ravel(), result["mpe"]["policy"])
    base = evaluate(first)
    rows = []
    for s, i, a in itertools.product(range(4), range(2), range(2)):
        alt = first.copy()
        alt[:, i] = np.eye(2)[a]
        rows.append(base[s, i] - evaluate(alt)[s, i])
    losses = np.square(np.minimum(grid @ np.array(rows).T, 0)).sum(axis=1)
    close(losses.min(), result["bbl"]["exact"]["loss"])
    close((losses == losses.min()).sum(), result["bbl"]["exact"]["ties"])


def check_pair(active):
    result = json.loads(command(BINARY, "pair", DATA, "4", "20"))
    close(result["profiles"], active[4] + 2 * active[20])
    if APPLE:
        device = json.loads(command(BINARY, "pair-gpu", DATA, "4", "20"))
        if device != result:
            raise ValueError("GPU results differ")
    # Enumerate all pure profiles independently with vectorized best responses.
    p = (np.arange(32) + 0.5) / 32
    e = np.log(p / (1 - p))
    eps = np.array(list(itertools.product(e, repeat=2)))
    observed = np.bincount(result["profiles"], minlength=4) / len(active)
    losses = []
    counts = np.array([int(s).bit_count() for s in result["profiles"]])
    br, berry = [], []
    for a, b in itertools.product(np.arange(-8, 9) / 2, np.arange(9) / 2):
        hits = []
        for mask in range(4):
            action = np.array([mask & 1, mask >> 1])
            gain = a - b * action[::-1] + eps
            hits.append(np.all(gain * (2 * action - 1) >= 0, axis=1))
        hits = np.array(hits)
        lo = (hits & (hits.sum(axis=0) == 1)).mean(axis=1)
        hi = hits.mean(axis=1)
        losses.append(np.sum((observed - np.clip(observed, lo, hi))**2))
        probs = -np.diff([1., expit(a), expit(a-b), 0.])
        ranked = np.sort(a + eps, axis=1)[:, ::-1]
        freq = np.bincount((ranked >= [0., b]).sum(axis=1), minlength=3) / len(eps)
        with np.errstate(divide="ignore"):
            br.append(-np.log(probs[counts]).sum())
            berry.append(-np.log(freq[counts]).sum())
    close(result["br"]["loss"], min(br))
    close(result["berry"]["loss"], min(berry))
    close(result["ct"].pop("grid_loss"), losses)
    for key in ("mpe", "npl", "merged"):
        if result[key]["residual"] > 1e-9:
            raise ValueError(key)
    check_dynamic(result)
    return result


def check_rows(df, rows):
    expected = []
    for _, m in df.groupby("market_ids"):
        firms = m.firm_ids.to_numpy()
        i, j = np.tril_indices(len(m), -1)
        mask = firms[i] != firms[j]
        i, j = i[mask], j[mask]
        s = m.shares.to_numpy()
        x = np.column_stack([s*m.prices, s, s*m.hpwt])
        total = pd.DataFrame(x).groupby(firms).transform("sum").to_numpy()
        combined = total[i] + total[j]
        after = (combined-x[i]-x[j]) / (1-s[i]-s[j])[:, None]
        delta = combined - after
        expected.append(np.column_stack([-delta[:, 1], -delta[:, 2],
                                         np.full(len(i), -0.002), delta[:, 0]]))
    close(rows, np.vstack(expected))


def native(*args):
    values = np.asarray(command(*args).splitlines(), dtype=float)
    return values[:RUNS].tolist(), values[RUNS:]


def benchmark(df):
    results = {"rust": native("target/release/kernel", str(THREADS)),
               "clang": native("target/reference", str(THREADS))}
    raw = np.fromfile(INPUTS, dtype="<f8")
    rows = raw[:-3072].reshape(4, -1).T
    grid = raw[-3072:].reshape(-1, 3)
    check_rows(df, rows)
    close(grid, list(itertools.product(range(8), range(8), np.arange(1, 17)/8)))
    work = np.empty((len(grid), 4096))

    def criterion():
        out = np.zeros(len(grid))
        for start in range(0, len(rows), work.shape[1]):
            block = rows[start:start+work.shape[1]]
            values = work[:, :len(block)]
            np.matmul(grid, block[:, :3].T, out=values)
            values += block[:, 3]
            np.minimum(values, 0., out=values)
            np.square(values, out=values)
            out += values.sum(axis=1)
        return out

    expected = criterion()
    samples = []
    for _ in range(RUNS):
        start = time.perf_counter_ns()
        output = criterion()
        samples.append((time.perf_counter_ns()-start)/1e6)
        np.testing.assert_array_equal(output, expected)
    results["numpy"] = samples, output
    if shutil.which("Rscript"):
        results["R"] = native("Rscript", "--vanilla", "benchmarks/reference.R")
    checksum = math.fsum(expected)
    median = statistics.median(results["rust"][0])
    metrics = {}
    for engine, (samples, output) in results.items():
        if len(samples) != RUNS or min(samples) <= 0 or not np.isfinite(samples).all():
            raise ValueError(samples)
        close(output, expected)
        total = math.fsum(output)
        close(total, checksum)
        ms = statistics.median(samples)
        metrics[engine] = dict(samples_ms=samples, median_ms=ms, speedup_rust=ms/median,
                               checksum=total, checksum_hex=total.hex(),
                               checksum_error=abs(total-checksum),
                               max_abs_error=float(np.max(np.abs(output-expected))))
    return metrics, len(rows), len(grid)


def check_receipt(report):
    stored = json.loads(Path("benchmarks/results.json").read_text())
    readme = Path("README.md").read_text()
    manifest = Path("data/MANIFEST.md").read_text()
    if SHA not in manifest or stored["runs"] != RUNS:
        raise ValueError("incorrect manifest or run count")
    for field in ("data_sha256", "inputs_sha256", "contrasts", "candidates"):
        if stored[field] != report[field]:
            raise ValueError(f"receipt drift in {field}")
    labels = {"rust": "Rust", "clang": "Clang C", "numpy": "Python / NumPy", "R": "R"}
    rust = stored["results"]["rust"]["median_ms"]
    reference = stored["results"]["numpy"]["checksum"]
    for engine, row in stored["results"].items():
        samples = row["samples_ms"]
        if len(samples) != RUNS or min(samples) <= 0:
            raise ValueError(f"invalid {engine} samples")
        ms = statistics.median(samples)
        close(ms, row["median_ms"])
        close(ms/rust, row["speedup_rust"])
        if (row["checksum_hex"] != row["checksum"].hex()
                or abs(row["checksum"]-reference) != row["checksum_error"]
                or not 0 <= row["max_abs_error"] <= LIMIT):
            raise ValueError(f"invalid {engine} checksum or parity")
        close(row["checksum"], report["results"]["numpy"]["checksum"])
        line = (f"| {labels[engine]} | {ms:.6f} | {ms/rust:.4f}× | {row['checksum']} | "
                f"{row['checksum_error']:.6g} | {row['max_abs_error']:.6g} |")
        if line not in readme:
            raise ValueError(f"stale README row for {engine}")
    close(stored["panel"]["transitions"], report["panel"]["transitions"])
    for key in ("br", "berry", "npl", "psd"):
        close(stored["pair"][key]["loss"], report["pair"][key]["loss"])


def main():
    if digest(DATA) != SHA or sys.byteorder != "little":
        raise ValueError("unexpected dataset or host byte order")
    df = pd.read_csv(DATA)
    if df.shape != (2217, 33) or df.isna().any().any() or df.duplicated(["market_ids", "car_ids"]).any():
        raise ValueError("invalid panel")
    panel, active = check_panel(df)
    pair = check_pair(active)
    results, n, m = benchmark(df)
    report = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  platform=platform.platform(), host=platform.node(),
                  cpu=command("sysctl", "-n", "machdep.cpu.brand_string") if APPLE else platform.processor(),
                  ram_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
                  logical_cpus=os.cpu_count(), native_threads=THREADS,
                  blas_thread_limit=int(os.environ["OPENBLAS_NUM_THREADS"]),
                  rustc=command("rustc", "--version"), rustflags=os.environ["RUSTFLAGS"],
                  clang=command("clang", "--version").splitlines()[0], c_flags=os.environ["CFLAGS"],
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  pandas=pd.__version__, statsmodels=statsmodels.__version__,
                  R=command("Rscript", "--version") if shutil.which("Rscript") else None,
                  warmups=1, runs=RUNS, reference="numpy", absolute_limit=LIMIT,
                  kernel="sum of squared negative affine withdrawal contrasts",
                  contrasts=n, candidates=m, coefficients=3, data_sha256=SHA,
                  inputs_sha256=digest(INPUTS), results=results, panel=panel, pair=pair,
                  opencl_grid_exact_match=True if APPLE else None)
    path = Path("target/results.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    check_receipt(report)
    for name, row in results.items():
        print(f"{name}: {row['median_ms']:.6f} ms, {row['speedup_rust']:.4f}x, "
              f"max error {row['max_abs_error']:.4g}, checksum {row['checksum_hex']}")


if __name__ == "__main__":
    main()
