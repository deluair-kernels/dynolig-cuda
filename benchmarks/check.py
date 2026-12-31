"""Exact dyadic parity for the three-coefficient BBL criterion."""
import datetime
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg.blas import dgemm
from scipy.special import expit

def command(*args):
    return subprocess.check_output(args, text=True).strip()

def lattice(n, m, width):
    r = np.arange(n)[:, None]
    j = np.arange(1, width+1)
    x = (r%127+j*(r//127%127)+j*j*(r//16129))*(m+j)+j*m
    matrix = (x%127-63)/64.
    if len(np.unique(matrix,axis=0)) != n:
        raise ValueError("duplicate lattice rows")
    return matrix

def criterion():
    values = dgemm(1., rows[:, :3], grid.T)
    values += rows[:, 3, None]
    np.minimum(values, 0., out=values)
    np.square(values, out=values)
    return values.sum(axis=0)

def record(samples, checksums, output):
    if len(samples) != 9 or min(samples) <= 0 or checksums != [checksum]*9:
        raise ValueError((samples, checksums))
    np.testing.assert_array_equal(output, expected)
    return dict(seconds=samples, median_seconds=statistics.median(samples),
                checksum=checksums[0], checksum_hex=float(checksums[0]).hex())

def native(binary):
    lines = command(binary, str(threads)).splitlines()
    samples, sums = zip(*(map(float, line.split()) for line in lines[:9]))
    return record(list(samples), list(sums), np.array(lines[9:], dtype=float))

threads = min(8, os.cpu_count() or 1)
rows = lattice(16384, 37, 4)
grid = lattice(2048, 19, 3)
expected = criterion()
checksum = float(expected.sum())
if not 0 < checksum < 2**29:
    raise ValueError("checksum outside exact dyadic range")
results = {"rust": native("target/release/kernel"), "clang": native("target/reference")}
samples, sums = [], []
for _ in range(9):
    start = time.perf_counter()
    out = criterion()
    samples.append(time.perf_counter()-start)
    sums.append(float(out.sum()))
    np.testing.assert_array_equal(out, expected)
results["scipy"] = record(samples, sums, out)
for row in results.values():
    row["speedup_rust_over_backend"] = row["median_seconds"]/results["rust"]["median_seconds"]

# Independent likelihood check through the public CLI.
path = Path("target/profits")
path.write_text("2 0 -1\n")
for i, p in enumerate(-np.diff([1., *expit([2., 0., -1.]), 0.])):
    loss = float(command("target/release/dynolig-cuda", "br", str(i), str(path)))
    np.testing.assert_allclose(loss, -np.log(p), rtol=1e-14)

apple = platform.system() == "Darwin"
report = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              platform=platform.platform(), cpu=command("sysctl","-n","machdep.cpu.brand_string") if apple else platform.processor(),
              logical_cpus=os.cpu_count(), native_threads=threads, blas_thread_limit=8,
              rustc=command("rustc","--version"), clang=command("clang","--version").splitlines()[0],
              c_flags="-O3 -ffp-contract=off -pthread", python=platform.python_version(),
              numpy=np.__version__, scipy=scipy.__version__, warmups=1, runs=9,
              kernel="BBL sum of squared negative affine contrasts",
              contrasts=len(rows), candidates=len(grid), coefficients=3, results=results)
Path("benchmarks/results.json").write_text(json.dumps(report, indent=2)+"\n")
for name, row in results.items():
    print(f"{name}: {row['median_seconds']*1000:.4f} ms, {row['speedup_rust_over_backend']:.3f}x, {row['checksum_hex']}")
