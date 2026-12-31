# Automobile product panel

**VERIFIED on 2026-12-31.** [blp_products.csv](blp_products.csv) is an unmodified copy of the staged PyBLP product file. Its SHA-256 matched both the staging copy and the [upstream CSV at revision 2f44bdd716d14f3e38892a30ab56087e858075b5](https://raw.githubusercontent.com/jeffgortmaker/pyblp/2f44bdd716d14f3e38892a30ab56087e858075b5/pyblp/data/blp_products.csv).

| Coverage | Data rows | Columns | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| 1971–1990, annual | 2,217 | 33 | 763,369 | `d203985e5caf6fbcf518ef4ca81748b06f749a3822277dddf8e77bc004859a01` |

[PyBLP's provenance note](https://github.com/jeffgortmaker/pyblp/blob/2f44bdd716d14f3e38892a30ab56087e858075b5/pyblp/data/__init__.py) attributes the extraction to Andrews, Gentzkow and Shapiro (2017), from the Berry, Levinsohn and Pakes (1999) GAUSS code. PyBLP adds excluded instruments. Equivalence to the 1995 paper's original file is unconfirmed.

The CSV has a header, no missing fields and unique `(market_ids, car_ids)` keys. The 20 markets contain 26 distinct firm IDs in total. The analysis uses the source values of `shares`, `prices` and `hpwt` without rescaling. A listing is evidence of inclusion in this file. The file does not identify potential entrants, legal firm births, realized mergers, costs or profit shocks.

The stress workload enumerates each unordered cross-firm product pair within a year once. Summing the market pair counts minus the within-firm pair counts gives 110,578 contrasts. The scenarios and grid are derived at runtime. [Benchmark receipt](../benchmarks/results.json) records the input digest over four contiguous contrast columns followed by row-major grid triples, all little-endian binary64.
