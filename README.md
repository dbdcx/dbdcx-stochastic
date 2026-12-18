<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="misc/logo/banner-dark-theme.svg">
    <img src="misc/logo/banner-light-theme.svg" alt="dbdcx" width="180">
  </picture>
</p>
<p align="center"><strong>Stochastic</strong></p>

---

A [dbdcx](https://github.com/dbdcx/dbdc-extension-sdk) extension with the probability distributions of the
[stochastic](https://github.com/query-farm/stochastic) extension of DuckDB, all 774 of its scalar functions: the density,
the cumulative and quantile functions, the hazard, the moments and samples of 36 distributions, e.g.
`dist_normal_cdf(mean, stddev, x)`. [More](docs/stochastic.md).

```sh
bazel build //:stochastic   # bazel-bin/stochastic.wasm
bazel test //...
```

`dbdcx.yaml` declares the extension; `misc/generate.py` writes it. A tag `v<version>` publishes a signed release, with
the workflow of the SDK.
