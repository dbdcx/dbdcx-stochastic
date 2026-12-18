# stochastic

A [dbdcx](https://github.com/dbdcx/dbdc-extension-sdk) extension with the probability distributions of the
[stochastic](https://github.com/query-farm/stochastic) extension of DuckDB, by Rusty Conover (Query.Farm), under the MIT
license in [LICENSE-stochastic](../LICENSE-stochastic). It is a port of its scalar functions at commit 7ac93b8: the
same names, arguments and errors, computed with [Boost.Math](https://www.boost.org/libs/math) like DuckDB's, in C++
with the C++ SDK. The extension has no telemetry.

```sql
-- The two-sided p-value of t = 2.3 with 15 degrees of freedom
SELECT 2 * (1 - dist_students_t_cdf(15, abs(2.3)));
-- The critical value of 97.5%, 1.959964
SELECT dist_normal_quantile(0, 1, 0.975);
-- 10000 rolls of two dice
SELECT dist_uniform_int_sample(1, 6) + dist_uniform_int_sample(1, 6) AS total, count(*)
FROM range(10000) GROUP BY total ORDER BY total;
```

## Functions

Every distribution has four functions, `dist_<distribution>_<function>`:

| Function | Arguments | Result |
| --- | --- | --- |
| `pdf` | the parameters, `x` | The density at x; of a discrete distribution the probability P(X = x), 0 between its integers |
| `cdf` | the parameters, `x` | P(X <= x); of a discrete distribution at floor(x) |
| `quantile` | the parameters, `p` | The smallest x with P(X <= x) >= p, the inverse of the CDF. The ends of the support at p = 0 and 1 |
| `sample` | the parameters | A random value of the distribution, another for every row |

`x` and `p` are DOUBLE. The parameters, in this order:

| Distribution | Parameters | `quantile` | `sample` |
| --- | --- | --- | --- |
| `bernoulli` | `prob` | DOUBLE | BOOLEAN |
| `beta` | `alpha`, `beta` | DOUBLE | DOUBLE |
| `binomial` | `trials` BIGINT, `prob` | BIGINT | BIGINT |
| `cauchy` | `location`, `scale` | DOUBLE | DOUBLE |
| `chi_squared` | `degrees_of_freedom` | DOUBLE | DOUBLE |
| `exponential` | `rate` | DOUBLE | DOUBLE |
| `extreme_value` | `location`, `scale` (Gumbel) | DOUBLE | DOUBLE |
| `fisher_f` | `d1`, `d2` | DOUBLE | DOUBLE |
| `gamma` | `shape`, `scale` | DOUBLE | DOUBLE |
| `geometric` | `prob` (failures before the first success) | DOUBLE | BIGINT |
| `hypergeometric` | `successes`, `draws`, `population`, all BIGINT | BIGINT | BIGINT |
| `inverse_gamma` | `shape`, `scale` | DOUBLE | DOUBLE |
| `inverse_gaussian` | `mean`, `shape` (Wald) | DOUBLE | DOUBLE |
| `laplace` | `location`, `scale` | DOUBLE | DOUBLE |
| `logistic` | `location`, `scale` | DOUBLE | DOUBLE |
| `lognormal` | `mean`, `stddev` of the logarithm | DOUBLE | DOUBLE |
| `negative_binomial` | `successes` BIGINT, `prob` (failures before the last success) | BIGINT | BIGINT |
| `normal` | `mean`, `stddev` | DOUBLE | DOUBLE |
| `pareto` | `scale`, `shape` | DOUBLE | DOUBLE |
| `poisson` | `rate` | DOUBLE | BIGINT |
| `students_t` | `degrees_of_freedom` | DOUBLE | DOUBLE |
| `triangular` | `lower`, `mode`, `upper` | DOUBLE | DOUBLE |
| `uniform_int` | `min`, `max`, integers as DOUBLE; its `x` is BIGINT | BIGINT | BIGINT |
| `uniform_real` | `min`, `max` | DOUBLE | DOUBLE |
| `weibull` | `shape`, `scale` | DOUBLE | DOUBLE |

Parameters are DOUBLE unless the table says otherwise. The host converts the arguments to these types, as SQL does: an
integer for a DOUBLE is converted, a DOUBLE for a BIGINT or text is an error.

A NULL argument gives NULL. Invalid parameters are an error that fails the query, with the message of DuckDB, which
names the distribution: `normal: stddev must be > 0, got -1`, `normal: Probability argument is 1.5, but must be >= 0 and
<= 1`. So are results that are not a number, and quantiles that do not fit the result: a BIGINT quantile that is
infinite, or one of a discrete distribution above 2^53.

The `sample` functions are random: every row gets another value, and so does every query. Each evaluator of a call
seeds its generator from the random numbers of the host (WASI `random_get`). There is no `setseed`, so samples cannot be
repeated. Integer samples whose distribution reaches beyond 2^53 are an error, as in DuckDB.

## Differences from DuckDB

**Fewer functions.** DuckDB's extension has about 800 scalar functions: 36 distributions with up to 24 functions each.
The port has the four that queries use most, for the 25 distributions that are used most, 100 functions, the most that
the SDK allowed when it was ported. Left out:

- The functions `pmf` and `log_pmf` of discrete distributions, `log_pdf`, `cdf_complement`, `log_cdf`,
  `log_cdf_complement`, `quantile_complement`, `hazard`, `chf`, `mean`, `stddev`, `variance`, `mode`, `median`,
  `skewness`, `kurtosis`, `kurtosis_excess`, `range`, `support` and `samples` (a list of n samples). `pmf` is `pdf`,
  which has the same implementation in DuckDB. `1 - cdf` is `cdf_complement`, and `quantile(1 - p)` that of a continuous
  distribution, both without its precision in the upper tail. `ln(pdf)` is `log_pdf` where the density does not
  underflow.
- The distributions `arcsine`, `dirichlet`, `inverse_chi_squared`, `kolmogorov_smirnov`, `multinomial`,
  `non_central_beta`, `non_central_chi_squared`, `non_central_f`, `non_central_t`, `rayleigh` and `skew_normal`. Some
  are others: Rayleigh(σ) is `weibull(2, σ·√2)`, arcsine on [a, b] is `beta(0.5, 0.5)` at (x - a) / (b - a), and the
  scaled inverse chi-squared distribution (ν, s) is `inverse_gamma(ν / 2, ν · s / 2)`.

**Aggregates.** The SDK has scalar and table functions, no aggregates. The fitting of distributions (`dist_*_fit`), the
Kolmogorov–Smirnov tests (`dist_*_ks_test`) and the other hypothesis tests of DuckDB's extension are left out.

**Sampling.** No `setseed`, as above. The samplers are those of DuckDB's extension, on libc++ (wasi-sdk) instead of
libstdc++, whose algorithms for the same distribution differ: the distributions of the samples are the same, the values
of a seed would not be.

**Errors.** DuckDB writes `Invalid Input Error: ` in front of the message; the host decides how it shows an error.

## Accuracy

The functions compute with Boost.Math 1.93 in DOUBLE, like DuckDB's, with its handling of the ends of the support, of
discrete distributions and of the discrete uniform distribution. `driver_test` checks the compiled extension against

- the 576 cases of DuckDB's tests that call the ported functions with constants (`tests/upstream.tsv`, translated from
  its `test/sql/*.test`), with their errors, and
- 722 values of pdf, cdf and quantile of every distribution, computed from the formulas with mpmath at 50 digits
  (`tests/reference.tsv`). All agree to a relative 1e-12; the largest difference is 8.3e-15, of `dist_lognormal_cdf`
  far in the lower tail. The community build of DuckDB's extension for DuckDB 1.4, an older version, has the same
  largest difference in its continuous distributions.

Two differences from DuckDB's results:

- The quantile of the inverse Gaussian distribution. Boost.Math 1.93 finds wrong ones with its Newton iteration, e.g.
  2.657 instead of 2.377 for `dist_inverse_gaussian_quantile(1, 2, 0.95)`. The port inverts the CDF with TOMS 748
  instead, as DuckDB's extension does for the Kolmogorov–Smirnov distribution, and gets those of DuckDB's tests.
- The last bit of some results, from another math library (that of wasi-sdk, not glibc) and version of Boost:
  `dist_binomial_pdf(10, 0.5, 7)` is 0.11718749999999999, not 0.1171875. The tests accept results within 1e-12 of a
  tie of DuckDB's `round`.

## Build and test

```
bazel build -c opt //:stochastic   # bazel-bin/stochastic.wasm
bazel test //...
```

| Test | |
| --- | --- |
| `driver_test` | The compiled extension on `dbdcx-driver`: DuckDB's cases and the references above, NULLs, constant and column arguments, and the mean and variance of 200000 samples of every distribution, as DuckDB's `sampling.test` |
| `unit_test` | The distributions natively, without exceptions: the errors of Boost, the checks of parameters, discrete quantiles |
| `browser_test_chromium`, `_firefox`, `_webkit` | The extension in browsers: pdf, cdf and quantile of several distributions against the references, BIGINT and BOOLEAN results, errors, and arguments of other types, which the host rejects |
| `clang_format_test`, `rustfmt_test`, `clippy_test` | Lint |

The toolchain of the SDK has no exceptions. Boost.Math reports its errors to the handlers of `src/errors.h`, which keep
the first one; the functions check for it after every call of Boost. `BUILD.bazel` makes them the default of every
policy. `bazel run @dbdcx//bazel:clang_format` and `bazel run @dbdcx//bazel:rustfmt` format the code.

Keep the SDK commit in `MODULE.bazel`, `.github/workflows/build.yml` and `.github/workflows/release.yml` in sync.
To build against a local checkout, add this to `.bazelrc.user`, which git ignores:

```
common --override_module=dbdcx=/absolute/path/to/dbdc-extension-sdk
```
