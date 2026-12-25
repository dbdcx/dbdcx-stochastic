# stochastic

A [dbdcx](https://github.com/dbdcx/dbdc-extension-sdk) extension with the probability distributions of the
[stochastic](https://github.com/query-farm/stochastic) extension of DuckDB, by Rusty Conover (Query.Farm), under the MIT
license in [LICENSE-stochastic](../LICENSE-stochastic). It is a port of its scalar functions at commit 7ac93b8, all 774
of them: the same names, arguments and errors, computed with [Boost.Math](https://www.boost.org/libs/math) like DuckDB's,
in C++ with the C++ SDK. The extension has no telemetry.

```sql
-- The two-sided p-value of t = 2.3 with 15 degrees of freedom
SELECT 2 * dist_students_t_cdf_complement(15, abs(2.3));
-- The critical value of 97.5%, 1.959964
SELECT dist_normal_quantile(0, 1, 0.975);
-- The mean, the standard deviation and the skewness of a gamma distribution
SELECT dist_gamma_mean(2, 3), dist_gamma_stddev(2, 3), dist_gamma_skewness(2, 3);
-- 10000 rolls of two dice
SELECT dist_uniform_int_sample(1, 6) + dist_uniform_int_sample(1, 6) AS total, count(*)
FROM range(10000) GROUP BY total ORDER BY total;
-- Shares of a budget, 20%, 30% and 50% on average
SELECT dist_dirichlet_sample([2.0, 3.0, 5.0]);
```

## Functions

Every distribution of the second table has these functions, `dist_<distribution>_<function>`; the discrete ones also
`pmf` and `log_pmf`:

| Function | Arguments | Result |
| --- | --- | --- |
| `pdf` | the parameters, `x` | The density at x; of a discrete distribution the probability P(X = x), 0 between its integers |
| `pmf` | the parameters, `x` | Of a discrete distribution: P(X = x), as `pdf` |
| `log_pdf`, `log_pmf` | the parameters, `x` | The logarithm of `pdf`, also where the density underflows; -inf where it is 0 |
| `cdf` | the parameters, `x` | P(X <= x); of a discrete distribution at floor(x) |
| `cdf_complement` | the parameters, `x` | P(X > x), precise in the upper tail, where `1 - cdf` rounds to 0 |
| `log_cdf`, `log_cdf_complement` | the parameters, `x` | log P(X <= x) and log P(X > x) |
| `quantile` | the parameters, `p` | The smallest x with P(X <= x) >= p, the inverse of the CDF. The ends of the support at p = 0 and 1 |
| `quantile_complement` | the parameters, `p` | The x with P(X > x) = p, of a discrete distribution the smallest with P(X > x) <= p |
| `hazard` | the parameters, `x` | pdf / P(X > x): 0 below the support, an error above it |
| `chf` | the parameters, `x` | The cumulative hazard, -log P(X > x) |
| `mean`, `stddev`, `variance`, `mode`, `median`, `skewness`, `kurtosis`, `kurtosis_excess` | the parameters | The property; NULL where it is undefined for the parameters, e.g. the mean of the Cauchy distribution |
| `range`, `support` | the parameters | [min, max] of its values and of where its density is positive, an array of two DOUBLE: -inf and inf for an unbounded end, e.g. `[0.0, inf]` |
| `sample` | the parameters | A random value of the distribution, another for every row |
| `samples` | the parameters, `n` BIGINT | An array of n random values, n from 0 to 10000000 |

`x` and `p` are DOUBLE. `kurtosis` is the fourth standardized moment, 3 for the normal distribution, and
`kurtosis_excess` 3 less. The parameters, in this order:

| Distribution | Parameters | `quantile` | `sample` |
| --- | --- | --- | --- |
| `arcsine` | `min`, `max` | DOUBLE | DOUBLE |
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
| `inverse_chi_squared` | `degrees_of_freedom`, `scale` (scaled) | DOUBLE | DOUBLE |
| `inverse_gamma` | `shape`, `scale` | DOUBLE | DOUBLE |
| `inverse_gaussian` | `mean`, `shape` (Wald) | DOUBLE | DOUBLE |
| `kolmogorov_smirnov` | `sample_size` (the limiting distribution of D_n) | DOUBLE | DOUBLE |
| `laplace` | `location`, `scale` | DOUBLE | DOUBLE |
| `logistic` | `location`, `scale` | DOUBLE | DOUBLE |
| `lognormal` | `mean`, `stddev` of the logarithm | DOUBLE | DOUBLE |
| `negative_binomial` | `successes` BIGINT, `prob` (failures before the last success) | BIGINT | BIGINT |
| `non_central_beta` | `alpha`, `beta`, `noncentrality` | DOUBLE | DOUBLE |
| `non_central_chi_squared` | `degrees_of_freedom`, `noncentrality` | DOUBLE | DOUBLE |
| `non_central_f` | `d1`, `d2`, `noncentrality` | DOUBLE | DOUBLE |
| `non_central_t` | `degrees_of_freedom`, `noncentrality` | DOUBLE | DOUBLE |
| `normal` | `mean`, `stddev` | DOUBLE | DOUBLE |
| `pareto` | `scale`, `shape` | DOUBLE | DOUBLE |
| `poisson` | `rate` | DOUBLE | BIGINT |
| `rayleigh` | `scale` | DOUBLE | DOUBLE |
| `skew_normal` | `location`, `scale`, `shape` | DOUBLE | DOUBLE |
| `students_t` | `degrees_of_freedom` | DOUBLE | DOUBLE |
| `triangular` | `lower`, `mode`, `upper` | DOUBLE | DOUBLE |
| `uniform_int` | `min`, `max`, integers as DOUBLE; its `x` is BIGINT | BIGINT | BIGINT |
| `uniform_real` | `min`, `max` | DOUBLE | DOUBLE |
| `weibull` | `shape`, `scale` | DOUBLE | DOUBLE |

Parameters are DOUBLE unless the table says otherwise. `quantile_complement` has the type of `quantile`, `samples` an
array of that of `sample`. The noncentralities are at most 1e8, that of `non_central_t` at most 1000 in absolute value.
The properties of `uniform_int` are never NULL, its `mode` is min, a BIGINT, and its `range` and `support` are arrays of
two BIGINT; its `hazard` is P(X = x) / P(X >= x), an error above max.

Two distributions have lists as parameters, `DOUBLE[]` and `BIGINT[]`:

| Function | Arguments | Result |
| --- | --- | --- |
| `dist_dirichlet_pdf`, `dist_dirichlet_log_pdf` | `alpha` DOUBLE[], `x` DOUBLE[] | The density at x, values in [0, 1] that sum to 1, and its logarithm |
| `dist_dirichlet_mean`, `dist_dirichlet_variance` | `alpha` DOUBLE[] | Those of each component, DOUBLE[] |
| `dist_dirichlet_sample` | `alpha` DOUBLE[] | Random shares that sum to 1, DOUBLE[] |
| `dist_multinomial_pmf`, `_pdf`, `_log_pmf`, `_log_pdf` | `trials` BIGINT, `probs` DOUBLE[], `x` BIGINT[] | The probability of the counts x of the outcomes of trials draws, and its logarithm |
| `dist_multinomial_mean`, `dist_multinomial_variance` | `trials` BIGINT, `probs` DOUBLE[] | Those of the count of each outcome, DOUBLE[] |
| `dist_multinomial_sample` | `trials` BIGINT, `probs` DOUBLE[] | Random counts that sum to trials, BIGINT[] |

alpha has at least 2 elements, all positive; probs sum to 1 within 1e-9. Their elements must not be NULL.

The host converts the arguments to the types of the parameters, as SQL does: an integer for a DOUBLE is converted, also
the elements of a list; a DOUBLE for a BIGINT or text is an error.

A NULL argument gives NULL. Invalid parameters are an error that fails the query, with the message of DuckDB, which
names the distribution: `normal: stddev must be > 0, got -1`, `normal: Probability argument is 1.5, but must be >= 0 and
<= 1`. So are results that are not a number, and quantiles that do not fit the result: a BIGINT quantile that is
infinite, or one of a discrete distribution above 2^53.

The `sample` and `samples` functions are random: every row gets other values, and so does every query. Each evaluator
of a call seeds its generator from the random numbers of the host (WASI `random_get`). There is no `setseed`, so samples
cannot be repeated. Integer samples whose distribution reaches beyond 2^53 are an error, as in DuckDB.

## Differences from DuckDB

**Aggregates.** The SDK has scalar and table functions, no aggregates. The fitting of distributions (`dist_*_fit`), the
Kolmogorov–Smirnov tests (`dist_*_ks_test`) and the hypothesis tests of DuckDB's extension (`welch_t_test`,
`student_t_test`, `one_sample_t_test`, `chi_squared_test`) are left out. Every scalar function is there.

**Arrays.** `range` and `support` are `ARRAY(DOUBLE, 2)` in DuckDB, of `uniform_int` `ARRAY(BIGINT, 2)`. The manifest has
arrays of any length, `DOUBLE[]`, which they are here, with the same two values. The lists of `samples` and of the
multivariate distributions are those of DuckDB.

**Sampling.** No `setseed`, as above. The samplers are those of DuckDB's extension, on libc++ (wasi-sdk) instead of
libstdc++, whose algorithms for the same distribution differ: the distributions of the samples are the same, the values
of a seed would not be.

**Errors.** DuckDB writes `Invalid Input Error: ` in front of the message; the host decides how it shows an error.

## Accuracy

The functions compute with Boost.Math 1.93 in DOUBLE, like DuckDB's, with its handling of the ends of the support, of
discrete distributions and of the discrete uniform distribution. `driver_test` checks the compiled extension against

- the 1435 cases of DuckDB's tests that call the functions with constants (`tests/upstream.tsv`, translated from its
  `test/sql/*.test`), with their errors,
- 2034 values of every function but the samples, of every distribution, computed from the formulas with mpmath at 50
  digits (`tests/reference.tsv`), with numeric sums and integrals where there are no closed forms. All but nine agree
  to a relative 1e-12, the largest difference is 4.8e-13, of `dist_non_central_chi_squared_log_cdf` in the upper tail,
- and the mean and the variance of 200000 samples of every distribution, 100000 of the multivariate ones, as DuckDB's
  `sampling.test`.

The nine have a tolerance of their own, as Boost computes them less precisely, in DuckDB as well:

- The modes of the non-central distributions, which Boost finds by searching the maximum of the density, to about the
  square root of the precision: up to 2.3e-8.
- Logarithms of probabilities near 1, which Boost computes from the probability, whose absolute error of about 1e-16 is
  a large relative one of a logarithm near 0: up to 2.0e-9, of `dist_hypergeometric_log_cdf(30, 20, 60, 19)`, about
  -7.2e-9.

Differences from DuckDB's results:

- The quantile of the inverse Gaussian distribution. Boost.Math 1.93 finds wrong ones with its Newton iteration, e.g.
  2.657 instead of 2.377 for `dist_inverse_gaussian_quantile(1, 2, 0.95)`. The port inverts the CDF with TOMS 748
  instead, as DuckDB's extension does for the Kolmogorov–Smirnov distribution, and gets those of DuckDB's tests. So does
  `quantile_complement`.
- The kurtosis of three distributions, which Boost.Math 1.93 gets wrong by 3: it subtracts 3 from the excess kurtosis of
  the inverse Gaussian distribution instead of adding it, and gives the kurtosis as the excess kurtosis of the
  hypergeometric and the non-central F distribution. The port corrects them; DuckDB gives Boost's.
- `median` is never NULL, as every distribution has one. DuckDB gives NULL where Boost reports an invalid argument with
  the policy of the extension, and an error where it reports one with its default policy; the port, which has one
  policy, gives the error for both.
- Where Boost on DuckDB's platforms finds no quantile, the port may: `dist_fisher_f_quantile_complement(5, 10, 1e-300)`
  is an error in DuckDB's tests and 3.2726e60 here, which the references confirm.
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
| `driver_test` | The compiled extension on `dbdcx-driver`: DuckDB's cases and the references above, that every function has a tested value, NULLs, constant and column arguments, lists, and the moments of samples |
| `unit_test` | The distributions natively, without exceptions: the errors of Boost, the checks of parameters, discrete quantiles, undefined properties, the kurtosis, lists |
| `browser_test_chromium`, `_firefox`, `_webkit` | The extension in browsers: functions of several distributions against the references, BIGINT and BOOLEAN results, lists as arguments and results, errors, and arguments of other types, which the host rejects |
| `hyper_test_chromium` | SQL on the extension in Hyper, with the hyperdb-wasm of the SDK |
| `clang_format_test`, `rustfmt_test`, `clippy_test` | Lint |

`misc/generate.py` writes `dbdcx.yaml` and `src/registrations.inc` from its table of distributions: change the table
and run `python3 misc/generate.py`, not the files. The build checks that the functions of the manifest are those that
the extension registers. One scalar function type in `src/extension.cc` evaluates all of them: it finds the function of
a call by its name, so the coroutines of the SDK are in the module once, not once for every function.

The toolchain of the SDK has no exceptions. Boost.Math reports its errors to the handlers of `src/errors.h`, which keep
the first one and its kind; the functions check for it after every call of Boost. `BUILD.bazel` makes them the default
of every policy. The policies are classes of their own, not aliases of Boost's, which keeps the names of the functions
in the name section of the module short. `bazel run @dbdcx//bazel:clang_format` and `bazel run @dbdcx//bazel:rustfmt`
format the code.

Keep the SDK commit in `MODULE.bazel`, `.github/workflows/build.yml` and `.github/workflows/release.yml` in sync.
To build against a local checkout, add this to `.bazelrc.user`, which git ignores:

```
common --override_module=dbdcx=/absolute/path/to/dbdc-extension-sdk
```
