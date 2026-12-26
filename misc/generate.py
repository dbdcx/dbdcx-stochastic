#!/usr/bin/env python3
"""Writes dbdcx.yaml and src/registrations.inc from the table of distributions below: the manifest declares every
function, and registrations.inc registers each with the function of src/functions.h that computes it. Run it from the
root of the repository after changing the table: python3 misc/generate.py"""

import pathlib
import textwrap

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Distribution:
    def __init__(self, name, spec, title, parameters, discrete=False, quantile="double", sample="double"):
        self.name = name
        # The type in src/distributions.h
        self.spec = spec
        # As descriptions name it
        self.title = title
        # (name, type) in SQL order
        self.parameters = parameters
        self.discrete = discrete
        self.quantile = quantile
        self.sample = sample


D = "double"
B = "bigint"

# The distributions of Boost, whose functions are those of stochastic::Functions<spec>, as in upstream's
# RegisterStandardDistribution
STANDARD = [
    Distribution("arcsine", "Arcsine", "arcsine", [("min", D), ("max", D)]),
    Distribution("bernoulli", "Bernoulli", "Bernoulli", [("prob", D)], discrete=True, sample="bool"),
    Distribution("beta", "Beta", "beta", [("alpha", D), ("beta", D)]),
    Distribution("binomial", "Binomial", "binomial", [("trials", B), ("prob", D)], True, B, B),
    Distribution("cauchy", "Cauchy", "Cauchy", [("location", D), ("scale", D)]),
    Distribution("chi_squared", "ChiSquared", "chi-squared", [("degrees_of_freedom", D)]),
    Distribution("exponential", "Exponential", "exponential", [("rate", D)]),
    Distribution("extreme_value", "ExtremeValue", "extreme value (Gumbel)", [("location", D), ("scale", D)]),
    Distribution("fisher_f", "FisherF", "Fisher's F", [("d1", D), ("d2", D)]),
    Distribution("gamma", "Gamma", "gamma", [("shape", D), ("scale", D)]),
    Distribution("geometric", "Geometric", "geometric", [("prob", D)], discrete=True, sample=B),
    Distribution(
        "hypergeometric", "Hypergeometric", "hypergeometric", [("successes", B), ("draws", B), ("population", B)],
        True, B, B
    ),
    Distribution(
        "inverse_chi_squared", "InverseChiSquared", "scaled inverse chi-squared",
        [("degrees_of_freedom", D), ("scale", D)]
    ),
    Distribution("inverse_gamma", "InverseGamma", "inverse gamma", [("shape", D), ("scale", D)]),
    Distribution("inverse_gaussian", "InverseGaussian", "inverse Gaussian (Wald)", [("mean", D), ("shape", D)]),
    Distribution("kolmogorov_smirnov", "KolmogorovSmirnov", "Kolmogorov-Smirnov", [("sample_size", D)]),
    Distribution("laplace", "Laplace", "Laplace", [("location", D), ("scale", D)]),
    Distribution("logistic", "Logistic", "logistic", [("location", D), ("scale", D)]),
    Distribution("lognormal", "Lognormal", "log-normal", [("mean", D), ("stddev", D)]),
    Distribution(
        "negative_binomial", "NegativeBinomial", "negative binomial", [("successes", B), ("prob", D)], True, B, B
    ),
    Distribution(
        "non_central_beta", "NonCentralBeta", "non-central beta", [("alpha", D), ("beta", D), ("noncentrality", D)]
    ),
    Distribution(
        "non_central_chi_squared", "NonCentralChiSquared", "non-central chi-squared",
        [("degrees_of_freedom", D), ("noncentrality", D)]
    ),
    Distribution("non_central_f", "NonCentralF", "non-central F", [("d1", D), ("d2", D), ("noncentrality", D)]),
    Distribution(
        "non_central_t", "NonCentralT", "non-central Student's t", [("degrees_of_freedom", D), ("noncentrality", D)]
    ),
    Distribution("normal", "Normal", "normal", [("mean", D), ("stddev", D)]),
    Distribution("pareto", "Pareto", "Pareto", [("scale", D), ("shape", D)]),
    Distribution("poisson", "Poisson", "Poisson", [("rate", D)], discrete=True, sample=B),
    Distribution("rayleigh", "Rayleigh", "Rayleigh", [("scale", D)]),
    Distribution("skew_normal", "SkewNormal", "skew normal", [("location", D), ("scale", D), ("shape", D)]),
    Distribution("students_t", "StudentsT", "Student's t", [("degrees_of_freedom", D)]),
    Distribution("triangular", "Triangular", "triangular", [("lower", D), ("mode", D), ("upper", D)]),
    Distribution("uniform_real", "UniformReal", "continuous uniform", [("min", D), ("max", D)]),
    Distribution("weibull", "Weibull", "Weibull", [("shape", D), ("scale", D)]),
]

UNIFORM_INT = Distribution(
    "uniform_int", "UniformInt", "discrete uniform", [("min", D), ("max", D)], True, B, B
)


def array(element):
    return {"name": "array", "element": element}


# What the parameters of the distributions are, by name, or by distribution and name where that differs. The limits are
# those that src/distributions.h and src/functions.h check.
PARAMETERS = {
    "alpha": "The first shape, above 0.",
    "beta": "The second shape, above 0.",
    "d1": "The degrees of freedom of the numerator, above 0.",
    "d2": "The degrees of freedom of the denominator, above 0.",
    "degrees_of_freedom": "The degrees of freedom, above 0.",
    "location": "The location, which moves the distribution along x.",
    "max": "The upper end, above min.",
    "mean": "The mean.",
    "min": "The lower end.",
    "noncentrality": "The noncentrality, from 0 to 1e8. 0 is the central distribution.",
    "prob": "The probability of success, from 0 to 1.",
    "rate": "The rate, above 0.",
    "sample_size": "The size of the sample, above 0.",
    "scale": "The scale, above 0.",
    "shape": "The shape, above 0.",
    "stddev": "The standard deviation, above 0.",
    "trials": "The number of trials, above 0.",
    ("cauchy", "location"): "The location, the median.",
    ("dirichlet", "alpha"): "The concentration of each component, at least two values above 0.",
    ("extreme_value", "location"): "The location, the mode.",
    ("geometric", "prob"): "The probability of success, above 0 and up to 1.",
    ("hypergeometric", "draws"): "How many are drawn, from 0 to population.",
    ("hypergeometric", "population"): "The size of the population, from 1 to 4294967295.",
    ("hypergeometric", "successes"): "How many of the population are successes, from 0 to population.",
    ("laplace", "location"): "The location, the mean.",
    ("logistic", "location"): "The location, the mean.",
    ("inverse_gaussian", "mean"): "The mean, above 0.",
    ("lognormal", "mean"): "The mean of the logarithm.",
    ("lognormal", "stddev"): "The standard deviation of the logarithm, above 0.",
    ("multinomial", "probs"): "The probability of each outcome, which sum to 1.",
    ("multinomial", "trials"): "The number of draws, at least 0.",
    ("negative_binomial", "prob"): "The probability of success, above 0 and up to 1.",
    ("negative_binomial", "successes"): "The number of successes to reach, above 0.",
    ("non_central_t", "noncentrality"): "The noncentrality, from -1000 to 1000. 0 is the central distribution.",
    ("pareto", "scale"): "The scale, the smallest value, above 0.",
    ("poisson", "rate"): "The mean number of events, above 0.",
    ("skew_normal", "shape"): "The shape: above 0 skews to the right, below 0 to the left, and 0 is the normal "
    "distribution.",
    ("triangular", "lower"): "The lower end.",
    ("triangular", "mode"): "The most likely value, from lower to upper.",
    ("triangular", "upper"): "The upper end, above lower.",
    ("uniform_int", "max"): "The largest value, an integer, at least min.",
    ("uniform_int", "min"): "The smallest value, an integer.",
}

# What the other parameters are: the point, the probability of a quantile and the length of a list
ARGUMENTS = {
    "n": "The number of values, from 0 to 10000000.",
    "p": "The probability, from 0 to 1.",
    "x": "The value.",
    ("dirichlet", "x"): "A value for each component, from 0 to 1, which sum to 1.",
    ("multinomial", "x"): "The count of each outcome.",
}


NULL_IF_UNDEFINED = "NULL where it is undefined for the parameters"


def standard_functions(d):
    """(name, function of src/functions.h, extra parameters, result type, description) of a distribution."""
    t = d.title
    x = [("x", B if d is UNIFORM_INT else D)]
    p = [("p", D)]
    mass = d.discrete
    density = "probability mass" if mass else "density"
    between = " 0 between the integers." if mass and d is not UNIFORM_INT else ""
    functions = [("pdf", "pdf", x, D, f"The {density} of the {t} distribution at x: {{call}}.{between}")]
    if mass:
        functions.append(
            ("pmf", "pdf", x, D, f"The probability mass of the {t} distribution at x, as pdf: {{call}}.{between}")
        )
    functions.append((
        "log_pdf", "log_pdf", x, D,
        f"The natural logarithm of the {density} of the {t} distribution at x, also where the {density} underflows: "
        "{call}."
    ))
    if mass:
        functions.append((
            "log_pmf", "log_pdf", x, D,
            f"The natural logarithm of the probability mass of the {t} distribution at x, as log_pdf: {{call}}."
        ))
    if d is UNIFORM_INT:
        complement = "the smallest x with P(X > x) <= p"
        hazard = (
            f"The discrete hazard of the {t} distribution at x, P(X = x) / P(X >= x); an error above max: {{call}}."
        )
    else:
        if mass:
            complement = "the smallest x with P(X > x) <= p"
        else:
            complement = "the x with P(X > x) = p, precise in the upper tail"
        hazard = (
            f"The hazard function of the {t} distribution at x, pdf / (1 - cdf); an error above the support: "
            "{call}."
        )
    functions += [
        ("cdf", "cdf", x, D, f"The cumulative distribution function of the {t} distribution, P(X <= x): {{call}}."),
        (
            "cdf_complement", "cdf_complement", x, D,
            f"The survival function of the {t} distribution, P(X > x), precise in the upper tail: {{call}}."
        ),
        (
            "log_cdf", "log_cdf", x, D,
            f"The natural logarithm of the cumulative distribution function of the {t} distribution, log P(X <= x): "
            "{call}."
        ),
        (
            "log_cdf_complement", "log_cdf_complement", x, D,
            f"The natural logarithm of the survival function of the {t} distribution, log P(X > x): {{call}}."
        ),
        (
            "quantile", "quantile", p, d.quantile,
            f"The quantile function (inverse CDF) of the {t} distribution, the smallest x with P(X <= x) >= p: "
            "{call}."
        ),
        (
            "quantile_complement", "quantile_complement", p, d.quantile,
            f"The complementary quantile function of the {t} distribution, {complement}: {{call}}."
        ),
        ("hazard", "hazard", x, D, hazard),
        ("chf", "chf", x, D, f"The cumulative hazard function of the {t} distribution at x, -log P(X > x): {{call}}."),
    ]
    if d is UNIFORM_INT:
        functions += [
            ("mean", "mean", [], D, f"The mean of the {t} distribution: {{call}}."),
            ("stddev", "stddev", [], D, f"The standard deviation of the {t} distribution: {{call}}."),
            ("variance", "variance", [], D, f"The variance of the {t} distribution: {{call}}."),
            ("mode", "mode", [], B, f"min, as every value of the {t} distribution is a mode: {{call}}."),
            ("median", "median", [], D, f"The median of the {t} distribution, its mean: {{call}}."),
            (
                "skewness", "skewness", [], D,
                f"The skewness of the {t} distribution; an error if min = max: {{call}}."
            ),
            (
                "kurtosis", "kurtosis", [], D,
                f"The kurtosis of the {t} distribution; an error if min = max: {{call}}."
            ),
            (
                "kurtosis_excess", "kurtosis_excess", [], D,
                f"The excess kurtosis, kurtosis - 3, of the {t} distribution; an error if min = max: {{call}}."
            ),
            ("range", "support", [], array(B), f"The range of the {t} distribution, [min, max]: {{call}}."),
            ("support", "support", [], array(B), f"The support of the {t} distribution, [min, max]: {{call}}."),
        ]
    else:
        functions += [
            ("mean", "mean", [], D, f"The mean of the {t} distribution, {NULL_IF_UNDEFINED}: {{call}}."),
            (
                "stddev", "stddev", [], D,
                f"The standard deviation of the {t} distribution, {NULL_IF_UNDEFINED}: {{call}}."
            ),
            ("variance", "variance", [], D, f"The variance of the {t} distribution, {NULL_IF_UNDEFINED}: {{call}}."),
            (
                "mode", "mode", [], D,
                f"The mode, the most likely value, of the {t} distribution, {NULL_IF_UNDEFINED}: {{call}}."
            ),
            ("median", "median", [], D, f"The median of the {t} distribution, {NULL_IF_UNDEFINED}: {{call}}."),
            ("skewness", "skewness", [], D, f"The skewness of the {t} distribution, {NULL_IF_UNDEFINED}: {{call}}."),
            ("kurtosis", "kurtosis", [], D, f"The kurtosis of the {t} distribution, {NULL_IF_UNDEFINED}: {{call}}."),
            (
                "kurtosis_excess", "kurtosis_excess", [], D,
                f"The excess kurtosis, kurtosis - 3, of the {t} distribution, {NULL_IF_UNDEFINED}: {{call}}."
            ),
            (
                "range", "range", [], array(D),
                f"The range of the {t} distribution, [min, max], with -inf or inf for an unbounded end: {{call}}."
            ),
            (
                "support", "support", [], array(D),
                f"The support of the {t} distribution, where its {density} is positive, as [min, max]: {{call}}."
            ),
        ]
    functions += [
        ("sample", "sample", [], d.sample, f"A random value of the {t} distribution, another for every row: {{call}}."),
        (
            "samples", "samples", [("n", B)], array(d.sample),
            f"A list of n random values of the {t} distribution, n at most 10000000: {{call}}."
        ),
    ]
    spec = d.spec if d is UNIFORM_INT else f"Functions<{d.spec}>"
    return [
        (f"dist_{d.name}_{name}", f"{spec}::{function}", d.parameters + extra, result, description)
        for name, function, extra, result, description in functions
    ]


def dirichlet_functions():
    alpha = [("alpha", array(D))]
    x = [("x", array(D))]
    return [
        (
            "dist_dirichlet_pdf", "Dirichlet::pdf", alpha + x, D,
            "The density of the Dirichlet distribution with the concentration parameters alpha at x, a list of values "
            "in [0, 1] that sums to 1: {call}."
        ),
        (
            "dist_dirichlet_log_pdf", "Dirichlet::log_pdf", alpha + x, D,
            "The natural logarithm of the density of the Dirichlet distribution at x: {call}."
        ),
        (
            "dist_dirichlet_mean", "Dirichlet::mean", alpha, array(D),
            "The mean of each component of the Dirichlet distribution, alpha_i / sum(alpha): {call}."
        ),
        (
            "dist_dirichlet_variance", "Dirichlet::variance", alpha, array(D),
            "The variance of each component of the Dirichlet distribution: {call}."
        ),
        (
            "dist_dirichlet_sample", "Dirichlet::sample", alpha, array(D),
            "A random value of the Dirichlet distribution, a list of probabilities that sums to 1, another for every "
            "row: {call}."
        ),
    ]


def multinomial_functions():
    parameters = [("trials", B), ("probs", array(D))]
    x = [("x", array(B))]
    return [
        (
            "dist_multinomial_pmf", "Multinomial::pmf", parameters + x, D,
            "The probability of the counts x of the outcomes of trials draws with the probabilities probs, which sum "
            "to 1: {call}."
        ),
        (
            "dist_multinomial_pdf", "Multinomial::pmf", parameters + x, D,
            "The probability of the counts x of the multinomial distribution, as pmf: {call}."
        ),
        (
            "dist_multinomial_log_pmf", "Multinomial::log_pmf", parameters + x, D,
            "The natural logarithm of the probability of the counts x of the multinomial distribution: {call}."
        ),
        (
            "dist_multinomial_log_pdf", "Multinomial::log_pmf", parameters + x, D,
            "The natural logarithm of the probability of the counts x of the multinomial distribution, as log_pmf: "
            "{call}."
        ),
        (
            "dist_multinomial_mean", "Multinomial::mean", parameters, array(D),
            "The mean count of each outcome of the multinomial distribution, trials * probs_i: {call}."
        ),
        (
            "dist_multinomial_variance", "Multinomial::variance", parameters, array(D),
            "The variance of the count of each outcome of the multinomial distribution, trials * p_i * (1 - p_i): "
            "{call}."
        ),
        (
            "dist_multinomial_sample", "Multinomial::sample", parameters, array(B),
            "Random counts of the outcomes of trials draws with the probabilities probs, a list that sums to trials, "
            "another for every row: {call}."
        ),
    ]


def ordered():
    """The functions by distribution, in alphabetical order, and in the order of their table within it."""
    groups = [(d.name, standard_functions(d)) for d in STANDARD + [UNIFORM_INT]]
    groups += [("dirichlet", dirichlet_functions()), ("multinomial", multinomial_functions())]
    return [function for _, functions in sorted(groups) for function in functions]


DESCRIPTION = (
    "Probability distributions, as the stochastic extension of DuckDB has them: the density, the cumulative and "
    "quantile functions, the hazard, the moments and random samples of 36 distributions, e.g. "
    "dist_normal_cdf(mean, stddev, x). The functions have DuckDB's names and arguments, and compute with Boost.Math "
    "like it."
)

EXAMPLES = """\
examples:
  - title: The p-value of a t statistic
    description: The two-sided p-value of t = 2.3 with 15 degrees of freedom.
    function: dist_students_t_cdf
    statements:
      - SELECT 2 * (1 - dist_students_t_cdf(15, abs(2.3))) AS p_value

  - title: A critical value
    description: The value of the standard normal distribution that 97.5% of its values are below, 1.959964.
    function: dist_normal_quantile
    statements:
      - SELECT dist_normal_quantile(0, 1, 0.975)

  - title: Simulate dice
    description: Rolls two dice 10000 times and counts the sums.
    function: dist_uniform_int_sample
    statements:
      - |
        SELECT dist_uniform_int_sample(1, 6) + dist_uniform_int_sample(1, 6) AS total, count(*) AS rolls
        FROM range(10000)
        GROUP BY total
        ORDER BY total

  - title: The probability of a count
    description: The probability of at most 3 events in an interval with 5 on average.
    function: dist_poisson_cdf
    statements:
      - SELECT dist_poisson_cdf(5, 3)

  - title: Far in the upper tail
    description: >
      The probability that a standard normal value is above 10, 7.62e-24, which 1 - dist_normal_cdf(0, 1, 10) rounds
      to 0.
    function: dist_normal_cdf_complement
    statements:
      - SELECT dist_normal_cdf_complement(0, 1, 10)

  - title: The moments of a distribution
    description: The mean, the standard deviation and the skewness of the gamma distribution with shape 2 and scale 3.
    function: dist_gamma_mean
    statements:
      - SELECT dist_gamma_mean(2, 3), dist_gamma_stddev(2, 3), dist_gamma_skewness(2, 3)

  - title: A list of samples
    description: Five values of the standard normal distribution, a row for each.
    function: dist_normal_samples
    statements:
      - SELECT unnest(dist_normal_samples(0, 1, 5)) AS value

  - title: Split a budget at random
    description: Shares of three parts, 20%, 30% and 50% on average, from the Dirichlet distribution.
    function: dist_dirichlet_sample
    statements:
      - SELECT dist_dirichlet_sample([2.0, 3.0, 5.0]) AS shares
"""


def parameter_description(function, parameter):
    """What a parameter of a function is, from the distribution in the name of the function."""
    texts = PARAMETERS | ARGUMENTS
    distributions = [key[0] for key in texts if isinstance(key, tuple) and key[1] == parameter]
    for distribution in distributions:
        if function.startswith(f"dist_{distribution}_"):
            return texts[distribution, parameter]
    return texts[parameter]


def yaml_text(text):
    """A text of one line, in quotes where it would not be a plain scalar of YAML."""
    return f'"{text}"' if ": " in text else text


def yaml_type(t):
    if isinstance(t, str):
        return t
    return "{name: array, element: %s}" % t["element"]


def wrap(text, indent):
    return "\n".join(textwrap.wrap(text, width=120, initial_indent=indent, subsequent_indent=indent,
                                   break_long_words=False, break_on_hyphens=False))


def manifest(functions):
    lines = [
        "# Written by misc/generate.py from its table of distributions: change that, and run it.",
        "name: stochastic",
        "title: Stochastic",
        "description: >",
        wrap(DESCRIPTION, "  "),
        "version: 0.0.3",
        "logo:",
        "  light_theme: logo/light.svg",
        "  dark_theme: logo/dark.svg",
        "  monochrome: logo/monochrome.svg",
        "",
        "functions:",
    ]
    for name, _, parameters, result, description in functions:
        call = "%s(%s)" % (name, ", ".join(parameter for parameter, _ in parameters))
        lines += [
            f"  - name: {name}",
            "    kind: scalar",
            "    description: >",
            wrap(description.format(call=call), "      "),
            "    parameters:",
        ]
        for parameter, t in parameters:
            lines += [
                f"      - name: {parameter}", f"        type: {yaml_type(t)}",
                f"        description: {yaml_text(parameter_description(name, parameter))}"
            ]
        lines += [f"    returns: {yaml_type(result)}", ""]
    return "\n".join(lines) + "\n" + EXAMPLES


def registrations(functions):
    lines = [
        "// Written by misc/generate.py from its table of distributions, with dbdcx.yaml: change that, and run it.",
        "// A function per line, STOCHASTIC_SCALAR(name, function of functions.h), for src/extension.cc.",
    ]
    lines += [f'STOCHASTIC_SCALAR("{name}", {function})' for name, function, _, _, _ in functions]
    return "\n".join(lines) + "\n"


def main():
    functions = ordered()
    names = [f[0] for f in functions]
    assert len(names) == len(set(names)), "a function twice"
    (ROOT / "dbdcx.yaml").write_text(manifest(functions))
    (ROOT / "src" / "registrations.inc").write_text(registrations(functions))
    print(f"{len(functions)} functions")


if __name__ == "__main__":
    main()
