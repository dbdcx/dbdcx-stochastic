// Translated from src/include/utils.hpp, src/include/multivariate.hpp, src/distribution_uniform_int.cpp,
// src/distribution_dirichlet.cpp and src/distribution_multinomial.cpp of the stochastic extension of DuckDB,
// https://github.com/query-farm/stochastic, Copyright 2025 Rusty Conover, MIT license in LICENSE-stochastic.
//
// The functions of a distribution, dist_<name>_<function>: the density, the cumulative functions, the quantiles, the
// hazard, the properties and samples. Each computes one value from its arguments; an error names the distribution, e.g.
// "normal: stddev must be > 0, got -1".

#pragma once

#include <algorithm>
#include <array>
#include <boost/math/special_functions/gamma.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "distributions.h"
#include "errors.h"

namespace stochastic {

/// The random numbers of an evaluator of sampling functions; a class of its own for short names of functions.
struct Random : std::mt19937_64 {};

/// The range or the support of a distribution, [min, max].
template <class T> using Interval = std::array<T, 2>;

/// A list argument, whose elements can be NULL.
template <class T> using List = std::vector<std::optional<T>>;

/// The most values of a call of dist_<name>_samples.
constexpr int64_t MAX_SAMPLES_PER_ROW = 10000000;

/// Rejects a probability outside [0, 1], with the message of Boost.
inline Outcome<void> check_probability_argument(double p) {
    if (!(p >= 0 && p <= 1))
        return fail(format_math_error("Probability argument is %1%, but must be >= 0 and <= 1", p));
    return {};
}

/// Rounding can push a probability slightly outside [0, 1]; larger excursions are numerical failures.
inline Outcome<double> checked_probability(Outcome<double> value) {
    if (!value || (*value >= 0 && *value <= 1)) return value;
    if (*value >= -1e-9 && *value < 0) return 0.0;
    if (*value > 1 && *value <= 1 + 1e-9) return 1.0;
    return fail("the result is not a valid probability for these arguments");
}

/// The logarithm of a probability, which must not be above 0.
inline Outcome<double> checked_log_probability(Outcome<double> value) {
    if (!value) return value;
    if (*value > 0 && *value <= 1e-9) return 0.0;
    if (*value > 0) return fail("the result is not a valid probability for these arguments");
    // -0 is 0
    return *value + 0.0;
}

/// Boost gives an unbounded end of a support as the largest DOUBLE, and an open end at 0 as the smallest positive
/// DOUBLE: these are infinity and 0.
inline double normalize_support_end(double value) {
    if (std::abs(value) >= std::numeric_limits<double>::max()) {
        return std::copysign(std::numeric_limits<double>::infinity(), value);
    }
    if (value > 0 && value <= std::numeric_limits<double>::min()) return 0;
    return value;
}

template <class T> Interval<double> normalize_interval(const std::pair<T, T>& interval) {
    return {normalize_support_end(static_cast<double>(interval.first)),
            normalize_support_end(static_cast<double>(interval.second))};
}

template <class Dist> Interval<double> support_of(const Dist& dist) {
    return normalize_interval(boost::math::support(dist));
}

enum class Position { Inside, Below, Above };

/// Where x lies relative to the support. An infinite x is always below or above it, so the density and the CDF are
/// their limits there, where Boost rejects x for many distributions. NaN is left to Boost to reject.
template <class Dist> Position locate(const Dist& dist, double x) {
    if (std::isnan(x)) return Position::Inside;
    const auto [low, high] = support_of(dist);
    if (x < low || x == -INFINITY) return Position::Below;
    if (x > high || x == INFINITY) return Position::Above;
    return Position::Inside;
}

/// The checked parameters, and the Boost distribution of them: those that the distribution checks, then that they are
/// finite.
template <class Spec> Outcome<typename Spec::boost_type> make_distribution(const typename Spec::params& params) {
    STOCHASTIC_CHECK(std::apply(Spec::validate, params));
    Outcome<void> finite;
    [&]<size_t... I>(std::index_sequence<I...>) {
        ((finite = finite ? require_finite(Spec::param_names[I], std::get<I>(params)) : finite), ...);
    }(std::make_index_sequence<std::tuple_size_v<typename Spec::params>>{});
    STOCHASTIC_CHECK(std::move(finite));
    return boost_call(
        [&] { return std::make_from_tuple<typename Spec::boost_type>(Spec::distribution_params(params)); });
}

/// The quantile of a discrete distribution: the smallest integer x with P(X <= x) >= p, or with P(X > x) <= p for the
/// complement. Boost's search steps through integers and does not finish for large quantiles, so the CDF is searched
/// directly: galloping out from the mean, then bisecting. Quantiles beyond 2^53, where DOUBLE no longer represents
/// every integer, are rejected.
template <class Dist> Outcome<double> discrete_quantile(const Dist& dist, double p, bool complement) {
    STOCHASTIC_CHECK(check_probability_argument(p));
    auto satisfied = [&](double x) {
        return boost_call([&] {
            return complement ? boost::math::cdf(boost::math::complement(dist, x)) <= p
                              : boost::math::cdf(dist, x) >= p;
        });
    };
    const auto support = boost::math::support(dist);
    const double low_end = static_cast<double>(support.first);
    // Boost gives an unbounded support as the largest DOUBLE
    const double high_end = static_cast<double>(support.second) >= std::numeric_limits<double>::max()
                                ? INFINITY
                                : static_cast<double>(support.second);
    if (p == (complement ? 0 : 1)) return high_end;
    const double limit = std::ldexp(1.0, 53);
    double low = low_end;
    double high = std::min(high_end, limit);
    auto at_low = satisfied(low);
    if (!at_low) return fail(std::move(at_low.error()));
    if (*at_low) return low;
    auto at_high = satisfied(high);
    if (!at_high) return fail(std::move(at_high.error()));
    if (!*at_high) {
        if (high == high_end) return high;
        return fail("the quantile is above 2^53, where DOUBLE cannot represent every integer");
    }
    // Invariant: not satisfied at low, satisfied at high
    auto mean = boost_call([&] { return boost::math::mean(dist); });
    const double guess = mean ? std::floor(*mean) : low;
    if (guess > low && guess < high) {
        auto at_guess = satisfied(guess);
        if (!at_guess) return fail(std::move(at_guess.error()));
        (*at_guess ? high : low) = guess;
        for (double step = 1;; step *= 2) {
            const double next = *at_guess ? high - step : low + step;
            if (next <= low || next >= high) break;
            auto at_next = satisfied(next);
            if (!at_next) return fail(std::move(at_next.error()));
            if (*at_next) {
                high = next;
                if (!*at_guess) break;
            } else {
                low = next;
                if (*at_guess) break;
            }
        }
    }
    while (high - low > 1) {
        const double middle = std::floor(low + (high - low) / 2);
        auto at_middle = satisfied(middle);
        if (!at_middle) return fail(std::move(at_middle.error()));
        (*at_middle ? high : low) = middle;
    }
    return high;
}

/// A quantile as the result type of the function: an infinite one cannot be a BIGINT.
template <class T> Outcome<T> convert_quantile(Outcome<double> quantile) {
    if (!quantile) return fail(std::move(quantile.error()));
    if constexpr (std::is_integral_v<T>) {
        if (!(std::abs(*quantile) < std::ldexp(1.0, 63))) {
            return fail("quantile is " + format_number(*quantile) + " and cannot be returned as BIGINT");
        }
    }
    return static_cast<T>(*quantile);
}

/// Whether a result is or has NaN, a numerical failure as the arguments were checked.
template <class T> bool has_nan(const T& value) {
    if constexpr (std::is_floating_point_v<T>) {
        return std::isnan(value);
    } else if constexpr (requires { value.has_value(); }) {
        return value && has_nan(*value);
    } else if constexpr (requires { value.begin(); }) {
        return std::any_of(value.begin(), value.end(), [](const auto& element) { return has_nan(element); });
    } else {
        return false;
    }
}

/// A result, which must not be NaN.
template <class T> Outcome<T> number(Outcome<T> value) {
    if (value && has_nan(*value)) return fail("the result is not a number for these arguments");
    return value;
}

/// The error with the name of the distribution in front, as DuckDB reports it.
template <class Spec, class T> Outcome<T> named(Outcome<T> value) {
    if (!value) return fail(std::string(Spec::name) + ": " + value.error());
    return value;
}

/// n values of a sampler, for dist_<name>_samples.
template <class T, class Sampler> Outcome<std::vector<T>> draw(Random& random, Sampler& sampler, int64_t n) {
    if (n < 0 || n > MAX_SAMPLES_PER_ROW) {
        return fail("n must be between 0 and " + std::to_string(MAX_SAMPLES_PER_ROW) + ", got " + std::to_string(n));
    }
    return boost_call([&] {
        std::vector<T> values;
        values.reserve(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; i++) values.push_back(static_cast<T>(sampler(random)));
        return values;
    });
}

template <class Spec, class Params = typename Spec::params> struct Functions;

/// The functions of the distributions of Boost, whose parameters are `P...`.
template <class Spec, class... P> struct Functions<Spec, std::tuple<P...>> {
    using Params = std::tuple<P...>;
    using Dist = typename Spec::boost_type;
    using Sample = typename Spec::sample_t;
    using Quantile = typename Spec::quantile_t;

    /// The density at x, or the probability mass of a discrete distribution: 0 outside the support, at an infinite x
    /// and between the integers of a discrete distribution.
    static Outcome<double> pdf(Random&, P... params, double x) {
        return evaluate<double>({params...}, [&](const Dist& dist) -> Outcome<double> {
            if (!inside(dist, x)) return 0.0;
            auto value = boost_call([&] { return Spec::density(dist, x); });
            return Spec::discrete ? checked_probability(std::move(value)) : value;
        });
    }

    /// The logarithm of the density, also where the density underflows: -inf where the density is 0.
    static Outcome<double> log_pdf(Random&, P... params, double x) {
        return evaluate<double>({params...}, [&](const Dist& dist) -> Outcome<double> {
            if (!inside(dist, x)) return -INFINITY;
            auto value = boost_call([&] { return Spec::log_density(dist, x); });
            return Spec::discrete ? checked_log_probability(std::move(value)) : value;
        });
    }

    /// P(X <= x): 0 below the support and 1 above it. A discrete distribution takes it at floor(x).
    static Outcome<double> cdf(Random&, P... params, double x) {
        return cumulative({params...}, x, 0.0, 1.0, [](const Dist& dist, double at) {
            return checked_probability(boost_call([&] { return boost::math::cdf(dist, at); }));
        });
    }

    /// P(X > x), with the precision of Boost in the upper tail.
    static Outcome<double> cdf_complement(Random&, P... params, double x) {
        return cumulative({params...}, x, 1.0, 0.0, [](const Dist& dist, double at) {
            return checked_probability(boost_call([&] { return boost::math::cdf(boost::math::complement(dist, at)); }));
        });
    }

    static Outcome<double> log_cdf(Random&, P... params, double x) {
        return cumulative({params...}, x, -INFINITY, 0.0, [](const Dist& dist, double at) {
            return checked_log_probability(boost_call([&] { return Spec::log_cdf(dist, at); }));
        });
    }

    static Outcome<double> log_cdf_complement(Random&, P... params, double x) {
        return cumulative({params...}, x, 0.0, -INFINITY, [](const Dist& dist, double at) {
            return checked_log_probability(boost_call([&] { return Spec::log_cdf_complement(dist, at); }));
        });
    }

    /// The smallest x with P(X <= x) >= p. The ends of the support at p = 0 and 1.
    static Outcome<Quantile> quantile(Random&, P... params, double p) { return quantile_of({params...}, p, false); }

    /// The x with P(X > x) = p, of a discrete distribution the smallest with P(X > x) <= p. The ends of the support at
    /// p = 1 and 0.
    static Outcome<Quantile> quantile_complement(Random&, P... params, double p) {
        return quantile_of({params...}, p, true);
    }

    /// pdf / (1 - cdf): 0 below the support, an error above it.
    static Outcome<double> hazard(Random&, P... params, double x) {
        return evaluate<double>({params...}, [&](const Dist& dist) -> Outcome<double> {
            switch (locate(dist, x)) {
                case Position::Below:
                    return 0.0;
                case Position::Above:
                    return fail("the hazard is undefined above the support, got x = " + format_number(x));
                case Position::Inside:
                    break;
            }
            if (!attainable(x)) return 0.0;
            return boost_call([&] { return Spec::hazard(dist, x); });
        });
    }

    /// -log(1 - cdf), which rounding can make slightly negative.
    static Outcome<double> chf(Random&, P... params, double x) {
        return cumulative({params...}, x, 0.0, INFINITY, [](const Dist& dist, double at) -> Outcome<double> {
            auto log_survival = checked_log_probability(boost_call([&] { return -boost::math::chf(dist, at); }));
            if (!log_survival) return log_survival;
            return 0.0 - *log_survival;
        });
    }

    // The properties, NULL where they are undefined for the parameters

    static Outcome<std::optional<double>> mean(Random&, P... params) {
        return property({params...}, [](const Dist& dist) { return boost::math::mean(dist); });
    }

    static Outcome<std::optional<double>> stddev(Random&, P... params) {
        return property({params...}, [](const Dist& dist) { return boost::math::standard_deviation(dist); });
    }

    /// Rounding can make the variance of a nearly degenerate distribution (e.g. triangular) slightly negative.
    static Outcome<std::optional<double>> variance(Random&, P... params) {
        return property({params...}, [](const Dist& dist) { return std::max(0.0, boost::math::variance(dist)); });
    }

    static Outcome<std::optional<double>> mode(Random&, P... params) {
        return property({params...}, [](const Dist& dist) { return Spec::mode(dist); });
    }

    /// Of a discrete distribution its quantile at 0.5. Every distribution has one, so an error of Boost is an error.
    static Outcome<std::optional<double>> median(Random&, P... params) {
        return evaluate<std::optional<double>>({params...}, [](const Dist& dist) -> Outcome<std::optional<double>> {
            if constexpr (Spec::discrete) {
                return discrete_quantile(dist, 0.5, false);
            } else {
                return boost_call([&] { return Spec::median(dist); });
            }
        });
    }

    static Outcome<std::optional<double>> skewness(Random&, P... params) {
        return property({params...}, [](const Dist& dist) { return boost::math::skewness(dist); });
    }

    static Outcome<std::optional<double>> kurtosis(Random&, P... params) {
        return property({params...}, [](const Dist& dist) { return Spec::kurtosis(dist); });
    }

    static Outcome<std::optional<double>> kurtosis_excess(Random&, P... params) {
        return property({params...}, [](const Dist& dist) { return Spec::kurtosis_excess(dist); });
    }

    /// [min, max] of the values, with -inf and inf for unbounded ends.
    static Outcome<Interval<double>> range(Random&, P... params) {
        return evaluate<Interval<double>>({params...}, [](const Dist& dist) {
            return boost_call([&] { return normalize_interval(boost::math::range(dist)); });
        });
    }

    /// [min, max] of where the density is positive.
    static Outcome<Interval<double>> support(Random&, P... params) {
        return evaluate<Interval<double>>(
            {params...}, [](const Dist& dist) { return boost_call([&] { return support_of(dist); }); });
    }

    /// A random value of the distribution.
    static Outcome<Sample> sample(Random& random, P... params) {
        return named<Spec>(number<Sample>([&]() -> Outcome<Sample> {
            auto sampler = make_sampler({params...});
            if (!sampler) return fail(std::move(sampler.error()));
            return boost_call([&] { return static_cast<Sample>((*sampler)(random)); });
        }()));
    }

    /// n random values of the distribution.
    static Outcome<std::vector<Sample>> samples(Random& random, P... params, int64_t n) {
        return named<Spec>(number<std::vector<Sample>>([&]() -> Outcome<std::vector<Sample>> {
            auto sampler = make_sampler({params...});
            if (!sampler) return fail(std::move(sampler.error()));
            return draw<Sample>(random, *sampler, n);
        }()));
    }

   private:
    /// What `compute` gives for the distribution of the parameters, which must not be NaN, with the name of the
    /// distribution in front of an error.
    template <class T, class Compute> static Outcome<T> evaluate(const Params& params, Compute compute) {
        return named<Spec>(number<T>([&]() -> Outcome<T> {
            auto dist = make_distribution<Spec>(params);
            if (!dist) return fail(std::move(dist.error()));
            return compute(*dist);
        }()));
    }

    /// Whether a discrete distribution can take the value x: its mass is 0 between the integers.
    static bool attainable(double x) { return !Spec::discrete || std::isnan(x) || x == std::floor(x); }

    /// Whether the density can be positive at x.
    static bool inside(const Dist& dist, double x) { return locate(dist, x) == Position::Inside && attainable(x); }

    /// A cumulative function, whose limits are `below` and `above` outside the support. A discrete distribution takes
    /// it at floor(x), as it takes only integers.
    template <class Compute>
    static Outcome<double> cumulative(const Params& params, double x, double below, double above, Compute compute) {
        return evaluate<double>(params, [&](const Dist& dist) -> Outcome<double> {
            switch (locate(dist, x)) {
                case Position::Below:
                    return below;
                case Position::Above:
                    return above;
                case Position::Inside:
                    break;
            }
            return compute(dist, Spec::discrete ? std::floor(x) : x);
        });
    }

    static Outcome<Quantile> quantile_of(const Params& params, double p, bool complement) {
        return evaluate<Quantile>(params, [&](const Dist& dist) -> Outcome<Quantile> {
            if constexpr (Spec::discrete) {
                return convert_quantile<Quantile>(discrete_quantile(dist, p, complement));
            } else {
                STOCHASTIC_CHECK(check_probability_argument(p));
                if (p == 0 || p == 1) {
                    const auto [low, high] = support_of(dist);
                    return convert_quantile<Quantile>((p == 0) != complement ? low : high);
                }
                return convert_quantile<Quantile>(boost_call(
                    [&] { return complement ? Spec::quantile_complement(dist, p) : Spec::quantile(dist, p); }));
            }
        });
    }

    /// A property that Boost computes, NULL where it is undefined.
    template <class Compute> static Outcome<std::optional<double>> property(const Params& params, Compute compute) {
        return evaluate<std::optional<double>>(
            params, [&](const Dist& dist) { return undefined_as_null([&] { return compute(dist); }); });
    }

    /// The sampler of the parameters. Integer samplers compute in DOUBLE and then convert, so their samples must stay
    /// where DOUBLE represents every integer: the conversion would overflow, and some samplers loop forever near that
    /// limit.
    static Outcome<typename Spec::sampler_type> make_sampler(const Params& params) {
        auto dist = make_distribution<Spec>(params);
        if (!dist) return fail(std::move(dist.error()));
        if constexpr (Spec::check_sample_range && std::is_integral_v<Sample> && !std::is_same_v<Sample, bool>) {
            auto bound =
                boost_call([&] { return boost::math::mean(*dist) + 40 * boost::math::standard_deviation(*dist); });
            if (!bound) return fail(std::move(bound.error()));
            if (!(*bound < std::ldexp(1.0, 53))) {
                return fail("parameters are too extreme to sample, samples could exceed 2^53");
            }
        }
        return std::make_from_tuple<typename Spec::sampler_type>(params);
    }
};

/// The discrete uniform distribution on the integers from min to max, which are DOUBLE as in DuckDB. Its CDF and
/// quantiles are exact also where DOUBLE does not represent every integer.
class DiscreteUniform {
   public:
    static Outcome<DiscreteUniform> make(double min, double max) {
        const double int64_limit = std::ldexp(1.0, 63);
        if (!std::isfinite(min) || !std::isfinite(max) || std::trunc(min) != min || std::trunc(max) != max ||
            min < -int64_limit || max >= int64_limit || min > max) {
            return fail("bounds must be finite BIGINT integers with min <= max");
        }
        return DiscreteUniform(static_cast<int64_t>(min), static_cast<int64_t>(max));
    }

    double pdf(int64_t x) const { return x < lower || x > upper ? 0.0 : 1.0 / count_; }

    double cdf(int64_t x) const { return x < lower ? 0.0 : x >= upper ? 1.0 : (distance(x, lower) + 1.0) / count_; }

    double survival(int64_t x) const { return x < lower ? 1.0 : x >= upper ? 0.0 : distance(upper, x) / count_; }

    /// The smallest x with P(X <= x) >= p, or with P(X > x) <= p for the complement, from the exact binary value of p:
    /// a rounded count of the support loses its ends above 2^53, and a rounded CDF can make several neighbors look like
    /// the quantile.
    Outcome<int64_t> quantile(double p, bool complement) const {
        if (!std::isfinite(p) || p < 0 || p > 1) return fail("probability must be finite and between 0 and 1");
        if (p == 0) return complement ? upper : lower;
        if (p == 1) return complement ? lower : upper;
        const auto size = static_cast<uint64_t>(upper) - static_cast<uint64_t>(lower) + 1;
        int exponent;
        const auto fraction = std::frexp(p, &exponent);
        const auto mantissa = static_cast<uint64_t>(std::ldexp(fraction, 53));
        const auto product = static_cast<unsigned __int128>(size) * mantissa;
        const auto shift = static_cast<uint64_t>(53 - exponent);
        // The product has at most 117 bits. Subnormal probabilities need no oversized shift: their positive product is
        // strictly between 0 and 1
        const unsigned __int128 integral = shift >= 128 ? 0 : product >> shift;
        const bool has_fraction = shift >= 128 || product != (integral << shift);
        const auto rank = static_cast<uint64_t>(integral);
        return add_offset(lower, complement ? size - rank - 1 : rank + (has_fraction ? 1 : 0) - 1);
    }

    double mean() const { return static_cast<double>(lower) / 2.0 + static_cast<double>(upper) / 2.0; }

    double variance() const { return (count_ * count_ - 1.0) / 12.0; }

    /// P(X = x) / P(X >= x).
    Outcome<double> hazard(int64_t x) const {
        if (x > upper) return fail("hazard is undefined above the maximum");
        return x < lower ? 0.0 : 1.0 / (distance(upper, x) + 1.0);
    }

    Outcome<double> skewness() const {
        STOCHASTIC_CHECK(check_nonzero_variance());
        return 0.0;
    }

    Outcome<double> kurtosis_excess() const {
        STOCHASTIC_CHECK(check_nonzero_variance());
        return -1.2 - 2.4 / (count_ * count_ - 1.0);
    }

    int64_t lower;
    int64_t upper;

   private:
    DiscreteUniform(int64_t lower, int64_t upper) : lower(lower), upper(upper), count_(distance(upper, lower) + 1.0) {}

    static int64_t add_offset(int64_t base, uint64_t offset) {
        if (base < 0) {
            const auto distance_to_zero = static_cast<uint64_t>(-(base + 1)) + 1;
            if (offset >= distance_to_zero) return static_cast<int64_t>(offset - distance_to_zero);
        }
        return base + static_cast<int64_t>(offset);
    }

    static double distance(int64_t high, int64_t low) {
        return static_cast<double>(static_cast<uint64_t>(high) - static_cast<uint64_t>(low));
    }

    Outcome<void> check_nonzero_variance() const {
        if (lower == upper) return fail("standardized moments are undefined for a single-point distribution");
        return {};
    }

    double count_;
};

/// The functions of dist_uniform_int_*, whose x is a BIGINT.
struct UniformInt {
    static constexpr const char* name = "uniform_int";
    using Dist = DiscreteUniform;

    static Outcome<double> pdf(Random&, double min, double max, int64_t x) {
        return evaluate<double>(min, max, [&](const Dist& dist) { return dist.pdf(x); });
    }

    static Outcome<double> log_pdf(Random&, double min, double max, int64_t x) {
        return evaluate<double>(min, max, [&](const Dist& dist) { return std::log(dist.pdf(x)); });
    }

    static Outcome<double> cdf(Random&, double min, double max, int64_t x) {
        return evaluate<double>(min, max, [&](const Dist& dist) { return dist.cdf(x); });
    }

    static Outcome<double> cdf_complement(Random&, double min, double max, int64_t x) {
        return evaluate<double>(min, max, [&](const Dist& dist) { return dist.survival(x); });
    }

    static Outcome<double> log_cdf(Random&, double min, double max, int64_t x) {
        return evaluate<double>(min, max, [&](const Dist& dist) { return std::log(dist.cdf(x)); });
    }

    static Outcome<double> log_cdf_complement(Random&, double min, double max, int64_t x) {
        return evaluate<double>(min, max, [&](const Dist& dist) { return std::log(dist.survival(x)); });
    }

    static Outcome<int64_t> quantile(Random&, double min, double max, double p) {
        return evaluate<int64_t>(min, max, [&](const Dist& dist) { return dist.quantile(p, false); });
    }

    static Outcome<int64_t> quantile_complement(Random&, double min, double max, double p) {
        return evaluate<int64_t>(min, max, [&](const Dist& dist) { return dist.quantile(p, true); });
    }

    static Outcome<double> hazard(Random&, double min, double max, int64_t x) {
        return evaluate<double>(min, max, [&](const Dist& dist) { return dist.hazard(x); });
    }

    static Outcome<double> chf(Random&, double min, double max, int64_t x) {
        return evaluate<double>(min, max, [&](const Dist& dist) { return -std::log(dist.survival(x)); });
    }

    static Outcome<double> mean(Random&, double min, double max) {
        return evaluate<double>(min, max, [](const Dist& dist) { return dist.mean(); });
    }

    static Outcome<double> stddev(Random&, double min, double max) {
        return evaluate<double>(min, max, [](const Dist& dist) { return std::sqrt(dist.variance()); });
    }

    static Outcome<double> variance(Random&, double min, double max) {
        return evaluate<double>(min, max, [](const Dist& dist) { return dist.variance(); });
    }

    /// min: every value of the support is a mode.
    static Outcome<int64_t> mode(Random&, double min, double max) {
        return evaluate<int64_t>(min, max, [](const Dist& dist) { return dist.lower; });
    }

    /// The mean, which is a median.
    static Outcome<double> median(Random&, double min, double max) {
        return evaluate<double>(min, max, [](const Dist& dist) { return dist.mean(); });
    }

    static Outcome<double> skewness(Random&, double min, double max) {
        return evaluate<double>(min, max, [](const Dist& dist) { return dist.skewness(); });
    }

    static Outcome<double> kurtosis(Random&, double min, double max) {
        return evaluate<double>(min, max, [](const Dist& dist) -> Outcome<double> {
            auto excess = dist.kurtosis_excess();
            if (!excess) return excess;
            return *excess + 3.0;
        });
    }

    static Outcome<double> kurtosis_excess(Random&, double min, double max) {
        return evaluate<double>(min, max, [](const Dist& dist) { return dist.kurtosis_excess(); });
    }

    /// [min, max], the range and the support.
    static Outcome<Interval<int64_t>> support(Random&, double min, double max) {
        return evaluate<Interval<int64_t>>(min, max,
                                           [](const Dist& dist) { return Interval<int64_t>{dist.lower, dist.upper}; });
    }

    static Outcome<int64_t> sample(Random& random, double min, double max) {
        return evaluate<int64_t>(min, max, [&](const Dist& dist) {
            return std::uniform_int_distribution<int64_t>(dist.lower, dist.upper)(random);
        });
    }

    static Outcome<std::vector<int64_t>> samples(Random& random, double min, double max, int64_t n) {
        return evaluate<std::vector<int64_t>>(min, max, [&](const Dist& dist) {
            std::uniform_int_distribution<int64_t> sampler(dist.lower, dist.upper);
            return draw<int64_t>(random, sampler, n);
        });
    }

   private:
    template <class T, class Compute> static Outcome<T> evaluate(double min, double max, Compute compute) {
        return named<UniformInt>(number<T>([&]() -> Outcome<T> {
            auto dist = Dist::make(min, max);
            if (!dist) return fail(std::move(dist.error()));
            return compute(*dist);
        }()));
    }
};

/// The values of a list argument, which must not be NULL and must be finite.
template <class T> Outcome<std::vector<T>> read_list(const List<T>& list, const char* parameter) {
    std::vector<T> values;
    values.reserve(list.size());
    for (const auto& element : list) {
        if (!element) return fail(std::string(parameter) + " must not contain NULL elements");
        STOCHASTIC_CHECK(require_finite(parameter, *element));
        values.push_back(*element);
    }
    return values;
}

inline double log_gamma(double x) { return boost::math::lgamma(x, Policy()); }

/// The functions of dist_dirichlet_*, whose concentration parameters alpha and values x are lists. Their results are
/// not checked for NaN, as in DuckDB.
struct Dirichlet {
    static constexpr const char* name = "dirichlet";

    static Outcome<double> pdf(Random&, const List<double>& alpha, const List<double>& x) {
        auto log_pdf = log_density(alpha, x);
        if (!log_pdf) return log_pdf;
        return std::exp(*log_pdf);
    }

    static Outcome<double> log_pdf(Random&, const List<double>& alpha, const List<double>& x) {
        return log_density(alpha, x);
    }

    /// alpha_i / sum(alpha).
    static Outcome<std::vector<double>> mean(Random&, const List<double>& alpha) { return moments(alpha, false); }

    /// alpha_i (a0 - alpha_i) / (a0^2 (a0 + 1)) with a0 = sum(alpha).
    static Outcome<std::vector<double>> variance(Random&, const List<double>& alpha) { return moments(alpha, true); }

    /// Normalized independent Gamma(alpha_i, 1) variates, drawn as their logarithms so that small alphas cannot
    /// underflow to 0.
    static Outcome<std::vector<double>> sample(Random& random, const List<double>& alpha_list) {
        auto alpha = read_alpha(alpha_list);
        if (!alpha) return alpha;
        std::vector<double> sample(alpha->size());
        double max_log = -INFINITY;
        for (size_t i = 0; i < alpha->size(); i++) {
            sample[i] = log_gamma_variate(random, (*alpha)[i]);
            max_log = std::max(max_log, sample[i]);
        }
        if (!std::isfinite(max_log)) {
            // Every log(U) / alpha overflowed (subnormal alphas): the sample is a vertex of the simplex, the component
            // with the largest log(U) / alpha, i.e. the smallest log(-log(U)) - log(alpha)
            size_t best = 0;
            double best_key = INFINITY;
            for (size_t i = 0; i < alpha->size(); i++) {
                const double key = std::log(-std::log(open_uniform(random))) - std::log((*alpha)[i]);
                if (key < best_key) {
                    best_key = key;
                    best = i;
                }
            }
            std::fill(sample.begin(), sample.end(), 0.0);
            sample[best] = 1;
            return sample;
        }
        double total = 0;
        for (auto& value : sample) {
            value = std::exp(value - max_log);
            total += value;
        }
        for (auto& value : sample) value /= total;
        return sample;
    }

   private:
    static Outcome<std::vector<double>> read_alpha(const List<double>& list) {
        return named<Dirichlet>([&]() -> Outcome<std::vector<double>> {
            auto alpha = read_list(list, "alpha");
            if (!alpha) return alpha;
            if (alpha->size() < 2)
                return fail("alpha must have at least 2 elements, got " + std::to_string(alpha->size()));
            double total = 0;
            for (double a : *alpha) {
                STOCHASTIC_CHECK(require_positive("alpha", a));
                total += a;
            }
            if (!std::isfinite(total)) return fail("the sum of alpha must be finite");
            return alpha;
        }());
    }

    static Outcome<double> log_density(const List<double>& alpha_list, const List<double>& x_list) {
        auto alpha = read_alpha(alpha_list);
        if (!alpha) return fail(std::move(alpha.error()));
        return named<Dirichlet>([&]() -> Outcome<double> {
            auto x = read_list(x_list, "x");
            if (!x) return fail(std::move(x.error()));
            if (x->size() != alpha->size()) {
                return fail("x must have the same length as alpha (" + std::to_string(alpha->size()) + "), got " +
                            std::to_string(x->size()));
            }
            double sum_x = 0;
            for (double v : *x) {
                if (v < 0 || v > 1) return fail("x elements must be between 0 and 1, got " + format_number(v));
                sum_x += v;
            }
            if (std::abs(sum_x - 1) > 1e-9) return fail("x must sum to 1, got " + format_number(sum_x));
            double alpha_sum = 0;
            double result = 0;
            for (size_t i = 0; i < alpha->size(); i++) {
                alpha_sum += (*alpha)[i];
                result -= log_gamma((*alpha)[i]);
                if ((*alpha)[i] != 1) result += ((*alpha)[i] - 1) * std::log((*x)[i]);
            }
            return result + log_gamma(alpha_sum);
        }());
    }

    static Outcome<std::vector<double>> moments(const List<double>& alpha_list, bool variance) {
        auto alpha = read_alpha(alpha_list);
        if (!alpha) return alpha;
        double a0 = 0;
        for (double a : *alpha) a0 += a;
        std::vector<double> result;
        for (double a : *alpha) {
            // Ratios, so that tiny alphas do not underflow to 0 / 0
            const double share = a / a0;
            result.push_back(variance ? share * ((a0 - a) / a0) / (a0 + 1) : share);
        }
        return result;
    }
};

/// The functions of dist_multinomial_*: the counts x, a list, of the outcomes of trials draws with the probabilities
/// probs, a list. Their results are not checked for NaN, as in DuckDB.
struct Multinomial {
    static constexpr const char* name = "multinomial";

    static Outcome<double> pmf(Random&, int64_t trials, const List<double>& probs, const List<int64_t>& x) {
        auto log_pmf = log_mass(trials, probs, x);
        if (!log_pmf) return log_pmf;
        return std::exp(*log_pmf);
    }

    static Outcome<double> log_pmf(Random&, int64_t trials, const List<double>& probs, const List<int64_t>& x) {
        return log_mass(trials, probs, x);
    }

    /// trials * probs_i.
    static Outcome<std::vector<double>> mean(Random&, int64_t trials, const List<double>& probs) {
        return per_outcome(trials, probs, [](double n, double p) { return n * p; });
    }

    /// trials * p_i * (1 - p_i).
    static Outcome<std::vector<double>> variance(Random&, int64_t trials, const List<double>& probs) {
        return per_outcome(trials, probs, [](double n, double p) { return n * p * (1 - p); });
    }

    /// Conditional binomials: x_i ~ Binomial(remaining trials, p_i / remaining probability).
    static Outcome<std::vector<int64_t>> sample(Random& random, int64_t trials, const List<double>& probs_list) {
        auto probs = read_parameters(trials, probs_list);
        if (!probs) return fail(std::move(probs.error()));
        std::vector<int64_t> counts(probs->size(), 0);
        int64_t remaining = trials;
        double remaining_prob = 1;
        for (size_t i = 0; i + 1 < probs->size() && remaining > 0; i++) {
            const double p = remaining_prob > 0 ? std::min(1.0, (*probs)[i] / remaining_prob) : 0;
            std::binomial_distribution<int64_t> binomial(remaining, p);
            counts[i] = binomial(random);
            remaining -= counts[i];
            remaining_prob -= (*probs)[i];
        }
        counts.back() += remaining;
        return counts;
    }

   private:
    /// The checked probabilities, renormalized to sum to 1.
    static Outcome<std::vector<double>> read_parameters(int64_t trials, const List<double>& list) {
        return named<Multinomial>([&]() -> Outcome<std::vector<double>> {
            STOCHASTIC_CHECK(require_non_negative("trials", trials));
            if (static_cast<double>(trials) >= std::ldexp(1.0, 53)) {
                return fail("trials must be < 2^53, got " + std::to_string(trials));
            }
            auto probs = read_list(list, "probs");
            if (!probs) return probs;
            if (probs->empty()) return fail("probs must not be empty");
            double total = 0;
            for (double p : *probs) {
                STOCHASTIC_CHECK(require_probability("probs", p));
                total += p;
            }
            if (std::abs(total - 1) > 1e-9) return fail("probs must sum to 1, got " + format_number(total));
            for (double& p : *probs) p /= total;
            return probs;
        }());
    }

    static Outcome<double> log_mass(int64_t trials, const List<double>& probs_list, const List<int64_t>& x_list) {
        auto probs = read_parameters(trials, probs_list);
        if (!probs) return fail(std::move(probs.error()));
        return named<Multinomial>([&]() -> Outcome<double> {
            auto x = read_list(x_list, "x");
            if (!x) return fail(std::move(x.error()));
            if (x->size() != probs->size()) {
                return fail("x must have the same length as probs (" + std::to_string(probs->size()) + "), got " +
                            std::to_string(x->size()));
            }
            int64_t total = 0;
            for (int64_t count : *x) {
                if (count < 0) return -INFINITY;
                total += count;
            }
            if (total != trials) return -INFINITY;
            double result = log_gamma(static_cast<double>(trials) + 1);
            for (size_t i = 0; i < x->size(); i++) {
                result -= log_gamma(static_cast<double>((*x)[i]) + 1);
                if ((*x)[i] > 0) {
                    if ((*probs)[i] == 0) return -INFINITY;
                    result += static_cast<double>((*x)[i]) * std::log((*probs)[i]);
                }
            }
            return result;
        }());
    }

    template <class Compute>
    static Outcome<std::vector<double>> per_outcome(int64_t trials, const List<double>& probs_list, Compute compute) {
        auto probs = read_parameters(trials, probs_list);
        if (!probs) return probs;
        std::vector<double> result;
        for (double p : *probs) result.push_back(compute(static_cast<double>(trials), p));
        return result;
    }
};

}  // namespace stochastic
