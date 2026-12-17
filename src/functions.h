// Translated from src/include/utils.hpp and src/distribution_uniform_int.cpp of the stochastic extension of DuckDB,
// https://github.com/query-farm/stochastic, Copyright 2025 Rusty Conover, MIT license in LICENSE-stochastic.
//
// The functions of a distribution: dist_<name>_pdf, _cdf, _quantile and _sample. Each computes one value from its
// arguments; an error names the distribution, e.g. "normal: stddev must be > 0, got -1".

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "distributions.h"
#include "errors.h"

namespace stochastic {

/// The random numbers of an evaluator of sampling functions.
using Random = std::mt19937_64;

/// Rejects a probability outside [0, 1], with the message of Boost.
inline Outcome<void> check_probability_argument(double p) {
    if (!(p >= 0 && p <= 1))
        return fail(format_math_error("Probability argument is %1%, but must be >= 0 and <= 1", p));
    return {};
}

/// Rounding can push a probability slightly outside [0, 1]; larger excursions are numerical failures.
inline Outcome<double> checked_probability(double value) {
    if (value >= 0 && value <= 1) return value;
    if (value >= -1e-9 && value < 0) return 0.0;
    if (value > 1 && value <= 1 + 1e-9) return 1.0;
    return fail("the result is not a valid probability for these arguments");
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

template <class Dist> std::pair<double, double> support_of(const Dist& dist) {
    const auto support = boost::math::support(dist);
    return {normalize_support_end(static_cast<double>(support.first)),
            normalize_support_end(static_cast<double>(support.second))};
}

enum class Position { Inside, Below, Above };

/// Where x lies relative to the support. An infinite x is always below or above it, so the density and the CDF are
/// their limits there, where Boost rejects x for many distributions. NaN is left to Boost to reject.
template <class Dist> Position locate(const Dist& dist, double x) {
    if (std::isnan(x)) return Position::Inside;
    const auto [low, high] = support_of(dist);
    if (x < low || x == -std::numeric_limits<double>::infinity()) return Position::Below;
    if (x > high || x == std::numeric_limits<double>::infinity()) return Position::Above;
    return Position::Inside;
}

/// The checked parameters, and the Boost distribution of them.
template <class Spec> Outcome<typename Spec::boost_type> make_distribution(const typename Spec::params& params) {
    STOCHASTIC_CHECK(std::apply(Spec::validate, params));
    Outcome<void> finite;
    [&]<size_t... I>(std::index_sequence<I...>) {
        ((finite = finite ? require_finite(Spec::param_names[I], std::get<I>(params)) : finite), ...);
    }(std::make_index_sequence<std::tuple_size_v<typename Spec::params>>{});
    STOCHASTIC_CHECK(std::move(finite));
    return boost_call([&] { return std::make_from_tuple<typename Spec::boost_type>(params); });
}

/// The quantile of a discrete distribution: the smallest integer x with P(X <= x) >= p. Boost's search steps through
/// integers and does not finish for large quantiles, so the CDF is searched directly: galloping out from the mean, then
/// bisecting. Quantiles beyond 2^53, where DOUBLE no longer represents every integer, are rejected.
template <class Dist> Outcome<double> discrete_quantile(const Dist& dist, double p) {
    STOCHASTIC_CHECK(check_probability_argument(p));
    auto satisfied = [&](double x) { return boost_call([&] { return boost::math::cdf(dist, x) >= p; }); };
    const auto support = boost::math::support(dist);
    const double low_end = static_cast<double>(support.first);
    // Boost gives an unbounded support as the largest DOUBLE
    const double high_end = static_cast<double>(support.second) >= std::numeric_limits<double>::max()
                                ? std::numeric_limits<double>::infinity()
                                : static_cast<double>(support.second);
    if (p == 1) return high_end;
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
template <class T> Outcome<T> convert_quantile(double quantile) {
    if constexpr (std::is_integral_v<T>) {
        if (!(std::abs(quantile) < std::ldexp(1.0, 63))) {
            return fail("quantile is " + format_number(quantile) + " and cannot be returned as BIGINT");
        }
    }
    return static_cast<T>(quantile);
}

/// A result, which must not be NaN as the arguments were checked.
template <class T> Outcome<T> number(Outcome<T> value) {
    if constexpr (std::is_floating_point_v<T>) {
        if (value && std::isnan(*value)) return fail("the result is not a number for these arguments");
    }
    return value;
}

/// The error with the name of the distribution in front, as DuckDB reports it.
template <class Spec, class T> Outcome<T> named(Outcome<T> value) {
    if (!value) return fail(std::string(Spec::name) + ": " + value.error());
    return value;
}

template <class Spec, class Params = typename Spec::params> struct Functions;

/// The functions of the distributions of Boost, whose parameters are `P...`.
template <class Spec, class... P> struct Functions<Spec, std::tuple<P...>> {
    using Params = std::tuple<P...>;

    /// The density at x, or the probability mass of a discrete distribution: 0 outside the support, at an infinite x
    /// and between the integers of a discrete distribution.
    static Outcome<double> pdf(Random&, P... params, double x) {
        return named<Spec>(number<double>([&]() -> Outcome<double> {
            auto dist = make_distribution<Spec>(Params(params...));
            if (!dist) return fail(std::move(dist.error()));
            const bool attainable = !Spec::discrete || std::isnan(x) || x == std::floor(x);
            if (locate(*dist, x) != Position::Inside || !attainable) return 0.0;
            auto value = boost_call([&] { return boost::math::pdf(*dist, x); });
            if (!value || !Spec::discrete) return value;
            return checked_probability(*value);
        }()));
    }

    /// P(X <= x): 0 below the support and 1 above it. A discrete distribution takes it at floor(x).
    static Outcome<double> cdf(Random&, P... params, double x) {
        return named<Spec>(number<double>([&]() -> Outcome<double> {
            auto dist = make_distribution<Spec>(Params(params...));
            if (!dist) return fail(std::move(dist.error()));
            switch (locate(*dist, x)) {
                case Position::Below:
                    return 0.0;
                case Position::Above:
                    return 1.0;
                case Position::Inside:
                    break;
            }
            const double at = Spec::discrete ? std::floor(x) : x;
            auto value = boost_call([&] { return boost::math::cdf(*dist, at); });
            if (!value) return value;
            return checked_probability(*value);
        }()));
    }

    /// The smallest x with P(X <= x) >= p. The ends of the support at p = 0 and 1.
    static Outcome<typename Spec::quantile_t> quantile(Random&, P... params, double p) {
        using T = typename Spec::quantile_t;
        return named<Spec>(number<T>([&]() -> Outcome<T> {
            auto dist = make_distribution<Spec>(Params(params...));
            if (!dist) return fail(std::move(dist.error()));
            if constexpr (Spec::discrete) {
                auto quantile = discrete_quantile(*dist, p);
                if (!quantile) return fail(std::move(quantile.error()));
                return convert_quantile<T>(*quantile);
            } else {
                STOCHASTIC_CHECK(check_probability_argument(p));
                if (p == 0 || p == 1)
                    return convert_quantile<T>((p == 0 ? support_of(*dist).first : support_of(*dist).second));
                auto quantile = boost_call([&] {
                    if constexpr (requires { Spec::quantile(*dist, p); }) {
                        return Spec::quantile(*dist, p);
                    } else {
                        return boost::math::quantile(*dist, p);
                    }
                });
                if (!quantile) return fail(std::move(quantile.error()));
                return convert_quantile<T>(*quantile);
            }
        }()));
    }

    /// A random value of the distribution.
    static Outcome<typename Spec::sample_t> sample(Random& random, P... params) {
        using T = typename Spec::sample_t;
        return named<Spec>(number<T>([&]() -> Outcome<T> {
            auto dist = make_distribution<Spec>(Params(params...));
            if (!dist) return fail(std::move(dist.error()));
            // Integer samplers compute in DOUBLE and then convert, so their samples must stay where DOUBLE represents
            // every integer: the conversion would overflow, and some samplers loop forever near that limit
            if constexpr (Spec::check_sample_range && std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                auto bound =
                    boost_call([&] { return boost::math::mean(*dist) + 40 * boost::math::standard_deviation(*dist); });
                if (!bound) return fail(std::move(bound.error()));
                if (!(*bound < std::ldexp(1.0, 53))) {
                    return fail("parameters are too extreme to sample, samples could exceed 2^53");
                }
            }
            typename Spec::sampler_type sampler(params...);
            return boost_call([&] { return static_cast<T>(sampler(random)); });
        }()));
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

    /// The smallest x with P(X <= x) >= p, from the exact binary value of p: a rounded count of the support loses
    /// its ends above 2^53, and a rounded CDF can make several neighbors look like the quantile.
    Outcome<int64_t> quantile(double p) const {
        if (!std::isfinite(p) || p < 0 || p > 1) return fail("probability must be finite and between 0 and 1");
        if (p == 0) return lower;
        if (p == 1) return upper;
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
        return add_offset(lower, rank + (has_fraction ? 1 : 0) - 1);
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

    double count_;
};

/// The functions of dist_uniform_int_*, whose x is a BIGINT.
struct UniformInt {
    static constexpr const char* name = "uniform_int";

    static Outcome<double> pdf(Random&, double min, double max, int64_t x) {
        auto dist = DiscreteUniform::make(min, max);
        if (!dist) return named<UniformInt>(Outcome<double>(fail(std::move(dist.error()))));
        return dist->pdf(x);
    }

    static Outcome<double> cdf(Random&, double min, double max, int64_t x) {
        auto dist = DiscreteUniform::make(min, max);
        if (!dist) return named<UniformInt>(Outcome<double>(fail(std::move(dist.error()))));
        return dist->cdf(x);
    }

    static Outcome<int64_t> quantile(Random&, double min, double max, double p) {
        auto dist = DiscreteUniform::make(min, max);
        if (!dist) return named<UniformInt>(Outcome<int64_t>(fail(std::move(dist.error()))));
        return named<UniformInt>(dist->quantile(p));
    }

    static Outcome<int64_t> sample(Random& random, double min, double max) {
        auto dist = DiscreteUniform::make(min, max);
        if (!dist) return named<UniformInt>(Outcome<int64_t>(fail(std::move(dist.error()))));
        return std::uniform_int_distribution<int64_t>(dist->lower, dist->upper)(random);
    }
};

}  // namespace stochastic
