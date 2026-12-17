// Translated from src/distribution_*.cpp, src/include/samplers.hpp and src/include/custom_random.hpp of the stochastic
// extension of DuckDB, https://github.com/query-farm/stochastic, Copyright 2025 Rusty Conover, MIT license in
// LICENSE-stochastic.
//
// The distributions: their parameters, how they are checked, the distribution of Boost.Math that computes them and the
// sampler that draws from them. The discrete uniform distribution is in functions.h.

#pragma once

#include <array>
#include <boost/math/distributions/bernoulli.hpp>
#include <boost/math/distributions/beta.hpp>
#include <boost/math/distributions/binomial.hpp>
#include <boost/math/distributions/cauchy.hpp>
#include <boost/math/distributions/chi_squared.hpp>
#include <boost/math/distributions/exponential.hpp>
#include <boost/math/distributions/extreme_value.hpp>
#include <boost/math/distributions/fisher_f.hpp>
#include <boost/math/distributions/gamma.hpp>
#include <boost/math/distributions/geometric.hpp>
#include <boost/math/distributions/hypergeometric.hpp>
#include <boost/math/distributions/inverse_gamma.hpp>
#include <boost/math/distributions/inverse_gaussian.hpp>
#include <boost/math/distributions/laplace.hpp>
#include <boost/math/distributions/logistic.hpp>
#include <boost/math/distributions/lognormal.hpp>
#include <boost/math/distributions/negative_binomial.hpp>
#include <boost/math/distributions/normal.hpp>
#include <boost/math/distributions/pareto.hpp>
#include <boost/math/distributions/poisson.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <boost/math/distributions/triangular.hpp>
#include <boost/math/distributions/uniform.hpp>
#include <boost/math/distributions/weibull.hpp>
#include <boost/math/tools/toms748_solve.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>

#include "errors.h"

/// Returns the error of an Outcome<void>.
#define STOCHASTIC_CHECK(outcome)                           \
    if (auto checked = (outcome); !checked) {               \
        return std::unexpected(std::move(checked.error())); \
    }

namespace stochastic {

// Checks of parameters. The messages leave out the distribution, which the functions put in front.

template <typename T> Outcome<void> require_finite(const char* parameter, T value) {
    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(value)) return fail(std::string(parameter) + " must be finite, got " + format_number(value));
    }
    return {};
}

template <typename T> Outcome<void> require_positive(const char* parameter, T value) {
    STOCHASTIC_CHECK(require_finite(parameter, value));
    if (!(value > 0)) return fail(std::string(parameter) + " must be > 0, got " + format_number(value));
    return {};
}

template <typename T> Outcome<void> require_non_negative(const char* parameter, T value) {
    STOCHASTIC_CHECK(require_finite(parameter, value));
    if (!(value >= 0)) return fail(std::string(parameter) + " must be >= 0, got " + format_number(value));
    return {};
}

inline Outcome<void> require_probability(const char* parameter, double value) {
    STOCHASTIC_CHECK(require_finite(parameter, value));
    if (!(value >= 0 && value <= 1)) {
        return fail(std::string(parameter) + " must be between 0 and 1, got " + format_number(value));
    }
    return {};
}

inline Outcome<void> require_ordered(double min, double max) {
    STOCHASTIC_CHECK(require_finite("min", min));
    STOCHASTIC_CHECK(require_finite("max", max));
    if (!(min < max)) return fail("min must be < max, got min=" + format_number(min) + " max=" + format_number(max));
    return {};
}

// Samplers of distributions that the standard library does not have

/// A uniform value in the open interval (0, 1).
template <class Generator> double open_uniform(Generator& generator) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    double u;
    do {
        u = uniform(generator);
    } while (u == 0.0);
    return u;
}

/// Samples by inverting the CDF: quantile(U) with U ~ Uniform(0, 1).
template <class Distribution, class T = double> class InverseTransformSampler {
   public:
    using result_type = T;

    template <class... Arguments>
    explicit InverseTransformSampler(Arguments... arguments) : distribution_(arguments...) {}

    template <class Generator> T operator()(Generator& generator) {
        return static_cast<T>(boost::math::quantile(distribution_, open_uniform(generator)));
    }

   private:
    Distribution distribution_;
};

/// The logarithm of a Gamma(shape, 1) variate, Gamma(shape) = Gamma(shape + 1) * U^(1 / shape), which does not
/// underflow for small shapes.
template <class Generator> double log_gamma_variate(Generator& generator, double shape) {
    std::gamma_distribution<double> gamma(shape + 1, 1);
    return std::log(gamma(generator)) + std::log(open_uniform(generator)) / shape;
}

/// X / (X + Y) for independent gamma variates of these shapes, computed from their logarithms.
template <class Generator> double gamma_ratio_variate(Generator& generator, double shape_x, double shape_y) {
    return 1 / (1 + std::exp(log_gamma_variate(generator, shape_y) - log_gamma_variate(generator, shape_x)));
}

class BetaSampler {
   public:
    using result_type = double;

    BetaSampler(double alpha, double beta) : alpha_(alpha), beta_(beta), gamma_a_(alpha, 1), gamma_b_(beta, 1) {}

    template <class Generator> double operator()(Generator& generator) {
        // Gamma variates with a shape below 1 can underflow to 0, so use their logarithms
        if (alpha_ < 1 || beta_ < 1) return gamma_ratio_variate(generator, alpha_, beta_);
        const double x = gamma_a_(generator);
        return x / (x + gamma_b_(generator));
    }

   private:
    double alpha_;
    double beta_;
    std::gamma_distribution<double> gamma_a_;
    std::gamma_distribution<double> gamma_b_;
};

class LaplaceSampler {
   public:
    using result_type = double;

    LaplaceSampler(double location, double scale) : location_(location), scale_(scale) {}

    template <class Generator> double operator()(Generator& generator) {
        const double u = open_uniform(generator) - 0.5;
        return location_ - scale_ * std::copysign(1.0, u) * std::log1p(-2 * std::abs(u));
    }

   private:
    double location_;
    double scale_;
};

class LogisticSampler {
   public:
    using result_type = double;

    LogisticSampler(double location, double scale) : location_(location), scale_(scale) {}

    template <class Generator> double operator()(Generator& generator) {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        double u;
        do {
            u = uniform(generator);
        } while (u == 0.0 || u == 1.0);
        return location_ + scale_ * std::log(u / (1 - u));
    }

   private:
    double location_;
    double scale_;
};

class ParetoSampler {
   public:
    using result_type = double;

    ParetoSampler(double scale, double shape) : scale_(scale), shape_(shape) {}

    template <class Generator> double operator()(Generator& generator) {
        return scale_ / std::pow(open_uniform(generator), 1 / shape_);
    }

   private:
    double scale_;
    double shape_;
};

/// scale / Y with Y ~ Gamma(shape, 1).
class InverseGammaSampler {
   public:
    using result_type = double;

    InverseGammaSampler(double shape, double scale) : gamma_(shape, 1), scale_(scale) {}

    template <class Generator> double operator()(Generator& generator) {
        // A gamma variate that underflows to 0 (tiny shape) gives +inf
        return scale_ / gamma_(generator);
    }

   private:
    std::gamma_distribution<double> gamma_;
    double scale_;
};

/// The transformation with multiple roots of Michael, Schucany and Haas (1976).
class InverseGaussianSampler {
   public:
    using result_type = double;

    InverseGaussianSampler(double mean, double shape) : mean_(mean), shape_(shape) {}

    template <class Generator> double operator()(Generator& generator) {
        std::normal_distribution<double> normal(0.0, 1.0);
        const double nu = normal(generator);
        const double y = nu * nu;
        const double m = mean_;
        const double x =
            m + m * m * y / (2 * shape_) - m / (2 * shape_) * std::sqrt(4 * m * shape_ * y + m * m * y * y);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        return uniform(generator) <= m / (m + x) ? x : m * m / x;
    }

   private:
    double mean_;
    double shape_;
};

/// What the distributions have unless they say otherwise.
struct Distribution {
    static constexpr bool discrete = false;
    using quantile_t = double;
    /// Reject parameters whose integer samples could exceed 2^53
    static constexpr bool check_sample_range = true;
};

// The distributions. Both boost_type and sampler_type are constructed from the parameters in their order, after
// `validate`, which runs before every parameter is checked to be finite.

struct Bernoulli : Distribution {
    static constexpr const char* name = "bernoulli";
    static constexpr bool discrete = true;
    using params = std::tuple<double>;
    static constexpr std::array<const char*, 1> param_names = {"prob"};
    using boost_type = boost::math::bernoulli_distribution<double, DiscretePolicy>;
    using sampler_type = std::bernoulli_distribution;
    using sample_t = bool;
    static Outcome<void> validate(double prob) { return require_probability("prob", prob); }
};

struct Beta : Distribution {
    static constexpr const char* name = "beta";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"alpha", "beta"};
    using boost_type = boost::math::beta_distribution<double, Policy>;
    using sampler_type = BetaSampler;
    using sample_t = double;
    static Outcome<void> validate(double alpha, double beta) {
        STOCHASTIC_CHECK(require_positive("alpha", alpha));
        return require_positive("beta", beta);
    }
};

struct Binomial : Distribution {
    static constexpr const char* name = "binomial";
    static constexpr bool discrete = true;
    using params = std::tuple<int64_t, double>;
    static constexpr std::array<const char*, 2> param_names = {"trials", "prob"};
    using boost_type = boost::math::binomial_distribution<double, DiscretePolicy>;
    using sampler_type = std::binomial_distribution<int64_t>;
    using sample_t = int64_t;
    using quantile_t = int64_t;
    static Outcome<void> validate(int64_t trials, double prob) {
        STOCHASTIC_CHECK(require_positive("trials", trials));
        return require_probability("prob", prob);
    }
};

struct Cauchy : Distribution {
    static constexpr const char* name = "cauchy";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"location", "scale"};
    using boost_type = boost::math::cauchy_distribution<double, Policy>;
    using sampler_type = std::cauchy_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double, double scale) { return require_positive("scale", scale); }
};

struct ChiSquared : Distribution {
    static constexpr const char* name = "chi_squared";
    using params = std::tuple<double>;
    static constexpr std::array<const char*, 1> param_names = {"degrees_of_freedom"};
    using boost_type = boost::math::chi_squared_distribution<double, Policy>;
    using sampler_type = std::chi_squared_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double degrees_of_freedom) {
        return require_positive("degrees_of_freedom", degrees_of_freedom);
    }
};

struct Exponential : Distribution {
    static constexpr const char* name = "exponential";
    using params = std::tuple<double>;
    static constexpr std::array<const char*, 1> param_names = {"rate"};
    using boost_type = boost::math::exponential_distribution<double, Policy>;
    using sampler_type = std::exponential_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double rate) { return require_positive("rate", rate); }
};

struct ExtremeValue : Distribution {
    static constexpr const char* name = "extreme_value";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"location", "scale"};
    using boost_type = boost::math::extreme_value_distribution<double, Policy>;
    using sampler_type = std::extreme_value_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double, double scale) { return require_positive("scale", scale); }
};

struct FisherF : Distribution {
    static constexpr const char* name = "fisher_f";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"d1", "d2"};
    using boost_type = boost::math::fisher_f_distribution<double, Policy>;
    using sampler_type = std::fisher_f_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double d1, double d2) {
        STOCHASTIC_CHECK(require_positive("d1", d1));
        return require_positive("d2", d2);
    }
};

struct Gamma : Distribution {
    static constexpr const char* name = "gamma";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"shape", "scale"};
    using boost_type = boost::math::gamma_distribution<double, Policy>;
    using sampler_type = std::gamma_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double shape, double scale) {
        STOCHASTIC_CHECK(require_positive("shape", shape));
        return require_positive("scale", scale);
    }
};

struct Geometric : Distribution {
    static constexpr const char* name = "geometric";
    static constexpr bool discrete = true;
    using params = std::tuple<double>;
    static constexpr std::array<const char*, 1> param_names = {"prob"};
    using boost_type = boost::math::geometric_distribution<double, DiscretePolicy>;
    using sampler_type = std::geometric_distribution<int64_t>;
    using sample_t = int64_t;
    static Outcome<void> validate(double prob) {
        STOCHASTIC_CHECK(require_probability("prob", prob));
        if (prob == 0) return fail("prob must be > 0, got 0");
        return {};
    }
};

struct Hypergeometric : Distribution {
    static constexpr const char* name = "hypergeometric";
    static constexpr bool discrete = true;
    using params = std::tuple<int64_t, int64_t, int64_t>;
    static constexpr std::array<const char*, 3> param_names = {"successes", "draws", "population"};
    using boost_type = boost::math::hypergeometric_distribution<double, DiscretePolicy>;
    using sampler_type = InverseTransformSampler<boost_type, int64_t>;
    using sample_t = int64_t;
    using quantile_t = int64_t;
    static Outcome<void> validate(int64_t successes, int64_t draws, int64_t population) {
        STOCHASTIC_CHECK(require_non_negative("successes", successes));
        STOCHASTIC_CHECK(require_non_negative("draws", draws));
        STOCHASTIC_CHECK(require_positive("population", population));
        if (population > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            return fail("population must be <= 4294967295, got " + format_number(population));
        }
        if (successes > population || draws > population) return fail("successes and draws must be <= population");
        return {};
    }
};

struct InverseGamma : Distribution {
    static constexpr const char* name = "inverse_gamma";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"shape", "scale"};
    using boost_type = boost::math::inverse_gamma_distribution<double, Policy>;
    using sampler_type = InverseGammaSampler;
    using sample_t = double;
    static Outcome<void> validate(double shape, double scale) {
        STOCHASTIC_CHECK(require_positive("shape", shape));
        return require_positive("scale", scale);
    }
};

struct InverseGaussian : Distribution {
    static constexpr const char* name = "inverse_gaussian";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"mean", "shape"};
    using boost_type = boost::math::inverse_gaussian_distribution<double, Policy>;
    using sampler_type = InverseGaussianSampler;
    using sample_t = double;
    static Outcome<void> validate(double mean, double shape) {
        STOCHASTIC_CHECK(require_positive("mean", mean));
        return require_positive("shape", shape);
    }

    /// The Newton iteration of Boost.Math 1.93 stops at wrong quantiles of this distribution, e.g. 2.657 instead of
    /// 2.377 for (1, 2) at 0.95, so the CDF is inverted by bracketing the root and solving with TOMS 748, as DuckDB's
    /// extension does for the Kolmogorov-Smirnov distribution. Above the median with the complement, for its precision.
    /// p is in (0, 1).
    static double quantile(const boost_type& dist, double p) {
        const bool upper = p > 0.5;
        // Increasing in x, negative at x = 0; 1 - p is exact above the median
        auto f = [&](double x) {
            return upper ? (1 - p) - boost::math::cdf(boost::math::complement(dist, x)) : boost::math::cdf(dist, x) - p;
        };
        double low = 0;
        double high = dist.mean();
        double f_high = f(high);
        while (f_high < 0) {
            low = high;
            high *= 2;
            f_high = f(high);
        }
        if (f_high == 0) return high;
        std::uintmax_t iterations = 200;
        auto root = boost::math::tools::toms748_solve(
            f, low, high, f(low), f_high, boost::math::tools::eps_tolerance<double>(52), iterations, Policy());
        return (root.first + root.second) / 2;
    }
};

struct Laplace : Distribution {
    static constexpr const char* name = "laplace";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"location", "scale"};
    using boost_type = boost::math::laplace_distribution<double, Policy>;
    using sampler_type = LaplaceSampler;
    using sample_t = double;
    static Outcome<void> validate(double, double scale) { return require_positive("scale", scale); }
};

struct Logistic : Distribution {
    static constexpr const char* name = "logistic";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"location", "scale"};
    using boost_type = boost::math::logistic_distribution<double, Policy>;
    using sampler_type = LogisticSampler;
    using sample_t = double;
    static Outcome<void> validate(double, double scale) { return require_positive("scale", scale); }
};

struct Lognormal : Distribution {
    static constexpr const char* name = "lognormal";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"mean", "stddev"};
    using boost_type = boost::math::lognormal_distribution<double, Policy>;
    using sampler_type = std::lognormal_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double, double stddev) { return require_positive("stddev", stddev); }
};

struct NegativeBinomial : Distribution {
    static constexpr const char* name = "negative_binomial";
    static constexpr bool discrete = true;
    using params = std::tuple<int64_t, double>;
    static constexpr std::array<const char*, 2> param_names = {"successes", "prob"};
    using boost_type = boost::math::negative_binomial_distribution<double, DiscretePolicy>;
    using sampler_type = std::negative_binomial_distribution<int64_t>;
    using sample_t = int64_t;
    using quantile_t = int64_t;
    static Outcome<void> validate(int64_t successes, double prob) {
        STOCHASTIC_CHECK(require_positive("successes", successes));
        STOCHASTIC_CHECK(require_probability("prob", prob));
        if (prob == 0) return fail("prob must be > 0, got 0");
        return {};
    }
};

struct Normal : Distribution {
    static constexpr const char* name = "normal";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"mean", "stddev"};
    using boost_type = boost::math::normal_distribution<double, Policy>;
    using sampler_type = std::normal_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double, double stddev) { return require_positive("stddev", stddev); }
};

struct Pareto : Distribution {
    static constexpr const char* name = "pareto";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"scale", "shape"};
    using boost_type = boost::math::pareto_distribution<double, Policy>;
    using sampler_type = ParetoSampler;
    using sample_t = double;
    static Outcome<void> validate(double scale, double shape) {
        STOCHASTIC_CHECK(require_positive("scale", scale));
        return require_positive("shape", shape);
    }
};

struct Poisson : Distribution {
    static constexpr const char* name = "poisson";
    static constexpr bool discrete = true;
    using params = std::tuple<double>;
    static constexpr std::array<const char*, 1> param_names = {"rate"};
    using boost_type = boost::math::poisson_distribution<double, DiscretePolicy>;
    using sampler_type = std::poisson_distribution<int64_t>;
    using sample_t = int64_t;
    static Outcome<void> validate(double rate) { return require_positive("rate", rate); }
};

struct StudentsT : Distribution {
    static constexpr const char* name = "students_t";
    using params = std::tuple<double>;
    static constexpr std::array<const char*, 1> param_names = {"degrees_of_freedom"};
    using boost_type = boost::math::students_t_distribution<double, Policy>;
    using sampler_type = std::student_t_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double degrees_of_freedom) {
        return require_positive("degrees_of_freedom", degrees_of_freedom);
    }
};

struct Triangular : Distribution {
    static constexpr const char* name = "triangular";
    using params = std::tuple<double, double, double>;
    static constexpr std::array<const char*, 3> param_names = {"lower", "mode", "upper"};
    using boost_type = boost::math::triangular_distribution<double, Policy>;
    using sampler_type = InverseTransformSampler<boost_type>;
    using sample_t = double;
    static Outcome<void> validate(double lower, double mode, double upper) {
        STOCHASTIC_CHECK(require_finite("lower", lower));
        STOCHASTIC_CHECK(require_finite("mode", mode));
        STOCHASTIC_CHECK(require_finite("upper", upper));
        if (!(lower < upper && lower <= mode && mode <= upper)) {
            return fail("parameters must satisfy lower <= mode <= upper and lower < upper");
        }
        return {};
    }
};

struct UniformReal : Distribution {
    static constexpr const char* name = "uniform_real";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"min", "max"};
    using boost_type = boost::math::uniform_distribution<double, Policy>;
    using sampler_type = std::uniform_real_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double min, double max) { return require_ordered(min, max); }
};

struct Weibull : Distribution {
    static constexpr const char* name = "weibull";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"shape", "scale"};
    using boost_type = boost::math::weibull_distribution<double, Policy>;
    using sampler_type = std::weibull_distribution<double>;
    using sample_t = double;
    static Outcome<void> validate(double shape, double scale) {
        STOCHASTIC_CHECK(require_positive("shape", shape));
        return require_positive("scale", scale);
    }
};

}  // namespace stochastic
