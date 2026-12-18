// Translated from src/distribution_*.cpp, src/include/samplers.hpp and src/include/custom_random.hpp of the stochastic
// extension of DuckDB, https://github.com/query-farm/stochastic, Copyright 2025 Rusty Conover, MIT license in
// LICENSE-stochastic.
//
// The distributions: their parameters, how they are checked, the distribution of Boost.Math that computes them and the
// sampler that draws from them. The discrete uniform, Dirichlet and multinomial distributions are in functions.h.

#pragma once

#include <algorithm>
#include <array>
#include <boost/math/distributions/arcsine.hpp>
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
#include <boost/math/distributions/inverse_chi_squared.hpp>
#include <boost/math/distributions/inverse_gamma.hpp>
#include <boost/math/distributions/inverse_gaussian.hpp>
#include <boost/math/distributions/kolmogorov_smirnov.hpp>
#include <boost/math/distributions/laplace.hpp>
#include <boost/math/distributions/logistic.hpp>
#include <boost/math/distributions/lognormal.hpp>
#include <boost/math/distributions/negative_binomial.hpp>
#include <boost/math/distributions/non_central_beta.hpp>
#include <boost/math/distributions/non_central_chi_squared.hpp>
#include <boost/math/distributions/non_central_f.hpp>
#include <boost/math/distributions/non_central_t.hpp>
#include <boost/math/distributions/normal.hpp>
#include <boost/math/distributions/pareto.hpp>
#include <boost/math/distributions/poisson.hpp>
#include <boost/math/distributions/rayleigh.hpp>
#include <boost/math/distributions/skew_normal.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <boost/math/distributions/triangular.hpp>
#include <boost/math/distributions/uniform.hpp>
#include <boost/math/distributions/weibull.hpp>
#include <boost/math/tools/minima.hpp>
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

template <typename T> Outcome<void> require_at_most(const char* parameter, T value, T limit) {
    if (!(value <= limit)) {
        return fail(std::string(parameter) + " must be <= " + format_number(limit) + ", got " + format_number(value));
    }
    return {};
}

/// The largest noncentrality of the non-central chi-squared, F and beta distributions: Boost's series take too long or
/// do not converge beyond it.
constexpr double MAX_NONCENTRALITY = 1e8;

/// The root of an increasing function f with f(0) < 0, e.g. to invert a CDF: in [0, start], doubled until f is not
/// negative at its end, with TOMS 748.
template <class F> double increasing_root(F f, double start) {
    double low = 0;
    double high = start;
    double f_high = f(high);
    while (f_high < 0) {
        low = high;
        high *= 2;
        f_high = f(high);
    }
    if (f_high == 0) return high;
    std::uintmax_t iterations = 200;
    auto root = boost::math::tools::toms748_solve(f, low, high, f(low), f_high,
                                                  boost::math::tools::eps_tolerance<double>(52), iterations, Policy());
    return (root.first + root.second) / 2;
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

/// A chi-squared variate with possibly fractional degrees of freedom k: Gamma(k / 2, 2).
template <class Generator> double chi_squared_variate(Generator& generator, double degrees_of_freedom) {
    std::gamma_distribution<double> gamma(degrees_of_freedom / 2, 2);
    return gamma(generator);
}

/// A non-central chi-squared variate as a Poisson mixture of central ones: chi2(k + 2J), J ~ Poisson(lambda / 2).
template <class Generator>
double non_central_chi_squared_variate(Generator& generator, double degrees_of_freedom, double noncentrality) {
    if (noncentrality == 0) return chi_squared_variate(generator, degrees_of_freedom);
    std::poisson_distribution<int64_t> poisson(noncentrality / 2);
    return chi_squared_variate(generator, degrees_of_freedom + 2 * static_cast<double>(poisson(generator)));
}

class NonCentralChiSquaredSampler {
   public:
    using result_type = double;

    NonCentralChiSquaredSampler(double degrees_of_freedom, double noncentrality)
        : degrees_of_freedom_(degrees_of_freedom), noncentrality_(noncentrality) {}

    template <class Generator> double operator()(Generator& generator) {
        return non_central_chi_squared_variate(generator, degrees_of_freedom_, noncentrality_);
    }

   private:
    double degrees_of_freedom_;
    double noncentrality_;
};

/// (Z + delta) / sqrt(V / k) with Z ~ N(0, 1) and V ~ chi2(k).
class NonCentralTSampler {
   public:
    using result_type = double;

    NonCentralTSampler(double degrees_of_freedom, double noncentrality)
        : degrees_of_freedom_(degrees_of_freedom), noncentrality_(noncentrality) {}

    template <class Generator> double operator()(Generator& generator) {
        std::normal_distribution<double> normal(0.0, 1.0);
        const double z = normal(generator);
        return (z + noncentrality_) /
               std::sqrt(chi_squared_variate(generator, degrees_of_freedom_) / degrees_of_freedom_);
    }

   private:
    double degrees_of_freedom_;
    double noncentrality_;
};

/// (X / d1) / (Y / d2) with X ~ non-central chi2(d1, lambda) and Y ~ chi2(d2).
class NonCentralFSampler {
   public:
    using result_type = double;

    NonCentralFSampler(double d1, double d2, double noncentrality) : d1_(d1), d2_(d2), noncentrality_(noncentrality) {}

    template <class Generator> double operator()(Generator& generator) {
        const double x = non_central_chi_squared_variate(generator, d1_, noncentrality_);
        return (x / d1_) / (chi_squared_variate(generator, d2_) / d2_);
    }

   private:
    double d1_;
    double d2_;
    double noncentrality_;
};

/// X / (X + Y) with X ~ non-central chi2(2 alpha, lambda) and Y ~ chi2(2 beta): a gamma ratio with the shapes
/// alpha + J, J ~ Poisson(lambda / 2), and beta.
class NonCentralBetaSampler {
   public:
    using result_type = double;

    NonCentralBetaSampler(double alpha, double beta, double noncentrality)
        : alpha_(alpha), beta_(beta), noncentrality_(noncentrality) {}

    template <class Generator> double operator()(Generator& generator) {
        double shape = alpha_;
        if (noncentrality_ > 0) {
            std::poisson_distribution<int64_t> poisson(noncentrality_ / 2);
            shape += static_cast<double>(poisson(generator));
        }
        return gamma_ratio_variate(generator, shape, beta_);
    }

   private:
    double alpha_;
    double beta_;
    double noncentrality_;
};

/// Azzalini's method: with delta = shape / sqrt(1 + shape^2) and independent U0, V ~ N(0, 1),
/// U1 = delta U0 + sqrt(1 - delta^2) V, and the sample is location + scale * (U0 >= 0 ? U1 : -U1).
class SkewNormalSampler {
   public:
    using result_type = double;

    SkewNormalSampler(double location, double scale, double shape)
        : location_(location), scale_(scale), delta_(shape / std::sqrt(1 + shape * shape)) {}

    template <class Generator> double operator()(Generator& generator) {
        std::normal_distribution<double> normal(0.0, 1.0);
        const double u0 = normal(generator);
        const double v = normal(generator);
        const double u1 = delta_ * u0 + std::sqrt(1 - delta_ * delta_) * v;
        return location_ + scale_ * (u0 >= 0 ? u1 : -u1);
    }

   private:
    double location_;
    double scale_;
    double delta_;
};

/// The scaled inverse chi-squared distribution: degrees_of_freedom * scale / Y with Y ~ chi2(degrees_of_freedom).
class InverseChiSquaredSampler {
   public:
    using result_type = double;

    InverseChiSquaredSampler(double degrees_of_freedom, double scale)
        : degrees_of_freedom_(degrees_of_freedom), scale_(scale) {}

    template <class Generator> double operator()(Generator& generator) {
        return degrees_of_freedom_ * scale_ / chi_squared_variate(generator, degrees_of_freedom_);
    }

   private:
    double degrees_of_freedom_;
    double scale_;
};

class RayleighSampler {
   public:
    using result_type = double;

    explicit RayleighSampler(double scale) : scale_(scale) {}

    template <class Generator> double operator()(Generator& generator) {
        return scale_ * std::sqrt(-2 * std::log(open_uniform(generator)));
    }

   private:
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

    // The functions of Boost, which a distribution replaces where they are unreliable

    /// The arguments of the constructor of boost_type, after the parameters were checked.
    template <class Params> static Params distribution_params(const Params& params) { return params; }
    template <class D> static double density(const D& dist, double x) { return boost::math::pdf(dist, x); }
    template <class D> static double log_density(const D& dist, double x) { return boost::math::logpdf(dist, x); }
    /// Boost's logcdf gives the CDF instead of its logarithm at an infinite x for some distributions.
    template <class D> static double log_cdf(const D& dist, double x) {
        return std::isinf(x) ? std::log(boost::math::cdf(dist, x)) : boost::math::logcdf(dist, x);
    }
    template <class D> static double log_cdf_complement(const D& dist, double x) {
        return std::isinf(x) ? std::log(boost::math::cdf(boost::math::complement(dist, x)))
                             : boost::math::logcdf(boost::math::complement(dist, x));
    }
    template <class D> static double hazard(const D& dist, double x) { return boost::math::hazard(dist, x); }
    template <class D> static double quantile(const D& dist, double p) { return boost::math::quantile(dist, p); }
    template <class D> static double quantile_complement(const D& dist, double q) {
        return boost::math::quantile(boost::math::complement(dist, q));
    }
    template <class D> static double mode(const D& dist) { return boost::math::mode(dist); }
    template <class D> static double median(const D& dist) { return boost::math::median(dist); }
    template <class D> static double kurtosis(const D& dist) { return boost::math::kurtosis(dist); }
    template <class D> static double kurtosis_excess(const D& dist) { return boost::math::kurtosis_excess(dist); }
};

/// Boost.Math 1.93 gives the kurtosis as the excess kurtosis of some distributions: their kurtosis is 3 more.
struct KurtosisAsExcess {
    template <class D> static double kurtosis(const D& dist) { return boost::math::kurtosis_excess(dist); }
    template <class D> static double kurtosis_excess(const D& dist) { return boost::math::kurtosis_excess(dist) - 3; }
};

// The distributions. Both boost_type and sampler_type are constructed from the parameters in their order, after
// `validate`, which runs before every parameter is checked to be finite.

struct Arcsine : Distribution {
    static constexpr const char* name = "arcsine";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"min", "max"};
    using boost_type = boost::math::arcsine_distribution<double, Policy>;
    using sampler_type = InverseTransformSampler<boost_type>;
    using sample_t = double;
    static Outcome<void> validate(double min, double max) { return require_ordered(min, max); }
};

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
    using boost_type = boost::math::cauchy_distribution<double, UndefinedPolicy>;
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

struct Hypergeometric : Distribution, KurtosisAsExcess {
    using KurtosisAsExcess::kurtosis;
    using KurtosisAsExcess::kurtosis_excess;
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

struct InverseChiSquared : Distribution {
    static constexpr const char* name = "inverse_chi_squared";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"degrees_of_freedom", "scale"};
    using boost_type = boost::math::inverse_chi_squared_distribution<double, Policy>;
    using sampler_type = InverseChiSquaredSampler;
    using sample_t = double;
    static Outcome<void> validate(double degrees_of_freedom, double scale) {
        STOCHASTIC_CHECK(require_positive("degrees_of_freedom", degrees_of_freedom));
        return require_positive("scale", scale);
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
    /// p is in (0, 1), the probability below the quantile, or above it for the complement.
    static double invert(const boost_type& dist, double p, bool complement) {
        const bool upper = complement ? p < 0.5 : p > 0.5;
        // P(X > x) and P(X <= x) at the quantile; 1 - p is exact where it is used
        const double above = complement ? p : 1 - p;
        const double below = complement ? 1 - p : p;
        // Increasing in x, negative at x = 0
        auto f = [&](double x) {
            return upper ? above - boost::math::cdf(boost::math::complement(dist, x))
                         : boost::math::cdf(dist, x) - below;
        };
        return increasing_root(f, dist.mean());
    }
    static double quantile(const boost_type& dist, double p) { return invert(dist, p, false); }
    static double quantile_complement(const boost_type& dist, double q) { return invert(dist, q, true); }
    /// Boost.Math 1.93 subtracts 3 from the excess kurtosis instead of adding it.
    static double kurtosis(const boost_type& dist) { return boost::math::kurtosis_excess(dist) + 3; }
};

struct KolmogorovSmirnov : Distribution {
    static constexpr const char* name = "kolmogorov_smirnov";
    using params = std::tuple<double>;
    static constexpr std::array<const char*, 1> param_names = {"sample_size"};
    using boost_type = boost::math::kolmogorov_smirnov_distribution<double, Policy>;
    using sample_t = double;
    static Outcome<void> validate(double sample_size) { return require_positive("sample_size", sample_size); }

    /// Beyond x * sqrt(n) = 40 the density is below the smallest DOUBLE. Boost's series for it never ends once 8 x
    /// overflows, so the tail is handled here.
    static bool in_far_tail(const boost_type& dist, double x) {
        return std::isfinite(x) && x * std::sqrt(dist.number_of_observations()) > 40;
    }
    static double density(const boost_type& dist, double x) {
        return in_far_tail(dist, x) ? 0 : boost::math::pdf(dist, x);
    }
    static double log_density(const boost_type& dist, double x) { return std::log(density(dist, x)); }
    /// pdf / (1 - cdf); in the far tail both are dominated by the first terms of their series, whose ratio is 4 x n.
    static double hazard(const boost_type& dist, double x) {
        return in_far_tail(dist, x) ? 4 * x * dist.number_of_observations() : boost::math::hazard(dist, x);
    }
    /// Boost's Newton iteration does not converge for many arguments, so the CDF is inverted with TOMS 748. p is in
    /// (0, 1).
    static double invert(const boost_type& dist, double p, bool complement) {
        auto f = [&](double x) {
            return complement ? p - boost::math::cdf(boost::math::complement(dist, x)) : boost::math::cdf(dist, x) - p;
        };
        return increasing_root(f, 1 / std::sqrt(dist.number_of_observations()));
    }
    static double quantile(const boost_type& dist, double p) { return invert(dist, p, false); }
    static double quantile_complement(const boost_type& dist, double q) { return invert(dist, q, true); }
    static double median(const boost_type& dist) { return invert(dist, 0.5, false); }

    /// The quantile of a uniform value.
    class Sampler {
       public:
        using result_type = double;

        explicit Sampler(double sample_size) : dist_(sample_size) {}

        template <class Generator> double operator()(Generator& generator) {
            return invert(dist_, open_uniform(generator), false);
        }

       private:
        boost_type dist_;
    };
    using sampler_type = Sampler;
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

    /// log(1 / (1 + exp(-z))), computed stably: Boost's logcdf gives the CDF instead for a large |z|.
    static double log_standard_cdf(double z) { return z > 0 ? -std::log1p(std::exp(-z)) : z - std::log1p(std::exp(z)); }
    // Boost reports NaN as an invalid argument
    static double log_cdf(const boost_type& dist, double x) {
        return std::isnan(x) ? boost::math::logcdf(dist, x) : log_standard_cdf((x - dist.location()) / dist.scale());
    }
    static double log_cdf_complement(const boost_type& dist, double x) {
        return std::isnan(x) ? boost::math::logcdf(boost::math::complement(dist, x))
                             : log_standard_cdf((dist.location() - x) / dist.scale());
    }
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

struct NonCentralBeta : Distribution {
    static constexpr const char* name = "non_central_beta";
    using params = std::tuple<double, double, double>;
    static constexpr std::array<const char*, 3> param_names = {"alpha", "beta", "noncentrality"};
    using boost_type = boost::math::non_central_beta_distribution<double, UndefinedPolicy>;
    using sampler_type = NonCentralBetaSampler;
    using sample_t = double;
    static Outcome<void> validate(double alpha, double beta, double noncentrality) {
        STOCHASTIC_CHECK(require_positive("alpha", alpha));
        STOCHASTIC_CHECK(require_positive("beta", beta));
        STOCHASTIC_CHECK(require_non_negative("noncentrality", noncentrality));
        return require_at_most("noncentrality", noncentrality, MAX_NONCENTRALITY);
    }
};

struct NonCentralChiSquared : Distribution {
    static constexpr const char* name = "non_central_chi_squared";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"degrees_of_freedom", "noncentrality"};
    using boost_type = boost::math::non_central_chi_squared_distribution<double, Policy>;
    using sampler_type = NonCentralChiSquaredSampler;
    using sample_t = double;
    static Outcome<void> validate(double degrees_of_freedom, double noncentrality) {
        STOCHASTIC_CHECK(require_positive("degrees_of_freedom", degrees_of_freedom));
        STOCHASTIC_CHECK(require_non_negative("noncentrality", noncentrality));
        return require_at_most("noncentrality", noncentrality, MAX_NONCENTRALITY);
    }

    /// Boost's search for the mode stops early for a large noncentrality (about half the mode at 1e6). There the
    /// density is unimodal and around the mean, so it is maximized with Brent's method.
    static double mode(const boost_type& dist) {
        if (dist.non_centrality() < 1000) return boost::math::mode(dist);
        const double mean = boost::math::mean(dist);
        const double stddev = boost::math::standard_deviation(dist);
        auto negative_pdf = [&](double x) { return -boost::math::pdf(dist, x); };
        std::uintmax_t iterations = 200;
        return boost::math::tools::brent_find_minima(negative_pdf, std::max(0.0, mean - 10 * stddev),
                                                     mean + 10 * stddev, 52, iterations)
            .first;
    }
};

struct NonCentralF : Distribution, KurtosisAsExcess {
    using KurtosisAsExcess::kurtosis;
    using KurtosisAsExcess::kurtosis_excess;
    static constexpr const char* name = "non_central_f";
    using params = std::tuple<double, double, double>;
    static constexpr std::array<const char*, 3> param_names = {"d1", "d2", "noncentrality"};
    using boost_type = boost::math::non_central_f_distribution<double, Policy>;
    using sampler_type = NonCentralFSampler;
    using sample_t = double;
    static Outcome<void> validate(double d1, double d2, double noncentrality) {
        STOCHASTIC_CHECK(require_positive("d1", d1));
        STOCHASTIC_CHECK(require_positive("d2", d2));
        STOCHASTIC_CHECK(require_non_negative("noncentrality", noncentrality));
        return require_at_most("noncentrality", noncentrality, MAX_NONCENTRALITY);
    }

    /// Boost's complement of the CDF is wrong (negative) for the noncentrality 0. The smallest normal DOUBLE gives the
    /// central F distribution to rounding; a subnormal one makes Boost's series fail.
    static params distribution_params(const params& values) {
        auto adjusted = values;
        if (std::get<2>(adjusted) == 0) std::get<2>(adjusted) = std::numeric_limits<double>::min();
        return adjusted;
    }
};

struct NonCentralT : Distribution {
    static constexpr const char* name = "non_central_t";
    using params = std::tuple<double, double>;
    static constexpr std::array<const char*, 2> param_names = {"degrees_of_freedom", "noncentrality"};
    using boost_type = boost::math::non_central_t_distribution<double, Policy>;
    using sampler_type = NonCentralTSampler;
    using sample_t = double;
    static Outcome<void> validate(double degrees_of_freedom, double noncentrality) {
        STOCHASTIC_CHECK(require_positive("degrees_of_freedom", degrees_of_freedom));
        // Boost's series and searches take too long or do not converge beyond this
        STOCHASTIC_CHECK(require_finite("noncentrality", noncentrality));
        return require_at_most("absolute value of noncentrality", std::abs(noncentrality), 1000.0);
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

struct Rayleigh : Distribution {
    static constexpr const char* name = "rayleigh";
    using params = std::tuple<double>;
    static constexpr std::array<const char*, 1> param_names = {"scale"};
    using boost_type = boost::math::rayleigh_distribution<double, Policy>;
    using sampler_type = RayleighSampler;
    using sample_t = double;
    static Outcome<void> validate(double scale) { return require_positive("scale", scale); }
};

struct SkewNormal : Distribution {
    static constexpr const char* name = "skew_normal";
    using params = std::tuple<double, double, double>;
    static constexpr std::array<const char*, 3> param_names = {"location", "scale", "shape"};
    using boost_type = boost::math::skew_normal_distribution<double, Policy>;
    using sampler_type = SkewNormalSampler;
    using sample_t = double;
    static Outcome<void> validate(double, double scale, double) { return require_positive("scale", scale); }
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
