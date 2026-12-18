// The distributions natively: the errors without exceptions, the checks of parameters, the quantiles of discrete
// distributions, the properties and the lists. The values are tested on the extension, by driver_test.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "src/functions.h"

using namespace stochastic;

#define CHECK(condition)                                                     \
    if (!(condition)) {                                                      \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
        std::abort();                                                        \
    }

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();
const double INF = std::numeric_limits<double>::infinity();

Random random_numbers;

/// The message of a failed outcome.
template <typename T> std::string error(const Outcome<T>& outcome) {
    CHECK(!outcome);
    return outcome.error();
}

void numbers_are_formatted_as_in_duckdb() {
    CHECK(format_number(1.5) == "1.5");
    CHECK(format_number(-1.0) == "-1");
    CHECK(format_number(1e20) == "1e+20");
    CHECK(format_number(0.1) == "0.1");
    CHECK(format_number(INF) == "inf");
    CHECK(format_number(-INF) == "-inf");
    CHECK(format_number(NaN) == "nan");
    CHECK(format_number(-NaN) == "nan");
    CHECK(format_number(int64_t{-7}) == "-7");
    CHECK(format_math_error("Probability argument is %1%, but must be >= 0 and <= 1 !", 1.5) ==
          "Probability argument is 1.5, but must be >= 0 and <= 1");
}

void boost_reports_its_errors_without_exceptions() {
    boost::math::normal_distribution<double, Policy> normal(0, 1);
    auto quantile = boost_call([&] { return boost::math::quantile(normal, 2.0); });
    CHECK(error(quantile) == "Probability argument is 2, but must be >= 0 and <= 1");
    // The error is gone after it was taken
    auto cdf = boost_call([&] { return boost::math::cdf(normal, 0.0); });
    CHECK(cdf && *cdf == 0.5);
    // The first error counts
    detail::math_error().reset();
    (void)boost::math::quantile(normal, -1.0);
    (void)boost::math::quantile(normal, 3.0);
    CHECK(take_math_error() == "Probability argument is -1, but must be >= 0 and <= 1");
    CHECK(!take_math_error());
    // Also with the default policy, which Boost uses within
    (void)boost::math::gamma_p(-1.0, 1.0);
    auto message = take_math_error();
    CHECK(message && message->find("-1") != std::string::npos);
}

void parameters_are_checked_in_the_order_of_duckdb() {
    using Normal = Functions<stochastic::Normal>;
    CHECK(error(Normal::pdf(random_numbers, 0, -1, 0.5)) == "normal: stddev must be > 0, got -1");
    CHECK(error(Normal::pdf(random_numbers, 0, NaN, 0.5)) == "normal: stddev must be finite, got nan");
    // validate comes first, then every parameter must be finite
    CHECK(error(Normal::pdf(random_numbers, NaN, -1, 0.5)) == "normal: stddev must be > 0, got -1");
    CHECK(error(Normal::cdf(random_numbers, INF, 1, 0)) == "normal: mean must be finite, got inf");
    CHECK(error(Functions<UniformReal>::sample(random_numbers, 1, 0)) ==
          "uniform_real: min must be < max, got min=1 max=0");
    CHECK(error(Functions<Binomial>::pdf(random_numbers, -1, 0.5, 0)) == "binomial: trials must be > 0, got -1");
    CHECK(error(Functions<Hypergeometric>::cdf(random_numbers, 10, 5, int64_t{1} << 33, 1)) ==
          "hypergeometric: population must be <= 4294967295, got 8589934592");
    CHECK(error(Functions<Geometric>::sample(random_numbers, 0)) == "geometric: prob must be > 0, got 0");
    CHECK(error(Functions<Triangular>::quantile(random_numbers, 0, 2, 1, 0.5)) ==
          "triangular: parameters must satisfy lower <= mode <= upper and lower < upper");
    CHECK(error(UniformInt::pdf(random_numbers, 1.5, 6, 3)) ==
          "uniform_int: bounds must be finite BIGINT integers with min <= max");
}

void densities_and_cdfs_take_their_limits_outside_the_support() {
    using Beta = Functions<stochastic::Beta>;
    CHECK(*Beta::pdf(random_numbers, 2, 5, 1.5) == 0);
    CHECK(*Beta::cdf(random_numbers, 2, 5, 1.5) == 1);
    CHECK(*Beta::cdf(random_numbers, 2, 5, -0.5) == 0);
    CHECK(*Functions<Normal>::pdf(random_numbers, 0, 1, INF) == 0);
    CHECK(*Functions<Normal>::cdf(random_numbers, 0, 1, -INF) == 0);
    // A discrete distribution has no mass between its integers, and its CDF is a step function
    using Poisson = Functions<stochastic::Poisson>;
    CHECK(*Poisson::pdf(random_numbers, 5, 2.5) == 0);
    CHECK(*Poisson::cdf(random_numbers, 5, 2.5) == *Poisson::cdf(random_numbers, 5, 2));
    // NaN is Boost's to reject
    CHECK(error(Functions<Normal>::cdf(random_numbers, 0, 1, NaN)).starts_with("normal: "));
}

void quantiles_check_p_and_have_the_ends_of_the_support() {
    using Normal = Functions<stochastic::Normal>;
    CHECK(error(Normal::quantile(random_numbers, 0, 1, 1.5)) ==
          "normal: Probability argument is 1.5, but must be >= 0 and <= 1");
    CHECK(error(Normal::quantile(random_numbers, 0, 1, NaN)) ==
          "normal: Probability argument is nan, but must be >= 0 and <= 1");
    CHECK(*Normal::quantile(random_numbers, 0, 1, 0) == -INF);
    CHECK(*Normal::quantile(random_numbers, 0, 1, 1) == INF);
    CHECK(*Functions<Exponential>::quantile(random_numbers, 1, 0) == 0);
    // Inverted with TOMS 748 instead of Boost's Newton iteration (inverse_gaussian.test of DuckDB)
    const double inverse_gaussian = *Functions<InverseGaussian>::quantile(random_numbers, 1, 2, 0.95);
    CHECK(std::abs(inverse_gaussian - 2.3773929962780707) < 1e-12 * 2.3773929962780707);
    CHECK(*Functions<Poisson>::quantile(random_numbers, 5, 1) == INF);
    CHECK(error(Functions<NegativeBinomial>::quantile(random_numbers, 10, 0.5, 1)) ==
          "negative_binomial: quantile is inf and cannot be returned as BIGINT");
    CHECK(
        error(Functions<NegativeBinomial>::quantile(random_numbers, std::numeric_limits<int64_t>::max(), 1e-10, 0.5)) ==
        "negative_binomial: the quantile is above 2^53, where DOUBLE cannot represent every integer");
}

void discrete_quantiles_are_the_smallest_x_with_cdf_x_at_least_p() {
    // edge_cases.test of DuckDB
    using Poisson = Functions<stochastic::Poisson>;
    for (int thousandths = 1; thousandths < 1000; thousandths++) {
        const double p = thousandths / 1000.0;
        const double q = *Poisson::quantile(random_numbers, 4.5, p);
        CHECK(*Poisson::cdf(random_numbers, 4.5, q) >= p);
        CHECK(q == 0 || *Poisson::cdf(random_numbers, 4.5, q - 1) < p);
    }
    CHECK(*Poisson::quantile(random_numbers, 4.5, 0) == 0);
    CHECK(*Functions<Binomial>::quantile(random_numbers, 10, 0.5, 1) == 10);
    CHECK(*Functions<Binomial>::quantile(random_numbers, 1000000, 0.5, 0.5) == 500000);
}

void the_discrete_uniform_quantile_is_exact() {
    CHECK(*UniformInt::quantile(random_numbers, 1, 6, 1.0 / 6) == 1);
    CHECK(*UniformInt::quantile(random_numbers, 1, 6, 0.166666667) == 2);
    CHECK(*UniformInt::quantile(random_numbers, 1, 10, 0.1) == 2);
    CHECK(*UniformInt::quantile(random_numbers, -9223372036854775808.0, 9223372036854774784.0, 0.5) == -512);
    CHECK(*UniformInt::quantile(random_numbers, -6, -1, 5e-324) == -6);
    CHECK(error(UniformInt::quantile(random_numbers, 1, 6, 1.1)) ==
          "uniform_int: probability must be finite and between 0 and 1");
    CHECK(*UniformInt::cdf(random_numbers, 1, 6, 3) == 0.5);
    CHECK(*UniformInt::pdf(random_numbers, 7, 7, 7) == 1);
}

void samples_are_in_range_or_refused() {
    for (int i = 0; i < 1000; i++) {
        const int64_t value = *UniformInt::sample(random_numbers, 1, 6);
        CHECK(value >= 1 && value <= 6);
        const double beta = *Functions<Beta>::sample(random_numbers, 1e-300, 1e-300);
        CHECK(beta == 0 || beta == 1);
    }
    CHECK(error(Functions<Poisson>::sample(random_numbers, 1e300)) ==
          "poisson: parameters are too extreme to sample, samples could exceed 2^53");
    CHECK(*Functions<Poisson>::sample(random_numbers, 1e12) > 0);
    CHECK(*UniformInt::sample(random_numbers, 7, 7) == 7);
}

void undefined_properties_are_null_and_others_errors() {
    // Boost reports these as domain errors, and the skewness of the non-central beta distribution as not implemented
    CHECK(*Functions<Cauchy>::mean(random_numbers, 0, 1) == std::nullopt);
    CHECK(*Functions<StudentsT>::variance(random_numbers, 1.5) == std::nullopt);
    CHECK(*Functions<Arcsine>::mode(random_numbers, 0, 1) == std::nullopt);
    CHECK(*Functions<NonCentralBeta>::skewness(random_numbers, 2, 3, 1) == std::nullopt);
    CHECK(**Functions<StudentsT>::variance(random_numbers, 5) == 5.0 / 3);
    CHECK(error(Functions<Gamma>::mean(random_numbers, NaN, 1)) == "gamma: shape must be finite, got nan");
    // Every distribution has a median: an error of Boost is no NULL (edge_cases.test of DuckDB)
    CHECK(error(Functions<InverseGaussian>::median(random_numbers, 5e-324, 1e300)) ==
          "inverse_gaussian: Random variate x is nan, but must be finite");
    CHECK(**Functions<Cauchy>::median(random_numbers, 1, 2) == 1);
}

void the_kurtosis_is_the_excess_kurtosis_plus_3() {
    // Boost.Math 1.93 errs by 3 for these three distributions
    CHECK(std::abs(**Functions<InverseGaussian>::kurtosis(random_numbers, 1, 2) - 10.5) < 1e-14);
    CHECK(std::abs(**Functions<InverseGaussian>::kurtosis_excess(random_numbers, 1, 2) - 7.5) < 1e-14);
    CHECK(std::abs(**Functions<Hypergeometric>::kurtosis_excess(random_numbers, 30, 20, 60) + 0.05) < 1e-14);
    CHECK(std::abs(**Functions<Hypergeometric>::kurtosis(random_numbers, 30, 20, 60) - 2.95) < 1e-14);
    // The central F distribution in the limit
    const double central = **Functions<FisherF>::kurtosis_excess(random_numbers, 5, 10);
    const double non_central = **Functions<NonCentralF>::kurtosis_excess(random_numbers, 5, 10, 0);
    CHECK(std::abs(non_central - central) < 1e-12 * central);
}

void list_parameters_are_checked_as_in_duckdb() {
    const List<double> alpha = {2.0, 3.0, 5.0};
    CHECK(std::abs(*Dirichlet::pdf(random_numbers, alpha, {0.2, 0.3, 0.5}) - 8.505) < 1e-12 * 8.505);
    CHECK(error(Dirichlet::pdf(random_numbers, alpha, {0.5, 0.5})) ==
          "dirichlet: x must have the same length as alpha (3), got 2");
    CHECK(error(Dirichlet::mean(random_numbers, {1.0, std::nullopt})) ==
          "dirichlet: alpha must not contain NULL elements");
    CHECK(error(Dirichlet::mean(random_numbers, {1.0, INF})) == "dirichlet: alpha must be finite, got inf");
    CHECK(error(Dirichlet::sample(random_numbers, {1.0})) == "dirichlet: alpha must have at least 2 elements, got 1");
    CHECK(error(Multinomial::sample(random_numbers, -1, {0.5, 0.5})) == "multinomial: trials must be >= 0, got -1");
    CHECK(error(Multinomial::mean(random_numbers, 10, {0.2, 0.3})) == "multinomial: probs must sum to 1, got 0.5");
    CHECK(error(Multinomial::pmf(random_numbers, 10, {0.5, 0.5}, {5, std::nullopt})) ==
          "multinomial: x must not contain NULL elements");
    CHECK(*Multinomial::pmf(random_numbers, 10, {0.5, 0.5}, {5, 4}) == 0);
    const auto counts = *Multinomial::sample(random_numbers, 5, {0.0, 1.0, 0.0});
    CHECK(counts == std::vector<int64_t>({0, 5, 0}));
}

void samples_are_lists_of_n() {
    CHECK(Functions<Normal>::samples(random_numbers, 0, 1, 3)->size() == 3);
    CHECK(Functions<Poisson>::samples(random_numbers, 4.5, 0)->empty());
    CHECK(error(Functions<Normal>::samples(random_numbers, 0, 1, -1)) ==
          "normal: n must be between 0 and 10000000, got -1");
    CHECK(error(UniformInt::samples(random_numbers, 1, 6, 10000001)) ==
          "uniform_int: n must be between 0 and 10000000, got 10000001");
}

}  // namespace

int main() {
    numbers_are_formatted_as_in_duckdb();
    boost_reports_its_errors_without_exceptions();
    parameters_are_checked_in_the_order_of_duckdb();
    densities_and_cdfs_take_their_limits_outside_the_support();
    quantiles_check_p_and_have_the_ends_of_the_support();
    discrete_quantiles_are_the_smallest_x_with_cdf_x_at_least_p();
    the_discrete_uniform_quantile_is_exact();
    samples_are_in_range_or_refused();
    undefined_properties_are_null_and_others_errors();
    the_kurtosis_is_the_excess_kurtosis_plus_3();
    list_parameters_are_checked_as_in_duckdb();
    samples_are_lists_of_n();
    std::printf("passed\n");
}
