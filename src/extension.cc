// The extension: the functions of functions.h on Arrow batches, and their registrations under the names of DuckDB.

#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "dbdcx/functions.h"
#include "functions.h"

using namespace dbdcx;

namespace {

template <typename T> constexpr ArrowType arrow_type() {
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, int64_t> || std::is_same_v<T, bool>);
    if constexpr (std::is_same_v<T, double>) {
        return NANOARROW_TYPE_DOUBLE;
    } else if constexpr (std::is_same_v<T, int64_t>) {
        return NANOARROW_TYPE_INT64;
    } else {
        return NANOARROW_TYPE_BOOL;
    }
}

/// Whether a column of this type has the values of a parameter of type T. Hosts give the types of the manifest; a
/// DOUBLE also takes integers.
template <typename T> bool accepts(ArrowType type) {
    switch (type) {
        case NANOARROW_TYPE_INT8:
        case NANOARROW_TYPE_INT16:
        case NANOARROW_TYPE_INT32:
        case NANOARROW_TYPE_INT64:
            return true;
        case NANOARROW_TYPE_FLOAT:
        case NANOARROW_TYPE_DOUBLE:
            return std::is_same_v<T, double>;
        default:
            return false;
    }
}

template <typename T> std::optional<T> value(const ArrowArrayView* column, int64_t row) {
    if (ArrowArrayViewIsNull(column, row)) return std::nullopt;
    if constexpr (std::is_same_v<T, double>) {
        return ArrowArrayViewGetDoubleUnsafe(column, row);
    } else {
        return ArrowArrayViewGetIntUnsafe(column, row);
    }
}

/// Where an evaluator finds an argument: a column of its batches, or a constant of the call (functions contract,
/// Metadata).
struct Source {
    bool constant;
    int64_t index;
};

/// The rows that an evaluator computes before it asks whether the host wants its thread back.
constexpr int64_t ROWS_BETWEEN_YIELDS = 1024;

template <auto F> struct Scalar;

/// A function of functions.h: NULL for a row with a NULL argument, and the first error fails the call, as in DuckDB.
template <typename R, typename... A, stochastic::Outcome<R> (*F)(stochastic::Random&, A...)>
struct Scalar<F> : ScalarFunction {
    static constexpr size_t ARITY = sizeof...(A);

    static Future<Description> describe_call(const Metadata&, const HostContext&) {
        co_return co_await Description::scalar(arrow_type<R>());
    }

    static Future<Scalar> prepare_evaluator(const Metadata& metadata, const Buffer&, const HostContext&) {
        Scalar evaluator;
        evaluator.name_ = metadata.name();
        const auto* arguments = metadata.root()->arguments();
        if (!arguments || arguments->size() != ARITY) {
            co_return fail(evaluator.name_ + " takes " + std::to_string(ARITY) + " arguments");
        }
        bool constants = false;
        for (size_t position = 0; position < ARITY; position++) {
            const auto* argument =
                arguments->Get(static_cast<flatbuffers::uoffset_t>(position))->data_as_ScalarArgument();
            if (!argument) co_return fail(evaluator.what(position) + " is not a scalar");
            if (argument->source() == functions::ArgumentSource::Input) {
                evaluator.sources_[position] = {false, argument->field_index()};
            } else if (!argument->value_available()) {
                co_return fail(evaluator.what(position) + " has no value");
            } else {
                evaluator.sources_[position] = {true, argument->field()};
                constants = true;
            }
        }
        if (constants) {
            const auto* stream = metadata.root()->scalar_arguments();
            if (!stream) co_return fail(evaluator.name_ + " has no constants");
            evaluator.constants_ = co_await Array::from_stream(std::vector<uint8_t>(stream->begin(), stream->end()));
        }
        // Every evaluator draws its own random numbers, seeded from those of the host (WASI random_get)
        std::random_device device;
        evaluator.random_.seed((static_cast<uint64_t>(device()) << 32) | device());
        co_return evaluator;
    }

    Future<Array> evaluate(const Array& batch, Reporter& cx) {
        std::array<const ArrowArrayView*, ARITY> columns;
        auto found = [&]<size_t... I>(std::index_sequence<I...>) -> Result<void> {
            Result<void> ok;
            ((ok = ok ? column<A>(batch, I, columns[I]) : ok), ...);
            return ok;
        }(std::index_sequence_for<A...>{});
        co_await found;
        ArrayBuilder results(arrow_type<R>());
        for (int64_t row = 0; row < batch.length(); row++) {
            auto result = [&]<size_t... I>(std::index_sequence<I...>) -> std::optional<stochastic::Outcome<R>> {
                std::tuple<std::optional<A>...> values{value<A>(columns[I], sources_[I].constant ? 0 : row)...};
                if (!(std::get<I>(values) && ...)) return std::nullopt;
                return F(random_, *std::get<I>(values)...);
            }(std::index_sequence_for<A...>{});
            if (!result) {
                results.values().append_null();
            } else if (!*result) {
                co_return fail(std::move(result->error()));
            } else {
                results.values().append(**result);
            }
            if (row % ROWS_BETWEEN_YIELDS == ROWS_BETWEEN_YIELDS - 1 && cx.should_yield()) co_await cx.yield_now();
        }
        co_return co_await results.finish();
    }

   private:
    std::string what(size_t position) const { return "argument " + std::to_string(position + 1) + " of " + name_; }

    /// The column of the argument at this position, of a type that has its values.
    template <typename T> Result<void> column(const Array& batch, size_t position, const ArrowArrayView*& found) const {
        const auto [constant, index] = sources_[position];
        const Array& values = constant ? *constants_ : batch;
        if (index >= values.columns()) return fail(what(position) + " is missing");
        found = values.column(index);
        if (!accepts<T>(found->storage_type)) {
            return fail(what(position) + std::string(" must be ") +
                        (std::is_same_v<T, double> ? "a DOUBLE" : "a BIGINT"));
        }
        return {};
    }

    std::string name_;
    std::array<Source, ARITY> sources_;
    std::optional<Array> constants_;
    stochastic::Random random_;
};

}  // namespace

using namespace stochastic;

DBDCX_SCALAR("dist_bernoulli_pdf", Scalar<&Functions<Bernoulli>::pdf>)
DBDCX_SCALAR("dist_bernoulli_cdf", Scalar<&Functions<Bernoulli>::cdf>)
DBDCX_SCALAR("dist_bernoulli_quantile", Scalar<&Functions<Bernoulli>::quantile>)
DBDCX_SCALAR("dist_bernoulli_sample", Scalar<&Functions<Bernoulli>::sample>)
DBDCX_SCALAR("dist_beta_pdf", Scalar<&Functions<Beta>::pdf>)
DBDCX_SCALAR("dist_beta_cdf", Scalar<&Functions<Beta>::cdf>)
DBDCX_SCALAR("dist_beta_quantile", Scalar<&Functions<Beta>::quantile>)
DBDCX_SCALAR("dist_beta_sample", Scalar<&Functions<Beta>::sample>)
DBDCX_SCALAR("dist_binomial_pdf", Scalar<&Functions<Binomial>::pdf>)
DBDCX_SCALAR("dist_binomial_cdf", Scalar<&Functions<Binomial>::cdf>)
DBDCX_SCALAR("dist_binomial_quantile", Scalar<&Functions<Binomial>::quantile>)
DBDCX_SCALAR("dist_binomial_sample", Scalar<&Functions<Binomial>::sample>)
DBDCX_SCALAR("dist_cauchy_pdf", Scalar<&Functions<Cauchy>::pdf>)
DBDCX_SCALAR("dist_cauchy_cdf", Scalar<&Functions<Cauchy>::cdf>)
DBDCX_SCALAR("dist_cauchy_quantile", Scalar<&Functions<Cauchy>::quantile>)
DBDCX_SCALAR("dist_cauchy_sample", Scalar<&Functions<Cauchy>::sample>)
DBDCX_SCALAR("dist_chi_squared_pdf", Scalar<&Functions<ChiSquared>::pdf>)
DBDCX_SCALAR("dist_chi_squared_cdf", Scalar<&Functions<ChiSquared>::cdf>)
DBDCX_SCALAR("dist_chi_squared_quantile", Scalar<&Functions<ChiSquared>::quantile>)
DBDCX_SCALAR("dist_chi_squared_sample", Scalar<&Functions<ChiSquared>::sample>)
DBDCX_SCALAR("dist_exponential_pdf", Scalar<&Functions<Exponential>::pdf>)
DBDCX_SCALAR("dist_exponential_cdf", Scalar<&Functions<Exponential>::cdf>)
DBDCX_SCALAR("dist_exponential_quantile", Scalar<&Functions<Exponential>::quantile>)
DBDCX_SCALAR("dist_exponential_sample", Scalar<&Functions<Exponential>::sample>)
DBDCX_SCALAR("dist_extreme_value_pdf", Scalar<&Functions<ExtremeValue>::pdf>)
DBDCX_SCALAR("dist_extreme_value_cdf", Scalar<&Functions<ExtremeValue>::cdf>)
DBDCX_SCALAR("dist_extreme_value_quantile", Scalar<&Functions<ExtremeValue>::quantile>)
DBDCX_SCALAR("dist_extreme_value_sample", Scalar<&Functions<ExtremeValue>::sample>)
DBDCX_SCALAR("dist_fisher_f_pdf", Scalar<&Functions<FisherF>::pdf>)
DBDCX_SCALAR("dist_fisher_f_cdf", Scalar<&Functions<FisherF>::cdf>)
DBDCX_SCALAR("dist_fisher_f_quantile", Scalar<&Functions<FisherF>::quantile>)
DBDCX_SCALAR("dist_fisher_f_sample", Scalar<&Functions<FisherF>::sample>)
DBDCX_SCALAR("dist_gamma_pdf", Scalar<&Functions<Gamma>::pdf>)
DBDCX_SCALAR("dist_gamma_cdf", Scalar<&Functions<Gamma>::cdf>)
DBDCX_SCALAR("dist_gamma_quantile", Scalar<&Functions<Gamma>::quantile>)
DBDCX_SCALAR("dist_gamma_sample", Scalar<&Functions<Gamma>::sample>)
DBDCX_SCALAR("dist_geometric_pdf", Scalar<&Functions<Geometric>::pdf>)
DBDCX_SCALAR("dist_geometric_cdf", Scalar<&Functions<Geometric>::cdf>)
DBDCX_SCALAR("dist_geometric_quantile", Scalar<&Functions<Geometric>::quantile>)
DBDCX_SCALAR("dist_geometric_sample", Scalar<&Functions<Geometric>::sample>)
DBDCX_SCALAR("dist_hypergeometric_pdf", Scalar<&Functions<Hypergeometric>::pdf>)
DBDCX_SCALAR("dist_hypergeometric_cdf", Scalar<&Functions<Hypergeometric>::cdf>)
DBDCX_SCALAR("dist_hypergeometric_quantile", Scalar<&Functions<Hypergeometric>::quantile>)
DBDCX_SCALAR("dist_hypergeometric_sample", Scalar<&Functions<Hypergeometric>::sample>)
DBDCX_SCALAR("dist_inverse_gamma_pdf", Scalar<&Functions<InverseGamma>::pdf>)
DBDCX_SCALAR("dist_inverse_gamma_cdf", Scalar<&Functions<InverseGamma>::cdf>)
DBDCX_SCALAR("dist_inverse_gamma_quantile", Scalar<&Functions<InverseGamma>::quantile>)
DBDCX_SCALAR("dist_inverse_gamma_sample", Scalar<&Functions<InverseGamma>::sample>)
DBDCX_SCALAR("dist_inverse_gaussian_pdf", Scalar<&Functions<InverseGaussian>::pdf>)
DBDCX_SCALAR("dist_inverse_gaussian_cdf", Scalar<&Functions<InverseGaussian>::cdf>)
DBDCX_SCALAR("dist_inverse_gaussian_quantile", Scalar<&Functions<InverseGaussian>::quantile>)
DBDCX_SCALAR("dist_inverse_gaussian_sample", Scalar<&Functions<InverseGaussian>::sample>)
DBDCX_SCALAR("dist_laplace_pdf", Scalar<&Functions<Laplace>::pdf>)
DBDCX_SCALAR("dist_laplace_cdf", Scalar<&Functions<Laplace>::cdf>)
DBDCX_SCALAR("dist_laplace_quantile", Scalar<&Functions<Laplace>::quantile>)
DBDCX_SCALAR("dist_laplace_sample", Scalar<&Functions<Laplace>::sample>)
DBDCX_SCALAR("dist_logistic_pdf", Scalar<&Functions<Logistic>::pdf>)
DBDCX_SCALAR("dist_logistic_cdf", Scalar<&Functions<Logistic>::cdf>)
DBDCX_SCALAR("dist_logistic_quantile", Scalar<&Functions<Logistic>::quantile>)
DBDCX_SCALAR("dist_logistic_sample", Scalar<&Functions<Logistic>::sample>)
DBDCX_SCALAR("dist_lognormal_pdf", Scalar<&Functions<Lognormal>::pdf>)
DBDCX_SCALAR("dist_lognormal_cdf", Scalar<&Functions<Lognormal>::cdf>)
DBDCX_SCALAR("dist_lognormal_quantile", Scalar<&Functions<Lognormal>::quantile>)
DBDCX_SCALAR("dist_lognormal_sample", Scalar<&Functions<Lognormal>::sample>)
DBDCX_SCALAR("dist_negative_binomial_pdf", Scalar<&Functions<NegativeBinomial>::pdf>)
DBDCX_SCALAR("dist_negative_binomial_cdf", Scalar<&Functions<NegativeBinomial>::cdf>)
DBDCX_SCALAR("dist_negative_binomial_quantile", Scalar<&Functions<NegativeBinomial>::quantile>)
DBDCX_SCALAR("dist_negative_binomial_sample", Scalar<&Functions<NegativeBinomial>::sample>)
DBDCX_SCALAR("dist_normal_pdf", Scalar<&Functions<Normal>::pdf>)
DBDCX_SCALAR("dist_normal_cdf", Scalar<&Functions<Normal>::cdf>)
DBDCX_SCALAR("dist_normal_quantile", Scalar<&Functions<Normal>::quantile>)
DBDCX_SCALAR("dist_normal_sample", Scalar<&Functions<Normal>::sample>)
DBDCX_SCALAR("dist_pareto_pdf", Scalar<&Functions<Pareto>::pdf>)
DBDCX_SCALAR("dist_pareto_cdf", Scalar<&Functions<Pareto>::cdf>)
DBDCX_SCALAR("dist_pareto_quantile", Scalar<&Functions<Pareto>::quantile>)
DBDCX_SCALAR("dist_pareto_sample", Scalar<&Functions<Pareto>::sample>)
DBDCX_SCALAR("dist_poisson_pdf", Scalar<&Functions<Poisson>::pdf>)
DBDCX_SCALAR("dist_poisson_cdf", Scalar<&Functions<Poisson>::cdf>)
DBDCX_SCALAR("dist_poisson_quantile", Scalar<&Functions<Poisson>::quantile>)
DBDCX_SCALAR("dist_poisson_sample", Scalar<&Functions<Poisson>::sample>)
DBDCX_SCALAR("dist_students_t_pdf", Scalar<&Functions<StudentsT>::pdf>)
DBDCX_SCALAR("dist_students_t_cdf", Scalar<&Functions<StudentsT>::cdf>)
DBDCX_SCALAR("dist_students_t_quantile", Scalar<&Functions<StudentsT>::quantile>)
DBDCX_SCALAR("dist_students_t_sample", Scalar<&Functions<StudentsT>::sample>)
DBDCX_SCALAR("dist_triangular_pdf", Scalar<&Functions<Triangular>::pdf>)
DBDCX_SCALAR("dist_triangular_cdf", Scalar<&Functions<Triangular>::cdf>)
DBDCX_SCALAR("dist_triangular_quantile", Scalar<&Functions<Triangular>::quantile>)
DBDCX_SCALAR("dist_triangular_sample", Scalar<&Functions<Triangular>::sample>)
DBDCX_SCALAR("dist_uniform_int_pdf", Scalar<&UniformInt::pdf>)
DBDCX_SCALAR("dist_uniform_int_cdf", Scalar<&UniformInt::cdf>)
DBDCX_SCALAR("dist_uniform_int_quantile", Scalar<&UniformInt::quantile>)
DBDCX_SCALAR("dist_uniform_int_sample", Scalar<&UniformInt::sample>)
DBDCX_SCALAR("dist_uniform_real_pdf", Scalar<&Functions<UniformReal>::pdf>)
DBDCX_SCALAR("dist_uniform_real_cdf", Scalar<&Functions<UniformReal>::cdf>)
DBDCX_SCALAR("dist_uniform_real_quantile", Scalar<&Functions<UniformReal>::quantile>)
DBDCX_SCALAR("dist_uniform_real_sample", Scalar<&Functions<UniformReal>::sample>)
DBDCX_SCALAR("dist_weibull_pdf", Scalar<&Functions<Weibull>::pdf>)
DBDCX_SCALAR("dist_weibull_cdf", Scalar<&Functions<Weibull>::cdf>)
DBDCX_SCALAR("dist_weibull_quantile", Scalar<&Functions<Weibull>::quantile>)
DBDCX_SCALAR("dist_weibull_sample", Scalar<&Functions<Weibull>::sample>)
