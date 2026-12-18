// Translated from src/include/stochastic_policy.hpp and src/include/utils.hpp of the stochastic extension of DuckDB,
// https://github.com/query-farm/stochastic, Copyright 2025 Rusty Conover, MIT license in LICENSE-stochastic.
//
// The errors of the distributions without exceptions. Boost.Math reports its errors to the handlers below, which keep
// the first one and return NaN; the functions check for it after every call of Boost. An instance computes one value at
// a time, so one place for the error is enough. BUILD.bazel makes these handlers the default of every policy (defines
// of :distributions), as the toolchain has no exceptions.

#pragma once

#include <boost/math/policies/error_handling.hpp>
#include <boost/math/policies/policy.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace stochastic {

/// A value, or the message of the error that fails the query.
template <typename T> using Outcome = std::expected<T, std::string>;

inline std::unexpected<std::string> fail(std::string message) { return std::unexpected(std::move(message)); }

/// A number in messages, as DuckDB prints it with 15 digits: 1.5, -1, inf, nan.
inline std::string format_number(double value) {
    if (std::isnan(value)) return "nan";
    char text[32];
    std::snprintf(text, sizeof(text), "%.15g", value);
    return text;
}

inline std::string format_number(int64_t value) { return std::to_string(value); }

/// Replaces wording of Boost that refers to its internals.
inline void rewrite_boost_phrases(std::string& text) {
    // Platforms spell NaN differently
    for (std::string_view spelling : {"-nan(ind)", "nan(ind)", "-nan"}) {
        for (auto at = text.find(spelling); at != std::string::npos; at = text.find(spelling, at)) {
            text.replace(at, spelling.size(), "nan");
        }
    }
    // Boost's root finders name themselves in this message
    const std::string_view no_root =
        "There appears to be no root to be found in boost::math::tools::newton_raphson_iterate, "
        "perhaps we have a local minima near current best guess of";
    if (auto at = text.find(no_root); at != std::string::npos) {
        text.replace(at, no_root.size(), "no solution was found; the closest value was");
    }
}

/// A message of Boost with its value in place of %1%, without the trailing " !".
inline std::string format_math_error(const char* message, double value) {
    std::string text = message ? message : "invalid argument";
    for (auto at = text.find("%1%"); at != std::string::npos; at = text.find("%1%", at)) {
        text.replace(at, 3, format_number(value));
    }
    rewrite_boost_phrases(text);
    while (!text.empty() && (text.back() == ' ' || text.back() == '!')) text.pop_back();
    return text;
}

/// An error that Boost reported, by the handler that it called.
struct MathError {
    enum class Kind { Domain, Pole, Evaluation, Rounding };
    Kind kind;
    std::string message;
};

namespace detail {

/// The first error that Boost reported since `take_math_error`.
inline std::optional<MathError>& math_error() {
    static std::optional<MathError> error;
    return error;
}

inline void report_math_error(MathError::Kind kind, const char* message, double value) {
    if (!math_error()) math_error() = MathError{kind, format_math_error(message, value)};
}

}  // namespace detail

/// The message of the error that Boost reported since the last call, and forgets it.
inline std::optional<std::string> take_math_error() {
    auto error = std::exchange(detail::math_error(), std::nullopt);
    if (!error) return std::nullopt;
    return std::move(error->message);
}

/// The result of a call of Boost, or the error that it reported.
template <typename F> auto boost_call(F&& call) -> Outcome<decltype(call())> {
    detail::math_error().reset();
    auto value = call();
    if (auto error = take_math_error()) return fail(std::move(*error));
    return value;
}

/// A property of a distribution that Boost computes, e.g. its mean: none where it is undefined for the parameters, like
/// the mean of the Cauchy distribution, for which Boost reports a domain error or returns NaN, or where Boost does not
/// implement it, like the skewness of the non-central beta distribution. Other errors are errors.
template <typename F> Outcome<std::optional<double>> undefined_as_null(F&& call) {
    detail::math_error().reset();
    const double value = call();
    if (auto error = std::exchange(detail::math_error(), std::nullopt)) {
        if (error->kind == MathError::Kind::Domain) return std::nullopt;
        if (error->kind == MathError::Kind::Evaluation &&
            error->message.find("not yet implemented") != std::string::npos) {
            return std::nullopt;
        }
        return fail(std::move(error->message));
    }
    if (std::isnan(value)) return std::nullopt;
    return value;
}

// The policies are classes of their own, not aliases of Boost's, so that the names of the functions of the
// distributions in the module stay short: the name section of the module has the name of every function.

namespace policies = boost::math::policies;

/// The policy of the continuous distributions: errors go to the handlers below, overflow returns +/-infinity (e.g. the
/// normal quantile at p = 1). Calculations stay in DOUBLE, as in DuckDB.
struct Policy
    : policies::policy<policies::domain_error<policies::user_error>, policies::pole_error<policies::user_error>,
                       policies::overflow_error<policies::ignore_error>,
                       policies::evaluation_error<policies::user_error>, policies::rounding_error<policies::user_error>,
                       policies::promote_double<false>> {};

/// That of distributions with a property that is undefined for any parameters, e.g. the mean of the Cauchy
/// distribution: Boost reports it as a domain error, instead of not compiling it.
struct UndefinedPolicy
    : policies::policy<policies::domain_error<policies::user_error>, policies::pole_error<policies::user_error>,
                       policies::overflow_error<policies::ignore_error>,
                       policies::evaluation_error<policies::user_error>, policies::rounding_error<policies::user_error>,
                       policies::promote_double<false>, policies::assert_undefined<false>> {};

/// That of the discrete distributions, whose quantiles are the smallest integer x with CDF(x) >= p.
struct DiscretePolicy
    : policies::policy<policies::domain_error<policies::user_error>, policies::pole_error<policies::user_error>,
                       policies::overflow_error<policies::ignore_error>,
                       policies::evaluation_error<policies::user_error>, policies::rounding_error<policies::user_error>,
                       policies::promote_double<false>, policies::discrete_quantile<policies::integer_round_up>> {};

}  // namespace stochastic

namespace boost::math::policies {

template <class T> T user_domain_error(const char*, const char* message, const T& value) {
    stochastic::detail::report_math_error(stochastic::MathError::Kind::Domain, message, static_cast<double>(value));
    return std::numeric_limits<T>::quiet_NaN();
}

template <class T> T user_pole_error(const char*, const char* message, const T& value) {
    stochastic::detail::report_math_error(stochastic::MathError::Kind::Pole, message, static_cast<double>(value));
    return std::numeric_limits<T>::quiet_NaN();
}

template <class T> T user_evaluation_error(const char*, const char* message, const T& value) {
    stochastic::detail::report_math_error(stochastic::MathError::Kind::Evaluation, message, static_cast<double>(value));
    return std::numeric_limits<T>::quiet_NaN();
}

template <class T, class TargetType>
TargetType user_rounding_error(const char*, const char* message, const T& value, const TargetType&) {
    stochastic::detail::report_math_error(stochastic::MathError::Kind::Rounding, message, static_cast<double>(value));
    return TargetType(0);
}

}  // namespace boost::math::policies
