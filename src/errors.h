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

namespace detail {

/// The first error that Boost reported since `take_math_error`.
inline std::optional<std::string>& math_error() {
    static std::optional<std::string> error;
    return error;
}

inline void report_math_error(const char* message, double value) {
    if (!math_error()) math_error() = format_math_error(message, value);
}

}  // namespace detail

/// The error that Boost reported since the last call, and forgets it.
inline std::optional<std::string> take_math_error() { return std::exchange(detail::math_error(), std::nullopt); }

/// The result of a call of Boost, or the error that it reported.
template <typename F> auto boost_call(F&& call) -> Outcome<decltype(call())> {
    detail::math_error().reset();
    auto value = call();
    if (auto error = take_math_error()) return fail(std::move(*error));
    return value;
}

/// The policy of the continuous distributions: errors go to the handlers below, overflow returns +/-infinity (e.g. the
/// normal quantile at p = 1). Calculations stay in DOUBLE, as in DuckDB.
using Policy = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::user_error>,
                                             boost::math::policies::pole_error<boost::math::policies::user_error>,
                                             boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
                                             boost::math::policies::evaluation_error<boost::math::policies::user_error>,
                                             boost::math::policies::rounding_error<boost::math::policies::user_error>,
                                             boost::math::policies::promote_double<false>>;

/// That of the discrete distributions, whose quantiles are the smallest integer x with CDF(x) >= p.
using DiscretePolicy =
    boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::user_error>,
                                  boost::math::policies::pole_error<boost::math::policies::user_error>,
                                  boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
                                  boost::math::policies::evaluation_error<boost::math::policies::user_error>,
                                  boost::math::policies::rounding_error<boost::math::policies::user_error>,
                                  boost::math::policies::promote_double<false>,
                                  boost::math::policies::discrete_quantile<boost::math::policies::integer_round_up>>;

}  // namespace stochastic

namespace boost::math::policies {

template <class T> T user_domain_error(const char*, const char* message, const T& value) {
    stochastic::detail::report_math_error(message, static_cast<double>(value));
    return std::numeric_limits<T>::quiet_NaN();
}

template <class T> T user_pole_error(const char*, const char* message, const T& value) {
    stochastic::detail::report_math_error(message, static_cast<double>(value));
    return std::numeric_limits<T>::quiet_NaN();
}

template <class T> T user_evaluation_error(const char*, const char* message, const T& value) {
    stochastic::detail::report_math_error(message, static_cast<double>(value));
    return std::numeric_limits<T>::quiet_NaN();
}

template <class T, class TargetType>
TargetType user_rounding_error(const char*, const char* message, const T& value, const TargetType&) {
    stochastic::detail::report_math_error(message, static_cast<double>(value));
    return TargetType(0);
}

}  // namespace boost::math::policies
