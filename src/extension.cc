// The extension: the functions of functions.h on Arrow batches, and their registrations under the names of DuckDB.
//
// One scalar function type evaluates all of them: it finds the function of a call by the name in its metadata, so the
// coroutines of the SDK are there once. Each function adds a kernel, which computes a range of rows.

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "dbdcx/functions.h"
#include "functions.h"

using namespace dbdcx;

namespace {

/// The types of arguments and results: those of the manifest, `double`, `bigint`, `bool` and arrays of them.
enum class Type : uint8_t { Double, BigInt, Bool, DoubleList, BigIntList, BoolList };

template <typename T> constexpr Type type_of() {
    using V = std::remove_cvref_t<T>;
    if constexpr (std::is_same_v<V, double> || std::is_same_v<V, std::optional<double>>) {
        return Type::Double;
    } else if constexpr (std::is_same_v<V, int64_t>) {
        return Type::BigInt;
    } else if constexpr (std::is_same_v<V, bool>) {
        return Type::Bool;
    } else if constexpr (std::is_same_v<V, stochastic::Interval<double>> || std::is_same_v<V, std::vector<double>> ||
                         std::is_same_v<V, stochastic::List<double>>) {
        return Type::DoubleList;
    } else if constexpr (std::is_same_v<V, stochastic::Interval<int64_t>> || std::is_same_v<V, std::vector<int64_t>> ||
                         std::is_same_v<V, stochastic::List<int64_t>>) {
        return Type::BigIntList;
    } else {
        static_assert(std::is_same_v<V, std::vector<bool>>);
        return Type::BoolList;
    }
}

bool is_list(Type type) { return type == Type::DoubleList || type == Type::BigIntList || type == Type::BoolList; }

/// The Arrow type of the values of a type, or of the elements of a list.
ArrowType element_type(Type type) {
    switch (type) {
        case Type::Double:
        case Type::DoubleList:
            return NANOARROW_TYPE_DOUBLE;
        case Type::BigInt:
        case Type::BigIntList:
            return NANOARROW_TYPE_INT64;
        case Type::Bool:
        case Type::BoolList:
            return NANOARROW_TYPE_BOOL;
    }
    return NANOARROW_TYPE_NA;
}

const char* sql_name(Type type) {
    switch (type) {
        case Type::Double:
            return "a DOUBLE";
        case Type::BigInt:
            return "a BIGINT";
        case Type::Bool:
            return "a BOOLEAN";
        case Type::DoubleList:
            return "a DOUBLE[]";
        case Type::BigIntList:
            return "a BIGINT[]";
        case Type::BoolList:
            return "a BOOLEAN[]";
    }
    return "";
}

/// Makes a field of this type; a list has the field `element`, as in the manifest.
ArrowErrorCode set_type(ArrowSchema* schema, Type type) {
    if (!is_list(type)) return ArrowSchemaSetType(schema, element_type(type));
    NANOARROW_RETURN_NOT_OK(ArrowSchemaSetType(schema, NANOARROW_TYPE_LIST));
    NANOARROW_RETURN_NOT_OK(ArrowSchemaSetType(schema->children[0], element_type(type)));
    return ArrowSchemaSetName(schema->children[0], "element");
}

/// Where an evaluator finds the arguments of its rows, the columns of its batch or the constants of the call (functions
/// contract, Metadata), and its random numbers.
struct Rows {
    static constexpr size_t MAX_ARITY = 4;
    std::array<const ArrowArrayView*, MAX_ARITY> columns{};
    std::array<bool, MAX_ARITY> constant{};
    stochastic::Random random;
};

template <typename T> std::optional<T> read(const ArrowArrayView* column, int64_t row) {
    if (ArrowArrayViewIsNull(column, row)) return std::nullopt;
    if constexpr (std::is_same_v<T, double>) {
        return ArrowArrayViewGetDoubleUnsafe(column, row);
    } else if constexpr (std::is_same_v<T, int64_t>) {
        return ArrowArrayViewGetIntUnsafe(column, row);
    } else {
        using Element = typename T::value_type::value_type;
        const int64_t end = ArrowArrayViewListChildOffset(column, row + 1);
        T list;
        for (int64_t at = ArrowArrayViewListChildOffset(column, row); at < end; at++) {
            list.push_back(read<Element>(column->children[0], at));
        }
        return list;
    }
}

template <typename T> void append(ArrayBuilder::Appender& results, const T& value) {
    if constexpr (requires { value.begin(); }) {
        ArrowArray* elements = results.array()->children[0];
        for (auto element : value) {
            if constexpr (std::is_same_v<decltype(+element), double>) {
                results.check(ArrowArrayAppendDouble(elements, element));
            } else {
                results.check(ArrowArrayAppendInt(elements, element));
            }
        }
        results.check(ArrowArrayFinishElement(results.array()));
    } else {
        results.append(value);
    }
}

/// Computes the rows from `begin` to `end` of a batch: NULL for a row with a NULL argument, and the first error fails
/// the call, as in DuckDB.
using Kernel = stochastic::Outcome<void> (*)(Rows& rows, int64_t begin, int64_t end, ArrayBuilder::Appender& results);

/// The types of a function of functions.h, and its kernel.
struct Signature {
    std::vector<Type> arguments;
    Type result;
    Kernel kernel;
};

template <auto F> struct Function;

template <typename R, typename... A, stochastic::Outcome<R> (*F)(stochastic::Random&, A...)> struct Function<F> {
    static_assert(sizeof...(A) <= Rows::MAX_ARITY);

    static stochastic::Outcome<void> kernel(Rows& rows, int64_t begin, int64_t end, ArrayBuilder::Appender& results) {
        for (int64_t row = begin; row < end; row++) {
            auto result = [&]<size_t... I>(std::index_sequence<I...>) -> std::optional<stochastic::Outcome<R>> {
                std::tuple<std::optional<std::remove_cvref_t<A>>...> values{
                    read<std::remove_cvref_t<A>>(rows.columns[I], rows.constant[I] ? 0 : row)...};
                if (!(std::get<I>(values) && ...)) return std::nullopt;
                return F(rows.random, *std::get<I>(values)...);
            }(std::index_sequence_for<A...>{});
            if (!result) {
                results.append_null();
            } else if (!*result) {
                return stochastic::fail(std::move(result->error()));
            } else {
                append(results, **result);
            }
        }
        return {};
    }

    static Signature signature() { return {{type_of<A>()...}, type_of<R>(), kernel}; }
};

/// A function by its name.
struct Entry {
    std::string_view name;
    Signature (*signature)();
};

namespace entries {
using namespace stochastic;

constexpr Entry ALL[] = {
#define STOCHASTIC_SCALAR(name, function) {name, Function<&function>::signature},
#include "registrations.inc"
#undef STOCHASTIC_SCALAR
};

}  // namespace entries

std::optional<Signature> find(std::string_view name) {
    const auto* entry = std::find_if(std::begin(entries::ALL), std::end(entries::ALL),
                                     [&](const Entry& entry) { return entry.name == name; });
    if (entry == std::end(entries::ALL)) return std::nullopt;
    return entry->signature();
}

/// The rows that an evaluator computes before it asks whether the host wants its thread back.
constexpr int64_t ROWS_BETWEEN_YIELDS = 1024;

/// Every function of the extension.
struct Stochastic {
    static Future<Description> describe_call(const Metadata& metadata, const HostContext&) {
        const std::string name(metadata.name());
        auto signature = find(name);
        if (!signature) co_return fail("there is no function " + name);
        nanoarrow::UniqueSchema schema;
        ArrowSchemaInit(schema.get());
        if (ArrowSchemaSetTypeStruct(schema.get(), 1) || set_type(schema->children[0], signature->result) ||
            ArrowSchemaSetName(schema->children[0], detail::RESULT)) {
            co_return fail("cannot describe the result of " + name);
        }
        co_return co_await Description::from_schema(schema.get());
    }

    static Future<void> run(const Metadata& metadata, ScalarRunContext& cx) {
        co_await cx.yield_work(ScalarWork::from_worker<run_batches>().constant_state(metadata.bytes()));
    }

    static Future<Buffer> run_batches(const Buffer& state, ScalarWorker& worker) {
        auto metadata = co_await Metadata::parse(state);
        Stochastic evaluator;
        evaluator.name_ = metadata.name();
        auto signature = find(evaluator.name_);
        if (!signature) co_return fail("there is no function " + evaluator.name_);
        evaluator.signature_ = std::move(*signature);
        const size_t arity = evaluator.signature_.arguments.size();
        const auto* arguments = metadata.root()->arguments();
        if (!arguments || arguments->size() != arity) {
            co_return fail(evaluator.name_ + " takes " + std::to_string(arity) + " arguments");
        }
        bool constants = false;
        for (size_t position = 0; position < arity; position++) {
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
            evaluator.rows_.constant[position] = evaluator.sources_[position].constant;
        }
        if (constants) {
            const auto* stream = metadata.root()->scalar_arguments();
            if (!stream) co_return fail(evaluator.name_ + " has no constants");
            evaluator.constants_ = co_await Array::from_stream(std::vector<uint8_t>(stream->begin(), stream->end()));
        }
        // Every evaluator draws its own random numbers, seeded from those of the host (WASI random_get)
        std::random_device device;
        evaluator.rows_.random.seed((static_cast<uint64_t>(device()) << 32) | device());
        co_await worker.map_batches([&](const Array& batch, Reporter& cx) { return evaluator.evaluate(batch, cx); });
        co_return Buffer();
    }

    Future<Array> evaluate(const Array& batch, Reporter& cx) {
        for (size_t position = 0; position < signature_.arguments.size(); position++) {
            co_await column(batch, position);
        }
        nanoarrow::UniqueSchema schema;
        ArrowSchemaInit(schema.get());
        if (set_type(schema.get(), signature_.result)) co_return fail("cannot make the result of " + name_);
        ArrayBuilder results(std::move(schema));
        auto values = results.values();
        for (int64_t begin = 0; begin < batch.length(); begin += ROWS_BETWEEN_YIELDS) {
            const int64_t end = std::min(batch.length(), begin + ROWS_BETWEEN_YIELDS);
            auto computed = signature_.kernel(rows_, begin, end, values);
            if (!computed) co_return fail(std::move(computed.error()));
            if (end < batch.length() && cx.should_yield()) co_await cx.yield_now();
        }
        co_return co_await results.finish();
    }

   private:
    /// Where an argument is: a column of the batches, or a constant of the call.
    struct Source {
        bool constant;
        int64_t index;
    };

    std::string what(size_t position) const { return "argument " + std::to_string(position + 1) + " of " + name_; }

    /// Finds the column of the argument at this position, in the type of its parameter, which hosts give.
    Result<void> column(const Array& batch, size_t position) {
        const auto [constant, index] = sources_[position];
        const Array& values = constant ? *constants_ : batch;
        if (index >= values.columns()) return fail(what(position) + " is missing");
        const ArrowArrayView* found = values.column(index);
        const Type type = signature_.arguments[position];
        const bool matches = is_list(type) ? found->storage_type == NANOARROW_TYPE_LIST &&
                                                 found->children[0]->storage_type == element_type(type)
                                           : found->storage_type == element_type(type);
        if (!matches) return fail(what(position) + " must be " + sql_name(type));
        rows_.columns[position] = found;
        return {};
    }

    std::string name_;
    Signature signature_;
    std::array<Source, Rows::MAX_ARITY> sources_{};
    std::optional<Array> constants_;
    Rows rows_;
};

}  // namespace

// The registrations, one per line of registrations.inc, which misc/generate.py writes with dbdcx.yaml
#define STOCHASTIC_SCALAR(name, function) DBDCX_SCALAR(name, Stochastic)
#include "registrations.inc"
#undef STOCHASTIC_SCALAR
