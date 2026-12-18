//! The functions through `dbdcx-driver`: the cases of DuckDB's tests, full-precision references, NULLs, constants, lists
//! and the moments of samples.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use dbdcx::arrow_array::cast::AsArray;
use dbdcx::arrow_array::types::{Float64Type, Int64Type};
use dbdcx::arrow_array::{
    Array, ArrayRef, Float64Array, Int64Array, ListArray, NullArray, RecordBatch, RecordBatchOptions,
};
use dbdcx::arrow_buffer::{NullBuffer, OffsetBuffer};
use dbdcx::arrow_ipc::writer::StreamWriter;
use dbdcx::arrow_schema::{DataType, Field, Schema};
use dbdcx_driver::{Argument, Call, Extension, Kind, Output, Result, Session};

static SESSION: LazyLock<Mutex<Session>> = LazyLock::new(|| {
    let path = std::env::var_os("STOCHASTIC_WASM").expect("STOCHASTIC_WASM is set by bazel test");
    Mutex::new(Extension::load_file(path).unwrap().session(2).unwrap())
});

fn run(call: &Call) -> Result<Output> {
    SESSION.lock().unwrap_or_else(PoisonError::into_inner).run(call, &())
}

/// An argument or a result.
#[derive(Clone, Debug, PartialEq)]
enum Value {
    Double(f64),
    Integer(i64),
    Bool(bool),
    List(Vec<Value>),
    Null,
}

/// `d:<double>`, `i:<bigint>`, `ld:<doubles>` or `li:<bigints>` separated by commas, with `null` for NULL elements, or
/// `null`.
fn value(text: &str) -> Value {
    let list = |items: &str, element: fn(&str) -> Value| {
        let items = items.split(',').filter(|item| !item.is_empty());
        Value::List(
            items
                .map(|item| if item == "null" { Value::Null } else { element(item) })
                .collect(),
        )
    };
    match text.split_once(':') {
        Some(("d", number)) => Value::Double(number.parse().unwrap()),
        Some(("i", number)) => Value::Integer(number.parse().unwrap()),
        Some(("ld", items)) => list(items, |item| Value::Double(item.parse().unwrap())),
        Some(("li", items)) => list(items, |item| Value::Integer(item.parse().unwrap())),
        _ if text == "null" => Value::Null,
        _ => panic!("argument {text}"),
    }
}

/// The input stream of a scalar call: a column for each argument, a row for each of `rows`. A column has the type of its
/// values, which the driver converts to that of the parameter as SQL does: doubles if one is a double, else integers.
fn input(rows: &[Vec<Value>]) -> Vec<u8> {
    let arguments = rows.first().map_or(0, Vec::len);
    let columns: Vec<ArrayRef> = (0..arguments)
        .map(|index| column(&rows.iter().map(|row| row[index].clone()).collect::<Vec<_>>()))
        .collect();
    let fields: Vec<Field> = columns
        .iter()
        .enumerate()
        .map(|(index, column)| Field::new(format!("a{index}"), column.data_type().clone(), true))
        .collect();
    stream(Schema::new(fields), columns, rows.len())
}

/// The values as a column: lists if one is a list, of doubles if their elements are all NULL.
fn column(values: &[Value]) -> ArrayRef {
    if values.iter().any(|value| matches!(value, Value::List(_))) {
        let mut offsets = vec![0i32];
        let mut valid = vec![];
        let mut elements = vec![];
        for value in values {
            if let Value::List(items) = value {
                elements.extend(items.iter().cloned());
            }
            valid.push(matches!(value, Value::List(_)));
            offsets.push(elements.len() as i32);
        }
        let elements: ArrayRef = if elements.iter().all(|element| *element == Value::Null) {
            Arc::new(Float64Array::from(vec![None; elements.len()]))
        } else {
            column(&elements)
        };
        let field = Arc::new(Field::new("item", elements.data_type().clone(), true));
        let nulls = Some(NullBuffer::from(valid));
        Arc::new(ListArray::new(
            field,
            OffsetBuffer::new(offsets.into()),
            elements,
            nulls,
        ))
    } else if values.iter().any(|value| matches!(value, Value::Double(_))) {
        Arc::new(Float64Array::from_iter(values.iter().cloned().map(number)))
    } else if values.iter().any(|value| matches!(value, Value::Integer(_))) {
        Arc::new(Int64Array::from_iter(values.iter().map(|value| match value {
            Value::Integer(number) => Some(*number),
            _ => None,
        })))
    } else {
        Arc::new(NullArray::new(values.len()))
    }
}

fn stream(schema: Schema, columns: Vec<ArrayRef>, rows: usize) -> Vec<u8> {
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    let batch = RecordBatch::try_new_with_options(Arc::new(schema), columns, &options).unwrap();
    let mut bytes = vec![];
    let mut writer = StreamWriter::try_new(&mut bytes, &batch.schema()).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    drop(writer);
    bytes
}

/// Calls a function for these rows of arguments, all of them columns; its results.
fn call(function: &str, rows: &[Vec<Value>]) -> Result<Vec<Value>> {
    let mut call = Call::new(Kind::Scalar, function);
    call.arguments.push(Argument::Input(input(rows)));
    results(&run(&call)?)
}

fn results(output: &Output) -> Result<Vec<Value>> {
    let mut values = vec![];
    for batch in output.batches()? {
        let column = batch.column(0);
        values.extend((0..column.len()).map(|row| element(column.as_ref(), row)));
    }
    Ok(values)
}

/// The value of a row of an array.
fn element(array: &dyn Array, row: usize) -> Value {
    match array.data_type() {
        _ if array.is_null(row) => Value::Null,
        DataType::Float64 => Value::Double(array.as_primitive::<Float64Type>().value(row)),
        DataType::Int64 => Value::Integer(array.as_primitive::<Int64Type>().value(row)),
        DataType::Boolean => Value::Bool(array.as_boolean().value(row)),
        DataType::List(_) => {
            let list = array.as_list::<i32>().value(row);
            Value::List((0..list.len()).map(|index| element(list.as_ref(), index)).collect())
        }
        other => panic!("a result of type {other}"),
    }
}

fn number(value: Value) -> Option<f64> {
    match value {
        Value::Double(number) => Some(number),
        Value::Integer(number) => Some(number as f64),
        Value::Bool(value) => Some(value as u8 as f64),
        _ => None,
    }
}

/// `round(x, digits)` of DuckDB.
fn round(x: f64, digits: i32) -> f64 {
    let modifier = 10f64.powi(digits);
    let rounded = (x * modifier).round() / modifier;
    if rounded.is_finite() { rounded } else { x }
}

fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
    actual == expected
        || (actual - expected).abs() <= tolerance * expected.abs().max(f64::MIN_POSITIVE)
        || (actual.is_nan() && expected.is_nan())
}

/// Whether a list has these elements, each to 1e-12, or NULL for `null`.
fn same_list(actual: &Value, expected: &[&str]) -> bool {
    let Value::List(elements) = actual else {
        return false;
    };
    elements.len() == expected.len()
        && elements
            .iter()
            .zip(expected)
            .all(|(element, expected)| match *expected {
                "null" => *element == Value::Null,
                expected => number(element.clone()).is_some_and(|x| close(x, expected.parse().unwrap(), 1e-12)),
            })
}

/// Whether a result meets an expectation of tests/upstream.tsv.
fn meets(actual: &Value, expectation: &str) -> bool {
    let (kind, rest) = expectation.split_once(':').unwrap_or((expectation, ""));
    let parse = |text: &str| -> f64 { text.parse().unwrap() };
    match (kind, number(actual.clone())) {
        ("null", _) => *actual == Value::Null,
        ("round", Some(x)) => {
            // A value within 1e-12 of a tie of the rounding, e.g. 0.1171875 to 6 digits, may round either way
            let (digits, expected) = rest.split_once(':').unwrap();
            let digits = digits.parse().unwrap();
            [x, x * (1.0 + 1e-12), x * (1.0 - 1e-12)]
                .into_iter()
                .any(|x| close(round(x, digits), parse(expected), 1e-12))
        }
        ("value", Some(x)) => close(x, parse(rest), 1e-12),
        ("int", _) => match actual {
            Value::Integer(n) => *n == rest.parse::<i64>().unwrap(),
            Value::Double(x) => *x == parse(rest),
            _ => false,
        },
        ("near", Some(x)) => {
            let (tolerance, expected) = rest.split_once(':').unwrap();
            let expected = parse(expected);
            (x - expected).abs() <= parse(tolerance) * expected.abs().max(1.0)
        }
        ("list", _) => {
            let expected: Vec<&str> = rest.split(',').filter(|item| !item.is_empty()).collect();
            same_list(actual, &expected)
        }
        _ => false,
    }
}

/// One case of a TSV file: where it is from, the function, the arguments and the last column.
struct Case {
    source: String,
    function: String,
    arguments: Vec<Value>,
    expected: String,
}

/// The cases of tests/upstream.tsv: source, function, arguments separated by spaces, expectation.
fn upstream_cases() -> Vec<Case> {
    lines("UPSTREAM_TSV")
        .into_iter()
        .map(|columns| Case {
            source: columns[0].clone(),
            function: columns[1].clone(),
            arguments: columns[2].split(' ').map(value).collect(),
            expected: columns[3].clone(),
        })
        .collect()
}

/// The cases of tests/reference.tsv: function, an argument per column, value.
fn reference_cases() -> Vec<Case> {
    lines("REFERENCE_TSV")
        .into_iter()
        .enumerate()
        .map(|(number, columns)| Case {
            source: format!("reference.tsv, case {}", number + 1),
            function: columns[0].clone(),
            arguments: columns[1..columns.len() - 1]
                .iter()
                .map(|argument| value(argument))
                .collect(),
            expected: columns[columns.len() - 1].clone(),
        })
        .collect()
}

/// The columns of the lines of a file that are no comment.
fn lines(variable: &str) -> Vec<Vec<String>> {
    let path = std::env::var_os(variable).expect("set by bazel test");
    let text = std::fs::read_to_string(path).unwrap();
    let lines = text.lines().filter(|line| !line.starts_with('#'));
    lines
        .map(|line| line.split('\t').map(str::to_owned).collect())
        .collect()
}

fn describe(case: &Case) -> String {
    format!("{}: {}({:?})", case.source, case.function, case.arguments)
}

#[test]
fn the_results_of_duckdbs_tests_are_the_same() {
    let cases = upstream_cases();
    let mut failures = vec![];
    // The rows of a function in one call; each error in a call of its own, as an error fails its call
    let mut by_function: BTreeMap<&str, Vec<&Case>> = BTreeMap::new();
    for case in &cases {
        if let Some(message) = case.expected.strip_prefix("error:") {
            match call(&case.function, std::slice::from_ref(&case.arguments)) {
                Ok(values) => failures.push(format!("{}: {values:?}, not the error {message:?}", describe(case))),
                Err(error) if !error.0.contains(message) => {
                    failures.push(format!("{}: the error {:?}, not {message:?}", describe(case), error.0))
                }
                Err(_) => {}
            }
        } else {
            by_function.entry(&case.function).or_default().push(case);
        }
    }
    for (function, cases) in by_function {
        let rows: Vec<Vec<Value>> = cases.iter().map(|case| case.arguments.clone()).collect();
        let values = call(function, &rows).unwrap_or_else(|error| panic!("{function}: {}", error.0));
        for (case, actual) in cases.iter().zip(values) {
            if !meets(&actual, &case.expected) {
                failures.push(format!("{}: {actual:?}, not {}", describe(case), case.expected));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases fail:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// The largest relative error of the references that is allowed, unless a reference has its own.
const ACCURACY: f64 = 1e-12;

/// The relative error of a value, or the absolute one where the reference is 0.
fn relative_error(actual: f64, expected: f64) -> f64 {
    if actual == expected {
        0.0
    } else if expected == 0.0 {
        actual.abs()
    } else {
        ((actual - expected) / expected).abs()
    }
}

#[test]
fn the_results_are_those_of_the_formulas_to_1e_12() {
    let cases = reference_cases();
    let mut by_function: BTreeMap<&str, Vec<&Case>> = BTreeMap::new();
    for case in &cases {
        by_function.entry(&case.function).or_default().push(case);
    }
    let mut failures = vec![];
    let mut worst = (0.0, String::new());
    for (function, cases) in by_function {
        let rows: Vec<Vec<Value>> = cases.iter().map(|case| case.arguments.clone()).collect();
        let values = call(function, &rows).unwrap_or_else(|error| panic!("{function}: {}", error.0));
        for (case, actual) in cases.iter().zip(values) {
            // A value, [<value>,<value>] or null; ~<tolerance> after a value that Boost approximates less precisely
            let (expected, tolerance) = match case.expected.split_once('~') {
                Some((expected, tolerance)) => (expected, tolerance.parse().unwrap()),
                None => (case.expected.as_str(), ACCURACY),
            };
            if expected == "null" {
                if actual != Value::Null {
                    failures.push(format!("{}: {actual:?}, not NULL", describe(case)));
                }
                continue;
            }
            let pairs: Vec<(Value, &str)> = match expected.strip_prefix('[').and_then(|list| list.strip_suffix(']')) {
                Some(list) => match &actual {
                    Value::List(elements) if elements.len() == list.split(',').count() => {
                        elements.iter().cloned().zip(list.split(',')).collect()
                    }
                    _ => {
                        failures.push(format!("{}: {actual:?}, not {expected}", describe(case)));
                        continue;
                    }
                },
                None => vec![(actual.clone(), expected)],
            };
            for (actual, expected) in pairs {
                let expected: f64 = expected.parse().unwrap();
                let actual = number(actual).unwrap_or(f64::NAN);
                let error = relative_error(actual, expected);
                if tolerance == ACCURACY && error > worst.0 {
                    worst = (error, describe(case));
                }
                if error.is_nan() || error > tolerance {
                    failures.push(format!("{}: {actual:e}, not {expected:e}", describe(case)));
                }
            }
        }
    }
    println!("the largest relative error is {:e}, of {}", worst.0, worst.1);
    assert!(
        failures.is_empty(),
        "{} of {} values fail:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// The distributions of the moments test: their parameters, mean and variance.
fn moments() -> Vec<(&'static str, Vec<Value>, f64, f64)> {
    let d = Value::Double;
    let i = Value::Integer;
    vec![
        ("arcsine", vec![d(0.0), d(1.0)], 0.5, 0.125),
        ("bernoulli", vec![d(0.3)], 0.3, 0.21),
        ("beta", vec![d(2.0), d(5.0)], 2.0 / 7.0, 0.025510204081632654),
        ("binomial", vec![i(20), d(0.3)], 6.0, 4.2),
        ("chi_squared", vec![d(4.0)], 4.0, 8.0),
        ("exponential", vec![d(2.0)], 0.5, 0.25),
        (
            "extreme_value",
            vec![d(1.0), d(2.0)],
            2.1544313298030655,
            6.579736267392906,
        ),
        (
            "fisher_f",
            vec![d(5.0), d(20.0)],
            1.1111111111111112,
            0.7098765432098766,
        ),
        ("gamma", vec![d(3.0), d(2.0)], 6.0, 12.0),
        ("geometric", vec![d(0.3)], 2.3333333333333335, 7.777777777777778),
        ("hypergeometric", vec![i(10), i(5), i(50)], 1.0, 0.7346938775510204),
        (
            "inverse_chi_squared",
            vec![d(20.0), d(0.5)],
            0.5555555555555556,
            0.038580246913580245,
        ),
        ("inverse_gamma", vec![d(6.0), d(2.0)], 0.4, 0.04),
        ("inverse_gaussian", vec![d(1.0), d(2.0)], 1.0, 0.5),
        (
            "kolmogorov_smirnov",
            vec![d(10.0)],
            0.27471691419718736,
            0.006777320396386508,
        ),
        ("laplace", vec![d(1.0), d(2.0)], 1.0, 8.0),
        ("logistic", vec![d(1.0), d(2.0)], 1.0, 13.159472534785811),
        (
            "lognormal",
            vec![d(0.0), d(0.5)],
            1.1331484530668263,
            0.3646958540123865,
        ),
        ("negative_binomial", vec![i(5), d(0.4)], 7.5, 18.75),
        (
            "non_central_beta",
            vec![d(2.0), d(3.0), d(1.0)],
            0.446639977907408,
            0.04163365802373482,
        ),
        ("non_central_chi_squared", vec![d(4.0), d(2.0)], 6.0, 16.0),
        ("non_central_f", vec![d(5.0), d(10.0), d(2.0)], 1.75, 2.5208333333333335),
        (
            "non_central_t",
            vec![d(10.0), d(1.0)],
            1.0837223079391436,
            1.325545959275056,
        ),
        ("normal", vec![d(3.0), d(2.0)], 3.0, 4.0),
        ("pareto", vec![d(1.0), d(5.0)], 1.25, 0.10416666666666667),
        ("poisson", vec![d(4.5)], 4.5, 4.5),
        ("rayleigh", vec![d(1.0)], 1.2533141373155003, 0.4292036732051034),
        (
            "skew_normal",
            vec![d(0.0), d(1.0), d(4.0)],
            0.7740617226446519,
            0.400828449536394,
        ),
        ("students_t", vec![d(10.0)], 0.0, 1.25),
        ("triangular", vec![d(0.0), d(0.5), d(1.0)], 0.5, 0.041666666666666664),
        ("uniform_int", vec![d(1.0), d(6.0)], 3.5, 2.9166666666666665),
        ("uniform_real", vec![d(0.0), d(1.0)], 0.5, 1.0 / 12.0),
        ("weibull", vec![d(1.5), d(1.0)], 0.9027452929509336, 0.37569028481393174),
    ]
}

#[test]
fn every_function_has_a_tested_value() {
    let path = std::env::var_os("MANIFEST_YAML").expect("set by bazel test");
    let manifest = std::fs::read_to_string(path).unwrap();
    let functions: Vec<&str> = manifest
        .lines()
        .filter_map(|line| line.strip_prefix("  - name: "))
        .collect();
    assert!(functions.len() > 700, "{} functions", functions.len());
    let mut tested: BTreeSet<String> = reference_cases().into_iter().map(|case| case.function).collect();
    let upstream = upstream_cases().into_iter();
    tested.extend(
        upstream
            .filter(|case| !case.expected.starts_with("error:"))
            .map(|case| case.function),
    );
    // The samples of these distributions are tested below
    let mut sampled: BTreeSet<&str> = moments().into_iter().map(|(name, ..)| name).collect();
    sampled.extend(["cauchy", "dirichlet", "multinomial"]);
    let sampled = |function: &str| {
        let name = function.strip_prefix("dist_").unwrap();
        let distribution = name.strip_suffix("_samples").or_else(|| name.strip_suffix("_sample"));
        distribution.is_some_and(|distribution| sampled.contains(distribution))
    };
    let untested: Vec<&str> = functions
        .into_iter()
        .filter(|function| !tested.contains(*function) && !sampled(function))
        .collect();
    assert!(untested.is_empty(), "no value is tested of {untested:?}");
}

#[test]
fn constants_and_columns_mix_and_nulls_give_null() {
    // mean and x are constants, stddev a column with a NULL
    let mut call = Call::new(Kind::Scalar, "dist_normal_cdf");
    let stddev = Float64Array::from(vec![Some(1.0), None, Some(2.0)]);
    let schema = Schema::new(vec![Field::new("stddev", DataType::Float64, true)]);
    call.arguments.push(Argument::Float(1.0));
    call.arguments
        .push(Argument::Input(stream(schema, vec![Arc::new(stddev)], 3)));
    call.arguments.push(Argument::Float(0.0));
    let values = results(&run(&call).unwrap()).unwrap();
    let expected = [Some(0.15865525393145707), None, Some(0.3085375387259869)];
    assert_eq!(values.len(), 3);
    for (actual, expected) in values.into_iter().zip(expected) {
        match expected {
            Some(expected) => assert!(close(number(actual.clone()).unwrap(), expected, 1e-15), "{actual:?}"),
            None => assert_eq!(actual, Value::Null),
        }
    }

    // A NULL constant
    let mut call = Call::new(Kind::Scalar, "dist_poisson_pdf");
    let x = Float64Array::from(vec![0.0, 2.0]);
    let schema = Schema::new(vec![Field::new("x", DataType::Float64, true)]);
    call.arguments.push(Argument::Null);
    call.arguments
        .push(Argument::Input(stream(schema, vec![Arc::new(x)], 2)));
    assert_eq!(results(&run(&call).unwrap()).unwrap(), [Value::Null, Value::Null]);

    // Integers for a DOUBLE, which the host converts
    let mut call = Call::new(Kind::Scalar, "dist_poisson_pdf");
    let x = Int64Array::from(vec![0, 2]);
    let schema = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
    call.arguments.push(Argument::Integer(5));
    call.arguments
        .push(Argument::Input(stream(schema, vec![Arc::new(x)], 2)));
    let values = results(&run(&call).unwrap()).unwrap();
    let expected = [0.006737946999085467, 0.08422433748856833];
    for (actual, expected) in values.into_iter().zip(expected) {
        assert!(close(number(actual.clone()).unwrap(), expected, 1e-12), "{actual:?}");
    }
}

#[test]
fn lists_are_constants_or_columns_and_their_elements_convert() {
    // A list constant, and the counts as a column with a NULL
    let mut call = Call::new(Kind::Scalar, "dist_multinomial_pmf");
    call.arguments.push(Argument::Integer(10));
    call.arguments
        .push(Argument::Constant(column(&[value("ld:0.2,0.3,0.5")])));
    let counts = column(&[value("li:2,3,5"), Value::Null, value("li:0,0,10")]);
    let schema = Schema::new(vec![Field::new("x", counts.data_type().clone(), true)]);
    call.arguments.push(Argument::Input(stream(schema, vec![counts], 3)));
    let values = results(&run(&call).unwrap()).unwrap();
    assert!(close(number(values[0].clone()).unwrap(), 0.08505, 1e-12), "{values:?}");
    assert_eq!(values[1], Value::Null);
    assert!(
        close(number(values[2].clone()).unwrap(), 0.0009765625, 1e-12),
        "{values:?}"
    );

    // Integers for the DOUBLE elements of alpha, which the host converts
    let alpha = column(&[value("li:2,3,5"), value("ld:0.5,1.5")]);
    let schema = Schema::new(vec![Field::new("alpha", alpha.data_type().clone(), true)]);
    let mut call = Call::new(Kind::Scalar, "dist_dirichlet_mean");
    call.arguments.push(Argument::Input(stream(schema, vec![alpha], 2)));
    let values = results(&run(&call).unwrap()).unwrap();
    assert!(same_list(&values[0], &["0.2", "0.3", "0.5"]), "{values:?}");
    assert!(same_list(&values[1], &["0.25", "0.75"]), "{values:?}");
}

#[test]
fn an_error_in_any_row_fails_the_call() {
    let mut rows = vec![vec![Value::Double(0.0), Value::Double(1.0), Value::Double(0.0)]; 3];
    rows[2][1] = Value::Double(-1.0);
    let error = call("dist_normal_pdf", &rows).unwrap_err();
    assert!(error.0.contains("normal: stddev must be > 0, got -1"), "{}", error.0);
}

#[test]
fn a_bigint_parameter_takes_no_double_and_a_double_no_text() {
    let rows = [vec![Value::Double(10.0), Value::Double(0.5), Value::Double(3.0)]];
    let error = call("dist_binomial_pdf", &rows).unwrap_err();
    assert!(
        error
            .0
            .contains("argument 1 of dist_binomial_pdf, trials, is Float64 and not Int64"),
        "{}",
        error.0
    );
    let mut call = Call::new(Kind::Scalar, "dist_normal_pdf");
    call.arguments.push(Argument::Text("0".to_owned()));
    call.arguments.push(Argument::Float(1.0));
    call.arguments.push(Argument::Float(0.0));
    let error = run(&call).unwrap_err();
    assert!(
        error
            .0
            .contains("argument 1 of dist_normal_pdf, mean, is Utf8 and not Float64"),
        "{}",
        error.0
    );
}

/// Samples of a function with constant arguments, in batches of rows without columns.
fn samples(function: &str, arguments: &[Value], rows: usize) -> Vec<Value> {
    let mut call = Call::new(Kind::Scalar, function);
    for argument in arguments {
        call.arguments.push(match argument {
            Value::Double(number) => Argument::Float(*number),
            Value::Integer(number) => Argument::Integer(*number),
            Value::List(_) => Argument::Constant(column(std::slice::from_ref(argument))),
            _ => panic!("an argument {argument:?}"),
        });
    }
    call.arguments
        .push(Argument::Input(stream(Schema::empty(), vec![], rows)));
    let values = results(&run(&call).unwrap_or_else(|error| panic!("{function}: {}", error.0))).unwrap();
    assert_eq!(values.len(), rows, "{function}: a sample for every row");
    values
}

/// The numbers of a list.
fn numbers(list: Value) -> Vec<f64> {
    let Value::List(elements) = list else {
        panic!("{list:?} is no list")
    };
    elements.into_iter().map(|element| number(element).unwrap()).collect()
}

/// Checks the mean of samples to 6 standard errors and their variance to 10%, as sampling.test of DuckDB.
fn check_moments(what: &str, values: &[f64], mean: f64, variance: f64) {
    let n = values.len() as f64;
    let sample_mean = values.iter().sum::<f64>() / n;
    let sample_variance = values.iter().map(|x| (x - sample_mean).powi(2)).sum::<f64>() / (n - 1.0);
    assert!(
        (sample_mean - mean).abs() < 6.0 * (variance / n).sqrt(),
        "{what}: the mean of the samples is {sample_mean}, not {mean}"
    );
    assert!(
        (sample_variance / variance - 1.0).abs() < 0.1,
        "{what}: the variance of the samples is {sample_variance}, not {variance}"
    );
}

#[test]
fn samples_have_the_moments_of_their_distribution() {
    const ROWS: usize = 200_000;
    for (name, parameters, mean, variance) in moments() {
        // A sample for every row, and as many in the list of one row
        let sample = format!("dist_{name}_sample");
        let values: Vec<f64> = samples(&sample, &parameters, ROWS)
            .into_iter()
            .map(|value| number(value).unwrap())
            .collect();
        check_moments(&sample, &values, mean, variance);
        let mut arguments = parameters.clone();
        arguments.push(Value::Integer(ROWS as i64));
        let function = format!("dist_{name}_samples");
        let values = numbers(samples(&function, &arguments, 1).remove(0));
        assert_eq!(values.len(), ROWS, "{function}");
        check_moments(&function, &values, mean, variance);
    }
    // The Cauchy distribution has no mean: a quarter of its samples is above location + scale
    let quarter_above = |values: &[f64]| {
        let above = values.iter().filter(|value| **value > 3.0).count() as f64 / values.len() as f64;
        assert!(
            (above - 0.25).abs() < 6.0 * (0.25 * 0.75 / ROWS as f64).sqrt(),
            "{above}"
        );
    };
    let parameters = [Value::Double(1.0), Value::Double(2.0)];
    let values: Vec<f64> = samples("dist_cauchy_sample", &parameters, ROWS)
        .into_iter()
        .map(|value| number(value).unwrap())
        .collect();
    quarter_above(&values);
    let arguments = [Value::Double(1.0), Value::Double(2.0), Value::Integer(ROWS as i64)];
    quarter_above(&numbers(samples("dist_cauchy_samples", &arguments, 1).remove(0)));
}

#[test]
fn multivariate_samples_have_the_moments_of_their_distribution() {
    const ROWS: usize = 100_000;
    // The values of each component, and the sums of the samples
    let components = |values: Vec<Value>| -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut components = vec![vec![]; 3];
        let mut sums = vec![];
        for value in values {
            let value = numbers(value);
            assert_eq!(value.len(), 3);
            sums.push(value.iter().sum());
            for (component, element) in components.iter_mut().zip(value) {
                component.push(element);
            }
        }
        (components, sums)
    };
    // Dirichlet([2, 3, 5]): shares that sum to 1, with the means alpha_i / 10
    let (shares, sums) = components(samples("dist_dirichlet_sample", &[value("ld:2.0,3.0,5.0")], ROWS));
    assert!(sums.iter().all(|sum| (sum - 1.0).abs() < 1e-12));
    let moments = [(0.2, 16.0 / 1100.0), (0.3, 21.0 / 1100.0), (0.5, 25.0 / 1100.0)];
    for (component, (mean, variance)) in shares.iter().zip(moments) {
        check_moments("dist_dirichlet_sample", component, mean, variance);
    }
    // Multinomial(10, [0.2, 0.3, 0.5]): counts that sum to 10, with the means 10 p_i and the variances 10 p_i (1 - p_i)
    let parameters = [Value::Integer(10), value("ld:0.2,0.3,0.5")];
    let (counts, sums) = components(samples("dist_multinomial_sample", &parameters, ROWS));
    assert!(sums.iter().all(|sum| *sum == 10.0));
    for (component, (mean, variance)) in counts.iter().zip([(2.0, 1.6), (3.0, 2.1), (5.0, 2.5)]) {
        check_moments("dist_multinomial_sample", component, mean, variance);
    }
}

#[test]
fn samples_differ_and_stay_in_the_support() {
    let values = samples(
        "dist_uniform_int_sample",
        &[Value::Double(1.0), Value::Double(6.0)],
        1000,
    );
    let values: Vec<i64> = values.into_iter().map(|value| number(value).unwrap() as i64).collect();
    assert!(values.iter().all(|value| (1..=6).contains(value)));
    assert!(values.iter().any(|value| *value != values[0]), "not all the same");
    let values = samples("dist_uniform_int_sample", &[Value::Double(7.0), Value::Double(7.0)], 10);
    assert!(values.iter().all(|value| *value == Value::Integer(7)));
    // Two calls draw other numbers, and so do the rows of a call of samples
    let first = samples("dist_normal_sample", &[Value::Double(0.0), Value::Double(1.0)], 10);
    let second = samples("dist_normal_sample", &[Value::Double(0.0), Value::Double(1.0)], 10);
    assert_ne!(first, second);
    let arguments = [Value::Double(0.0), Value::Double(1.0), Value::Integer(3)];
    let values = samples("dist_normal_samples", &arguments, 2);
    assert_ne!(values[0], values[1]);
    // An empty list, and a list of BOOLEAN
    let arguments = [Value::Double(4.5), Value::Integer(0)];
    assert_eq!(samples("dist_poisson_samples", &arguments, 1), [Value::List(vec![])]);
    let arguments = [Value::Double(1.0), Value::Integer(3)];
    let all_true = Value::List(vec![Value::Bool(true); 3]);
    assert_eq!(samples("dist_bernoulli_samples", &arguments, 1), [all_true]);
}

#[test]
fn samples_check_their_parameters() {
    let error = call("dist_normal_sample", &[vec![Value::Double(0.0), Value::Double(-1.0)]]).unwrap_err();
    assert!(error.0.contains("normal: stddev must be > 0, got -1"), "{}", error.0);
    let error = call("dist_poisson_sample", &[vec![Value::Double(1e300)]]).unwrap_err();
    assert!(
        error
            .0
            .contains("poisson: parameters are too extreme to sample, samples could exceed 2^53"),
        "{}",
        error.0
    );
    let sample = call("dist_poisson_sample", &[vec![Value::Double(1e12)]]).unwrap();
    assert!(number(sample[0].clone()).unwrap() > 0.0);
    let error = call("dist_poisson_samples", &[vec![Value::Double(1e300), Value::Integer(3)]]).unwrap_err();
    assert!(
        error.0.contains("poisson: parameters are too extreme to sample"),
        "{}",
        error.0
    );
}
