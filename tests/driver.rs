//! The functions through `dbdcx-driver`: the cases of DuckDB's tests, full-precision references, NULLs, constants and
//! the moments of samples.

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use dbdcx::arrow_array::cast::AsArray;
use dbdcx::arrow_array::types::{Float64Type, Int64Type};
use dbdcx::arrow_array::{Array, ArrayRef, Float64Array, Int64Array, RecordBatch, RecordBatchOptions};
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

/// A SQL type of the manifest.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Type {
    Double,
    Bigint,
    Bool,
}

/// The parameter types and the result type of every function, from dbdcx.yaml.
static SIGNATURES: LazyLock<BTreeMap<String, (Vec<Type>, Type)>> = LazyLock::new(|| {
    let types = |name: &str| match name {
        "double" => Type::Double,
        "bigint" => Type::Bigint,
        "bool" => Type::Bool,
        other => panic!("type {other}"),
    };
    let path = std::env::var_os("MANIFEST").expect("MANIFEST is set by bazel test");
    let manifest = std::fs::read_to_string(path).unwrap();
    let mut signatures = BTreeMap::new();
    let mut function = None;
    for line in manifest.lines() {
        if let Some(name) = line.strip_prefix("  - name: ") {
            function = Some(name.to_owned());
            signatures.insert(name.to_owned(), (vec![], Type::Double));
        } else if let Some(name) = line.strip_prefix("        type: ") {
            signatures
                .get_mut(function.as_ref().unwrap())
                .unwrap()
                .0
                .push(types(name));
        } else if let Some(name) = line.strip_prefix("    returns: ") {
            signatures.get_mut(function.as_ref().unwrap()).unwrap().1 = types(name);
        } else if line == "examples:" {
            break;
        }
    }
    signatures
});

/// An argument or a result.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Value {
    Double(f64),
    Integer(i64),
    Bool(bool),
    Null,
}

fn value(text: &str) -> Value {
    match text.split_once(':') {
        Some(("d", number)) => Value::Double(number.parse().unwrap()),
        Some(("i", number)) => Value::Integer(number.parse().unwrap()),
        _ if text == "null" => Value::Null,
        _ => panic!("argument {text}"),
    }
}

/// The input stream of a scalar call: a column for each argument, a row for each of `rows`.
fn input(types: &[Type], rows: &[Vec<Value>]) -> Vec<u8> {
    let columns: Vec<ArrayRef> = types
        .iter()
        .enumerate()
        .map(|(column, kind)| -> ArrayRef {
            let values = rows.iter().map(|row| row[column]);
            match kind {
                Type::Double => Arc::new(Float64Array::from_iter(values.map(|value| match value {
                    Value::Double(number) => Some(number),
                    Value::Integer(number) => Some(number as f64),
                    _ => None,
                }))),
                _ => Arc::new(Int64Array::from_iter(values.map(|value| match value {
                    Value::Integer(number) => Some(number),
                    _ => None,
                }))),
            }
        })
        .collect();
    let fields: Vec<Field> = columns
        .iter()
        .enumerate()
        .map(|(index, column)| Field::new(format!("a{index}"), column.data_type().clone(), true))
        .collect();
    stream(Schema::new(fields), columns, rows.len())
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
    let (types, _) = &SIGNATURES[function];
    let mut call = Call::new(Kind::Scalar, function);
    call.arguments.push(Argument::Input(input(types, rows)));
    results(&run(&call)?)
}

fn results(output: &Output) -> Result<Vec<Value>> {
    let mut values = vec![];
    for batch in output.batches()? {
        let column = batch.column(0);
        for row in 0..column.len() {
            values.push(match column.data_type() {
                _ if column.is_null(row) => Value::Null,
                DataType::Float64 => Value::Double(column.as_primitive::<Float64Type>().value(row)),
                DataType::Int64 => Value::Integer(column.as_primitive::<Int64Type>().value(row)),
                DataType::Boolean => Value::Bool(column.as_boolean().value(row)),
                other => panic!("a result of type {other}"),
            });
        }
    }
    Ok(values)
}

fn number(value: Value) -> Option<f64> {
    match value {
        Value::Double(number) => Some(number),
        Value::Integer(number) => Some(number as f64),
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
    actual == expected || (actual - expected).abs() <= tolerance * expected.abs().max(f64::MIN_POSITIVE)
}

/// Whether a result meets an expectation of tests/upstream.tsv.
fn meets(actual: Value, expectation: &str) -> bool {
    let (kind, rest) = expectation.split_once(':').unwrap_or((expectation, ""));
    let parse = |text: &str| -> f64 { text.parse().unwrap() };
    match (kind, number(actual)) {
        ("null", _) => actual == Value::Null,
        ("round", Some(x)) => {
            // A value within 1e-12 of a tie of the rounding, e.g. 0.1171875 to 6 digits, may round either way
            let (digits, expected) = rest.split_once(':').unwrap();
            let digits = digits.parse().unwrap();
            [x, x * (1.0 + 1e-12), x * (1.0 - 1e-12)]
                .into_iter()
                .any(|x| close(round(x, digits), parse(expected), 1e-12))
        }
        ("value", Some(x)) => close(x, parse(rest), 1e-12) || (x.is_nan() && parse(rest).is_nan()),
        ("int", _) => match actual {
            Value::Integer(n) => n == rest.parse::<i64>().unwrap(),
            Value::Double(x) => x == parse(rest),
            _ => false,
        },
        ("near", Some(x)) => {
            let (tolerance, expected) = rest.split_once(':').unwrap();
            let expected = parse(expected);
            (x - expected).abs() <= parse(tolerance) * expected.abs().max(1.0)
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
            if !meets(actual, &case.expected) {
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

/// The largest relative error of the references that is allowed.
const ACCURACY: f64 = 1e-12;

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
            let expected: f64 = case.expected.parse().unwrap();
            let actual = number(actual).unwrap_or(f64::NAN);
            let error = if actual == expected {
                0.0
            } else if expected == 0.0 {
                actual.abs()
            } else {
                ((actual - expected) / expected).abs()
            };
            if error > worst.0 {
                worst = (error, describe(case));
            }
            if error.is_nan() || error > ACCURACY {
                failures.push(format!("{}: {actual:e}, not {expected:e}", describe(case)));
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
            Some(expected) => assert!(close(number(actual).unwrap(), expected, 1e-15), "{actual:?}"),
            None => assert_eq!(actual, Value::Null),
        }
    }

    // A NULL constant, and integers for a DOUBLE
    let mut call = Call::new(Kind::Scalar, "dist_poisson_pdf");
    let x = Int64Array::from(vec![0, 2]);
    let schema = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
    call.arguments
        .push(Argument::Constant(Arc::new(Float64Array::from(vec![None::<f64>]))));
    call.arguments
        .push(Argument::Input(stream(schema, vec![Arc::new(x)], 2)));
    assert_eq!(results(&run(&call).unwrap()).unwrap(), [Value::Null, Value::Null]);
}

#[test]
fn an_error_in_any_row_fails_the_call() {
    let mut rows = vec![vec![Value::Double(0.0), Value::Double(1.0), Value::Double(0.0)]; 3];
    rows[2][1] = Value::Double(-1.0);
    let error = call("dist_normal_pdf", &rows).unwrap_err();
    assert!(error.0.contains("normal: stddev must be > 0, got -1"), "{}", error.0);
}

#[test]
fn a_bigint_parameter_takes_no_double() {
    let rows = [vec![Value::Double(10.0), Value::Double(0.5), Value::Double(3.0)]];
    let mut call = Call::new(Kind::Scalar, "dist_binomial_pdf");
    call.arguments.push(Argument::Input(input(
        &[Type::Double, Type::Double, Type::Double],
        &rows,
    )));
    let error = run(&call).unwrap_err();
    assert!(
        error.0.contains("argument 1 of dist_binomial_pdf must be a BIGINT"),
        "{}",
        error.0
    );
}

/// Samples of a function with constant parameters, in batches of rows without columns.
fn samples(function: &str, parameters: &[Value], rows: usize) -> Vec<Value> {
    let mut call = Call::new(Kind::Scalar, function);
    for parameter in parameters {
        call.arguments.push(match *parameter {
            Value::Double(number) => Argument::Float(number),
            Value::Integer(number) => Argument::Integer(number),
            _ => panic!("a parameter {parameter:?}"),
        });
    }
    call.arguments
        .push(Argument::Input(stream(Schema::empty(), vec![], rows)));
    let values = results(&run(&call).unwrap_or_else(|error| panic!("{function}: {}", error.0))).unwrap();
    assert_eq!(values.len(), rows, "{function}: a sample for every row");
    values
}

#[test]
fn samples_have_the_moments_of_their_distribution() {
    // As in sampling.test of DuckDB: the mean within 6 standard errors, the variance within 10%
    const ROWS: usize = 200_000;
    let d = Value::Double;
    let i = Value::Integer;
    let distributions: &[(&str, &[Value], f64, f64)] = &[
        ("bernoulli", &[d(0.3)], 0.3, 0.21),
        ("beta", &[d(2.0), d(5.0)], 2.0 / 7.0, 0.025510204081632654),
        ("binomial", &[i(20), d(0.3)], 6.0, 4.2),
        ("chi_squared", &[d(4.0)], 4.0, 8.0),
        ("exponential", &[d(2.0)], 0.5, 0.25),
        (
            "extreme_value",
            &[d(1.0), d(2.0)],
            2.1544313298030655,
            6.579736267392906,
        ),
        ("fisher_f", &[d(5.0), d(20.0)], 1.1111111111111112, 0.7098765432098766),
        ("gamma", &[d(3.0), d(2.0)], 6.0, 12.0),
        ("geometric", &[d(0.3)], 2.3333333333333335, 7.777777777777778),
        ("hypergeometric", &[i(10), i(5), i(50)], 1.0, 0.7346938775510204),
        ("inverse_gamma", &[d(6.0), d(2.0)], 0.4, 0.04),
        ("inverse_gaussian", &[d(1.0), d(2.0)], 1.0, 0.5),
        ("laplace", &[d(1.0), d(2.0)], 1.0, 8.0),
        ("logistic", &[d(1.0), d(2.0)], 1.0, 13.159472534785811),
        ("lognormal", &[d(0.0), d(0.5)], 1.1331484530668263, 0.3646958540123865),
        ("negative_binomial", &[i(5), d(0.4)], 7.5, 18.75),
        ("normal", &[d(3.0), d(2.0)], 3.0, 4.0),
        ("pareto", &[d(1.0), d(5.0)], 1.25, 0.10416666666666667),
        ("poisson", &[d(4.5)], 4.5, 4.5),
        ("students_t", &[d(10.0)], 0.0, 1.25),
        ("triangular", &[d(0.0), d(0.5), d(1.0)], 0.5, 0.041666666666666664),
        ("uniform_int", &[d(1.0), d(6.0)], 3.5, 2.9166666666666665),
        ("uniform_real", &[d(0.0), d(1.0)], 0.5, 1.0 / 12.0),
        ("weibull", &[d(1.5), d(1.0)], 0.9027452929509336, 0.37569028481393174),
    ];
    for &(name, parameters, mean, variance) in distributions {
        let values = samples(&format!("dist_{name}_sample"), parameters, ROWS);
        let values: Vec<f64> = values
            .into_iter()
            .map(|value| match value {
                Value::Bool(value) => value as u8 as f64,
                value => number(value).unwrap(),
            })
            .collect();
        let n = values.len() as f64;
        let sample_mean = values.iter().sum::<f64>() / n;
        let sample_variance = values.iter().map(|x| (x - sample_mean).powi(2)).sum::<f64>() / (n - 1.0);
        assert!(
            (sample_mean - mean).abs() < 6.0 * (variance / n).sqrt(),
            "{name}: the mean of the samples is {sample_mean}, not {mean}"
        );
        assert!(
            (sample_variance / variance - 1.0).abs() < 0.1,
            "{name}: the variance of the samples is {sample_variance}, not {variance}"
        );
    }
    // The Cauchy distribution has no mean: a quarter of its samples is above location + scale
    let values = samples("dist_cauchy_sample", &[d(1.0), d(2.0)], ROWS);
    let above = values.iter().filter(|value| number(**value).unwrap() > 3.0).count() as f64 / ROWS as f64;
    assert!(
        (above - 0.25).abs() < 6.0 * (0.25 * 0.75 / ROWS as f64).sqrt(),
        "{above}"
    );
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
    // Two calls draw other numbers
    let first = samples("dist_normal_sample", &[Value::Double(0.0), Value::Double(1.0)], 10);
    let second = samples("dist_normal_sample", &[Value::Double(0.0), Value::Double(1.0)], 10);
    assert_ne!(first, second);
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
    assert!(number(call("dist_poisson_sample", &[vec![Value::Double(1e12)]]).unwrap()[0]).unwrap() > 0.0);
}
