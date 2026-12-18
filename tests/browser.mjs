// The extension in browsers: it runs on the browser test host of the SDK, each instance in a Web Worker. The host binds
// the arguments to the parameters of dbdcx.yaml, as a database does: integers for a DOUBLE are converted, also in lists,
// text is an error. The values are those of tests/reference.tsv, computed with mpmath; driver_test tests every function.

/// The rows of a function and the value of each, a number or null.
const cases = {
    dist_normal_pdf: [
        [[0, 1, -3], 0.0044318484119380075],
        [[0, 1, 0.3], 0.3813878154605241],
        [[0, null, 0.3], null],
    ],
    dist_normal_cdf: [
        [[0, 1, 2], 0.9772498680518208],
        [[3, 2.5, 0.5], 0.15865525393145705],
    ],
    dist_normal_quantile: [
        [[0, 1, 0.9], 1.2815515655446006],
        [[3, 2.5, 0.01], -2.815869685102103],
    ],
    dist_exponential_pdf: [[[1, 0.1], 0.9048374180359595]],
    dist_exponential_cdf: [[[0.25, 1], 0.22119921692859512]],
    dist_exponential_quantile: [[[1, 0.9], 2.302585092994046]],
    dist_gamma_pdf: [[[2, 1, 0.05], 0.047561471225035706]],
    dist_gamma_cdf: [[[0.5, 3, 0.7], 0.5054753321161294]],
    dist_gamma_quantile: [[[2, 1, 0.9], 3.8897201698674295]],
    dist_beta_cdf: [[[0.5, 0.5, 0.2], 0.2951672353008666]],
    dist_beta_quantile: [[[2, 5, 0.9], 0.5103163065514916]],
    dist_students_t_pdf: [[[10, -4], 0.002031033911041216]],
    dist_students_t_cdf: [[[2.5, -0.5], 0.32884895993485735]],
    dist_students_t_quantile: [[[10, 0.9], 1.3721836411103359]],
    dist_binomial_pdf: [
        [[10, 0.5, 0], 0.0009765625],
        [[10n, 0.5, 9], 0.009765625],
    ],
    dist_binomial_cdf: [[[40, 0.15, 3], 0.13016876164665878]],
    dist_poisson_pdf: [[[5, 12], 0.0034342402855723243]],
    dist_poisson_cdf: [[[0.4, 2], 0.9920736681327461]],
    dist_hypergeometric_pdf: [[[10, 5, 50, 0], 0.3105627820045687]],
    dist_normal_cdf_complement: [[[3, 2.5, 12], 0.00015910859015753388]],
    dist_normal_log_pdf: [[[3, 2.5, -1.5], -3.455229265078828]],
    dist_rayleigh_quantile_complement: [[[2.5, 1e-10], 16.96535106103778]],
    dist_skew_normal_cdf_complement: [[[1, 2, -3, -1], 0.6827457365707977]],
    dist_kolmogorov_smirnov_cdf_complement: [[[10, 0.6], 0.0014931716161319915]],
    dist_non_central_t_cdf_complement: [[[10, 1, 8], 9.505635707033908e-5]],
    dist_weibull_hazard: [[[1.5, 2, 12], 1.8371173070873836]],
    dist_binomial_pmf: [[[20, 0.3, 4], 0.13042097437387065]],
    dist_gamma_mean: [[[2, 3], 6]],
    dist_cauchy_mean: [[[0, 1], null]],
    dist_hypergeometric_kurtosis_excess: [[[30, 20, 60], -0.05]],
};

/// The numbers of a list, which the host gives as text, e.g. [0.2, 0.3, 0.5].
const numbers = text => text.slice(1, -1).split(', ').map(Number);

export default ({ scalar, assert, assertEqual }) => {
    const failure = call =>
        scalar(call).then(
            () => 'no error',
            e => e.message,
        );

    describe('stochastic', () => {
        for (const [name, rows] of Object.entries(cases)) {
            it(`computes ${name}`, async () => {
                const { results } = await scalar({ name, rows: rows.map(([row]) => row) });
                assertEqual(results.length, rows.length, `${name}: a result for every row`);
                rows.forEach(([row, expected], index) => {
                    const actual = results[index];
                    const close =
                        expected === null
                            ? actual === null
                            : Math.abs(Number(actual) - expected) <= 1e-12 * Math.abs(expected);
                    assert(close, `${name}(${row.join(', ')}): ${actual}, not ${expected}`);
                });
            });
        }

        it('gives BIGINT and BOOLEAN results', async () => {
            const quantiles = await scalar({
                name: 'dist_binomial_quantile',
                rows: [
                    [10, 0.5, 0.9],
                    [40, 0.15, 0.01],
                ],
            });
            assertEqual(quantiles.results, ['7', '1'], 'the quantiles of binomial distributions');
            const hypergeometric = await scalar({
                name: 'dist_hypergeometric_quantile',
                rows: [[10, 5, 50, 0.9999999990686774]],
            });
            assertEqual(hypergeometric.results, ['5'], 'the quantile of a hypergeometric distribution');
            const coins = await scalar({ name: 'dist_bernoulli_sample', rows: [[1], [0], [null]] });
            assertEqual(coins.results, ['true', 'false', null], 'certain samples of Bernoulli distributions');
            const dice = await scalar({
                name: 'dist_uniform_int_sample',
                rows: [
                    [7, 7],
                    [1, 6],
                ],
            });
            assert(dice.results[0] === '7' && /^[1-6]$/.test(dice.results[1]), `rolls ${dice.results}`);
        });

        it('takes and gives lists', async () => {
            // Lists in rows, with a NULL, and as constants after a column
            const density = await scalar({
                name: 'dist_dirichlet_pdf',
                rows: [
                    [
                        [2, 3, 5],
                        [0.2, 0.3, 0.5],
                    ],
                    [null, [0.5, 0.5]],
                ],
            });
            assert(Math.abs(Number(density.results[0]) - 8.505) <= 1e-12 * 8.505, `${density.results[0]}`);
            assertEqual(density.results[1], null, 'the density of NULL parameters');
            const mass = await scalar({
                name: 'dist_multinomial_pmf',
                rows: [[10], [7]],
                constants: [
                    [0.2, 0.3, 0.5],
                    [2, 3, 5],
                ],
            });
            assert(Math.abs(Number(mass.results[0]) - 0.08505) <= 1e-12 * 0.08505, `${mass.results[0]}`);
            assertEqual(Number(mass.results[1]), 0, 'the probability of counts that are not the trials');
            // Lists as results
            const means = await scalar({ name: 'dist_dirichlet_mean', rows: [[[2, 3, 5]], [[1, 3]]] });
            const close = (actual, expected) => actual.every((x, i) => Math.abs(x - expected[i]) <= 1e-15);
            assert(close(numbers(means.results[0]), [0.2, 0.3, 0.5]), `the means ${means.results[0]}`);
            assert(close(numbers(means.results[1]), [0.25, 0.75]), `the means ${means.results[1]}`);
            const support = await scalar({ name: 'dist_uniform_int_support', rows: [[1, 6]] });
            assertEqual(support.results, ['[1, 6]'], 'the support of a die');
            const range = await scalar({ name: 'dist_normal_range', rows: [[0, 1]] });
            assertEqual(range.results, ['[-inf, inf]'], 'the range of the normal distribution');
            const counts = await scalar({
                name: 'dist_multinomial_sample',
                rows: [
                    [10, [0.2, 0.3, 0.5]],
                    [5, [0, 1, 0]],
                ],
            });
            assertEqual(numbers(counts.results[0]).reduce((a, b) => a + b), 10, `the counts ${counts.results[0]}`);
            assertEqual(counts.results[1], '[0, 5, 0]', 'certain counts');
            const rolls = await scalar({ name: 'dist_uniform_int_samples', rows: [[1, 6, 5]] });
            const values = numbers(rolls.results[0]);
            assert(values.length === 5 && values.every(x => x >= 1 && x <= 6), `rolls ${rolls.results[0]}`);
            const error = await failure({ name: 'dist_multinomial_sample', rows: [[10, [0.2, 0.3]]] });
            assert(error.includes('multinomial: probs must sum to 1, got 0.5'), error);
        });

        it('rejects arguments of other types', async () => {
            const text = await failure({ name: 'dist_normal_pdf', rows: [['0', 1, 0]] });
            assert(text.includes('argument 1 of dist_normal_pdf, mean, is Utf8 and not Float64'), text);
            const fraction = await failure({ name: 'dist_binomial_pdf', rows: [[10.5, 0.5, 3]] });
            assert(fraction.includes('argument 1 of dist_binomial_pdf, trials, is Float64 and not Int64'), fraction);
        });

        it('fails a call with invalid parameters', async () => {
            const error = await failure({
                name: 'dist_normal_pdf',
                rows: [
                    [0, 1, 0],
                    [0, -1, 0],
                ],
            });
            assert(error.includes('normal: stddev must be > 0, got -1'), error);
        });
    });
};
