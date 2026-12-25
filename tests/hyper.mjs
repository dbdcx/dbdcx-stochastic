// The functions in Hyper: SQL on the hyperdb-wasm of the SDK, which installs the extension like an application does.

export default ({ sql, assert, assertEqual }) => {
    describe('stochastic in Hyper', () => {
        it('computes distributions on columns', async () => {
            const { rows } = await sql(`
                SELECT dist_normal_cdf(0, 1, x)
                FROM (VALUES (1, 0::double precision), (2, 2), (3, NULL)) AS t(i, x)
                ORDER BY i`);
            assertEqual(rows[0], ['0.5'], 'the median');
            assert(Math.abs(Number(rows[1][0]) - 0.9772498680518208) < 1e-12, `${rows[1][0]}`);
            assertEqual(rows[2], [null], 'the result of NULL');
        });

        it('samples for every row', async () => {
            const { rows } = await sql(`
                SELECT count(*), min(x), max(x)
                FROM (SELECT dist_uniform_int_sample(1, 6) AS x FROM generate_series(1, 10000)) AS t`);
            assertEqual(rows, [['10000', '1', '6']], 'the rolls of a die');
        });

        it('takes and returns lists', async () => {
            const { rows } = await sql(`
                SELECT (dist_dirichlet_mean(ARRAY[2, 3, 5]::double precision[]))[2]`);
            assert(Math.abs(Number(rows[0][0]) - 0.3) < 1e-12, `the second mean ${rows[0][0]}`);
        });
    });
};
