// The extension in a browser: it runs on the browser test host of the SDK, each instance in a Web Worker. The test
// context of the SDK calls only table functions, and the extension has scalar functions only, so the test shows that the
// extension loads, instantiates with its imports and answers a call. driver_test tests the functions.

export default ({ run, assert }) => {
    describe('stochastic', () => {
        it('loads and answers a call', async () => {
            const error = await run({ name: 'dist_normal_pdf', arguments: ['0', '1', '0.5'] }).then(
                () => 'no error',
                e => e.message,
            );
            assert(error.includes('no table function named "dist_normal_pdf"'), error);
        });
    });
};
