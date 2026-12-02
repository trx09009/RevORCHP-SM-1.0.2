# NTUA proposal for the first TANGO release

We’ll publish the first RevORCHP-SM package for TANGO from the NTUA surrogate repository. After testing the release, we’ll give TANGO the Git tag to pin.

We’ll start with Chad’s draft pull requests for regression tests, CI, packaging and public API documentation. The existing commands and reference outputs will give us a baseline to check that packaging preserves current results.

The first release will also let TANGO send several HP or ORC operating points in one call. The API will return one result per input, in the same order, with a machine-readable operating status. It will expose the validity bounds and flag unsupported points. We’ll compare the batch results with individual calls.

TANGO will be able to run the portable models without scikit-learn. We’ll ship the three trained neural networks as arrays, the one-stage ORC boosted model as ONNX, and the loaders for both formats. We’ll check the full prediction path, including preprocessing and output reconstruction, against the `.joblib` references within agreed numerical tolerances.

The cost and module aggregation functions will sit outside the thermodynamic model so they can be used with the surrogate now and with the analytical model later. For the first release, we’ll estimate plant CAPEX at **€600,000 per MWₜₕ of installed nominal HP heating capacity**. Connecting the analytical model will come later.

## Who does what

NTUA will implement, validate and release the package. We’ll agree the inputs and outputs with the TANGO team, who will write their adapter and check the tagged release in their own environment.

- [Chad’s proposal for RevORCHP-SM](https://github.com/GEG-ETHZ/NTUA-RevORCHP-SM/pull/1)
- [TANGO proposal for coupling the reversible ORC and heat pump](https://github.com/GEG-ETHZ/TANGO-core/pull/158)
