# NTUA proposal for the first TANGO release

1. Publication of the RevORCHP-SM package from the NTUA surrogate repository. NTUA will share the exact Git tag for TANGO to pin.

2. Addition of regression tests, CI, installable packaging and public API documentation, starting from draft pull requests. The existing commands and reference outputs will serve as the baseline for checking the packaging changes.

3. Support for multiple HP or ORC operating points in one call, with one result per input in the same order. The API will expose the validity bounds and flag unsupported points through machine-readable statuses. Batch results will be checked against individual calls.

4. Delivery of the three trained neural networks as arrays and the one-stage ORC boosted model in ONNX format, with loaders that run without scikit-learn. The full prediction path, including preprocessing and output reconstruction, will be checked against the .joblib reference outputs within agreed tolerances.

5. Addition of standalone functions that can be used with the surrogate now and with the analytical model when it is integrated. The first release will use a provisional plant CAPEX of €600,000 per MWₜₕ of installed nominal HP heating capacity.

6. Responsibilities: NTUA will implement and release the package. TANGO will maintain its adapter and verify the tagged release in its own environment.
