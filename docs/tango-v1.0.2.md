# RevORCHP-SM v1.0.2 for TANGO

## Release notes

This release couples TANGO to the four corrected 1.0.2 surrogate models. TANGO
can size the nominal module, select HP, ORC or OFF for each hour, and evaluate
a representative day in one call. The results give heat, signed net electrical
power, unmet heat, branch outlet conditions and machine-readable status.
TANGO controls scheduling, module allocations and bypass mixing.

The portable build uses NumPy weights for the neural networks and a
double-precision ONNX model for the one-stage ORC. It includes the feature
scalers, property tables, validity bounds and output reconstruction used by
the reference predictors. The release also includes standalone functions for
hourly module aggregation and plant investment in 2026 EUR. The planned
1.0.3 dataset expansion is a separate release.

## Install the tagged portable build

Once NTUA publishes the `v1.0.2` Git tag, use this direct dependency in the
TANGO environment. The `portable` subdirectory selects the build that runs
without scikit-learn or joblib.

```bash
pip install "revorchp-sm @ git+https://github.com/trx09009/RevORCHP-SM-1.0.2.git@v1.0.2#subdirectory=portable"
```

For an installation directly from Git, this check prints the exact commit
pip installed. Compare it with the commit NTUA supplies with the tag.

```python
import json
from importlib.metadata import distribution

metadata = distribution("revorchp-sm").read_text("direct_url.json")
print(json.loads(metadata)["vcs_info"]["commit_id"])
```

## Check one hourly batch

```python
from revorchp_sm.api import predict_batch

hours = [
    dict(requested_mode="HP", heating_load_W=800_000, T_brine_in_C=65,
         p_brine_bar=18, T_brine_out_min_C=45, m_brine_max_kg_s=10,
         temperature_lift_K=25, sink_deltaT_K=15),
    dict(requested_mode="OFF", heating_load_W=300_000),
    dict(requested_mode="ORC", design_expander_stage_count=1, T_amb_C=9.7,
         T_brine_in_C=105, p_brine_bar=18, T_brine_out_min_C=70,
         m_brine_max_kg_s=6),
]
results = predict_batch(hours, backend="portable")
assert [result["requested_mode"] for result in results] == ["HP", "OFF", "ORC"]
assert results[1]["unmet_heat_W"] == 300_000
assert results[1]["net_electric_power_W"] == 0
```

The example uses one full OFF hour between modes. Extend `hours` to 24
records or pass a pandas DataFrame for a representative day. Query
`validity_bounds(model, backend="portable")` from `revorchp_sm.api` for the
selected model's declared envelope, training bounds and fitting limits.

## Acceptance before publishing

NTUA runs the source, installed-package, portable-only and numerical comparison
tests on the final reviewed commit. Reference comparisons use a relative
tolerance of 1e-9 and an absolute tolerance of 1e-12, with a 1e-6 W absolute
tolerance for balance residuals. Modes, statuses and warning texts match the
reference. Artifact paths identify the actual model used by each backend.
After the checks pass, tag that commit `v1.0.2` and give TANGO the tag and
full commit SHA. TANGO verifies the pinned installation in its environment.
