# RevORCHP-SM

Surrogate models for reversible organic Rankine cycle and heat-pump systems using R1234ze(E).

## Corrected release 1.0.2

This release replaces the earlier models after correcting compressor/expander displacement sizing and independently sizing each stage of the two-stage expander.

All nominal modules use 10 kg/s brine flow and a 1 MW HP design target. The one-stage ORC reference has mean ambient 9.7°C and design pressure ratio 6.4642; the two-stage reference uses −4°C and total (two-stage) ratio 10.1857. Each nominal compressor and expander stage is sized at 1500 rpm. 

The design surrogate sizes variable geometry. The off-design surrogates describe their own fixed nominal hardware. An arbitrary design-surrogate geometry cannot be passed into the fixed-hardware off-design bundles. Identical modules may be aggregated by summing heat, power and mass flows; temperatures, pressures and efficiencies remain intensive.

## Install

Use the four model files in this release together: the design ANN, the HP
off-design model and the one- and two-stage ORC off-design models. The
predictors support these corrected model formats. To reproduce results from
an older format, use its original release.

Tested with Python 3.12.10. From this repository directory on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux or macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The files listed under [Files](#files) are the complete runtime package. No training datasets, MATLAB files, analytical solver or CoolProp installation are needed for inference. Small property approximations/tables required for physical reconstruction are embedded in the relevant bundles and checked against the analytical property routines. In the commands below, use `.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` (Linux/macOS) in place of `python` when using this environment.

To use the models from other Python code, run this command from the repository root. It installs the package, including all four model files, with the dependency ranges in `pyproject.toml`.

```bash
pip install .
```

Import the predictors from `revorchp_sm`. Use `revorchp_sm.bundled_model_path(filename)` to get a model path for a predictor that takes one. Use the exact pins in `requirements.txt` when reproducing the reference environment.

## Portable installation for TANGO

From the repository root, install the portable build in a fresh environment:

```bash
pip install ./portable
```

This build runs the 1.0.2 design model, heat pump and both ORC stage
configurations without scikit-learn or joblib. It uses NumPy for the neural
networks and ONNX Runtime on the CPU for the one-stage ORC. Both backends
use the same feature calculations, engineering constraints and output units.

Select `backend="portable"` on the API call. For a representative day,
pass it once for the whole batch:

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
assert results[1]["unmet_heat_W"] == 300_000
```

`predict_design_point`, `predict_operating_point` and `validity_bounds`
accept the same backend argument. Result paths identify the model file
actually loaded. For a side-by-side comparison of both backends, install
`pip install ".[portable]"` from the repository root. Calls that omit
`backend` use the reference joblib models.

The [TANGO handoff](docs/tango-v1.0.2.md) gives the install command for the
release tag and a batch example. The portable distribution identifies itself
as `1.0.2+portable` in pip metadata and uses the same `revorchp_sm` import.

## Design commands

The design result retains `orc_expander_fallback_probability` for compatibility
with older callers. Its value is always 0.0. The current model predicts the
displacement of each expander stage directly. TANGO should ignore this field.

HP priority for two nominal 10 kg/s modules:

```powershell
python reversible_design_ann_vopt6_wrapper.py hp --total-heating-load-mw 1.8 --total-brine-flow-kg-s 20 --T-brine-in-hp-c 65 --avg-T-amb-c 9.7 --p-brine-bar 18 --T-brine-out-min-orc-c 70
```

ORC priority searches the supported 0.5–1.0 MW HP design interval:

```powershell
python reversible_design_ann_vopt6_wrapper.py orc --total-brine-flow-kg-s 20 --T-brine-well-c 105 --avg-T-amb-c 9.7 --p-brine-bar 18 --T-brine-out-min-orc-c 70 --grid-points 201
```

The temperature mapping is `T_brine_in_HP_C = T_brine_in_ANN_C - 40`. The design module always sizes 10 kg/s; the equal split of actual plant flow is reported separately. The HP design minimum brine outlet is 45°C. Design topology uses a strict rule: pressure ratio > 8 selects two stages; ratio ≤ 8 selects one stage.

The per-module design output `acc_margin` estimates the ratio of available
air-cooled condenser area to required area at the design point. The ratio is
dimensionless. A value of 1.20 means 20% spare area relative to the requirement.
A value below 1 indicates an area shortfall.

## HP off-design command

In design and off-design, HP evaporation temperature equals the calculated
brine outlet temperature minus the offset stored under `hp_evap_approach_K`
in the corresponding model file. The predictors use 5 K when that field is
absent. The condenser approach is a separate setting.

```powershell
python hp_offdesign_surrogate_1mw_filtered_variants_vopt6.py --model models/hp_synthetic_year_surrogate_1mw_filtered_variants_vopt6_hp55_75_out35_45_sourcebalanced.joblib --T-brine-in-c 65 --p-brine-bar 18 --T-brine-out-min-c 45 --m-brine-max-kg-s 10 --heating-load-mw 0.8 --temperature-lift-K 25 --sink-deltaT-K 15 --selected-only
```

The selected variant is `inverse_cop`; `direct_w` and `pressure_hybrid` remain available. Sink supply temperature is HP brine inlet plus `temperature_lift_K`; sink return is supply minus `sink_deltaT_K`. Condensation temperature is supply plus 5 K. Minimum brine outlet is a lower operating constraint. Delivered heat is capped by requested load, source heat and fixed condenser capacity, with `Q_delivered = Q_source + W_comp`. Full available brine flow is used, matching the corrected analytical controller. Raw heat/power and pressure diagnostics remain available separately from reconciled outputs. Loads below 0.2 MW are extrapolation.

## ORC off-design command

```powershell
python orc_offdesign_surrogate_filtered_variants_vopt6.py --model models/orc_synthetic_year_surrogate_filtered_variants_vopt6.joblib --two-stage-model models/orc_synthetic_year_surrogate_filtered_variants_vopt6_two_stage.joblib --T-amb-c 9.7 --T-brine-in-c 105 --p-brine-bar 18 --T-brine-out-min-c 70 --m-brine-max-kg-s 8 --design-expander-stage-count 1
```

Use `--design-expander-stage-count 2` with the two-stage nominal hardware. Alternatively supply `--design-p-evap-bar` and `--design-p-cond-bar`; topology is determined by the **design** ratio, rather than the current operating ratio. Fixed geometry is preserved in off-design operation. Net electrical power is signed and includes generator efficiency, pump, air-condenser fan and other auxiliaries. Heat rejection includes pump shaft work. Brine source and electrical balances are reconciled explicitly.

The one-stage off-design dataset covers 3–8 kg/s of actual brine flow through the fixed 10 kg/s nominal hardware. Operation at nominal 10 kg/s is outside this surrogate's validated flow domain. The two-stage off-design dataset covers 3–10 kg/s. Nominal analytical verification and surrogate operating-domain validation are separate checks.

## Requested operating mode

TANGO selects the operating mode for each module and time step. Use
`predict_operating_point` with the inputs for that mode. A direct HP or ORC
call returns the same model output as the wrapper's `prediction` field.

```python
from revorchp_sm.api import predict_operating_point

hp = predict_operating_point(
    "HP", heating_load_W=800_000, T_brine_in_C=65, p_brine_bar=18,
    T_brine_out_min_C=45, m_brine_max_kg_s=10, temperature_lift_K=25,
    sink_deltaT_K=15,
)
orc = predict_operating_point(
    "ORC", design_expander_stage_count=2, T_amb_C=9.7, T_brine_in_C=105,
    p_brine_bar=18, T_brine_out_min_C=70, m_brine_max_kg_s=8,
)
off = predict_operating_point("OFF", heating_load_W=300_000)
```

| Requested mode | Useful heat delivered | Net electrical power (positive for export) | Unmet heat |
| --- | --- | --- | --- |
| HP | HP heat delivered | Negative compressor electricity | HP load shortfall |
| ORC | 0 W | Signed ORC net electrical power | Supplied heating load |
| OFF | 0 W | 0 W | Supplied heating load |

These quantities are returned in W as `delivered_heat_W`, `net_electric_power_W`
and `unmet_heat_W`. HP requires `heating_load_W`. In ORC and OFF, an omitted
load gives `unmet_heat_W=None`. TANGO handles backup dispatch.

In HP and ORC, the native result includes `prediction["warnings"]` and the
brine outlet temperature under `prediction["hp"]["hp_T_brine_out_C"]` or
`prediction["orc"]["orc_T_brine_out_C"]`. For ORC, supply the installed
stage count or design pressures and read `prediction["orc"]["orc_prediction_active"]`
for the operating result. Both released classifiers return
`orc_active_probability=1.0` even when the operating checks return inactive.
Read net electrical power separately to determine import or export. OFF skips
both predictors and returns `prediction=None`.

## Hourly batch predictions

`predict_batch(hourly_inputs)` evaluates one operating point per row and
returns a list in input order. Each result has the same fields, units and
warnings as the corresponding `predict_operating_point` call. TANGO sets
`requested_mode` for each row and can mix HP, ORC and OFF in one call.

```python
from revorchp_sm.api import predict_batch

hours = [
    dict(requested_mode="HP", heating_load_W=800_000, T_brine_in_C=65,
         p_brine_bar=18, T_brine_out_min_C=45, m_brine_max_kg_s=10,
         temperature_lift_K=25, sink_deltaT_K=15),
    dict(requested_mode="OFF", heating_load_W=300_000),
    dict(requested_mode="ORC", design_expander_stage_count=1, T_amb_C=9.7,
         T_brine_in_C=105, p_brine_bar=18, T_brine_out_min_C=70,
         m_brine_max_kg_s=8),
]
results = predict_batch(hours)
assert results[1]["unmet_heat_W"] == 300_000
```

A pandas DataFrame with these column names also works, e.g.
`predict_batch(pd.DataFrame(hours))` after `import pandas as pd`.
Supply the inputs for each row's mode and leave unused cells blank.
Blank cells are treated as omitted arguments, so optional inputs take
their usual defaults. Use dictionary rows to pass an explicit `None`.
Results follow row position even with a custom or repeated index.
An empty batch returns `[]`. A row that raises an exception stops the
call and the traceback identifies its zero-based position. Operating
warnings are returned with the corresponding prediction.

The three rows illustrate a reversal with one full OFF hour. TANGO schedules
at least one full OFF hour between HP and ORC operation of the same module,
in either direction. An existing full OFF hour satisfies this requirement.
The surrogate evaluates the supplied schedule one row at a time. TANGO
carries the last mode across consecutive batches. When TANGO repeats a
representative day, it also checks the transition from the last hour to the
first. For example, a day ending in HP cannot restart in ORC at midnight
without an intervening OFF hour. The OFF result reports the demand TANGO
needs to cover from another source that hour.

## Hourly plant totals and investment cost

TANGO selects each module's mode and allocates the heating load and available
brine flow. Evaluate the modules at their assigned conditions and call
`aggregate_modules` with their results for **one hour** and the demand of
the whole plant. For a time series, aggregate the modules separately at
each time step.

```python
from revorchp_sm.api import predict_operating_point
from revorchp_sm.plant import aggregate_modules, plant_capex_eur

hp_inputs = dict(T_brine_in_C=65, T_brine_out_min_C=45, p_brine_bar=18,
                 m_brine_max_kg_s=8, temperature_lift_K=25, sink_deltaT_K=15)
module_results = [
    predict_operating_point("HP", heating_load_W=700_000, **hp_inputs),
    predict_operating_point("HP", heating_load_W=700_000, **hp_inputs),
    predict_operating_point("OFF"),
]
plant = aggregate_modules(module_results, heating_load_W=1_600_000)
assert plant["unmet_heat_W"] == max(0.0, 1_600_000 - plant["delivered_heat_W"])
assert plant_capex_eur(3_000_000) == 1_800_000
```

The plant totals are `delivered_heat_W`, `net_electric_power_W` (positive
for export), `used_flow_kg_s` and `unmet_heat_W`. Unallocated demand counts
towards the shortfall. The ordered `module_results` retain each branch's
outlet temperature, flow and operating status for TANGO's mixing calculation.
The aggregation accepts results from any model with the documented fields.

`plant_capex_eur(installed_hp_capacity_W)` uses a 2026 quote of €600,000 per
MW of installed nominal HP heating capacity and returns **2026 EUR** without
inflation adjustment. Include idle modules in the installed capacity. Three
nominal 1 MW modules have an estimated CAPEX of €1.8 million, regardless of
how many operate in a particular hour. This function estimates investment only.

## Brine conditions at each module

For hourly HP and ORC calls, TANGO supplies `T_brine_in_C` and `p_brine_bar`
at the geothermal exchanger inlet and the available flow for this module in
`m_brine_max_kg_s`. For an HP downstream of direct heat extraction, pass the
temperature leaving that upstream exchanger. The 40 K conversion in the
design model applies only to its nominal design temperature mapping.

The released HP and ORC off-design bundles use a constant brine specific
heat of 4,200 J/(kg·K) in their exchanger energy balances.
The hourly result's `brine["outlet_temperature_C"]` and `brine["used_flow_kg_s"]`
give the branch outlet temperature and the flow through the module. TANGO
handles bypass mixing and reinjection. It sums the enthalpy flows of the
return streams, divides by their combined mass flow, then evaluates the
mixed temperature at the return pressure. Exclude zero-flow branches from
the sum. When the total return flow is zero there is no mixed temperature.

## Reading validity and status in Python

```python
from revorchp_sm.api import predict_operating_point, validity_bounds

limits = validity_bounds("orc_one_stage")
assert limits["declared_bounds"]["T_amb_C"]["min"] == -11.9
hour = predict_operating_point(
    "ORC", design_expander_stage_count=1, T_amb_C=-13, T_brine_in_C=105,
    p_brine_bar=18, T_brine_out_min_C=70, m_brine_max_kg_s=6,
)
assert hour["status"]["within_declared_bounds"] is False
assert hour["status"]["within_training_bounds"] is True
```

Use `validity_bounds` with `design`, `hp`, `orc_one_stage` or `orc_two_stage`.
The result gives the bounds and units for the selected hardware, its fit
limits and any fixed design conditions. For design, use
`revorchp_sm.api.predict_design_point` to read the input status and the
nominal HP source-limit flag alongside the design prediction.

| Result field in `status` | How TANGO can use it |
| --- | --- |
| `within_declared_bounds` | Check the published operating envelope. |
| `within_training_bounds` | Check the sampled feature ranges stored in the bundle. This is `None` for design. |
| `within_fit_limits` | Check the HP fitting threshold of 200 kW. An unavailable check returns `None`. |
| `extrapolated`, `violations` | Identify excursions past training or fitting limits, and inspect each violation by feature and basis. Design uses its declared limits for the extrapolation check. |
| `operating_status` | Read `active`, `partial_delivery`, `inactive` or scheduled `off` for an hourly point. Read `unmet_heat_W` for the shortfall. |

HP also reports `hp_pressure_state_supported` for reconstructed pressures
and `hp_physical_status_supported` for the classifier check. The released
HP bundle has no physical-status classifier and its predictor defaults that
flag to true. ORC reports `orc_machine_diagnostics_valid`. Unavailable
mode-specific checks are returned as `None`.

Valid numeric inputs outside a range are passed through to the predictor.
TANGO can flag those hours for a separate analytical evaluation when the same
hardware and boundary conditions are available. An OFF hour skips the domain
checks. The native prediction retains its warnings. Invalid calls raise their
usual exceptions.

## Operating domain and units for version 1.0.2

Temperatures are °C, pressures are absolute bar, heat/power are W in the Python API, mass flow is kg/s, displacement is m³/rev, areas are m², and temperature differences are K. Command options ending in `mw` use MW. Input ordering and bounds are embedded in every bundle. Warnings identify marginal extrapolation; rectangular input bounds do not establish manufacturer map validity for every possible joint condition.

- **design**: `target_load_W` 500000–1e+06, `avg_T_amb_C` -10–20, `T_brine_in_C` 95–115, `p_brine_bar` 12–24, `T_brine_out_min_C` 60–75.
- **hp**: `T_brine_in_C` 55–75, `p_brine_bar` 12–24, `T_brine_out_min_C` 35–45, `m_brine_max_kg_s` 5–12, `heating_load_W` 50000–1e+06, `T_sink_supply_C` 75–100, `sink_deltaT_K` 10–25.
- **orc_one_stage**: `T_amb_C` -11.9–34.8, `T_brine_in_C` 95–115, `p_brine_bar` 12–24, `T_brine_out_min_C` 60–75, `m_brine_max_kg_s` 3–8.
- **orc_two_stage**: `T_amb_C` -15.2–34.8, `T_brine_in_C` 95–115, `p_brine_bar` 12–24, `T_brine_out_min_C` 60–75, `m_brine_max_kg_s` 3–10.

The one-stage ORC has a provisional lower ambient limit of −11.9 °C. At colder
temperatures the predictor uses the supplied value and adds a message to
`warnings`. The one-stage bundle records −15.2 °C as its lower training bound,
so inputs below −15.2 °C also receive the existing training-range warning.
For two-stage ORC, the lower ambient limit is −15.2 °C.

### Planned dataset expansion in version 1.0.3

Version 1.0.2 uses the datasets and operating ranges above. Version 1.0.3
will follow with an expanded dataset and retrained models for a wider range
of brine inlet temperatures and pressures. The planned expansion keeps the
current per-module maximum flow for each hardware case. NTUA will publish
the revised limits with the retrained models after independent validation.

## Fresh reserved-test accuracy

Model selection used training/validation data only. Design experts retain the selected training-only fits; HP and ORC models are subsequently refitted on training+validation. Each task has 500 newly sampled test inputs frozen before label generation. HP scores cover physical requests at or above 20% nominal load, including capacity shortages. ORC scores include all physical active fresh test cases, including low or negative net power. Stress cases are separate. No cases were removed according to prediction error.

| Model | Test cases | Reported output | R² | Bundle MiB |
|---|---:|---|---:|---:|
| Design | 500 | orc_P_net_W | 0.9998 | 0.326 |
| HP off-design | 421 | hp_COP | 0.9984 | 0.299 |
| One-stage ORC off-design | 500 | orc_P_net_W | 0.9985 | 4.074 |
| Two-stage ORC off-design | 500 | orc_P_net_W | 0.9959 | 0.101 |

These scores measure agreement with the corrected thermodynamic simulator. Numerical checks do not substitute for experimental validation or establish the calibration envelope of the underlying machine maps.

## Files

- `README.md`
- `LICENSE`
- `CITATION.cff`
- `requirements.txt`
- `pyproject.toml`
- `src/revorchp_sm/__init__.py`
- `src/revorchp_sm/api.py`
- `src/revorchp_sm/domain.py`
- `src/revorchp_sm/plant.py`
- `src/revorchp_sm/bundle_io.py`
- `src/revorchp_sm/design_ann_vopt6_predictor.py`
- `src/revorchp_sm/reversible_design_ann_vopt6_wrapper.py`
- `src/revorchp_sm/hp_offdesign_surrogate_1mw_filtered_variants_vopt6.py`
- `src/revorchp_sm/orc_offdesign_surrogate_filtered_variants_vopt6.py`
- `design_ann_vopt6_predictor.py`, `reversible_design_ann_vopt6_wrapper.py`, `hp_offdesign_surrogate_1mw_filtered_variants_vopt6.py`, `orc_offdesign_surrogate_filtered_variants_vopt6.py` (entry points for the repository commands above)
- `bundle_io.py` (compatibility imports for the shared model cache)
- `models/design_ann_vopt6_module.joblib`
- `models/hp_synthetic_year_surrogate_1mw_filtered_variants_vopt6_hp55_75_out35_45_sourcebalanced.joblib`
- `models/orc_synthetic_year_surrogate_filtered_variants_vopt6.joblib`
- `models/orc_synthetic_year_surrogate_filtered_variants_vopt6_two_stage.joblib`

## Licence and citation

Apache-2.0; see LICENSE and CITATION.cff. Cite version 1.0.2 for these corrected models.
