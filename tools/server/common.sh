# Shared paths for the retrain steps (sourced by the step scripts). Phase 1b names (v4).
R=$HOME/Geospatial-Urban-Flood-Analytics
PY=$R/.venvs/urbanflow-training-server/bin/python
FIX=$HOME/urbanflow_fix
W=$HOME/urbanflow_train_v3
P1B=$FIX/phase1b
WATER=$P1B/water_bodies_bengaluru.parquet          # step 0: OSM water share per hex (lakes)
CALIB=calib_v4                                     # step 1: calibration grid with pit filling + lakes
DRYCFG=$P1B/config_dryrun_v4.yaml                  # step 2: dry-run pick, checked before it is applied
PLAUS=$FIX/plausibility_2022_v4                    # step 2: .json + .log
V4=$R/local_stage/data/hydrologic_components_v4    # step 3: regenerated hazard years + labels
V4_LABELS=$V4/bengaluru/openmeteo
EXP=gatv2_lead3_v4                                 # step 5: experiment name
LEAD=3                                             # step 5: forecast lead (hours)
RUNS=$R/local_stage/data/experiments/model_outputs/openmeteo
