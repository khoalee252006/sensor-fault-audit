"""Missing values per dataset, for the dataset-characteristics table requested by reviewer 4 (camera-ready,
2026-12-27). Loads every dataset of both studies through trust.datasets (the code the testbed used) and counts
missing entries in the model inputs and the target after the loader's own cleaning. Together with the loader
rules (documented in trust/datasets.py and summarised in the table), this shows that no model saw a missing value.
Writes results/camera_ready/datasets_missing.json (new path). Reads data/ only; nothing is downloaded if present.
usage: python scripts/31_dataset_missing.py"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from trust import datasets as D

NAMES = ["airquality", "appliances_energy", "beijing_pm25", "cmapss_fd001_fd003", "cmapss_fd002", "cmapss_fd002_fd004",
         "cmapss_fd004", "gas_drift", "gas_turbine_nox", "household_power", "hydraulic_valve"] + \
        [f"intel_lab_m{m}" for m in D.INTEL_TARGETS] + \
        ["steel_energy", "tetouan_power", "uav_power_v1", "uci_har_stairs", "acs_income", "bike_sharing", "credit_fraud",
         "diabetes_readmission", "elec2", "telco_churn"] + [f"purpleair_{g.lower()}" for g in D.PA_GROUPS]

out = {}
for n in NAMES:
    t0 = time.time()
    ds = D.load(n)
    X = np.asarray(ds.X, float); y = np.asarray(ds.y, float)
    out[n] = dict(rows=int(len(y)), d=int(X.shape[1]), n_cont=len(ds.cont), task=ds.task,
                  missing_X=int(np.isnan(X).sum()), missing_y=int(np.isnan(y).sum()))
    print(f"{n:26s} rows {len(y):7d} d {X.shape[1]:3d} cont {len(ds.cont):3d} missing X {out[n]['missing_X']} "
          f"y {out[n]['missing_y']}  ({time.time() - t0:.0f} s)", flush=True)
os.makedirs("results/camera_ready", exist_ok=True)
json.dump(out, open("results/camera_ready/datasets_missing.json", "w"), indent=1)
