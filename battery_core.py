"""
battery_core.py  -  pure-Python logic for the EV Battery Streamlit app.
Everything here is lifted from your two notebooks (feature extraction, SOH, RUL,
models) and from the report (LOBO validation, split-ratio stability, SHAP).
No Streamlit imports, so you can test/import it anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:  # xgboost not installed -> graceful fallback
    HAS_XGB = False

try:
    import shap  # noqa: F401
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]

# Feature sets
SENSOR_FEATURES = ["voltage_mean", "voltage_max", "current_mean", "temp_mean", "time_total"]
NOTEBOOK_FEATURES = SENSOR_FEATURES + ["battery_age_pct", "temp_voltage_ratio"]  # multi-battery notebook
FEATURE_SETS = {
    "Sensor-only (recommended, no leakage)": SENSOR_FEATURES,
    "Multi-battery notebook set (+ age %, T/V ratio)": NOTEBOOK_FEATURES,
}


# --------------------------------------------------------------------------- #
# 1. Loading  (same logic as extract_battery_features in multi-battery notebook)
# --------------------------------------------------------------------------- #
def extract_battery_features(source, battery_name: str) -> pd.DataFrame:
    """`source` = path to a NASA .mat file OR a file-like object (uploaded file)."""
    battery = loadmat(source)
    cycles = battery[battery_name][0, 0]["cycle"]
    rows, k = [], 0
    for i in range(cycles.shape[1]):
        cyc = cycles[0, i]
        if cyc["type"][0] != "discharge":
            continue
        k += 1
        d = cyc["data"]
        volt = d["Voltage_measured"][0, 0].flatten()
        curr = d["Current_measured"][0, 0].flatten()
        temp = d["Temperature_measured"][0, 0].flatten()
        time = d["Time"][0, 0].flatten()
        cap = float(d["Capacity"][0, 0][0, 0])
        rows.append(
            dict(
                battery_id=battery_name, cycle_number=k,
                voltage_mean=volt.mean(), voltage_max=volt.max(),
                current_mean=curr.mean(), temp_mean=temp.mean(),
                capacity=cap, time_total=time.max(),
            )
        )
    return pd.DataFrame(rows)


def generate_demo_batteries(seed: int = 7) -> pd.DataFrame:
    """Synthetic stand-in shaped like NASA B0005/6/7/18 discharge-cycle features."""
    spec = {  # name: (n_cycles, initial Ah, final Ah, curvature)
        "B0005": (168, 1.856, 1.287, 1.15),
        "B0006": (168, 2.035, 1.185, 1.00),
        "B0007": (168, 1.891, 1.432, 1.25),
        "B0018": (132, 1.855, 1.341, 1.10),
    }
    frames = []
    for j, (name, (n, c0, c1, p)) in enumerate(spec.items()):
        rng = np.random.default_rng(seed + j)
        k = np.arange(n)
        frac = k / (n - 1)
        noise = np.convolve(rng.normal(0, 0.012, n + 4), np.ones(5) / 5, mode="valid")
        cap = c0 - (c0 - c1) * frac ** p + noise
        fade = 1 - cap / c0
        frames.append(pd.DataFrame(dict(
            battery_id=name, cycle_number=k + 1, capacity=cap,
            time_total=cap / 2.0 * 3600 + rng.normal(0, 8, n),
            voltage_mean=3.52 - 0.45 * fade + rng.normal(0, 0.004, n),
            voltage_max=4.19 + rng.normal(0, 0.003, n),
            current_mean=-1.83 + rng.normal(0, 0.004, n),
            temp_mean=32.0 + 8.0 * fade + rng.normal(0, 0.25, n),
        )))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# 2. Targets & engineered features
# --------------------------------------------------------------------------- #
def build_dataset(raw: pd.DataFrame, eol_threshold: float = 80.0) -> pd.DataFrame:
    df = raw.sort_values(["battery_id", "cycle_number"]).reset_index(drop=True).copy()
    g = df.groupby("battery_id")
    df["SOH"] = g["capacity"].transform(lambda x: x / x.iloc[0] * 100)
    df["SOH_smooth"] = g["SOH"].transform(lambda x: x.rolling(5, min_periods=1).mean())
    df["battery_age_pct"] = g["cycle_number"].transform(lambda x: x / x.max())
    df["capacity_fade_rate"] = g["capacity"].diff()
    df["temp_voltage_ratio"] = df["temp_mean"] / df["voltage_mean"]

    eol = {}
    for b, d in df.groupby("battery_id"):
        hit = d[d["SOH"] <= eol_threshold]
        eol[b] = int(hit["cycle_number"].iloc[0]) if len(hit) else np.nan
    df["eol_cycle"] = df["battery_id"].map(eol)
    # RUL only defined up to EOL (as in the notebook: rows with cycle <= EOL)
    df["RUL"] = np.where(df["cycle_number"] <= df["eol_cycle"], df["eol_cycle"] - df["cycle_number"], np.nan)
    df["maintenance_status"] = df["SOH"].apply(maintenance_status)
    return df


def maintenance_status(soh: float) -> str:
    if soh >= 90:
        return "Healthy"
    if soh >= 80:
        return "Monitor"
    if soh >= 70:
        return "Maintenance Required"
    return "Replace Soon"


# --------------------------------------------------------------------------- #
# 3. Models & metrics
# --------------------------------------------------------------------------- #
def make_models(seed: int = 42) -> dict:
    if HAS_XGB:
        boost = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=seed)
        boost_name = "XGBoost"
    else:
        boost = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=seed)
        boost_name = "XGBoost"  # same label so the UI is stable; app shows a note when xgboost is missing
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1),
        boost_name: boost,
        "SVR (Linear)": make_pipeline(StandardScaler(), SVR(kernel="linear")),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10, gamma="scale")),
    }


def metrics(y_true, y_pred) -> dict:
    return dict(
        MAE=mean_absolute_error(y_true, y_pred),
        RMSE=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        R2=r2_score(y_true, y_pred),
    )


def _clean(df, features, target):
    d = df.dropna(subset=features + [target])
    return d[features], d[target], d


def evaluate_split(df, features, target, model_names, test_size=0.2, seed=42):
    """Random train/test split on the pooled data (your multi-battery notebook)."""
    X, y, _ = _clean(df, features, target)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed)
    rows, preds = [], {}
    for name, model in make_models(seed).items():
        if name not in model_names:
            continue
        model.fit(Xtr, ytr)
        p = model.predict(Xte)
        rows.append({"Model": name, **metrics(yte, p)})
        preds[name] = p
    res = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
    return res, yte.to_numpy(), preds


def split_sensitivity(df, features, target, model_names, ratios=(0.1, 0.2, 0.3, 0.4, 0.5), seed=42):
    """R2 vs held-out fraction  (report Fig. 2.5.5)."""
    rows = []
    for r in ratios:
        res, *_ = evaluate_split(df, features, target, model_names, r, seed)
        for _, x in res.iterrows():
            rows.append({"test_size": r, "Model": x["Model"], "R2": x["R2"]})
    return pd.DataFrame(rows)


def lobo(df, features, target, model_names, seed=42):
    """Leave-One-Battery-Out validation (report Fig. 2.5.7)."""
    _, _, d = _clean(df, features, target)
    rows = []
    for held in sorted(d["battery_id"].unique()):
        tr, te = d[d["battery_id"] != held], d[d["battery_id"] == held]
        if len(tr) == 0 or len(te) < 2:
            continue
        for name, model in make_models(seed).items():
            if name not in model_names:
                continue
            model.fit(tr[features], tr[target])
            rows.append({"Held-out battery": held, "Model": name, **metrics(te[target], model.predict(te[features]))})
    return pd.DataFrame(rows)


def setting_comparison(df, features, target, model_names, seed=42):
    """Single-battery vs multi-battery vs LOBO  (report Fig. 2.5.6)."""
    first = sorted(df["battery_id"].unique())[0]
    single, _, _ = evaluate_split(df[df["battery_id"] == first], features, target, model_names, 0.2, seed)
    multi, _, _ = evaluate_split(df, features, target, model_names, 0.2, seed)
    lb = lobo(df, features, target, model_names, seed).groupby("Model")["R2"].mean().reset_index()
    out = []
    for label, t in [(f"Single ({first})", single), ("Multi-battery", multi), ("LOBO (mean)", lb)]:
        for _, r in t.iterrows():
            out.append({"Setting": label, "Model": r["Model"], "R2": r["R2"]})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# 4. Explainability
# --------------------------------------------------------------------------- #
TREE_MODELS = {"Decision Tree", "Random Forest", "XGBoost"}


def fit_for_explain(df, features, target, model_name, seed=42):
    X, y, _ = _clean(df, features, target)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = make_models(seed)[model_name].fit(Xtr, ytr)
    return model, Xtr, Xte, yte


def importance_table(model, model_name, Xte, yte, seed=42):
    """SHAP mean|value| for tree models when shap is installed, else permutation importance."""
    if HAS_SHAP and model_name in TREE_MODELS:
        import shap
        sv = shap.TreeExplainer(model).shap_values(Xte)
        imp = np.abs(sv).mean(axis=0)
        return pd.DataFrame({"Feature": Xte.columns, "Importance": imp}).sort_values("Importance", ascending=False), sv, "SHAP (mean |value|)"
    pi = permutation_importance(model, Xte, yte, n_repeats=15, random_state=seed)
    t = pd.DataFrame({"Feature": Xte.columns, "Importance": pi.importances_mean})
    return t.sort_values("Importance", ascending=False), None, "Permutation importance (drop in R²)"


# --------------------------------------------------------------------------- #
# 5. Deployed-style predictor (train on everything, predict one cycle)
# --------------------------------------------------------------------------- #
def train_final(df, features, target, model_name, seed=42):
    X, y, _ = _clean(df, features, target)
    return make_models(seed)[model_name].fit(X, y)
