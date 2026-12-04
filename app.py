"""
EV Battery Lifecycle Intelligence  -  Streamlit app
Run:  streamlit run app.py
Data: NASA B0005/B0006/B0007/B0018 .mat files from a folder (default: ./data).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import battery_core as bc

st.set_page_config(page_title="EV Battery Intelligence", page_icon="🔋", layout="wide")
STATUS_COLORS = {"Healthy": "#2e9e5b", "Monitor": "#e0a800", "Maintenance Required": "#e8741a", "Replace Soon": "#d03b3b"}
ALL_MODELS = list(bc.make_models().keys())


# ----------------------------- data loading ------------------------------ #
@st.cache_data(show_spinner="Parsing .mat files (can take a minute)...")
def load_folder(folder: str):
    frames, missing = [], []
    for b in bc.BATTERIES:
        p = Path(folder) / f"{b}.mat"
        if p.exists():
            frames.append(bc.extract_battery_features(str(p), b))
        else:
            missing.append(b)
    return (pd.concat(frames, ignore_index=True) if frames else None), missing


# ------------------------------ cached ML -------------------------------- #
@st.cache_data(show_spinner="Training models...")
def run_eval(df, features, target, models, test_size, seed):
    return bc.evaluate_split(df, list(features), target, list(models), test_size, seed)


@st.cache_data(show_spinner="Running split-ratio sweep...")
def run_sweep(df, features, target, models, seed):
    return bc.split_sensitivity(df, list(features), target, list(models), seed=seed)


@st.cache_data(show_spinner="Running Leave-One-Battery-Out...")
def run_lobo(df, features, target, models, seed):
    return bc.lobo(df, list(features), target, list(models), seed)


@st.cache_data(show_spinner="Comparing single / multi / LOBO...")
def run_settings(df, features, target, models, seed):
    return bc.setting_comparison(df, list(features), target, list(models), seed)


@st.cache_data(show_spinner="Fitting final model...")
def get_final(df, features, target, model_name, seed):
    return bc.train_final(df, list(features), target, model_name, seed)


# ------------------------------- sidebar --------------------------------- #
st.sidebar.title("🔋 EV Battery Intelligence")
st.sidebar.subheader("Data source: NASA .mat folder")
folder = st.sidebar.text_input("Folder containing B0005.mat, B0006.mat, B0007.mat, B0018.mat", "data")
raw, demo = None, False
if Path(folder).is_dir():
    raw, missing = load_folder(folder)
    if missing:
        st.sidebar.warning(f"Not found in folder: {', '.join(missing)}")
else:
    st.sidebar.error("Folder not found.")

if raw is None or raw.empty:
    st.title("EV Battery Lifecycle Intelligence")
    st.info("Enter the folder that contains your NASA .mat files (B0005, B0006, B0007, B0018) in the sidebar.")
    st.stop()

eol_thr = st.sidebar.slider("End-of-life SOH threshold (%)", 60, 90, 80)
fs_name = st.sidebar.selectbox("Feature set", list(bc.FEATURE_SETS))
features = tuple(bc.FEATURE_SETS[fs_name])
seed = st.sidebar.number_input("Random seed", value=42, step=1)
df = bc.build_dataset(raw, eol_thr)
batteries = sorted(df["battery_id"].unique())

if not bc.HAS_XGB:
    st.sidebar.caption("xgboost not installed: 'XGBoost' uses sklearn GradientBoosting. `pip install xgboost`.")
if not bc.HAS_SHAP:
    st.sidebar.caption("shap not installed: explainability uses permutation importance. `pip install shap`.")
if "battery_age_pct" in features:
    st.sidebar.warning("battery_age_pct uses each battery's final cycle count, so it is not known for a live battery.")

st.title("🔋 Explainable Battery Lifecycle Intelligence")
st.caption("SOH & RUL prediction on the NASA PCoE battery aging dataset (B0005, B0006, B0007, B0018)")
if demo:
    st.warning("Showing **synthetic demo data** shaped like the NASA cells. Numbers here are not your real results.")

tabs = st.tabs(["Overview", "Degradation", "Model lab", "Generalisation (LOBO)", "Explainability", "Predict & maintain"])

# ------------------------------- Overview -------------------------------- #
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Batteries", len(batteries))
    c[1].metric("Discharge cycles", len(df))
    c[2].metric("Mean initial capacity", f"{df.groupby('battery_id')['capacity'].first().mean():.3f} Ah")
    c[3].metric(f"EOL (SOH ≤ {eol_thr}%)", ", ".join(f"{b}: {int(e)}" if e == e else f"{b}: -" for b, e in df.groupby("battery_id")["eol_cycle"].first().items()))
    st.dataframe(df.drop(columns=["maintenance_status"]).round(4), use_container_width=True, height=320)
    st.download_button("Download processed dataset (CSV)", df.to_csv(index=False), "battery_features.csv", "text/csv")

# ------------------------------ Degradation ------------------------------ #
with tabs[1]:
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for b, d in df.groupby("battery_id"):
        ax.plot(d["cycle_number"], d["SOH"], label=b)
    ax.axhline(eol_thr, color="red", ls="--", label=f"{eol_thr}% EOL")
    ax.set(xlabel="Discharge cycle", ylabel="SOH (%)", title="SOH degradation"); ax.grid(alpha=.3); ax.legend()
    c1.pyplot(fig)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for b, d in df.groupby("battery_id"):
        ax.plot(d["cycle_number"], d["capacity"], label=b)
    ax.set(xlabel="Discharge cycle", ylabel="Capacity (Ah)", title="Capacity fade"); ax.grid(alpha=.3); ax.legend()
    c2.pyplot(fig)

    c1, c2 = st.columns(2)
    sel = c1.selectbox("Battery for raw vs smoothed SOH", batteries)
    d = df[df["battery_id"] == sel]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(d["cycle_number"], d["SOH"], alpha=.6, label="Raw SOH")
    ax.plot(d["cycle_number"], d["SOH_smooth"], lw=2, label="Smoothed (5-cycle mean)")
    ax.axhline(eol_thr, color="red", ls="--"); ax.set(xlabel="Cycle", ylabel="SOH (%)", title=sel); ax.grid(alpha=.3); ax.legend()
    c1.pyplot(fig)

    order = ["Healthy", "Monitor", "Maintenance Required", "Replace Soon"]
    counts = df["maintenance_status"].value_counts().reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(order, counts.values, color=[STATUS_COLORS[o] for o in order])
    ax.set(title="Maintenance categories (all cycles)", ylabel="Cycles"); plt.setp(ax.get_xticklabels(), rotation=15)
    c2.pyplot(fig)

    num = df[["SOH", "capacity", "voltage_mean", "voltage_max", "current_mean", "temp_mean", "time_total"]].corr()
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    im = ax.imshow(num, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num))); ax.set_xticklabels(num.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(num))); ax.set_yticklabels(num.columns)
    for i in range(len(num)):
        for j in range(len(num)):
            ax.text(j, i, f"{num.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title("Feature correlation")
    st.pyplot(fig)

# ------------------------------- Model lab ------------------------------- #
with tabs[2]:
    c1, c2, c3 = st.columns([1, 2, 1])
    target = c1.radio("Target", ["SOH", "RUL"], horizontal=True)
    models = tuple(c2.multiselect("Models", ALL_MODELS, default=ALL_MODELS))
    test_size = c3.slider("Test fraction", 0.1, 0.5, 0.2, 0.05)
    if not models:
        st.stop()
    res, y_te, preds = run_eval(df, features, target, models, test_size, seed)
    st.dataframe(res.round(4), use_container_width=True, hide_index=True)
    best = res.iloc[0]["Model"]
    view = st.selectbox("Inspect model", list(res["Model"]), index=0)
    c1, c2, c3 = st.columns(3)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.bar(res["Model"], res["R2"]); ax.set(title="R² by model", ylim=(max(0, res["R2"].min() - .05), 1.0)); plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    c1.pyplot(fig)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.scatter(y_te, preds[view], alpha=.6)
    ax.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], "r--"); ax.set(xlabel=f"Actual {target}", ylabel=f"Predicted {target}", title=f"{view}: actual vs predicted")
    c2.pyplot(fig)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.hist(y_te - preds[view], bins=25); ax.set(title="Error distribution", xlabel="Actual − predicted")
    c3.pyplot(fig)
    st.caption(f"Best model on this split: **{best}**. Random splits mix cycles from the same battery in train and test, so these numbers are optimistic. Check the LOBO tab.")
    if st.button("Run split-ratio sweep (R² vs test fraction)"):
        sw = run_sweep(df, features, target, models, seed)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for m, d in sw.groupby("Model"):
            ax.plot(d["test_size"], d["R2"], marker="o", label=m)
        ax.set(xlabel="Test fraction", ylabel="R²", title="R² stability across split ratios"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        st.pyplot(fig)

# --------------------------------- LOBO ---------------------------------- #
with tabs[3]:
    st.write("Train on all batteries except one, test on the held-out battery. Repeat for each. This is the honest generalisation test from your report.")
    c1, c2 = st.columns([1, 3])
    t_l = c1.radio("Target ", ["SOH", "RUL"], horizontal=True)
    m_l = tuple(c2.multiselect("Models ", ALL_MODELS, default=["Linear Regression", "Random Forest", "XGBoost", "SVR (RBF)"]))
    if st.button("Run LOBO + single/multi/LOBO comparison") and m_l:
        lb = run_lobo(df, features, t_l, m_l, seed)
        piv = lb.pivot(index="Held-out battery", columns="Model", values="R2")
        st.subheader("R² per held-out battery"); st.dataframe(piv.round(4), use_container_width=True)
        st.subheader("MAE per held-out battery"); st.dataframe(lb.pivot(index="Held-out battery", columns="Model", values="MAE").round(3), use_container_width=True)
        sc = run_settings(df, features, t_l, m_l, seed)
        p2 = sc.pivot(index="Model", columns="Setting", values="R2")
        fig, ax = plt.subplots(figsize=(8, 4)); p2.plot.bar(ax=ax)
        ax.set(ylabel="R²", title="Single vs multi-battery vs LOBO"); ax.grid(alpha=.3, axis="y"); plt.setp(ax.get_xticklabels(), rotation=0)
        st.pyplot(fig)

# ----------------------------- Explainability ---------------------------- #
with tabs[4]:
    c1, c2 = st.columns(2)
    t_e = c1.radio("Target  ", ["SOH", "RUL"], horizontal=True)
    m_e = c2.selectbox("Model  ", sorted(bc.TREE_MODELS) if bc.HAS_SHAP else ALL_MODELS, index=1)
    model, Xtr, Xte, yte = bc.fit_for_explain(df, list(features), t_e, m_e, seed)
    imp, sv, label = bc.importance_table(model, m_e, Xte, yte, seed)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(imp["Feature"][::-1], imp["Importance"][::-1]); ax.set(title=label)
    st.pyplot(fig)
    if sv is not None:
        import shap
        st.subheader("SHAP summary (direction & magnitude)")
        shap.summary_plot(sv, Xte, show=False); st.pyplot(plt.gcf()); plt.close("all")
        dep = st.selectbox("Dependence plot feature", list(features))
        shap.dependence_plot(dep, sv, Xte, show=False); st.pyplot(plt.gcf()); plt.close("all")
    else:
        st.info("Install `shap` (and use a tree model) for the beeswarm and dependence plots.")

# ---------------------------- Predict & maintain -------------------------- #
with tabs[5]:
    st.write("Pick a real cycle to load its values, or move the sliders to try a hypothetical discharge cycle.")
    c1, c2, c3 = st.columns(3)
    mdl = c1.selectbox("Model", ALL_MODELS, index=2, key="pm")
    b = c2.selectbox("Load from battery", batteries)
    nmax = int(df[df["battery_id"] == b]["cycle_number"].max())
    cyc = c3.slider("Cycle", 1, nmax, min(50, nmax))
    row = df[(df["battery_id"] == b) & (df["cycle_number"] == cyc)].iloc[0]
    vals, cols = {}, st.columns(3)
    for i, f in enumerate(features):
        if f == "temp_voltage_ratio":
            continue
        lo, hi = float(df[f].min()), float(df[f].max())
        pad = (hi - lo) * 0.05 or 0.01
        vals[f] = cols[i % 3].slider(f, lo - pad, hi + pad, float(row[f]), key=f"{f}_{b}_{cyc}", format="%.4f")
    if "temp_voltage_ratio" in features:
        vals["temp_voltage_ratio"] = vals["temp_mean"] / vals["voltage_mean"]
    x = pd.DataFrame([[vals[f] for f in features]], columns=list(features))
    soh_hat = float(get_final(df, features, "SOH", mdl, seed).predict(x)[0])
    rul_hat = max(0.0, float(get_final(df, features, "RUL", mdl, seed).predict(x)[0]))
    status = bc.maintenance_status(soh_hat)
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted SOH", f"{soh_hat:.1f}%", f"{soh_hat - row['SOH']:+.2f} vs actual {row['SOH']:.1f}%", delta_color="off")
    m2.metric("Predicted RUL", f"{rul_hat:.0f} cycles", f"actual {row['RUL']:.0f}" if row["RUL"] == row["RUL"] else "past EOL", delta_color="off")
    m3.markdown(f"<div style='padding:14px;border-radius:8px;background:{STATUS_COLORS[status]};color:white;text-align:center;font-weight:600;font-size:18px'>{status}</div>", unsafe_allow_html=True)
    st.progress(min(max(soh_hat / 100, 0), 1.0), text=f"Health: {soh_hat:.1f}%  (EOL at {eol_thr}%)")
    st.caption("This cycle's own row was part of the training data, so the comparison is a demo of the runner, not a held-out test. Use the LOBO tab for that.")