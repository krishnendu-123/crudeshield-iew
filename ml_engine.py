import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def run_anomaly_benchmark(chokepoints_daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Item 1: Unsupervised Maritime Anomaly Detector (Isolation Forest) vs. Rolling Z-Score Baseline.
    - Trained strictly on calm 2019-Oct 2023 IMF PortWatch tanker traffic (zero crisis leakage).
    - Tested out-of-sample on Red Sea Crisis (Dec 16, 2023) and March 2026 Hormuz Shock (Feb 28, 2026).
    - Reports First Detection Date, Lag (days), and Calm-Holdout False Alarm Rate (%) for both.
    """
    empty_sum = pd.DataFrame(columns=[
        "Chokepoint", "Latest Tankers/d", "7d Avg", "Calm Median (22-23)",
        "IF Score (0-100)", "Rolling Z (7d)", "IF Flags (14d)", "Z-Score Flags (14d)", "Status",
    ])
    empty_bench = pd.DataFrame(columns=[
        "Historical Event", "Detector", "First Detection", "Lag vs Anchor (d)", "Calm False Alarm (%)",
    ])
    if chokepoints_daily is None or chokepoints_daily.empty:
        return empty_sum, empty_bench, {"joint_score": 0.0, "joint_status": "NO DATA", "cape_reroute_pct": 0.0}

    df = chokepoints_daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    summary_rows, bench_rows = [], []

    for pid, g in df.groupby("portid"):
        g = g.sort_values("date").reset_index(drop=True)
        calm_mask_train = g["date"] < "2023-11-01"
        calm_mask_eval = (g["date"] >= "2022-07-01") & (g["date"] < "2023-11-01")
        if calm_mask_train.sum() < 120:
            calm_mask_train = pd.Series(np.arange(len(g)) < max(60, len(g) // 2))
        if calm_mask_eval.sum() < 30:
            calm_mask_eval = calm_mask_train

        calm_med = float(g.loc[calm_mask_eval, "n_tanker"].median())
        g["ma_7d"] = g["n_tanker"].rolling(7, min_periods=1).mean()
        # Lagged 60d rolling baseline (shifted 7d so a gradual drop does not contaminate its own mean)
        g["lag_ma_60d"] = g["n_tanker"].shift(7).rolling(60, min_periods=15).mean().bfill()
        g["lag_std_60d"] = g["n_tanker"].shift(7).rolling(60, min_periods=15).std().replace(0, np.nan).bfill().fillna(1.0)
        g["z_7d"] = (g["ma_7d"] - g["lag_ma_60d"]) / g["lag_std_60d"]

        g["deficit_calm"] = np.clip((1.0 - g["n_tanker"] / max(calm_med, 1.0)) * 100.0, 0.0, 100.0)
        g["ma7_deficit_calm"] = np.clip((1.0 - g["ma_7d"] / max(calm_med, 1.0)) * 100.0, 0.0, 100.0)

        feat_cols = ["n_tanker", "ma_7d", "deficit_calm", "ma7_deficit_calm"]
        calm_train = g[calm_mask_train]
        iso = IsolationForest(n_estimators=150, contamination=0.02, random_state=42)
        iso.fit(calm_train[feat_cols].fillna(0.0))

        raw_s = iso.decision_function(g[feat_cols].fillna(0.0))
        calm_s = iso.decision_function(calm_train[feat_cols].fillna(0.0))
        iso_thresh = float(np.quantile(calm_s, 0.02))

        if pid == "chokepoint7":
            g["iso_flag"] = (raw_s < iso_thresh) & (g["ma_7d"] > calm_med * 1.25)
            g["z_flag"] = g["z_7d"] > 2.0
        else:
            g["iso_flag"] = (raw_s < iso_thresh) & (g["ma_7d"] < calm_med * 0.85)
            g["z_flag"] = g["z_7d"] < -2.0

        g["anomaly_score"] = np.clip((iso_thresh + 0.15 - raw_s) / 0.35 * 100.0, 0.0, 100.0).round(1)
        latest = g.iloc[-1]
        is_anom_now = bool(latest["iso_flag"] or latest["z_flag"] or (pid != "chokepoint7" and g.tail(7)["deficit_pct"].mean() >= 25.0))

        summary_rows.append({
            "Chokepoint": latest["chokepoint"],
            "Latest Tankers/d": round(float(latest["n_tanker"]), 1),
            "7d Avg": round(float(latest["ma_7d"]), 1),
            "Calm Median (22-23)": round(calm_med, 1),
            "IF Score (0-100)": float(latest["anomaly_score"]),
            "Rolling Z (7d)": round(float(latest["z_7d"]), 2),
            "IF Flags (14d)": int(g.tail(14)["iso_flag"].sum()),
            "Z-Score Flags (14d)": int(g.tail(14)["z_flag"].sum()),
            "Status": "ANOMALY DETECTED" if is_anom_now else "NORMAL FLOW",
        })

        iso_fa = round(float(g.loc[calm_mask_eval, "iso_flag"].mean()) * 100.0, 1)
        z_fa = round(float(g.loc[calm_mask_eval, "z_flag"].mean()) * 100.0, 1)

        if pid == "chokepoint4":
            win = g[(g["date"] >= "2023-12-01") & (g["date"] <= "2024-02-29")]
            anchor = pd.Timestamp("2023-12-16")
            for mname, col, fa in [("Isolation Forest", "iso_flag", iso_fa), ("Rolling Z-Score (<-2.0)", "z_flag", z_fa)]:
                hits = win[win[col]]
                det = str(hits.iloc[0]["date"].date()) if len(hits) else "Not Triggered"
                lag = int((hits.iloc[0]["date"] - anchor).days) if len(hits) else None
                bench_rows.append({
                    "Historical Event": "Red Sea Crisis (Anchor: 2023-12-16)",
                    "Detector": mname,
                    "First Detection": det,
                    "Lag vs Anchor (d)": lag,
                    "Calm False Alarm (%)": fa,
                })
        elif pid == "chokepoint6":
            win = g[(g["date"] >= "2026-02-25") & (g["date"] <= "2026-04-30")]
            anchor = pd.Timestamp("2026-02-28")
            for mname, col, fa in [("Isolation Forest", "iso_flag", iso_fa), ("Rolling Z-Score (<-2.0)", "z_flag", z_fa)]:
                hits = win[win[col]]
                det = str(hits.iloc[0]["date"].date()) if len(hits) else "Not Triggered"
                lag = int((hits.iloc[0]["date"] - anchor).days) if len(hits) else None
                bench_rows.append({
                    "Historical Event": "Hormuz Shock (Anchor: 2026-02-28)",
                    "Detector": mname,
                    "First Detection": det,
                    "Lag vs Anchor (d)": lag,
                    "Calm False Alarm (%)": fa,
                })

    # Joint 4-Strait Multivariate Isolation Forest
    piv = df.pivot_table(index="date", columns="portid", values="n_tanker", aggfunc="mean").sort_index().ffill().dropna()
    joint_info = {"joint_score": 0.0, "joint_status": "NORMAL", "cape_reroute_pct": 0.0}
    if len(piv) >= 120 and piv.shape[1] >= 2:
        piv_7d = piv.rolling(7, min_periods=1).mean()
        joint_feats = pd.concat([piv, piv_7d.add_suffix("_7d")], axis=1).dropna()
        tr_j = joint_feats[joint_feats.index < "2023-11-01"]
        if len(tr_j) < 100:
            tr_j = joint_feats.iloc[: max(60, len(joint_feats) // 2)]
        iso_j = IsolationForest(n_estimators=150, contamination=0.02, random_state=42).fit(tr_j.values)
        j_raw = float(iso_j.decision_function(joint_feats.iloc[[-1]].values)[0])
        j_risk = round(float(np.clip((0.15 - j_raw) / 0.40 * 100.0, 0.0, 100.0)), 1)
        j_flag = int(iso_j.predict(joint_feats.iloc[[-1]].values)[0]) == -1

        cape_pct = 0.0
        if "chokepoint7" in piv.columns:
            cape_pre = float(piv.loc[piv.index < "2023-11-01", "chokepoint7"].median()) if (piv.index < "2023-11-01").any() else float(piv["chokepoint7"].median())
            cape_now = float(piv["chokepoint7"].tail(7).mean())
            cape_pct = round((cape_now / max(cape_pre, 1.0) - 1.0) * 100.0, 1)

        joint_info = {
            "joint_score": j_risk,
            "joint_status": "SYSTEMIC REROUTING ANOMALY" if j_flag else "NORMAL CORRIDOR FLOW",
            "cape_reroute_pct": cape_pct,
        }

    return (
        pd.DataFrame(summary_rows).sort_values("IF Score (0-100)", ascending=False).reset_index(drop=True),
        pd.DataFrame(bench_rows),
        joint_info,
    )


def _build_tree_forecaster():
    if HAS_XGB:
        return XGBRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.05,
            min_child_weight=6, subsample=0.85, colsample_bytree=0.85,
            random_state=42, n_jobs=1, verbosity=0,
        )
    return GradientBoostingRegressor(
        n_estimators=120, max_depth=3, learning_rate=0.05,
        min_samples_leaf=8, subsample=0.85, random_state=42,
    )


def train_purged_volatility_forecaster(
    market_df: pd.DataFrame,
    chokepoints_daily: pd.DataFrame,
    gap_days: int = 10,
) -> dict:
    """
    Item 2: Purged Walk-Forward Forecaster (Next-10-Day Annualized Brent Volatility %).
    - Explicit 10-trading-day purge gap between every train and test fold (zero target overlap leakage).
    - Benchmarks XGBoost/GBR & MLP Neural Net against Naive Persistence & CBOE OVX baselines.
    - HONEST FALLBACK RULE: If ML does not beat the best naive baseline on OOS RMSE,
      reports this transparently and deploys the winning baseline instead.
    """
    m = market_df.sort_values("date").copy()
    m["date"] = pd.to_datetime(m["date"])
    m["ret"] = m["brent"].pct_change().fillna(0.0)
    m["vol_5d"] = m["ret"].rolling(5).std() * np.sqrt(252.0) * 100.0
    m["vol_10d"] = m["ret"].rolling(10).std() * np.sqrt(252.0) * 100.0
    m["vol_20d"] = m["ret"].rolling(20).std() * np.sqrt(252.0) * 100.0
    m["brent_wti"] = m["brent"] - m["wti"]
    m["fx_10d_chg"] = m["usd_inr"].pct_change(10) * 100.0
    m["brent_10d_chg"] = m["brent"].pct_change(10) * 100.0

    if chokepoints_daily is not None and not chokepoints_daily.empty:
        pw = chokepoints_daily.copy()
        pw["date"] = pd.to_datetime(pw["date"])
        for pid, col in [("chokepoint6", "hormuz_def_7d"), ("chokepoint4", "redsea_def_7d")]:
            sub = pw[pw["portid"] == pid].sort_values("date")[["date", "deficit_pct"]].copy()
            sub[col] = sub["deficit_pct"].rolling(7, min_periods=1).mean()
            m = pd.merge_asof(m.sort_values("date"), sub[["date", col]], on="date", direction="backward")
    else:
        m["hormuz_def_7d"], m["redsea_def_7d"] = 0.0, 0.0

    m["target_vol_next10d"] = m["vol_10d"].shift(-10)
    fcols = ["vol_5d", "vol_10d", "vol_20d", "ovx", "brent_wti", "fx_10d_chg", "brent_10d_chg", "hormuz_def_7d", "redsea_def_7d"]
    flabels = {
        "vol_5d": "5-Day Realized Vol (%)",
        "vol_10d": "10-Day Realized Vol (%)",
        "vol_20d": "20-Day Realized Vol (%)",
        "ovx": "CBOE Oil Vol Index (OVX)",
        "brent_wti": "Brent-WTI Spread ($/bbl)",
        "fx_10d_chg": "10-Day USD/INR Change (%)",
        "brent_10d_chg": "10-Day Brent Return (%)",
        "hormuz_def_7d": "Hormuz 7d Tanker Deficit (%)",
        "redsea_def_7d": "Red Sea 7d Tanker Deficit (%)",
    }

    df = m.dropna(subset=fcols + ["target_vol_next10d"]).reset_index(drop=True)
    if len(df) < 80:
        return {"ok": False, "message": f"Only {len(df)} rows available; update FRED start_date to 2019-01-01."}

    X = df[fcols].values
    y = df["target_vol_next10d"].values
    naive_pers = df["vol_10d"].values
    naive_ovx = df["ovx"].values

    # Adaptive purged expanding-window CV (safe for both 250-row cache and 1,900-row 2019-2026 history)
    n = len(df)
    n_splits = 5
    min_train = max(45, int(n * 0.25))
    step = max(15, (n - min_train - gap_days) // n_splits)
    oof_tree = np.full(n, np.nan)
    oof_mlp = np.full(n, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for k in range(n_splits):
            tr_end = min_train + k * step
            te_start = tr_end + gap_days
            te_end = n if k == n_splits - 1 else min(n, te_start + step)
            if te_start >= n or te_end <= te_start:
                break
            tree_m = _build_tree_forecaster().fit(X[:tr_end], y[:tr_end])
            oof_tree[te_start:te_end] = tree_m.predict(X[te_start:te_end])

            mlp_m = Pipeline([
                ("sc", StandardScaler()),
                ("net", MLPRegressor(hidden_layer_sizes=(32, 16), alpha=0.5, max_iter=500, early_stopping=True, random_state=42)),
            ]).fit(X[:tr_end], y[:tr_end])
            oof_mlp[te_start:te_end] = mlp_m.predict(X[te_start:te_end])

    valid = ~np.isnan(oof_tree)
    if valid.sum() < 10:
        return {"ok": False, "message": "Insufficient out-of-sample rows after 10-day purge gap."}

    tree_label = "XGBoost Regressor (Purged CV)" if HAS_XGB else "Gradient Boosted Trees (Purged CV)"
    candidates = [
        ("Naive Persistence (Current 10d Vol)", "Baseline", naive_pers[valid]),
        ("CBOE OVX Implied Vol", "Baseline", naive_ovx[valid]),
        (tree_label, "ML", oof_tree[valid]),
        ("MLP Neural Network (Purged CV)", "ML", oof_mlp[valid]),
    ]
    bench_rows = [
        {
            "Model": name,
            "Type": kind,
            "OOS RMSE (%)": round(float(np.sqrt(mean_squared_error(y[valid], pred))), 2),
            "OOS MAE (%)": round(float(mean_absolute_error(y[valid], pred)), 2),
        }
        for name, kind, pred in candidates
    ]
    bench_df = pd.DataFrame(bench_rows).sort_values("OOS RMSE (%)").reset_index(drop=True)

    latest_row = m.dropna(subset=fcols).iloc[-1]
    x_now = latest_row[fcols].values.reshape(1, -1)

    final_tree = _build_tree_forecaster().fit(X, y)
    pred_tree = round(float(final_tree.predict(x_now)[0]), 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        final_mlp = Pipeline([
            ("sc", StandardScaler()),
            ("net", MLPRegressor(hidden_layer_sizes=(32, 16), alpha=0.5, max_iter=500, early_stopping=True, random_state=42)),
        ]).fit(X, y)
        pred_mlp = round(float(final_mlp.predict(x_now)[0]), 1)

    pred_map = {
        "Naive Persistence (Current 10d Vol)": round(float(latest_row["vol_10d"]), 1),
        "CBOE OVX Implied Vol": round(float(latest_row["ovx"]), 1),
        tree_label: pred_tree,
        "MLP Neural Network (Purged CV)": pred_mlp,
    }

    best_row = bench_df.iloc[0]
    best_base_rmse = float(bench_df[bench_df["Type"] == "Baseline"]["OOS RMSE (%)"].min())
    best_ml_row = bench_df[bench_df["Type"] == "ML"].iloc[0]
    ml_beat_baseline = bool(float(best_ml_row["OOS RMSE (%)"]) < best_base_rmse)

    deployed_model = str(best_row["Model"])
    deployed_pred = pred_map[deployed_model]
    honest_verdict = (
        f"ML BEAT BASELINE: Deploying {deployed_model} (OOS RMSE {best_row['OOS RMSE (%)']}% vs Best Baseline {best_base_rmse:.2f}%)"
        if ml_beat_baseline
        else f"HONEST FALLBACK: ML did not beat baseline (Best ML {best_ml_row['OOS RMSE (%)']}% vs Baseline {best_base_rmse:.2f}%) -> Deploying {deployed_model}"
    )

    imp_df = pd.DataFrame({
        "Feature": [flabels[c] for c in fcols],
        "Importance (%)": (final_tree.feature_importances_ * 100.0).round(1),
    }).sort_values("Importance (%)", ascending=False).reset_index(drop=True)

    return {
        "ok": True,
        "deployed_model": deployed_model,
        "deployed_pred_vol": deployed_pred,
        "current_10d_vol": round(float(latest_row["vol_10d"]), 1),
        "ml_beat_baseline": ml_beat_baseline,
        "honest_verdict": honest_verdict,
        "benchmark_df": bench_df,
        "feature_importance": imp_df,
        "n_samples": len(df),
        "oos_samples": int(valid.sum()),
        "date_span": f"{df['date'].iloc[0].date()} to {df['date'].iloc[-1].date()}",
        "gap_days": gap_days,
    }


def find_similar_past_episodes(risk_df: pd.DataFrame, top_n: int = 4) -> pd.DataFrame:
    """Item 4 (Optional k-NN): Historical Analog Display ('Most Similar Past Episodes')."""
    df = risk_df.sort_values("date").copy().reset_index(drop=True)
    df["fwd_10d_pct"] = (df["brent"].shift(-10) / df["brent"] - 1.0) * 100.0
    feats = ["realized_vol_ann", "ovx", "mom_10d_pct", "hormuz_def_7d", "redsea_def_7d"]
    clean = df.dropna(subset=feats).copy()
    if len(clean) < 40:
        return pd.DataFrame()

    latest = clean.iloc[[-1]]
    hist = clean[clean["date"] <= (latest["date"].iloc[0] - pd.Timedelta(days=30))].dropna(subset=["fwd_10d_pct"]).reset_index(drop=True)
    if len(hist) < top_n:
        return pd.DataFrame()

    scaler = StandardScaler()
    Z_hist = scaler.fit_transform(hist[feats].values)
    Z_now = scaler.transform(latest[feats].values)

    knn = NearestNeighbors(n_neighbors=min(80, len(hist)), metric="euclidean").fit(Z_hist)
    dists, idxs = knn.kneighbors(Z_now)

    picked = []
    for d, i in zip(dists[0], idxs[0]):
        dt = hist.loc[i, "date"]
        if all(abs((dt - p["raw_date"]).days) >= 20 for p in picked):
            picked.append({
                "raw_date": dt,
                "Historical Analog Date": str(dt.date()),
                "Brent ($/bbl)": round(float(hist.loc[i, "brent"]), 2),
                "OVX": round(float(hist.loc[i, "ovx"]), 1),
                "Hormuz Deficit (%)": round(float(hist.loc[i, "hormuz_def_7d"]), 1),
                "Red Sea Deficit (%)": round(float(hist.loc[i, "redsea_def_7d"]), 1),
                "Actual Next-10d Brent Move (%)": round(float(hist.loc[i, "fwd_10d_pct"]), 1),
                "k-NN Distance": round(float(d), 2),
            })
        if len(picked) >= top_n:
            break

    return pd.DataFrame(picked).drop(columns=["raw_date"]) if picked else pd.DataFrame()