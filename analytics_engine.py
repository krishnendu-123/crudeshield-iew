import numpy as np
import pandas as pd
import networkx as nx


def compute_effective_diversification(assays_df: pd.DataFrame) -> dict:
    """
    Inverse Herfindahl-Hirschman Index (1 / sum(s_i^2)) across active TradeStat import shares:
    Nominal suppliers -> Shared sea lanes (chokepoints) -> Sanctions/payment rails.
    """
    active = assays_df[assays_df["current_share"] > 1e-6].copy()
    if active.empty:
        active = assays_df.copy()

    w_sup = active.groupby("supplier")["current_share"].sum()
    w_sup = w_sup / w_sup.sum()
    n_nominal = 1.0 / np.sum(w_sup.values ** 2)

    w_choke = active.groupby("chokepoint")["current_share"].sum()
    w_choke = w_choke / w_choke.sum()
    n_chokepoint = 1.0 / np.sum(w_choke.values ** 2)

    bucket = np.where(
        active["sanctions_rail"] != "Clean USD",
        "Sanctions/Non-USD",
        active["chokepoint"],
    )
    w_comb = active.groupby(bucket)["current_share"].sum()
    w_comb = w_comb / w_comb.sum()
    n_stress = 1.0 / np.sum(w_comb.values ** 2)

    return {
        "nominal_count": int(active["supplier"].nunique()),
        "n_eff_suppliers": round(float(n_nominal), 2),
        "n_eff_chokepoints": round(float(n_chokepoint), 2),
        "n_eff_stress": round(float(n_stress), 2),
        "chokepoint_breakdown": (w_choke * 100).round(1).to_dict(),
    }


def build_contagion_graph(
    trigger_node: str = "Strait of Hormuz",
    shock_intensity: float = 0.60,
    assays_df: pd.DataFrame = None,
    refineries_df: pd.DataFrame = None,
) -> tuple:
    """
    3-hop Supply-Chain Dependency Graph (NetworkX):
    Chokepoint -> Active Crude Grade (TradeStat share) -> Refinery Cluster (metallurgy compatibility).
    """
    G = nx.DiGraph()
    if assays_df is None or refineries_df is None or assays_df.empty or refineries_df.empty:
        return G, pd.DataFrame(columns=["cluster", "exposure_pct", "path"])

    active = assays_df[assays_df["current_share"] > 1e-6].copy()
    clusters = sorted(refineries_df["cluster"].unique().tolist())

    for choke, grp in active.groupby("chokepoint"):
        choke_total = float(grp["current_share"].sum())
        for _, cr in grp.iterrows():
            w_edge = float(cr["current_share"]) / max(choke_total, 1e-6)
            G.add_edge(choke, cr["grade"], weight=round(max(w_edge, 0.05), 3))
            voy_w = float(np.clip(cr["voyage_days"] / max(active["voyage_days"].max(), 1.0), 0.1, 1.0))
            G.add_edge("Global Freight", cr["grade"], weight=round(voy_w, 3))

    for cluster, rgrp in refineries_df.groupby("cluster"):
        tot_cap = float(rgrp["cap_kbd"].sum())
        for _, cr in active.iterrows():
            compat = rgrp[
                (rgrp["api_min"] <= cr["api"])
                & (cr["api"] <= rgrp["api_max"])
                & (cr["sulphur"] <= rgrp["max_sulphur"])
                & (cr["tan"] <= rgrp["max_tan"])
                & (cr["v_ni"] <= rgrp["max_v_ni"])
            ]
            cap_frac = float(compat["cap_kbd"].sum()) / max(tot_cap, 1e-6)
            if cap_frac > 0:
                edge_w = float(np.clip(cap_frac * (0.5 + cr["current_share"] * 2.0), 0.05, 1.0))
                G.add_edge(cr["grade"], cluster, weight=round(edge_w, 3))

    if "Strait of Hormuz" in G and "Bypass Hormuz" in G:
        G.add_edge("Strait of Hormuz", "Bypass Hormuz", weight=0.5)
    if "Strait of Hormuz" in G and "Global Freight" in G:
        G.add_edge("Strait of Hormuz", "Global Freight", weight=0.6)

    top_paths = []
    for c in clusters:
        if trigger_node in G and c in G and nx.has_path(G, trigger_node, c):
            best_score, best_path = 0.0, []
            for path in nx.all_simple_paths(G, trigger_node, c, cutoff=4):
                trans = shock_intensity
                for a, b in zip(path[:-1], path[1:]):
                    trans *= G[a][b]["weight"]
                if trans > best_score:
                    best_score, best_path = trans, path
            top_paths.append({
                "cluster": c,
                "exposure_pct": round(min(best_score * 100.0, 99.0), 1),
                "path": " -> ".join(best_path),
            })
        else:
            top_paths.append({"cluster": c, "exposure_pct": 0.0, "path": f"No direct corridor path from {trigger_node}"})

    return G, pd.DataFrame(top_paths).sort_values("exposure_pct", ascending=False).reset_index(drop=True)


def compute_market_risk_signals(
    market_df: pd.DataFrame,
    chokepoints_daily: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    P1-Fixed Causal Maritime + Market Regime Engine (zero look-ahead):
    Fuses IMF PortWatch 7-day Hormuz & Red Sea deficits with calm-calibrated market stress.
    """
    df = market_df.sort_values("date").copy().reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    ret = df["icb_usd"].pct_change().fillna(0.0)
    vol_20d = ret.rolling(20, min_periods=5).std().fillna(ret.std() if len(ret) > 1 else 0.01)
    vol_ann = vol_20d * np.sqrt(252.0) * 100.0
    mom_10d = df["icb_usd"].pct_change(10).fillna(0.0) * 100.0

    pred = df["icb_usd"].shift(1).fillna(df["icb_usd"].iloc[0])
    band_half = 1.645 * vol_20d * pred
    df["band_upper"] = (pred + band_half).round(2)
    df["band_lower"] = np.maximum(0.0, pred - band_half).round(2)
    df["realized_vol_ann"] = vol_ann.round(1)
    df["mom_10d_pct"] = mom_10d.round(2)

    if chokepoints_daily is not None and not chokepoints_daily.empty:
        pw = chokepoints_daily.copy()
        pw["date"] = pd.to_datetime(pw["date"])
        for pid, col in [("chokepoint6", "hormuz_def_7d"), ("chokepoint4", "redsea_def_7d")]:
            sub = pw[pw["portid"] == pid].sort_values("date")[["date", "deficit_pct"]].copy()
            sub[col] = sub["deficit_pct"].rolling(7, min_periods=1).mean()
            df = pd.merge_asof(df.sort_values("date"), sub[["date", col]], on="date", direction="backward")
        df["hormuz_def_7d"] = df["hormuz_def_7d"].fillna(0.0).round(1)
        df["redsea_def_7d"] = df["redsea_def_7d"].fillna(0.0).round(1)
    else:
        df["hormuz_def_7d"] = 0.0
        df["redsea_def_7d"] = 0.0

    calm = df[(df["date"] >= "2022-07-01") & (df["date"] < "2023-11-01")]
    if len(calm) < 60:
        calm = df[df["date"] < "2026-02-27"]
    if len(calm) < 20:
        calm = df

    ovx_90, ovx_98 = float(calm["ovx"].quantile(0.90)), float(calm["ovx"].quantile(0.98))
    vol_90, vol_98 = float(calm["realized_vol_ann"].quantile(0.90)), float(calm["realized_vol_ann"].quantile(0.98))

    mkt_score = (
        0.5 * np.clip((df["ovx"] - ovx_90) / max(ovx_98 - ovx_90, 5.0), 0.0, 1.5)
        + 0.5 * np.clip((df["realized_vol_ann"] - vol_90) / max(vol_98 - vol_90, 5.0), 0.0, 1.5)
    ) * 50.0
    mar_score = np.maximum(df["hormuz_def_7d"] * 1.0, df["redsea_def_7d"] * 0.65)
    df["stress_pct"] = np.clip(np.maximum(mar_score, mkt_score + 0.35 * mar_score), 0.0, 100.0).round(1)

    regime = []
    for _, row in df.iterrows():
        h_def, rs_def = float(row["hormuz_def_7d"]), float(row["redsea_def_7d"])
        ovx_v, vol_v = float(row["ovx"]), float(row["realized_vol_ann"])
        if (h_def >= 50.0) or (float(row["stress_pct"]) >= 75.0) or (ovx_v >= ovx_98 and vol_v >= vol_98):
            regime.append("RED")
        elif (h_def >= 20.0) or (rs_def >= 35.0) or (float(row["stress_pct"]) >= 45.0) or (ovx_v >= ovx_90 and vol_v >= vol_90):
            regime.append("AMBER")
        else:
            regime.append("GREEN")

    df["regime"] = regime
    df.attrs["empirical_thresholds"] = {
        "ovx_amber": round(ovx_90, 1),
        "ovx_red": round(ovx_98, 1),
        "vol_amber": round(vol_90, 1),
        "vol_red": round(vol_98, 1),
    }
    return df


def analyze_futures_and_cracks(
    futures_df: pd.DataFrame,
    usd_inr: float,
    market_df: pd.DataFrame = None,
    refineries_df: pd.DataFrame = None,
) -> dict:
    """Physical crude market structure (Backwardation / Contango) & 60-day term-lock arithmetic."""
    f_sorted = futures_df.sort_values("tenor_idx").reset_index(drop=True)
    m1 = float(f_sorted.iloc[0]["brent_fut"])
    m2 = float(f_sorted.iloc[min(1, len(f_sorted) - 1)]["brent_fut"])
    m_last = float(f_sorted.iloc[-1]["brent_fut"])
    days_span = max(float(f_sorted.iloc[-1]["days_to_expiry"] - f_sorted.iloc[0]["days_to_expiry"]), 30.0)

    spread_m1_m6 = round(m1 - m_last, 2)
    roll_yield_ann = round(((m1 - m_last) / max(m1, 1.0)) * (365.0 / days_span) * 100.0, 1)

    curve_noise = max(float(market_df["brent"].diff().dropna().std()) * 0.5, 0.5) if (market_df is not None and len(market_df) > 10) else 0.75
    if spread_m1_m6 > curve_noise:
        curve_state = "BACKWARDATION"
        spr_signal = "DRAW ISPRL (Backwardation: acute physical scarcity in prompt barrels)"
    elif spread_m1_m6 < -curve_noise:
        curve_state = "CONTANGO"
        spr_signal = "REFILL ISPRL (Contango: cheap prompt oil supports strategic restocking)"
    else:
        curve_state = "FLAT"
        spr_signal = "HOLD ISPRL (Flat curve within 1-day empirical price noise)"

    diesel_crack = float(f_sorted["diesel_crack_usd"].iloc[0]) if ("diesel_crack_usd" in f_sorted.columns and pd.notna(f_sorted["diesel_crack_usd"].iloc[0])) else None
    gasoline_crack = float(f_sorted["gasoline_crack_usd"].iloc[0]) if ("gasoline_crack_usd" in f_sorted.columns and pd.notna(f_sorted["gasoline_crack_usd"].iloc[0])) else None

    psu_kbd = float(refineries_df[refineries_df["is_psu"] == 1]["cap_kbd"].sum()) if (refineries_df is not None and len(refineries_df)) else 3190.0
    hedge_mbbl = (psu_kbd * 0.25 * 60.0) / 1000.0
    scenarios = []
    for label, mult in [("Flat Market (0% move)", 1.00), ("Moderate Shock (+10% spot)", 1.10), ("Acute Hormuz Spike (+20% spot)", 1.20)]:
        spot_px = round(m1 * mult, 2)
        diff_bbl = round(spot_px - m2, 2)
        savings_cr = round(diff_bbl * (hedge_mbbl * 1e6) * usd_inr / 1e7, 0)
        scenarios.append({
            "60-Day Spot Scenario": label,
            "Spot Brent ($/bbl)": f"${spot_px}",
            "M2 Term Lock ($/bbl)": f"${m2}",
            "Savings vs Unhedged ($/bbl)": f"${diff_bbl:+.2f}",
            "60d PSU Impact (25% Slate, INR Cr)": f"INR {savings_cr:+,.0f} Cr",
        })

    return {
        "m1_brent": m1,
        "m2_brent": m2,
        "m6_brent": m_last,
        "spread_m1_m6": spread_m1_m6,
        "roll_yield_pct": roll_yield_ann,
        "curve_state": curve_state,
        "spr_signal": spr_signal,
        "diesel_crack_usd": round(diesel_crack, 2) if diesel_crack is not None else None,
        "gasoline_crack_usd": round(gasoline_crack, 2) if gasoline_crack is not None else None,
        "inr_parity_bbl": round(m1 * usd_inr, 0),
        "hedge_table": pd.DataFrame(scenarios),
    }


def compute_time_to_pain(
    refineries_df: pd.DataFrame,
    isprl_df: pd.DataFrame,
    hormuz_cut_pct: float = 0.60,
    commercial_tank_days: int = 19,
    monsoon_active: bool = False,
    assays_df: pd.DataFrame = None,
    red_sea_cut_pct: float = 0.0,
    russia_cut_pct: float = 0.0,
) -> pd.DataFrame:
    """Non-cancelling physical mass-balance Time-to-Pain countdown across all 3 disruption sliders."""
    import_dep = 0.88
    active = (
        assays_df[assays_df["current_share"] > 1e-6].copy()
        if (assays_df is not None and not assays_df.empty and assays_df["current_share"].sum() > 0)
        else pd.DataFrame()
    )
    open_ocean = assays_df[assays_df["chokepoint"] == "Open Ocean"] if (assays_df is not None and not assays_df.empty) else pd.DataFrame()

    isprl_local = (
        isprl_df.assign(acc_kbbl=isprl_df["stock_mbbl"] * (isprl_df["strategic_pct"] + isprl_df["commercial_pct"]) * 1000.0)
        .groupby("cluster")["acc_kbbl"]
        .sum()
        .to_dict()
    )

    rows = []
    for cluster, grp in refineries_df.groupby("cluster"):
        cap_kbd = float(grp["cap_kbd"].sum())
        dom_frac = float(grp[grp["port"].str.contains("Domestic", case=False, na=False)]["cap_kbd"].sum()) / max(cap_kbd, 1e-6)
        cluster_imp_dep = max(0.30, import_dep * (1.0 - 0.5 * dom_frac))
        import_kbd = cap_kbd * cluster_imp_dep

        if not active.empty:
            grade_weights = []
            for _, cr in active.iterrows():
                compat = grp[
                    (grp["api_min"] <= cr["api"])
                    & (cr["api"] <= grp["api_max"])
                    & (cr["sulphur"] <= grp["max_sulphur"])
                    & (cr["tan"] <= grp["max_tan"])
                    & (cr["v_ni"] <= grp["max_v_ni"])
                ]
                cap_frac = float(compat["cap_kbd"].sum()) / max(cap_kbd, 1e-6)
                grade_weights.append(float(cr["current_share"]) * cap_frac)
            w = np.array(grade_weights, dtype=float)
            w = (w / w.sum()) if w.sum() > 0 else (active["current_share"].values / active["current_share"].sum())

            disrupted_frac = 0.0
            on_water_days = 0.0
            for idx_i, (_, cr) in enumerate(active.iterrows()):
                surv = 1.0
                if cr["chokepoint"] == "Strait of Hormuz":
                    surv *= (1.0 - hormuz_cut_pct)
                if cr["chokepoint"] == "Bab el-Mandeb":
                    surv *= (1.0 - red_sea_cut_pct)
                if cr["supplier"] == "Russia":
                    surv *= (1.0 - russia_cut_pct)
                loss_i = w[idx_i] * (1.0 - surv)
                disrupted_frac += loss_i
                on_water_days += loss_i * (float(cr["voyage_days"]) * 0.5)
        else:
            disrupted_frac = 0.30 * hormuz_cut_pct
            on_water_days = 2.0 * disrupted_frac

        if monsoon_active and cluster == "Mangalore/South":
            disrupted_frac = min(0.95, disrupted_frac + 0.15)

        lost_kbd = import_kbd * disrupted_frac
        turnaround_days = float(np.average(grp["turnaround_hr"], weights=grp["cap_kbd"])) / 24.0
        usable_tank_days = max(2.0, commercial_tank_days * 0.70 - turnaround_days)
        usable_stock_kbbl = (usable_tank_days + on_water_days) * import_kbd + float(isprl_local.get(cluster, 0.0))
        days_until_pain = 90.0 if lost_kbd <= 1e-3 else min(round(usable_stock_kbbl / lost_kbd, 1), 90.0)

        if not open_ocean.empty:
            compat_oo = open_ocean[
                (open_ocean["api"] >= grp["api_min"].min())
                & (open_ocean["api"] <= grp["api_max"].max())
                & (open_ocean["sulphur"] <= grp["max_sulphur"].max())
            ]
            pool = compat_oo if not compat_oo.empty else open_ocean
            base_voy_ramp = float((pool["voyage_days"] + pool["ramp_days"]).median())
        else:
            base_voy_ramp = 35.0

        monsoon_delay = 5.0 if (monsoon_active and cluster == "Mangalore/South") else 0.0
        repl_lead = round(base_voy_ramp + turnaround_days + monsoon_delay, 1)
        margin_days = round(days_until_pain - repl_lead, 1)
        status = (
            "CRITICAL (Short before cargo arrives)" if margin_days < 0
            else ("TIGHT (<5d cushion)" if margin_days < 5 else "COVERED")
        )

        rows.append({
            "Cluster": cluster,
            "Capacity (kbd)": round(cap_kbd, 0),
            "Disrupted Flow (kbd)": round(lost_kbd, 0),
            "Replacement Lead (d)": repl_lead,
            "Days Until Pain": days_until_pain,
            "Net Cushion (d)": margin_days,
            "Status": status,
        })

    return pd.DataFrame(rows).sort_values("Days Until Pain").reset_index(drop=True)


def summarize_gdelt_confirmation(gdelt_timeline: pd.DataFrame, anom_sum: pd.DataFrame) -> dict:
    """
    Cross-checks the 90-day GDELT News Spike Z-Score against physical IMF PortWatch
    Isolation Forest anomalies to classify live confirmation status.
    """
    phys_anom = bool(
        anom_sum is not None
        and not anom_sum.empty
        and (anom_sum["Status"] == "ANOMALY DETECTED").any()
    )

    if gdelt_timeline is None or gdelt_timeline.empty:
        return {
            "available": False,
            "badge_level": "warning" if phys_anom else "info",
            "headline": "GDELT 90d timeline unavailable (rate-limited); relying on IMF PortWatch physical anomaly detector.",
            "vol_zscore": None,
            "tone_3d": None,
            "tone_drop": None,
            "source_mode": "Unavailable",
        }

    latest = gdelt_timeline.sort_values("date").iloc[-1]
    z_val = float(latest["vol_zscore"])
    tone_3d = float(latest["tone_3d"])
    tone_drop = float(latest["tone_drop"])
    news_spike = bool(z_val >= 1.5 or tone_drop <= -1.0)

    if phys_anom and news_spike:
        level = "error"
        headline = "CONFIRMED CRISIS: Physical Tanker Anomaly (PortWatch) + Chokepoint News Spike (GDELT) Aligned"
    elif phys_anom and not news_spike:
        level = "warning"
        headline = "PHYSICAL ANOMALY ACTIVE: Sustained Tanker Disruption Confirmed (Media Coverage Normalized)"
    elif not phys_anom and news_spike:
        level = "warning"
        headline = "EARLY WATCHLIST: Chokepoint News Volume Spiking Ahead of Physical Tanker Drop"
    else:
        level = "success"
        headline = "NORMAL FLOW: No Physical Tanker Anomaly or Chokepoint News Volume Spike"

    return {
        "available": True,
        "badge_level": level,
        "headline": headline,
        "vol_zscore": round(z_val, 2),
        "tone_3d": round(tone_3d, 2),
        "tone_drop": round(tone_drop, 2),
        "source_mode": str(latest.get("source_mode", "Live GDELT 2.0")),
    }
    