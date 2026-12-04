import numpy as np
import pandas as pd
from scipy.optimize import linprog


# 8 Canonical Physical Supply-Cut Scenarios (Policy Stress Weight Assumptions, NOT calibrated probabilities)
# (name, base_weight, hormuz_cut, redsea_cut, russia_cut, price_jump_usd, awrp_pct)
SUPPLY_CUT_SCENARIOS = [
    ("1. Calm Baseline",                   0.34, 0.00, 0.05, 0.00,  0.0, 0.25),
    ("2. Red Sea 50% (Dec 2023 Analog)",   0.18, 0.00, 0.50, 0.00,  5.0, 1.50),
    ("3. Moderate Hormuz 35% + Red Sea",   0.14, 0.35, 0.35, 0.00, 12.0, 3.00),
    ("4. Acute Hormuz 65% + Red Sea 40%",  0.10, 0.65, 0.40, 0.00, 22.0, 5.00),
    ("5. Russia Secondary Sanctions 50%",  0.08, 0.15, 0.30, 0.50, 14.0, 2.50),
    ("6. Severe Hormuz 90% (Mar 2026)",    0.07, 0.90, 0.35, 0.00, 30.0, 7.00),
    ("7. Hormuz 75% + Red Sea 75%",        0.05, 0.75, 0.75, 0.00, 34.0, 8.00),
    ("8. Extreme Compound (H85+RS50+Ru40)",0.04, 0.85, 0.50, 0.40, 40.0, 9.00),
]

# Policy Stress Weight Profiles for Sensitivity Testing
WEIGHT_PROFILES = {
    "Calm-Heavy Assumption":   [0.58, 0.16, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01],
    "Base Policy Assumption":  [0.34, 0.18, 0.14, 0.10, 0.08, 0.07, 0.05, 0.04],
    "Crisis-Heavy Assumption": [0.12, 0.14, 0.16, 0.16, 0.10, 0.14, 0.10, 0.08],
}

# TradeStat-anchored country caps (kbd) where JODI TOTEXPSB is unreported
NON_JODI_COUNTRY_CAPS_KBD = {
    "Russia": 2000.0,
    "Iraq": 1150.0,
    "UAE": 1050.0,
    "Oman": 380.0,
    "Angola": 360.0,
    "Qatar": 380.0,
}


def compute_historical_brent_anchors(market_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes actual observed peak Brent jumps ($/bbl and %) directly from FRED history
    for major oil shocks as transparent reference anchors (never overfit to 3 points).
    """
    if market_df is None or market_df.empty:
        return pd.DataFrame()
    df = market_df.sort_values("date").copy()
    df["date"] = pd.to_datetime(df["date"])

    episodes = [
        ("Russia-Ukraine Shock (2022)", "2022-02-01", "2022-02-23", "2022-02-24", "2022-03-31"),
        ("Red Sea Crisis (Dec 2023)",   "2023-12-01", "2023-12-15", "2023-12-16", "2024-01-31"),
        ("Hormuz Blockade (Mar 2026)",  "2026-02-10", "2026-02-27", "2026-02-28", "2026-04-15"),
    ]
    rows = []
    for label, pre_s, pre_e, win_s, win_e in episodes:
        pre = df[(df["date"] >= pre_s) & (df["date"] <= pre_e)]["brent"]
        win = df[(df["date"] >= win_s) & (df["date"] <= win_e)]["brent"]
        if len(pre) >= 3 and len(win) >= 3:
            base_px = float(pre.mean())
            peak_px = float(win.max())
            jump = round(peak_px - base_px, 2)
            pct = round((peak_px / max(base_px, 1.0) - 1.0) * 100.0, 1)
            rows.append({
                "Historical Episode (FRED)": label,
                "Pre-Shock Avg ($/bbl)": round(base_px, 2),
                "Crisis Peak ($/bbl)": round(peak_px, 2),
                "Observed Jump ($/bbl)": f"+${jump:.2f}" if jump >= 0 else f"-${abs(jump):.2f}",
                "Observed Jump (%)": f"{pct:+.1f}%",
            })
    return pd.DataFrame(rows)


def build_country_supply_caps(
    assays_df: pd.DataFrame,
    jodi_df: pd.DataFrame = None,
    target_demand_kbd: float = 3190.0,
) -> dict:
    """
    Computes ONE shared India-accessible export ceiling per supplier country
    so country-level JODI exports are never double-counted across multiple grades or terminals.
    """
    jodi_latest = {}
    if jodi_df is not None and not jodi_df.empty:
        for _, r in jodi_df.iterrows():
            val = r["exports_kbd"] if pd.notna(r.get("exports_kbd")) else r.get("max_export_kbd")
            if pd.notna(val) and float(val) > 0:
                jodi_latest[str(r["supplier"])] = float(val)

    caps = {}
    for sup, grp in assays_df.groupby("supplier"):
        base_india_kbd = float(grp["current_share"].sum()) * target_demand_kbd
        if sup in jodi_latest:
            india_share_cap = 0.25 * jodi_latest[sup]
            cap = max(india_share_cap, base_india_kbd * 1.25, 120.0)
            src = f"25% JODI Latest ({jodi_latest[sup]:,.0f} kbd)"
        elif sup in NON_JODI_COUNTRY_CAPS_KBD:
            cap = max(NON_JODI_COUNTRY_CAPS_KBD[sup], base_india_kbd * 1.15)
            src = "TradeStat-Anchored Country Cap"
        else:
            cap = max(float(grp["max_avail_kbd"].max()), base_india_kbd * 1.20)
            src = "Assay Reference Cap"
        caps[sup] = {"cap_kbd": round(cap, 1), "source": src, "n_grades": int(len(grp))}
    return caps


def wiehe_compatibility_check(sbn_list: list, in_list: list, vol_fracs: list) -> dict:
    """Wiehe Oil Compatibility Model (ASTM D7112): safe when SBN_mix >= 1.4 * max(IN_i)."""
    v = np.array(vol_fracs, dtype=float)
    v = v / (v.sum() + 1e-12)
    sbn_mix = float(np.dot(v, sbn_list))
    active_ins = [in_i for in_i, vi in zip(in_list, v) if vi > 1e-4]
    in_max = float(max(active_ins)) if active_ins else 1.0
    ratio = sbn_mix / max(in_max, 1e-6)

    if ratio < 1.0:
        verdict, safe = "BLOCKED - Asphaltene Precipitation & CDU Fouling", False
    elif ratio < 1.4:
        verdict, safe = "CAUTION - Marginal Solvency (Requires Blending Order)", False
    else:
        verdict, safe = "SAFE - Wiehe ASTM D7112 Compliant", True

    return {
        "sbn_mix": round(sbn_mix, 2),
        "in_max": round(in_max, 2),
        "ratio": round(ratio, 2),
        "fouling_penalty_f": round(max(0.0, (1.4 - ratio) * 100.0), 1),
        "verdict": verdict,
        "safe": safe,
    }


def crack_spread_gpw(
    api: float,
    sulphur: float,
    ccr: float,
    lpg_wt: float,
    brent_usd: float,
    diesel_crack_usd: float,
    gasoline_crack_usd: float,
) -> dict:
    """Gross Product Worth (GPW) valued at live NYMEX crack spreads (HO=F diesel, RB=F gasoline)."""
    lpg_frac = float(np.clip(lpg_wt / 100.0, 0.005, 0.06))
    resid_frac = float(np.clip(0.08 + 0.015 * ccr + max(0.0, 32.0 - api) * 0.012, 0.05, 0.48))
    light_frac = float(np.clip(0.14 + max(0.0, api - 26.0) * 0.008, 0.08, 0.36))
    distillate_frac = max(0.15, 1.0 - lpg_frac - resid_frac - light_frac)

    total = lpg_frac + light_frac + distillate_frac + resid_frac
    lpg_frac, light_frac, distillate_frac, resid_frac = (
        lpg_frac / total, light_frac / total, distillate_frac / total, resid_frac / total
    )

    gpw_usd = (
        distillate_frac * (brent_usd + diesel_crack_usd)
        + light_frac * (brent_usd + gasoline_crack_usd)
        + lpg_frac * (brent_usd * 0.72)
        + resid_frac * (brent_usd - max(2.0, 0.25 * abs(diesel_crack_usd)) - 1.5 * sulphur)
    )
    return {
        "lpg_wt": round(lpg_frac * 100.0, 2),
        "diesel_wt": round(distillate_frac * 100.0, 1),
        "naphtha_wt": round(light_frac * 100.0, 1),
        "gpw_usd": round(float(gpw_usd), 2),
    }


def check_refinery_feasibility(assays_df: pd.DataFrame, refineries_df: pd.DataFrame, brent_usd: float) -> pd.DataFrame:
    """Screens all 23 PPAC refineries against API, sulphur, TAN, and metals limits."""
    rows = []
    for _, ref in refineries_df.iterrows():
        feasible_grades, blocked_high_tan = [], 0
        for _, cr in assays_df.iterrows():
            api_ok = ref["api_min"] <= cr["api"] <= ref["api_max"]
            s_ok = cr["sulphur"] <= ref["max_sulphur"]
            tan_ok = cr["tan"] <= ref["max_tan"]
            metal_ok = cr["v_ni"] <= ref["max_v_ni"]
            if not tan_ok:
                blocked_high_tan += 1
            if api_ok and s_ok and tan_ok and metal_ok:
                feasible_grades.append(cr["grade"])
        rows.append({
            "Refinery": ref["refinery"],
            "Company": ref["company"],
            "Cluster": ref["cluster"],
            "Cap (MMTPA)": ref["cap_mmtpa"],
            "NCI": ref["nci"],
            "Feasible Grades": len(feasible_grades),
            "Sample Safe Crudes": ", ".join(feasible_grades[:4]),
            "LPG Floor (TMT/d)": ref["lpg_floor_tmt_d"],
            "TAN Blocks": blocked_high_tan,
        })
    return pd.DataFrame(rows)


def screen_dropin_assays(
    assays_df: pd.DataFrame,
    refineries_df: pd.DataFrame,
    blocked_grade: str,
    selected_refinery: str,
    top_n: int = 5,
    avoid_same_chokepoint: bool = True,
) -> tuple:
    """Deterministic 4-Spec Drop-In Assay Screener (non-ML Q&A reference alongside the CVaR LP)."""
    feats = ["api", "sulphur", "tan", "ccr"]
    X = assays_df[feats].astype(float)
    Z = (X - X.mean()) / X.std().replace(0, 1.0)

    b_idx = assays_df.index[assays_df["grade"] == blocked_grade][0]
    b_row = assays_df.loc[b_idx]
    b_vec = Z.loc[b_idx].values

    cand = assays_df[assays_df["grade"] != blocked_grade].copy()
    if avoid_same_chokepoint and b_row["chokepoint"] != "Open Ocean":
        cand = cand[cand["chokepoint"] != b_row["chokepoint"]]

    cand["spec_gap"] = [round(float(np.linalg.norm(Z.loc[idx].values - b_vec)), 2) for idx in cand.index]
    top = cand.sort_values("spec_gap").head(top_n).reset_index(drop=True)

    def _eval_spec(cr, ref):
        fails = []
        if not (ref["api_min"] <= cr["api"] <= ref["api_max"]):
            fails.append("API")
        if cr["sulphur"] > ref["max_sulphur"]:
            fails.append("S")
        if cr["tan"] > ref["max_tan"]:
            fails.append("TAN")
        if cr["v_ni"] > ref["max_v_ni"]:
            fails.append("V+Ni")
        return (True, "On-spec") if not fails else (False, "Fail: " + "/".join(fails))

    ref_row = refineries_df[refineries_df["refinery"] == selected_refinery].iloc[0]
    verdicts = [
        "PASS (On-spec)" if _eval_spec(cr, ref_row)[0] else f"BLOCK ({_eval_spec(cr, ref_row)[1]})"
        for _, cr in top.iterrows()
    ]

    summary_df = pd.DataFrame({
        "Crude Grade": top["grade"],
        "Supplier": top["supplier"],
        "Chokepoint": top["chokepoint"],
        "API (deg)": top["api"],
        "Sulphur (wt%)": top["sulphur"],
        "TAN": top["tan"],
        "Voyage (d)": top["voyage_days"],
        "Assay Gap": top["spec_gap"],
        f"Spec at {selected_refinery}": verdicts,
    })

    key_refs = ["Jamnagar SEZ", "Vadinar", "Paradip", "Kochi", "Mangalore (MRPL)", "Panipat", "Mathura", "Mumbai (BPCL)"]
    mat_refs = refineries_df[refineries_df["refinery"].isin(key_refs)].copy()
    if selected_refinery not in mat_refs["refinery"].values:
        mat_refs = pd.concat([mat_refs, refineries_df[refineries_df["refinery"] == selected_refinery]], ignore_index=True)

    z_mat, text_mat = [], []
    for _, cr in top.iterrows():
        z_row, t_row = [], []
        for _, rr in mat_refs.iterrows():
            ok, lbl = _eval_spec(cr, rr)
            z_row.append(1 if ok else 0)
            t_row.append(lbl)
        z_mat.append(z_row)
        text_mat.append(t_row)

    return b_row, summary_df, top["grade"].tolist(), mat_refs["refinery"].tolist(), np.array(z_mat), text_mat


def _compute_naive_reactive_cost_single(
    grades: pd.DataFrame,
    unit_costs: np.ndarray,
    spot_costs: np.ndarray,
    surv_vec: np.ndarray,
    grade_cap_vec: np.ndarray,
    country_caps: dict,
    target_demand_kbd: float,
    unmet_penalty: float,
) -> float:
    """Simulated Naive Reactive Spot Benchmark respecting the exact same shared country & terminal caps."""
    n_g = len(grades)
    rem = target_demand_kbd
    used = np.zeros(n_g)
    country_used = {sup: 0.0 for sup in country_caps}
    cost = 0.0

    for i in range(n_g):
        sup = str(grades.at[i, "supplier"])
        c_headroom = max(0.0, country_caps[sup]["cap_kbd"] - country_used[sup])
        want = target_demand_kbd * float(grades.at[i, "current_share"])
        avail_i = min(grade_cap_vec[i] * surv_vec[i], c_headroom)
        take = min(want, avail_i, rem)
        used[i] = take
        country_used[sup] += take
        cost += take * unit_costs[i]
        rem -= take

    for i in np.argsort(grades["voyage_days"].values):
        if rem <= 1e-6:
            break
        sup = str(grades.at[i, "supplier"])
        c_headroom = max(0.0, country_caps[sup]["cap_kbd"] - country_used[sup])
        lead_ratio = 1.0 if grades.at[i, "voyage_days"] <= 21.0 else max(0.35, 28.0 / (grades.at[i, "voyage_days"] + grades.at[i, "ramp_days"]))
        spare_grade = max(0.0, grade_cap_vec[i] * surv_vec[i] * lead_ratio - used[i])
        take = min(spare_grade, c_headroom, rem)
        used[i] += take
        country_used[sup] += take
        cost += take * spot_costs[i]
        rem -= take

    cost += rem * unmet_penalty
    return float(cost / target_demand_kbd)


def solve_supply_cut_cvar_lp(
    assays_df: pd.DataFrame,
    isprl_df: pd.DataFrame,
    brent_usd: float = 95.0,
    usd_inr: float = 92.5,
    hormuz_cut: float = 0.60,
    red_sea_cut: float = 0.35,
    russia_cut: float = 0.0,
    monsoon_active: bool = False,
    awrp_pct: float = 4.5,
    cvar_weight: float = 0.40,
    cvar_beta: float = 0.90,
    enforce_wiehe: bool = True,
    enforce_lpg_law: bool = True,
    enforce_term_contracts: bool = True,
    adcop_2027_expansion: bool = False,
    weight_profile: str = "Base Policy Assumption",
    live_price_shock_usd: float = 0.0,
    target_demand_kbd: float = None,
    refineries_df: pd.DataFrame = None,
    futures_df: pd.DataFrame = None,
    market_df: pd.DataFrame = None,
    jodi_df: pd.DataFrame = None,
) -> dict:
    """
    Two-Stage Stochastic Physical Supply-Cut CVaR-90% Linear Program (SciPy HiGHS):
    - Enforces ONE shared India-accessible JODI/TradeStat ceiling per supplier country.
    - Enforces explicit physical bypass terminal caps for Fujairah ADCOP & Yanbu Petroline.
    - Uses an explicit user-controlled incremental Brent shock (`live_price_shock_usd`) to avoid
      silent crisis double-counting on top of live FRED spot prices.
    """
    grades = assays_df.reset_index(drop=True)
    n_g = len(grades)

    if target_demand_kbd is None:
        target_demand_kbd = (
            float(refineries_df[refineries_df["is_psu"] == 1]["cap_kbd"].sum())
            if (refineries_df is not None and not refineries_df.empty)
            else 3190.0
        )

    country_caps = build_country_supply_caps(grades, jodi_df=jodi_df, target_demand_kbd=target_demand_kbd)
    fujairah_cap_kbd = 1050.0 if adcop_2027_expansion else 650.0
    yanbu_cap_kbd = 550.0

    prof_w = WEIGHT_PROFILES.get(weight_profile, WEIGHT_PROFILES["Base Policy Assumption"])
    live_price_jump = float(live_price_shock_usd) if live_price_shock_usd is not None else 0.0

    all_scenarios = [
        (name, prof_w[idx] * 0.90, hc, rsc, ruc, pj, aw)
        for idx, (name, _, hc, rsc, ruc, pj, aw) in enumerate(SUPPLY_CUT_SCENARIOS)
    ] + [
        (f"9. Active Sidebar (+${live_price_jump:.0f} Brent)", 0.10, hormuz_cut, red_sea_cut, russia_cut, live_price_jump, awrp_pct)
    ]
    n_s = len(all_scenarios)
    weights = np.array([sc[1] for sc in all_scenarios], dtype=float)
    weights = weights / weights.sum()

    diesel_crack, gasoline_crack = 18.0, 12.0
    if futures_df is not None and not futures_df.empty:
        if "diesel_crack_usd" in futures_df.columns and pd.notna(futures_df["diesel_crack_usd"].iloc[0]):
            diesel_crack = float(futures_df["diesel_crack_usd"].iloc[0])
        if "gasoline_crack_usd" in futures_df.columns and pd.notna(futures_df["gasoline_crack_usd"].iloc[0]):
            gasoline_crack = float(futures_df["gasoline_crack_usd"].iloc[0])

    if market_df is not None and len(market_df):
        pre_crisis = market_df[market_df["date"] < "2026-02-27"]["icb_usd"]
        spr_cost = float(pre_crisis.mean()) if len(pre_crisis) else float(market_df["icb_usd"].min())
        unmet_pen = max(float(market_df["icb_usd"].max()) * 2.0, (brent_usd + live_price_jump) * 2.1)
    else:
        spr_cost = brent_usd * 0.82
        unmet_pen = (brent_usd + live_price_jump) * 2.1

    acc_isprl_mbbl = float((isprl_df["stock_mbbl"] * (isprl_df["strategic_pct"] + isprl_df["commercial_pct"])).sum())
    max_spr_kbd = (acc_isprl_mbbl * 1000.0) / 28.0
    vlcc_awrp_per_pct = 100e6 / 2e6 / 100.0  # $0.50/bbl per 1% VLCC hull premium

    wiehe_cutoff = 28.0
    active_max_in = float(grades[grades["in_num"] < wiehe_cutoff]["in_num"].max()) if enforce_wiehe else float(grades["in_num"].max())
    wiehe_sbn_floor = round(1.4 * active_max_in, 2)

    idx_spot = n_g
    idx_spr = idx_spot + n_s * n_g
    idx_unm = idx_spr + n_s
    idx_eta = idx_unm + n_s
    idx_z = idx_eta + 1
    n_vars = idx_z + n_s

    gpw_bonus = np.array([
        crack_spread_gpw(g["api"], g["sulphur"], g["ccr"], g["lpg_wt"], brent_usd, diesel_crack, gasoline_crack)["gpw_usd"] - brent_usd
        for _, g in grades.iterrows()
    ])

    grade_cap_vec = np.zeros(n_g)
    bounds = []
    for i, g in grades.iterrows():
        c_cap = country_caps[str(g["supplier"])]["cap_kbd"]
        gname = str(g["grade"])
        if "Fujairah" in gname:
            ub = min(fujairah_cap_kbd, c_cap)
        elif "Yanbu" in gname:
            ub = min(yanbu_cap_kbd, c_cap)
        else:
            ub = min(float(g["max_avail_kbd"]), c_cap)

        if g["tan"] > 1.0:
            ub = min(ub, target_demand_kbd * 0.08)
        if enforce_wiehe and g["in_num"] >= wiehe_cutoff:
            ub = 0.0

        grade_cap_vec[i] = ub
        lb = 0.0
        if enforce_term_contracts and g["current_share"] > 0 and g["chokepoint"] in ["Bypass Hormuz", "Open Ocean"]:
            lb = min(ub * 0.85, target_demand_kbd * float(g["current_share"]) * 0.40)
        bounds.append((lb, ub))

    surv_mat = np.ones((n_s, n_g))
    base_cost_mat = np.zeros((n_s, n_g))
    spot_cost_mat = np.zeros((n_s, n_g))

    for s, (sname, _, hc, rsc, ruc, pj, awrp_s) in enumerate(all_scenarios):
        for i, g in grades.iterrows():
            sv = 1.0
            if g["chokepoint"] == "Strait of Hormuz":
                sv *= (1.0 - hc)
            if g["chokepoint"] == "Bab el-Mandeb":
                sv *= (1.0 - rsc)
            if g["supplier"] == "Russia":
                sv *= (1.0 - ruc)
            if monsoon_active and s == n_s - 1 and g["corridor"] in ["West Africa", "US Gulf Coast"]:
                sv *= 0.88
            surv_mat[s, i] = sv

            war_s = (
                awrp_s * vlcc_awrp_per_pct * 2.0 if g["chokepoint"] == "Strait of Hormuz"
                else (awrp_s * vlcc_awrp_per_pct * 1.0 if g["chokepoint"] == "Bab el-Mandeb" else 0.0)
            )
            c_deliv = (brent_usd + pj + float(g["fob_diff"]) + float(g["freight_base"]) + war_s) - 0.25 * gpw_bonus[i]
            base_cost_mat[s, i] = c_deliv
            spot_cost_mat[s, i] = c_deliv + 3.5 + 0.14 * float(g["voyage_days"]) + 0.08 * pj

            lead_ratio = 1.0 if g["voyage_days"] <= 21.0 else max(0.35, 28.0 / (g["voyage_days"] + g["ramp_days"]))
            ub_spot = grade_cap_vec[i] * sv * lead_ratio
            bounds.append((0.0, ub_spot))

    bounds += [(0.0, max_spr_kbd)] * n_s
    bounds += [(0.0, target_demand_kbd)] * n_s
    bounds += [(None, None)]
    bounds += [(0.0, None)] * n_s

    lam = float(np.clip(cvar_weight, 0.0, 1.0))
    c_obj = np.zeros(n_vars)
    for s in range(n_s):
        w = weights[s]
        for i in range(n_g):
            c_obj[i] += (1.0 - lam) * w * (base_cost_mat[s, i] * surv_mat[s, i]) / target_demand_kbd
            c_obj[idx_spot + s * n_g + i] = (1.0 - lam) * w * spot_cost_mat[s, i] / target_demand_kbd
        c_obj[idx_spr + s] = (1.0 - lam) * w * spr_cost / target_demand_kbd
        c_obj[idx_unm + s] = (1.0 - lam) * w * unmet_pen / target_demand_kbd
    c_obj[idx_eta] = lam
    for s in range(n_s):
        c_obj[idx_z + s] = lam * weights[s] / (1.0 - cvar_beta)

    A_eq, b_eq, A_ub, b_ub = [], [], [], []

    row_base = np.zeros(n_vars)
    row_base[:n_g] = 1.0
    A_eq.append(row_base); b_eq.append(target_demand_kbd)

    for s in range(n_s):
        row_s = np.zeros(n_vars)
        for i in range(n_g):
            row_s[i] = surv_mat[s, i]
            row_s[idx_spot + s * n_g + i] = 1.0
        row_s[idx_spr + s] = 1.0
        row_s[idx_unm + s] = 1.0
        A_eq.append(row_s); b_eq.append(target_demand_kbd)

    for s in range(n_s):
        for i in range(n_g):
            if surv_mat[s, i] > 0 and grade_cap_vec[i] > 0:
                row_cap = np.zeros(n_vars)
                row_cap[i] = surv_mat[s, i]
                row_cap[idx_spot + s * n_g + i] = 1.0
                A_ub.append(row_cap); b_ub.append(grade_cap_vec[i] * surv_mat[s, i])

    for sup, info in country_caps.items():
        idxs = grades.index[grades["supplier"] == sup].tolist()
        if len(idxs) > 1:
            r_c1 = np.zeros(n_vars)
            for i in idxs:
                r_c1[i] = 1.0
            A_ub.append(r_c1); b_ub.append(info["cap_kbd"])
            for s in range(n_s):
                r_cs = np.zeros(n_vars)
                for i in idxs:
                    r_cs[i] = surv_mat[s, i]
                    r_cs[idx_spot + s * n_g + i] = 1.0
                A_ub.append(r_cs); b_ub.append(info["cap_kbd"])

    for term_kw, term_cap in [("Fujairah", fujairah_cap_kbd), ("Yanbu", yanbu_cap_kbd)]:
        t_idxs = [i for i, g in grades.iterrows() if term_kw in str(g["grade"])]
        if t_idxs:
            r_t1 = np.zeros(n_vars)
            for i in t_idxs:
                r_t1[i] = 1.0
            A_ub.append(r_t1); b_ub.append(term_cap)
            for s in range(n_s):
                r_ts = np.zeros(n_vars)
                for i in t_idxs:
                    r_ts[i] = surv_mat[s, i]
                    r_ts[idx_spot + s * n_g + i] = 1.0
                A_ub.append(r_ts); b_ub.append(term_cap)

    if enforce_wiehe:
        rw = np.zeros(n_vars)
        for i, g in grades.iterrows():
            rw[i] = wiehe_sbn_floor - float(g["sbn"])
        A_ub.append(rw); b_ub.append(0.0)

    if enforce_lpg_law:
        if refineries_df is not None and not refineries_df.empty:
            psu = refineries_df[refineries_df["is_psu"] == 1]
            lpg_floor_wt = float(np.clip((psu["lpg_floor_tmt_d"].sum() / (psu["cap_kbd"].sum() * 0.1364)) * 100.0, 1.2, 2.0))
        else:
            lpg_floor_wt = 1.55
        rl = np.zeros(n_vars)
        for i, g in grades.iterrows():
            rl[i] = lpg_floor_wt - float(g["lpg_wt"])
        A_ub.append(rl); b_ub.append(0.0)

    for s in range(n_s):
        row_c = np.zeros(n_vars)
        for i in range(n_g):
            row_c[i] = (base_cost_mat[s, i] * surv_mat[s, i]) / target_demand_kbd
            row_c[idx_spot + s * n_g + i] = spot_cost_mat[s, i] / target_demand_kbd
        row_c[idx_spr + s] = spr_cost / target_demand_kbd
        row_c[idx_unm + s] = unmet_pen / target_demand_kbd
        row_c[idx_eta] = -1.0
        row_c[idx_z + s] = -1.0
        A_ub.append(row_c); b_ub.append(0.0)

    res = linprog(c_obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    if not res.success:
        return {"success": False, "message": res.message}

    sol = res.x
    base_x = sol[:n_g]
    live_s = n_s - 1
    y_live = sol[idx_spot + live_s * n_g : idx_spot + (live_s + 1) * n_g]
    spr_live = float(sol[idx_spr + live_s])
    unm_live = float(sol[idx_unm + live_s])

    scen_rows, scen_costs = [], []
    for s, (sname, _, hc, rsc, ruc, pj, awrp_s) in enumerate(all_scenarios):
        y_s = sol[idx_spot + s * n_g : idx_spot + (s + 1) * n_g]
        sp_s = float(sol[idx_spr + s])
        un_s = float(sol[idx_unm + s])
        cost_s = float(
            (np.dot(base_cost_mat[s] * surv_mat[s], base_x) + np.dot(spot_cost_mat[s], y_s) + spr_cost * sp_s + unmet_pen * un_s)
            / target_demand_kbd
        )
        scen_costs.append(cost_s)
        scen_rows.append({
            "Supply-Cut Scenario": sname,
            "Stress Weight (%)": round(weights[s] * 100.0, 1),
            "Spot Recourse (kbd)": round(float(y_s.sum()), 1),
            "ISPRL Draw (kbd)": round(sp_s, 1),
            "Unmet (kbd)": round(un_s, 1),
            "Realized Cost ($/bbl)": round(cost_s, 2),
        })

    scen_costs = np.array(scen_costs)
    exp_cost = float(np.dot(weights, scen_costs))
    eta_val = float(sol[idx_eta])
    cvar_90 = float(eta_val + np.dot(weights, sol[idx_z:]) / (1.0 - cvar_beta))

    delivered_live = base_x * surv_mat[live_s] + y_live
    alloc_df = grades[["grade", "supplier", "chokepoint", "api", "sulphur", "sbn", "in_num", "lpg_wt", "voyage_days"]].copy()
    alloc_df["Committed Base (kbd)"] = base_x.round(1)
    alloc_df["Spot Recourse (kbd)"] = y_live.round(1)
    alloc_df["Allocated (kbd)"] = delivered_live.round(1)
    alloc_df["Share (%)"] = (delivered_live / max(delivered_live.sum(), 1e-6) * 100.0).round(1)
    alloc_df["Unit Cost ($/bbl)"] = base_cost_mat[live_s].round(2)
    alloc_df = alloc_df[alloc_df["Allocated (kbd)"] > 0.5].sort_values("Allocated (kbd)", ascending=False)

    cap_rows = []
    for label, kw, cap_val, basis in [
        ("Fujairah Terminal (UAE ADCOP)", "Fujairah", fujairah_cap_kbd, "3.0 Mbd 2027 Exp." if adcop_2027_expansion else "1.8 Mbd Operational"),
        ("Yanbu Terminal (Saudi Petroline)", "Yanbu", yanbu_cap_kbd, "4.2 Mbd Berth + Red Sea Risk"),
    ]:
        mask = grades["grade"].str.contains(kw, case=False, na=False).values
        c_base = float(base_x[mask].sum())
        c_live = float(delivered_live[mask].sum())
        util = round(max(c_base, c_live) / max(cap_val, 1.0) * 100.0, 1)
        cap_rows.append({
            "Bottleneck / Country": label,
            "Constraint Type": f"Bypass Terminal ({basis})",
            "India Cap (kbd)": round(cap_val, 1),
            "Committed (kbd)": round(c_base, 1),
            "Active Crisis Lift (kbd)": round(c_live, 1),
            "Peak Util (%)": util,
            "Status": "BINDING (AT CAP)" if util >= 98.0 else ("HIGH (>75%)" if util >= 75.0 else "HEADROOM"),
        })

    for sup in ["Saudi Arabia", "Iraq", "Russia", "USA", "Brazil", "Guyana"]:
        if sup in country_caps:
            info = country_caps[sup]
            mask = (grades["supplier"] == sup).values
            c_base = float(base_x[mask].sum())
            c_live = float(delivered_live[mask].sum())
            util = round(max(c_base, c_live) / max(info["cap_kbd"], 1.0) * 100.0, 1)
            cap_rows.append({
                "Bottleneck / Country": f"{sup} ({info['n_grades']} grades shared)",
                "Constraint Type": info["source"],
                "India Cap (kbd)": info["cap_kbd"],
                "Committed (kbd)": round(c_base, 1),
                "Active Crisis Lift (kbd)": round(c_live, 1),
                "Peak Util (%)": util,
                "Status": "BINDING (AT CAP)" if util >= 98.0 else ("HIGH (>75%)" if util >= 75.0 else "HEADROOM"),
            })
    cap_audit_df = pd.DataFrame(cap_rows)

    wiehe = wiehe_compatibility_check(
        alloc_df["sbn"].tolist(), alloc_df["in_num"].tolist(), alloc_df["Allocated (kbd)"].tolist()
    )

    live_cvar_cost = scen_costs[live_s]
    naive_live_cost = _compute_naive_reactive_cost_single(
        grades, base_cost_mat[live_s], spot_cost_mat[live_s], surv_mat[live_s],
        grade_cap_vec, country_caps, target_demand_kbd, unmet_pen,
    )
    savings_bbl = round(max(0.0, naive_live_cost - live_cvar_cost), 2)
    daily_savings_cr = savings_bbl * (target_demand_kbd * 1000.0) * usd_inr / 1e7

    return {
        "success": True,
        "alloc_df": alloc_df.reset_index(drop=True),
        "scenario_df": pd.DataFrame(scen_rows),
        "cap_audit_df": cap_audit_df,
        "weight_profile": weight_profile,
        "live_price_shock_usd": round(live_price_jump, 1),
        "effective_brent_usd": round(brent_usd + live_price_jump, 2),
        "weekly_spr_kbd": [round(spr_live, 1)] * 4,
        "weekly_unmet_kbd": [round(unm_live, 1)] * 4,
        "avg_landed_usd": round(live_cvar_cost, 2),
        "expected_scen_usd": round(exp_cost, 2),
        "var_90_usd": round(eta_val, 2),
        "cvar_90_usd": round(cvar_90, 2),
        "cvar_weight": round(lam, 2),
        "naive_landed_usd": round(naive_live_cost, 2),
        "savings_usd_bbl": savings_bbl,
        "savings_cr_per_month": round(daily_savings_cr * 30.0, 1),
        "shadow_price_usd": round(live_cvar_cost, 2),
        "wiehe": wiehe,
        "avg_lpg_wt": round(float(np.average(alloc_df["lpg_wt"], weights=alloc_df["Allocated (kbd)"])), 2),
    }


def compute_supply_cvar_pareto(
    assays_df: pd.DataFrame,
    isprl_df: pd.DataFrame,
    brent_usd: float,
    usd_inr: float,
    hormuz_cut: float,
    red_sea_cut: float,
    russia_cut: float,
    awrp_pct: float,
    enforce_term_contracts: bool = True,
    adcop_2027_expansion: bool = False,
    weight_profile: str = "Base Policy Assumption",
    live_price_shock_usd: float = 0.0,
    refineries_df: pd.DataFrame = None,
    futures_df: pd.DataFrame = None,
    market_df: pd.DataFrame = None,
    jodi_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """Sweeps CVaR Risk Aversion lambda from 0.0 to 0.95 to trace the E[Cost] vs CVaR-90% Pareto Frontier."""
    rows = []
    for lam in [0.0, 0.20, 0.40, 0.60, 0.80, 0.95]:
        out = solve_supply_cut_cvar_lp(
            assays_df, isprl_df,
            brent_usd=brent_usd, usd_inr=usd_inr,
            hormuz_cut=hormuz_cut, red_sea_cut=red_sea_cut, russia_cut=russia_cut,
            awrp_pct=awrp_pct, cvar_weight=lam,
            enforce_term_contracts=enforce_term_contracts,
            adcop_2027_expansion=adcop_2027_expansion,
            weight_profile=weight_profile,
            live_price_shock_usd=live_price_shock_usd,
            refineries_df=refineries_df, futures_df=futures_df,
            market_df=market_df, jodi_df=jodi_df,
        )
        if out["success"]:
            alloc = out["alloc_df"]
            base_tot = max(float(alloc["Committed Base (kbd)"].sum()), 1e-6)
            h_share = float(alloc[alloc["chokepoint"] == "Strait of Hormuz"]["Committed Base (kbd)"].sum() / base_tot * 100.0)
            rows.append({
                "CVaR Weight (lambda)": lam,
                "Expected Cost ($/bbl)": out["expected_scen_usd"],
                "CVaR-90% Tail Cost ($/bbl)": out["cvar_90_usd"],
                "Committed Hormuz (%)": round(h_share, 1),
            })
    return pd.DataFrame(rows)


def run_price_shock_sensitivity(
    assays_df: pd.DataFrame,
    isprl_df: pd.DataFrame,
    brent_usd: float,
    usd_inr: float,
    hormuz_cut: float,
    red_sea_cut: float,
    russia_cut: float,
    awrp_pct: float,
    cvar_weight: float = 0.40,
    enforce_term_contracts: bool = True,
    adcop_2027_expansion: bool = False,
    weight_profile: str = "Base Policy Assumption",
    refineries_df: pd.DataFrame = None,
    futures_df: pd.DataFrame = None,
    market_df: pd.DataFrame = None,
    jodi_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Tests cost & procurement slate robustness across incremental Brent shocks:
    +$0 (Live Spot), +$5, +$15, and +$30/bbl.
    """
    rows = []
    for sh in [0.0, 5.0, 15.0, 30.0]:
        out = solve_supply_cut_cvar_lp(
            assays_df, isprl_df,
            brent_usd=brent_usd, usd_inr=usd_inr,
            hormuz_cut=hormuz_cut, red_sea_cut=red_sea_cut, russia_cut=russia_cut,
            awrp_pct=awrp_pct, cvar_weight=cvar_weight,
            enforce_term_contracts=enforce_term_contracts,
            adcop_2027_expansion=adcop_2027_expansion,
            weight_profile=weight_profile,
            live_price_shock_usd=sh,
            refineries_df=refineries_df, futures_df=futures_df,
            market_df=market_df, jodi_df=jodi_df,
        )
        if out["success"]:
            alloc = out["alloc_df"]
            base_tot = max(float(alloc["Committed Base (kbd)"].sum()), 1e-6)
            h_pct = round(float(alloc[alloc["chokepoint"] == "Strait of Hormuz"]["Committed Base (kbd)"].sum() / base_tot * 100.0), 1)
            safe_pct = round(float(alloc[alloc["chokepoint"].isin(["Open Ocean", "Bypass Hormuz"])]["Committed Base (kbd)"].sum() / base_tot * 100.0), 1)
            rows.append({
                "Shock Label": "+$0 (Live)" if sh == 0 else f"+${sh:.0f}/bbl",
                "Effective Brent ($/bbl)": out["effective_brent_usd"],
                "Active Cost ($/bbl)": out["avg_landed_usd"],
                "CVaR-90% ($/bbl)": out["cvar_90_usd"],
                "ISPRL Draw (kbd)": out["weekly_spr_kbd"][0],
                "Committed Hormuz (%)": h_pct,
                "Bypass + Open Ocean (%)": safe_pct,
                "Top Allocated Grade": str(alloc.iloc[0]["grade"]),
            })
    return pd.DataFrame(rows)


def run_weight_sensitivity_analysis(
    assays_df: pd.DataFrame,
    isprl_df: pd.DataFrame,
    brent_usd: float,
    usd_inr: float,
    hormuz_cut: float,
    red_sea_cut: float,
    russia_cut: float,
    awrp_pct: float,
    cvar_weight: float = 0.40,
    enforce_term_contracts: bool = True,
    adcop_2027_expansion: bool = False,
    live_price_shock_usd: float = 0.0,
    refineries_df: pd.DataFrame = None,
    futures_df: pd.DataFrame = None,
    market_df: pd.DataFrame = None,
    jodi_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """Runs sensitivity across 3 transparent Policy Stress Weight assumptions."""
    rows = []
    for prof_name in WEIGHT_PROFILES:
        out = solve_supply_cut_cvar_lp(
            assays_df, isprl_df,
            brent_usd=brent_usd, usd_inr=usd_inr,
            hormuz_cut=hormuz_cut, red_sea_cut=red_sea_cut, russia_cut=russia_cut,
            awrp_pct=awrp_pct, cvar_weight=cvar_weight,
            enforce_term_contracts=enforce_term_contracts,
            adcop_2027_expansion=adcop_2027_expansion,
            weight_profile=prof_name,
            live_price_shock_usd=live_price_shock_usd,
            refineries_df=refineries_df, futures_df=futures_df,
            market_df=market_df, jodi_df=jodi_df,
        )
        if out["success"]:
            alloc = out["alloc_df"]
            base_tot = max(float(alloc["Committed Base (kbd)"].sum()), 1e-6)
            h_pct = round(float(alloc[alloc["chokepoint"] == "Strait of Hormuz"]["Committed Base (kbd)"].sum() / base_tot * 100.0), 1)
            safe_pct = round(float(alloc[alloc["chokepoint"].isin(["Open Ocean", "Bypass Hormuz"])]["Committed Base (kbd)"].sum() / base_tot * 100.0), 1)
            fuj_kbd = round(float(alloc[alloc["grade"].str.contains("Fujairah", case=False, na=False)]["Allocated (kbd)"].sum()), 1)
            yan_kbd = round(float(alloc[alloc["grade"].str.contains("Yanbu", case=False, na=False)]["Allocated (kbd)"].sum()), 1)
            rows.append({
                "Policy Weight Assumption": prof_name,
                "Expected Cost ($/bbl)": out["expected_scen_usd"],
                "CVaR-90% Tail ($/bbl)": out["cvar_90_usd"],
                "Committed Hormuz (%)": h_pct,
                "Bypass + Open Ocean (%)": safe_pct,
                "Fujairah / Yanbu (kbd)": f"{fuj_kbd} / {yan_kbd}",
            })
    return pd.DataFrame(rows)


def run_peacetime_diversification(
    assays_df: pd.DataFrame,
    isprl_df: pd.DataFrame,
    market_df: pd.DataFrame = None,
    refineries_df: pd.DataFrame = None,
    futures_df: pd.DataFrame = None,
    jodi_df: pd.DataFrame = None,
    adcop_2027_expansion: bool = False,
) -> dict:
    """Exact peacetime insurance cost ($/bbl) comparing risk-neutral (lambda=0) vs CVaR-protected (lambda=0.45)."""
    if market_df is not None and len(market_df):
        pre = market_df[market_df["date"] < "2026-02-27"]["brent"]
        base_brent = float(pre.mean()) if len(pre) else float(market_df["brent"].median())
    else:
        base_brent = 75.0

    neutral = solve_supply_cut_cvar_lp(
        assays_df, isprl_df, brent_usd=base_brent, hormuz_cut=0.0, red_sea_cut=0.05, awrp_pct=0.25,
        cvar_weight=0.0, adcop_2027_expansion=adcop_2027_expansion, live_price_shock_usd=0.0,
        refineries_df=refineries_df, futures_df=futures_df, market_df=market_df, jodi_df=jodi_df,
    )
    insured = solve_supply_cut_cvar_lp(
        assays_df, isprl_df, brent_usd=base_brent, hormuz_cut=0.0, red_sea_cut=0.05, awrp_pct=0.25,
        cvar_weight=0.45, adcop_2027_expansion=adcop_2027_expansion, live_price_shock_usd=0.0,
        refineries_df=refineries_df, futures_df=futures_df, market_df=market_df, jodi_df=jodi_df,
    )
    premium = round(max(0.0, insured["expected_scen_usd"] - neutral["expected_scen_usd"]), 2)
    tail_saved = round(max(0.0, neutral["cvar_90_usd"] - insured["cvar_90_usd"]), 2)
    return {
        "calm_cost": neutral["expected_scen_usd"],
        "resilient_cost": insured["expected_scen_usd"],
        "insurance_premium_usd": premium,
        "tail_cvar_reduction_usd": tail_saved,
    }


def run_historical_replay(
    risk_df: pd.DataFrame,
    assays_df: pd.DataFrame,
    isprl_df: pd.DataFrame,
    refineries_df: pd.DataFrame = None,
    futures_df: pd.DataFrame = None,
    chokepoints_daily: pd.DataFrame = None,
    jodi_df: pd.DataFrame = None,
) -> dict:
    """Point-in-Time Historical Replay (zero fabricated AMBER/RED gaps; actual historical FRED Brent on each date)."""
    df = risk_df.sort_values("date").copy()
    df["date"] = pd.to_datetime(df["date"])

    calm_pre = df[(df["date"] >= "2022-07-01") & (df["date"] < "2023-11-01")]
    if len(calm_pre) < 40:
        calm_pre = df[df["date"] < "2026-02-27"]
    false_alarm_rate = round(float((calm_pre["regime"] == "RED").mean()) * 100.0, 1) if len(calm_pre) else 0.0

    crisis_window = df[df["date"] >= "2026-02-27"]
    if crisis_window.empty:
        crisis_window = df.tail(60)

    first_amber = crisis_window[crisis_window["regime"].isin(["AMBER", "RED"])]
    first_red = crisis_window[crisis_window["regime"] == "RED"]
    peak_row = crisis_window.loc[crisis_window["icb_usd"].idxmax()]

    amber_row = first_amber.iloc[0] if len(first_amber) else crisis_window.iloc[0]
    red_row = first_red.iloc[0] if len(first_red) else peak_row
    amber_date, red_date, peak_date = amber_row["date"], red_row["date"], peak_row["date"]

    lead_days_before_peak = int((peak_date - amber_date).days)
    early_window_days = int((red_date - amber_date).days)
    sudden_onset = bool(early_window_days == 0)

    def _state_on(row_s):
        dt_val = row_s["date"]
        h_cut = float(row_s.get("hormuz_def_7d", 0.0)) / 100.0
        rs_cut = float(row_s.get("redsea_def_7d", 0.0)) / 100.0
        awrp_est = round(0.25 + 6.5 * h_cut + 2.0 * rs_cut, 2)
        return h_cut, rs_cut, awrp_est, dt_val

    fleet_kbd = float(refineries_df[refineries_df["is_psu"] == 1]["cap_kbd"].sum()) if (refineries_df is not None and len(refineries_df)) else 3190.0
    fleet_mbd = fleet_kbd / 1000.0
    fx_avg = float(crisis_window["usd_inr"].mean())

    def _solve_on_row(r_series):
        hc, rsc, aw, dt_v = _state_on(r_series)
        return solve_supply_cut_cvar_lp(
            assays_df, isprl_df,
            brent_usd=float(r_series["brent"]), usd_inr=float(r_series["usd_inr"]),
            hormuz_cut=hc, red_sea_cut=rsc, awrp_pct=aw, cvar_weight=0.40,
            live_price_shock_usd=0.0,
            refineries_df=refineries_df, futures_df=futures_df,
            market_df=df[df["date"] <= dt_v], jodi_df=jodi_df,
        )

    sol_amber = _solve_on_row(amber_row)
    sol_red = sol_amber if sudden_onset else _solve_on_row(red_row)
    sol_peak = _solve_on_row(peak_row)

    naive_peak_usd = float(sol_peak["naive_landed_usd"]) if sol_peak["success"] else float(peak_row["icb_usd"])
    peak_lp_usd = float(sol_peak["avg_landed_usd"]) if sol_peak["success"] else naive_peak_usd
    amber_cost = float(sol_amber["avg_landed_usd"]) if sol_amber["success"] else naive_peak_usd
    red_cost = float(sol_red["avg_landed_usd"]) if sol_red["success"] else naive_peak_usd

    shock_days = max(21, lead_days_before_peak)
    amber_savings_cr = round(max(0.0, naive_peak_usd - amber_cost) * fleet_mbd * 1e6 * shock_days * fx_avg / 1e7, 0)
    red_savings_cr = round(max(0.0, naive_peak_usd - red_cost) * fleet_mbd * 1e6 * shock_days * fx_avg / 1e7, 0)
    peak_lp_savings_cr = round(max(0.0, naive_peak_usd - peak_lp_usd) * fleet_mbd * 1e6 * shock_days * fx_avg / 1e7, 0)

    early_bonus_cr = round(max(0.0, amber_savings_cr - (peak_lp_savings_cr if sudden_onset else red_savings_cr)), 0)
    non_h_kbd = float(sol_amber["alloc_df"][sol_amber["alloc_df"]["chokepoint"] != "Strait of Hormuz"]["Allocated (kbd)"].sum()) if sol_amber["success"] else 0.0
    barrels_protected_m = round((non_h_kbd * max(lead_days_before_peak, 1) * 0.25) / 1000.0, 2)

    return {
        "peak_date": str(peak_date.date()),
        "peak_icb_usd": float(peak_row["icb_usd"]),
        "amber_trigger_date": str(amber_date.date()),
        "red_trigger_date": str(red_date.date()),
        "sudden_onset": sudden_onset,
        "lead_days_before_peak": lead_days_before_peak,
        "early_window_days": early_window_days,
        "false_alarm_rate_pct": false_alarm_rate,
        "amber_savings_cr": amber_savings_cr,
        "red_savings_cr": red_savings_cr,
        "peak_lp_savings_cr": peak_lp_savings_cr,
        "early_bonus_cr": early_bonus_cr,
        "barrels_protected_m": barrels_protected_m,
        "isprl_days_extended": round(max(lead_days_before_peak, 0) * 0.25, 1),
    }


def compute_cross_psu_swap(
    usd_inr: float = 92.5,
    refineries_df: pd.DataFrame = None,
    assays_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """Bilateral Cross-PSU Cargo Swap (50/50 cost-savings split from demurrage + sweet/sour arbitrage)."""
    if refineries_df is None or assays_df is None or refineries_df.empty or assays_df.empty:
        return pd.DataFrame(columns=["PSU Refinery", "Cargo Swap Action", "Margin Gain ($/bbl)", "50/50 Annual Savings (INR Cr)"])

    psu = refineries_df[refineries_df["is_psu"] == 1].copy()
    demurrage_usd_bbl_day = 50000.0 / 1e6
    sweet_fob = float(assays_df[assays_df["sulphur"] < 0.5]["fob_diff"].mean())
    sour_fob = float(assays_df[assays_df["sulphur"] >= 1.5]["fob_diff"].mean())
    quality_spread = max(0.5, sweet_fob - sour_fob)

    constrained = psu.sort_values(["nci", "turnaround_hr"], ascending=[True, False]).head(2)
    complex_refs = psu.sort_values(["nci", "max_sulphur"], ascending=[False, False]).head(2)

    rows = []
    for (_, low_r), (_, high_r) in zip(constrained.iterrows(), complex_refs.iterrows()):
        saved_days = max(0.0, (float(low_r["turnaround_hr"]) - float(high_r["turnaround_hr"])) / 24.0)
        total_gain_bbl = round(saved_days * demurrage_usd_bbl_day + quality_spread * float(np.clip((high_r["nci"] - low_r["nci"]) / 10.0, 0.1, 0.75)), 2)
        swap_kbd = 0.15 * min(float(low_r["cap_kbd"]), float(high_r["cap_kbd"]))
        half_cr = round(total_gain_bbl * (swap_kbd * 1000.0 * 365.0) * usd_inr / 1e7 * 0.5, 1)

        rows.append({
            "PSU Refinery": f"{high_r['company']} {high_r['refinery']} (NCI {high_r['nci']})",
            "Cargo Swap Action": f"Absorbs sour parcel from {low_r['refinery']} ({saved_days:.1f}d faster berth)",
            "Margin Gain ($/bbl)": round(total_gain_bbl * 0.5, 2),
            "50/50 Annual Savings (INR Cr)": half_cr,
        })
        rows.append({
            "PSU Refinery": f"{low_r['company']} {low_r['refinery']} (NCI {low_r['nci']})",
            "Cargo Swap Action": f"Receives sweet parcel via {high_r['refinery']} swap (avoids high-S/TAN)",
            "Margin Gain ($/bbl)": round(total_gain_bbl * 0.5, 2),
            "50/50 Annual Savings (INR Cr)": half_cr,
        })
    return pd.DataFrame(rows)


def build_trigger_playbook(
    assays_df: pd.DataFrame,
    isprl_df: pd.DataFrame,
    brent_usd: float,
    risk_df: pd.DataFrame = None,
    chokepoints_summary: pd.DataFrame = None,
) -> pd.DataFrame:
    """Empirical operating trigger table (pure ASCII for FPDF Latin-1 compatibility)."""
    th = risk_df.attrs.get("empirical_thresholds", {}) if risk_df is not None else {}
    ovx_a, ovx_r = th.get("ovx_amber", 42.0), th.get("ovx_red", 52.0)
    vol_a, vol_r = th.get("vol_amber", 35.0), th.get("vol_red", 50.0)

    h_base = 55.0
    if chokepoints_summary is not None and not chokepoints_summary.empty:
        h_row = chokepoints_summary[chokepoints_summary["portid"] == "chokepoint6"]
        if len(h_row):
            h_base = float(h_row.iloc[0]["prewar_median_tankers"])
    h_amber, h_red = round(h_base * 0.80, 0), round(h_base * 0.50, 0)

    waf = assays_df.loc[assays_df["grade"] == "Bonny Light"].iloc[0]
    wti = assays_df.loc[assays_df["grade"] == "WTI Midland"].iloc[0]
    waf_wti_flip = round((float(wti["fob_diff"]) + float(wti["freight_base"])) - (float(waf["fob_diff"]) + float(waf["freight_base"])), 2)
    curve_band = round(brent_usd * 0.01, 2)

    return pd.DataFrame([
        {
            "Regime": "GREEN (Normal)",
            "Trigger Condition": f"Hormuz > {h_amber:.0f}/d | Red Sea Deficit < 35% | OVX < {ovx_a}",
            "Procurement & Reserves Action": f"Run Peacetime CVaR Slate; refill ISPRL if M1-M6 contango < -${curve_band}/bbl.",
            "What Flips It (Solver Breakeven)": f"Flips to AMBER if Hormuz < {h_amber:.0f}/d (-20%), Red Sea drop >= 35%, or IsolationForest flags anomaly.",
        },
        {
            "Regime": "AMBER (Early Warning)",
            "Trigger Condition": f"Hormuz {h_red:.0f}-{h_amber:.0f}/d OR Red Sea >= 35% drop OR OVX {ovx_a}-{ovx_r}",
            "Procurement & Reserves Action": "Pre-book Open-Ocean non-Hormuz parcels + lock 25% 60d supply on M2 futures + stage 20% ISPRL tranche.",
            "What Flips It (Solver Breakeven)": f"Flips WAF Bonny Light -> USGC WTI Midland if WAF diff rises +${waf_wti_flip}/bbl; flips to RED if Hormuz < {h_red:.0f}/d.",
        },
        {
            "Regime": "RED (Acute Blockade)",
            "Trigger Condition": f"Hormuz < {h_red:.0f}/d (-50%) OR Stress >= 75 OR (OVX >= {ovx_r} & Vol >= {vol_r}%)",
            "Procurement & Reserves Action": "Activate Two-Stage CVaR-90% Crisis Slate + Cross-PSU Cargo Swaps + 50% ISPRL strategic drawdown.",
            "What Flips It (Solver Breakeven)": f"De-escalates to AMBER after 5 consecutive days of Hormuz > {h_red:.0f}/d AND M1-M6 backwardation < ${curve_band}/bbl.",
        },
    ])