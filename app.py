import os
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ingest_live import DB_PATH, run_ingestion
from analytics_engine import (
    compute_effective_diversification,
    build_contagion_graph,
    compute_market_risk_signals,
    analyze_futures_and_cracks,
    compute_time_to_pain,
    summarize_gdelt_confirmation,
)
from ml_engine import (
    run_anomaly_benchmark,
    train_purged_volatility_forecaster,
    find_similar_past_episodes,
)
from optimizer_engine import (
    WEIGHT_PROFILES,
    compute_historical_brent_anchors,
    wiehe_compatibility_check,
    check_refinery_feasibility,
    screen_dropin_assays,
    solve_supply_cut_cvar_lp,
    compute_supply_cvar_pareto,
    run_price_shock_sensitivity,
    run_weight_sensitivity_analysis,
    run_peacetime_diversification,
    run_historical_replay,
    compute_cross_psu_swap,
    build_trigger_playbook,
)
from governance import build_cvc_audit_pdf, build_aspen_pims_xml, build_sap_idoc_json

st.set_page_config(page_title="CrudeShield 2.0 | IEW Hackathon", layout="wide")

REQUIRED_TABLES = [
    "market_spot_fx", "futures_curve", "hormuz_telemetry",
    "chokepoints_daily", "chokepoints_summary", "jodi_country_supply",
    "eia_steo_metrics", "gdelt_alerts", "gdelt_timeline",
    "refineries_23", "crude_assays", "isprl_caverns", "vessel_sanctions",
]


@st.cache_data(ttl=900)
def load_all_tables():
    if not os.path.exists(DB_PATH):
        run_ingestion(DB_PATH)
    con = duckdb.connect(DB_PATH, read_only=True)
    existing = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    con.close()
    if not set(REQUIRED_TABLES).issubset(existing):
        run_ingestion(DB_PATH)
    con = duckdb.connect(DB_PATH, read_only=True)
    data = {t: con.execute(f"SELECT * FROM {t}").fetchdf() for t in REQUIRED_TABLES}
    con.close()
    return data


@st.cache_data(ttl=900)
def run_ai_pipeline(market_df: pd.DataFrame, chokepoints_daily: pd.DataFrame):
    anom_sum, anom_bench, joint_info = run_anomaly_benchmark(chokepoints_daily)
    vol_fc = train_purged_volatility_forecaster(market_df, chokepoints_daily, gap_days=10)
    return anom_sum, anom_bench, joint_info, vol_fc


# Sidebar Controls
st.sidebar.title("CrudeShield 2.0")
st.sidebar.caption("AI Anomaly + Purged Forecaster + Two-Stage CVaR-90% LP")

if st.sidebar.button("Refresh Live APIs (DuckDB)", width="stretch"):
    with st.spinner("Syncing FRED, PPAC, TradeStat, IMF PortWatch, JODI, EIA STEO, GDELT & OpenSanctions..."):
        status = run_ingestion(DB_PATH)
        st.cache_data.clear()
        st.sidebar.success(f"Synced: {status['market_source']}")

data = load_all_tables()
market_df = data["market_spot_fx"]
futures_df = data["futures_curve"]
hormuz_df = data["hormuz_telemetry"]
chokepoints_daily = data["chokepoints_daily"]
chokepoints_summary = data["chokepoints_summary"]
jodi_df = data["jodi_country_supply"]
eia_steo_df = data["eia_steo_metrics"]
alerts_df = data["gdelt_alerts"]
gdelt_timeline = data["gdelt_timeline"]
refineries_df = data["refineries_23"]
assays_df = data["crude_assays"]
isprl_df = data["isprl_caverns"]
sanctions_df = data["vessel_sanctions"]

risk_df = compute_market_risk_signals(market_df, chokepoints_daily=chokepoints_daily)
latest = risk_df.iloc[-1]
anom_sum, anom_bench, joint_info, vol_fc = run_ai_pipeline(market_df, chokepoints_daily)
episodes_df = find_similar_past_episodes(risk_df, top_n=4)
hist_anchors_df = compute_historical_brent_anchors(market_df)


def _emp_cut(pid: str, fallback: int) -> int:
    row = chokepoints_summary[chokepoints_summary["portid"] == pid]
    if len(row):
        val = int(round(float(row.iloc[0]["empirical_cut_pct"]) / 5.0) * 5)
        return int(np.clip(val, 0, 95))
    return fallback


emp_hormuz_default = _emp_cut("chokepoint6", 60)
emp_redsea_default = _emp_cut("chokepoint4", 35)

st.sidebar.subheader("Scenario Stress & CVaR Controls")
hormuz_cut = st.sidebar.slider("Hormuz Disruption (%)", 0, 95, emp_hormuz_default, 5) / 100.0
red_sea_cut = st.sidebar.slider("Red Sea / Bab el-Mandeb Cut (%)", 0, 90, emp_redsea_default, 5) / 100.0
russia_cut = st.sidebar.slider("Russia Sanctions Cut (%)", 0, 80, 0, 5) / 100.0
price_shock_usd = st.sidebar.slider(
    "Incremental Brent Shock ($/bbl)", 0, 40, 0, 1,
    help="Added on top of live FRED Brent. Default $0 avoids double-counting active crisis pricing; slide up to stress-test an extra +$5 to +$40 jump.",
)
awrp_pct = st.sidebar.slider("War-Risk Insurance AWRP (% hull)", 0.25, 10.0, 4.5, 0.25)
comm_tank_days = st.sidebar.slider("OMC Commercial Crude Cover (days, MoPNG ref)", 8, 45, 19, 1)
cvar_weight = st.sidebar.slider("CVaR-90% Tail Risk Aversion (lambda)", 0.0, 0.95, 0.40, 0.05)
weight_profile = st.sidebar.selectbox(
    "Scenario Weight Assumption",
    list(WEIGHT_PROFILES.keys()),
    index=1,
    help="Policy stress weights for the 8 canonical scenarios (assumptions, not calibrated probabilities).",
)
monsoon_active = st.sidebar.checkbox("Southwest Monsoon (Mangalore SPM Closed)", value=False)
enforce_term_contracts = st.sidebar.checkbox("Enforce PSU Term-Contract Floors (40% min)", value=True)
adcop_2027 = st.sidebar.checkbox("2027 Fujairah ADCOP Expansion (3.0 Mbd)", value=False)

# Pre-compute core outputs
eff_div = compute_effective_diversification(assays_df)
mkt_struct = analyze_futures_and_cracks(futures_df, float(latest["usd_inr"]), market_df=market_df, refineries_df=refineries_df)
ttp_df = compute_time_to_pain(
    refineries_df, isprl_df, hormuz_cut, comm_tank_days, monsoon_active,
    assays_df=assays_df, red_sea_cut_pct=red_sea_cut, russia_cut_pct=russia_cut,
)
solver_out = solve_supply_cut_cvar_lp(
    assays_df, isprl_df,
    brent_usd=float(latest["brent"]),
    usd_inr=float(latest["usd_inr"]),
    hormuz_cut=hormuz_cut,
    red_sea_cut=red_sea_cut,
    russia_cut=russia_cut,
    monsoon_active=monsoon_active,
    awrp_pct=awrp_pct,
    cvar_weight=cvar_weight,
    enforce_term_contracts=enforce_term_contracts,
    adcop_2027_expansion=adcop_2027,
    weight_profile=weight_profile,
    live_price_shock_usd=float(price_shock_usd),
    refineries_df=refineries_df,
    futures_df=futures_df,
    market_df=market_df,
    jodi_df=jodi_df,
)
replay = run_historical_replay(
    risk_df, assays_df, isprl_df,
    refineries_df=refineries_df, futures_df=futures_df,
    chokepoints_daily=chokepoints_daily, jodi_df=jodi_df,
)
playbook_df = build_trigger_playbook(
    assays_df, isprl_df, float(latest["brent"]),
    risk_df=risk_df, chokepoints_summary=chokepoints_summary,
)

# Header KPI Banner
st.title("CrudeShield 2.0 — AI-Powered Crude Procurement & Supply-Risk Intelligence")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Current Regime", str(latest["regime"]), f"Stress: {latest['stress_pct']}/100 | H-Drop: {latest['hormuz_def_7d']}%")
c2.metric("Indian Crude Basket", f"${latest['icb_usd']}/bbl", f"INR {latest['icb_inr']:,.0f}/bbl")
c3.metric("Effective Diversification", f"{eff_div['n_eff_chokepoints']} sea-lane", f"Looks like {eff_div['nominal_count']} active suppliers")
c4.metric("Earliest Cluster Pain", f"Day {ttp_df.iloc[0]['Days Until Pain']}", f"{ttp_df.iloc[0]['Cluster']}")
if solver_out["success"]:
    c5.metric("CVaR-LP Savings vs Naive", f"${solver_out['savings_usd_bbl']}/bbl", f"CVaR-90%: ${solver_out['cvar_90_usd']}/bbl")
else:
    c5.metric("CVaR-LP Solver", "Infeasible", solver_out.get("message", "Relax constraints"))

tabs = st.tabs([
    "1. Command Center & Anomaly AI",
    "2. Purged Forecaster, Futures & Analogs",
    "3. Supply-Cut CVaR-90% LP & Metallurgy",
    "4. Historical Replay (Zero Look-Ahead)",
    "5. Trigger Playbook & CVC Export",
])

# --- TAB 1: COMMAND CENTER, ISOLATION FOREST & 90-DAY GDELT CONFIRMATION ---
with tabs[0]:
    st.subheader(f"Hidden Concentration: Looks Like {eff_div['nominal_count']} Active Suppliers, Behaves Like {eff_div['n_eff_chokepoints']} Sea Lanes")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Nominal Supplier Effective N", eff_div["n_eff_suppliers"])
    k2.metric("Sea-Lane Adjusted Effective N", eff_div["n_eff_chokepoints"])
    k3.metric("Hormuz + Sanctions Stress N", eff_div["n_eff_stress"])
    k4.metric("Joint 4-Strait AI Score", f"{joint_info['joint_score']}/100", f"Cape Reroute: {joint_info['cape_reroute_pct']:+.1f}%")

    col_l, col_r = st.columns([1.2, 1.0])
    with col_l:
        st.markdown(f"**Cluster Time-to-Pain Countdown** *(Commercial Cover = {comm_tank_days}d; 70% working stock minus berth turnaround + local ISPRL)*")
        fig_ttp = px.bar(
            ttp_df, x="Days Until Pain", y="Cluster", orientation="h", color="Status",
            text="Days Until Pain",
            color_discrete_map={"CRITICAL (Short before cargo arrives)": "#d93025", "TIGHT (<5d cushion)": "#f29900", "COVERED": "#1e8e3e"},
        )
        fig_ttp.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(color="#000000", size=13),
            xaxis=dict(
                title="<b>Days Until Pain</b>",
                showline=True,
                linewidth=2,
                linecolor="#000000",
                ticks="outside",
                tickcolor="#000000",
                tickwidth=1.5,
                showgrid=True,
                gridcolor="#CBD5E1",
                zeroline=True,
                zerolinecolor="#000000",
                zerolinewidth=2,
                tickfont=dict(color="#000000", size=13, weight="bold"),
                title_font=dict(color="#000000", size=14),
            ),
            yaxis=dict(
                title="<b>Cluster</b>",
                showline=True,
                linewidth=2,
                linecolor="#000000",
                ticks="outside",
                tickcolor="#000000",
                tickwidth=1.5,
                tickfont=dict(color="#000000", size=13, weight="bold"),
                title_font=dict(color="#000000", size=14),
            ),
            legend=dict(
                font=dict(color="#000000", size=13, weight="bold"),
                title_font=dict(color="#000000", size=13, weight="bold"),
            ),
        )
        fig_ttp.update_traces(textfont=dict(size=13, family="Arial Black"))
        st.plotly_chart(fig_ttp, width="stretch", theme=None)
        
    with col_r:
        st.markdown(f"**Hormuz Tanker Crossings & Empirical Transit Deficit** (`{hormuz_df.iloc[-1]['source_mode']}`)")
        fig_h = go.Figure()
        fig_h.add_trace(go.Bar(x=hormuz_df["date"], y=hormuz_df["crossings"], name="Daily Tankers (PortWatch)", marker_color="#1a73e8"))
        fig_h.add_trace(go.Scatter(x=hormuz_df["date"], y=hormuz_df["deficit_pct"], name="Transit Deficit vs Pre-Crisis Median (%)", yaxis="y2", line=dict(color="#d93025", width=2)))
        fig_h.update_layout(
            height=300, margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(title="Tankers / day"),
            yaxis2=dict(title="Deficit %", overlaying="y", side="right", range=[0, 100]),
            legend=dict(orientation="h", y=1.14),
        )
        st.plotly_chart(fig_h, width="stretch")

        trigger_choice = st.selectbox("3-Hop Supply Dependency Shock Source", ["Strait of Hormuz", "Bab el-Mandeb", "Bypass Hormuz", "Global Freight"])
        _, path_df = build_contagion_graph(trigger_choice, max(hormuz_cut, 0.25), assays_df=assays_df, refineries_df=refineries_df)
        st.markdown("**Top Cascading Exposure Paths (TradeStat + Refinery Compatibility Graph)**")
        st.dataframe(path_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader(f"Maritime Anomaly Detection: Isolation Forest vs. Rolling Z-Score Baseline ({joint_info['joint_status']})")
    a1, a2 = st.columns([1.25, 1.0])
    with a1:
        st.markdown("**Live 4-Chokepoint Status (Trained on Calm 2019-Oct 2023 PortWatch Flows)**")
        st.dataframe(anom_sum, width="stretch", hide_index=True)
    with a2:
        st.markdown("**Out-of-Sample Event Backtest: Red Sea (Dec 2023) & Hormuz (Mar 2026)**")
        st.dataframe(anom_bench, width="stretch", hide_index=True)
        st.caption("False-alarm rates evaluated strictly on calm holdout period (Jul 2022 - Oct 2023).")

    with st.expander("IMF PortWatch Multi-Chokepoint Summary & JODI-Oil Export Ceilings"):
        st.dataframe(chokepoints_summary, width="stretch", hide_index=True)
        st.dataframe(jodi_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("90-Day Maritime News Confirmation Signal (GDELT timelinevol + timelinetone)")
    g_conf = summarize_gdelt_confirmation(gdelt_timeline, anom_sum)
    getattr(st, g_conf["badge_level"])(g_conf["headline"])

    if g_conf["available"]:
        gn1, gn2, gn3 = st.columns([0.9, 0.9, 2.2])
        gn1.metric("Chokepoint News Spike Z-Score", f"{g_conf['vol_zscore']:+.2f} sigma", "3d avg vs prior 60d")
        gn2.metric("3-Day Media Tone", f"{g_conf['tone_3d']:+.2f}", f"Shift: {g_conf['tone_drop']:+.2f} vs 60d")
        with gn3:
            fig_gd = go.Figure()
            fig_gd.add_trace(go.Bar(x=gdelt_timeline["date"], y=gdelt_timeline["vol_zscore"], name="News Volume Spike (Z-Score)", marker_color="#f29900"))
            fig_gd.add_trace(go.Scatter(x=gdelt_timeline["date"], y=gdelt_timeline["tone_3d"], name="3d Avg Media Tone", yaxis="y2", line=dict(color="#d93025", width=2)))
            fig_gd.add_hline(y=1.5, line_dash="dot", line_color="#d93025")
            fig_gd.update_layout(
                height=190, margin=dict(l=10, r=10, t=10, b=10),
                yaxis=dict(title="Vol Z-Score"),
                yaxis2=dict(title="Tone", overlaying="y", side="right"),
                legend=dict(orientation="h", y=1.18),
            )
            st.plotly_chart(fig_gd, width="stretch")
        st.caption(
            f"Source: `{g_conf['source_mode']}` | Acts strictly as an independent Tab 1 confirmation & early-watchlist signal; "
            "excluded from 2019-2026 ML training because GDELT's free API covers a 90-day rolling window."
        )

    st.markdown("**Live GDELT Maritime Alerts & OpenSanctions 7-Digit IMO Watchlist (300 Vessels)**")
    f1, f2 = st.columns([1.4, 1.0])
    if not alerts_df.empty:
        f1.dataframe(alerts_df[["seen_date", "target_node", "verification", "title"]], width="stretch", hide_index=True)
    else:
        f1.info("GDELT API rate-limited on last pull; click Refresh Live APIs to retry.")
    f2.dataframe(sanctions_df, width="stretch", hide_index=True)

# --- TAB 2: PURGED WALK-FORWARD FORECASTER, FUTURES & EPISODE k-NN ---
with tabs[1]:
    st.subheader("Indian Crude Basket vs. Brent & Rolling 20-Day Volatility Band")
    plot_df = risk_df.tail(360)
    fig_m = go.Figure()
    fig_m.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["band_upper"], line=dict(width=0), showlegend=False))
    fig_m.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["band_lower"], fill="tonexty", fillcolor="rgba(26,115,232,0.16)", line=dict(width=0), name="90% Rolling Volatility Band"))
    fig_m.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["icb_usd"], name="Indian Crude Basket ($/bbl)", line=dict(color="#1a73e8", width=2)))
    fig_m.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["brent"], name="Brent ($/bbl)", line=dict(color="#5f6368", dash="dot")))
    fig_m.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="USD / bbl")
    st.plotly_chart(fig_m, width="stretch")

    st.subheader("Purged Walk-Forward Forecaster: Next-10-Day Annualized Brent Volatility (10-Day Embargo Gap)")
    if vol_fc.get("ok"):
        if vol_fc["ml_beat_baseline"]:
            st.success(vol_fc["honest_verdict"])
        else:
            st.warning(vol_fc["honest_verdict"])

        ml_l, ml_r = st.columns([1.1, 1.0])
        with ml_l:
            v1, v2, v3 = st.columns(3)
            v1.metric("Deployed Next-10d Vol", f"{vol_fc['deployed_pred_vol']}%", f"Current 10d: {vol_fc['current_10d_vol']}%")
            v2.metric("Training Span", f"{vol_fc['n_samples']} days", f"Gap: {vol_fc['gap_days']}d purge")
            v3.metric("Active Engine", vol_fc["deployed_model"].split("(")[0].strip(), vol_fc["date_span"])
            st.markdown("**Chronological Purged Walk-Forward Benchmark (Zero Overlap Leakage)**")
            st.dataframe(vol_fc["benchmark_df"], width="stretch", hide_index=True)
        with ml_r:
            fig_imp = px.bar(
                vol_fc["feature_importance"], x="Importance (%)", y="Feature", orientation="h",
                text="Importance (%)", title="Tree Forecaster Feature Importances (Market + PortWatch)",
            )
            fig_imp.update_layout(height=280, margin=dict(l=10, r=10, t=35, b=10), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_imp, width="stretch")
    else:
        st.info(vol_fc.get("message", "Insufficient history for purged walk-forward validation."))

    if not episodes_df.empty:
        st.markdown("**Historical Episode Analog Finder (k-NN on Vol, OVX, Momentum & Chokepoint Deficits)**")
        st.dataframe(episodes_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Live Futures Term Structure (Backwardation / Contango) & 60-Day Procurement Lock-In")
    d1, d2 = st.columns([1.1, 1.0])
    with d1:
        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=futures_df["tenor_label"], y=futures_df["brent_fut"], mode="lines+markers", name="Brent Curve ($/bbl)"))
        fig_f.add_trace(go.Scatter(x=futures_df["tenor_label"], y=futures_df["wti_fut"], mode="lines+markers", name="NYMEX WTI Futures ($/bbl)"))
        fig_f.update_layout(height=270, margin=dict(l=10, r=10, t=15, b=10), yaxis_title="USD / bbl")
        st.plotly_chart(fig_f, width="stretch")
        st.info(
            f"**ISPRL Signal ({mkt_struct['curve_state']}):** {mkt_struct['spr_signal']} | "
            f"M1-M6 Spread: `${mkt_struct['spread_m1_m6']}/bbl` | Roll Yield: `{mkt_struct['roll_yield_pct']}%/yr`"
        )
    with d2:
        st.dataframe(mkt_struct["hedge_table"], width="stretch", hide_index=True)
        m_a, m_b, m_c = st.columns(3)
        m_a.metric("20d Realized Vol", f"{latest['realized_vol_ann']}%")
        m_b.metric("Diesel Crack (HO=F)", f"${mkt_struct['diesel_crack_usd']}/bbl" if mkt_struct["diesel_crack_usd"] is not None else "N/A")
        m_c.metric("Gasoline Crack (RB=F)", f"${mkt_struct['gasoline_crack_usd']}/bbl" if mkt_struct["gasoline_crack_usd"] is not None else "N/A")

# --- TAB 3: TWO-STAGE PHYSICAL SUPPLY-CUT CVaR-90% LP, PRICE SHOCK & WEIGHT SENSITIVITY ---
with tabs[2]:
    st.subheader("Two-Stage Physical Supply-Cut CVaR-90% LP (Shared Country Caps, Bypass Terminals, Wiehe & LPG)")

    w1, w2 = st.columns([1.0, 1.35])
    with w1:
        heavy_pct = st.slider("Wiehe Fouling Check — Heavy Sour Heel % (Basrah Heavy: SBN 63, IN 35)", 5, 95, 25, 5)
        light_pct = 100 - heavy_pct
        blend_check = wiehe_compatibility_check([63.0, 29.0], [35.0, 11.0], [heavy_pct / 100.0, light_pct / 100.0])
        lin_api = round(23.9 * heavy_pct / 100 + 41.5 * light_pct / 100, 1)
        lin_s = round(3.83 * heavy_pct / 100 + 0.22 * light_pct / 100, 2)
        st.write(f"**Linear API/Sulphur Blend:** `{lin_api} deg API`, `{lin_s}% S`")
        if blend_check["safe"]:
            st.success(f"Wiehe SBN/IN = {blend_check['ratio']} — {blend_check['verdict']}")
        else:
            st.error(f"Wiehe SBN/IN = {blend_check['ratio']} — {blend_check['verdict']}")

        pareto_df = compute_supply_cvar_pareto(
            assays_df, isprl_df, float(latest["brent"]), float(latest["usd_inr"]),
            hormuz_cut, red_sea_cut, russia_cut, awrp_pct,
            enforce_term_contracts=enforce_term_contracts,
            adcop_2027_expansion=adcop_2027,
            weight_profile=weight_profile,
            live_price_shock_usd=float(price_shock_usd),
            refineries_df=refineries_df, futures_df=futures_df,
            market_df=market_df, jodi_df=jodi_df,
        )
        if not pareto_df.empty:
            fig_ef = px.line(
                pareto_df, x="Expected Cost ($/bbl)", y="CVaR-90% Tail Cost ($/bbl)", markers=True,
                hover_data=["CVaR Weight (lambda)", "Committed Hormuz (%)"],
                title=f"Supply-Cut Pareto Frontier ({weight_profile})",
            )
            fig_ef.update_layout(height=250, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_ef, width="stretch")

    with w2:
        if solver_out["success"]:
            s1, s2, s3 = st.columns(3)
            s1.metric("Active Scenario Cost", f"${solver_out['avg_landed_usd']}/bbl", f"Naive Spot: ${solver_out['naive_landed_usd']}/bbl")
            s2.metric("Expected Cost (All 9 Scen.)", f"${solver_out['expected_scen_usd']}/bbl", f"Savings: INR {solver_out['savings_cr_per_month']:,.0f} Cr/mo")
            s3.metric("CVaR-90% Worst-Case Cost", f"${solver_out['cvar_90_usd']}/bbl", f"VaR-90 (eta): ${solver_out['var_90_usd']}/bbl")
            alloc_view = solver_out["alloc_df"][["grade", "supplier", "chokepoint", "Committed Base (kbd)", "Spot Recourse (kbd)", "Allocated (kbd)", "Share (%)"]]
            st.dataframe(
                alloc_view.style
                .set_properties(**{"color": "#000000", "font-weight": "600"})
                .format("{:.1f}", subset=["Committed Base (kbd)", "Spot Recourse (kbd)", "Allocated (kbd)", "Share (%)"]),
                width="stretch", hide_index=True,
            )
            st.caption(
                f"Active ISPRL Draw: {solver_out['weekly_spr_kbd'][0]} kbd | Unmet: {solver_out['weekly_unmet_kbd'][0]} kbd | "
                f"Fleet LPG Yield: `{solver_out['avg_lpg_wt']} wt%` | Term Floors: `{enforce_term_contracts}` | "
                f"Fujairah Cap: `{'1,050' if adcop_2027 else '650'} kbd`"
            )
        else:
            st.error(f"CVaR-LP infeasible: {solver_out.get('message')}")

    st.divider()
    st.subheader("Crude Price-Shock Sensitivity (+$0, +$5, +$15, +$30/bbl) & FRED Historical Reference Anchors")
    ps_df = run_price_shock_sensitivity(
        assays_df, isprl_df, float(latest["brent"]), float(latest["usd_inr"]),
        hormuz_cut, red_sea_cut, russia_cut, awrp_pct,
        cvar_weight=cvar_weight,
        enforce_term_contracts=enforce_term_contracts,
        adcop_2027_expansion=adcop_2027,
        weight_profile=weight_profile,
        refineries_df=refineries_df, futures_df=futures_df,
        market_df=market_df, jodi_df=jodi_df,
    )
    ps_l, ps_r = st.columns([1.05, 1.25])
    with ps_l:
        if not ps_df.empty:
            fig_ps = go.Figure()
            fig_ps.add_trace(go.Bar(
                x=ps_df["Shock Label"], y=ps_df["Active Cost ($/bbl)"],
                name="Active Landed Cost ($/bbl)", marker_color="#1a73e8",
                text=ps_df["Active Cost ($/bbl)"], textposition="outside",
            ))
            fig_ps.add_trace(go.Scatter(
                x=ps_df["Shock Label"], y=ps_df["Committed Hormuz (%)"],
                name="Committed Hormuz (%)", yaxis="y2", mode="lines+markers",
                line=dict(color="#d93025", width=2.5),
            ))
            fig_ps.update_layout(
                title="Landed Cost vs. Hormuz Allocation Across Price Shocks",
                height=265, margin=dict(l=10, r=10, t=35, b=10),
                yaxis=dict(title="Cost ($/bbl)"),
                yaxis2=dict(title="Hormuz (%)", overlaying="y", side="right", range=[0, 25]),
                legend=dict(orientation="h", y=1.18),
            )
            st.plotly_chart(fig_ps, width="stretch")
    with ps_r:
        st.dataframe(ps_df, width="stretch", hide_index=True)
        if not hist_anchors_df.empty:
            st.markdown("**Observed FRED Historical Brent Jumps (Reference Anchors — Not Overfit Slopes)**")
            st.dataframe(hist_anchors_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("**Shared Country JODI Ceilings & Bypass Terminal Bottlenecks (Zero Double-Counting)**")
    if solver_out["success"]:
        st.dataframe(solver_out["cap_audit_df"], width="stretch", hide_index=True)
       

    st.divider()
    r1, r2 = st.columns([1.15, 1.0])
    with r1:
        st.markdown(f"**Second-Stage Supply-Cut Scenarios ({weight_profile} — Stress Assumptions)**")
        if solver_out["success"]:
            st.dataframe(solver_out["scenario_df"], width="stretch", hide_index=True)
            st.caption("Stress weights represent policy planning assumptions, not statistically calibrated event probabilities.")
    with r2:
        st.markdown("**Scenario Weight Sensitivity Analysis (Robustness Check)**")
        sens_df = run_weight_sensitivity_analysis(
            assays_df, isprl_df, float(latest["brent"]), float(latest["usd_inr"]),
            hormuz_cut, red_sea_cut, russia_cut, awrp_pct,
            cvar_weight=cvar_weight,
            enforce_term_contracts=enforce_term_contracts,
            adcop_2027_expansion=adcop_2027,
            live_price_shock_usd=float(price_shock_usd),
            refineries_df=refineries_df, futures_df=futures_df,
            market_df=market_df, jodi_df=jodi_df,
        )
        st.dataframe(sens_df, width="stretch", hide_index=True)
        pt = run_peacetime_diversification(
            assays_df, isprl_df, market_df=market_df, refineries_df=refineries_df,
            futures_df=futures_df, jodi_df=jodi_df, adcop_2027_expansion=adcop_2027,
        )
        st.caption(
            f"Peacetime Diversification Trade-off: Paying **+${pt['insurance_premium_usd']}/bbl** in expected cost "
            f"cuts worst-10% supply-cut CVaR by **-${pt['tail_cvar_reduction_usd']}/bbl**."
        )

    st.markdown("**Bilateral Cross-PSU Cargo Swaps (50/50 Cost-Savings Split)**")
    st.dataframe(compute_cross_psu_swap(float(latest["usd_inr"]), refineries_df=refineries_df, assays_df=assays_df), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Deterministic 4-Spec Drop-In Assay Screener")
    s_left, s_right = st.columns([0.9, 2.1])
    with s_left:
        blocked_grade = st.selectbox("Blocked / Disrupted Crude Grade", assays_df["grade"].tolist(), index=0)
        default_ref_idx = (
            int(refineries_df.index[refineries_df["refinery"] == "Mumbai (BPCL)"][0])
            if (refineries_df["refinery"] == "Mumbai (BPCL)").any() else 0
        )
        selected_ref = st.selectbox("Target Indian Refinery", refineries_df["refinery"].tolist(), index=default_ref_idx)
        avoid_choke = st.checkbox("Exclude same disrupted chokepoint", value=True)

    b_row, sub_df, y_grades, x_refs, z_mat, text_mat = screen_dropin_assays(
        assays_df, refineries_df, blocked_grade, selected_ref, top_n=5, avoid_same_chokepoint=avoid_choke
    )
    with s_right:
        st.dataframe(sub_df, width="stretch", hide_index=True)
       

    fig_sub = go.Figure(
        data=go.Heatmap(
            z=z_mat, x=x_refs, y=y_grades, text=text_mat,
            texttemplate="%{text}", textfont=dict(color="white", size=12),
            colorscale=[[0.0, "#d93025"], [1.0, "#1e8e3e"]],
            zmin=0, zmax=1, showscale=False, xgap=3, ygap=3,
        )
    )
    fig_sub.update_layout(
        title="4-Spec Refinery Metallurgy Check Across 8 Major Indian Refineries (API, Sulphur, TAN & V+Ni)",
        height=260, margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_sub, width="stretch")

    with st.expander("View All 23 PPAC Indian Refineries (267.1 MMTPA) Metallurgy Matrix"):
        st.dataframe(check_refinery_feasibility(assays_df, refineries_df, float(latest["brent"])), width="stretch", hide_index=True)

# --- TAB 4: P1-FIXED HISTORICAL REPLAY (ZERO FABRICATED GAPS) ---
with tabs[3]:
    st.subheader("Point-in-Time 2026 Shock Replay")
    if replay["sudden_onset"]:
        st.info(
            f"**Sudden Weekend Shock Detected ({replay['amber_trigger_date']}):** Strikes began Saturday Feb 28 and Hormuz traffic "
            "halted immediately, jumping straight to RED on Monday with a **0-day AMBER-to-RED gap**. "
            "Rather than fabricating an artificial AMBER advantage, this chart compares **Acting at Trigger Day vs. Waiting Until the Late-March Peak**."
        )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Lead Time Before Peak", f"{replay['lead_days_before_peak']} days", f"First Alert: {replay['amber_trigger_date']} | Peak: {replay['peak_date']}")
    m2.metric("Calm Pre-Crisis False Alarms", f"{replay['false_alarm_rate_pct']}%", "RED alerts on calm holdout")
    m3.metric("Savings: Act on Trigger Day", f"INR {replay['amber_savings_cr']:,.0f} Cr", "CVaR-LP vs Naive Peak")
    m4.metric("Early-Action Bonus", f"+INR {replay['early_bonus_cr']:,.0f} Cr", f"vs Waiting for Peak | {replay['barrels_protected_m']}M bbl")

    if replay["sudden_onset"]:
        comp_df = pd.DataFrame([
            {"Response Policy": "Naive Spot Scramble (Peak)", "Savings vs Naive Peak (INR Cr)": 0},
            {"Response Policy": f"Optimize Late at Peak ({replay['peak_date']})", "Savings vs Naive Peak (INR Cr)": replay["peak_lp_savings_cr"]},
            {"Response Policy": f"Act Immediately on Trigger ({replay['red_trigger_date']})", "Savings vs Naive Peak (INR Cr)": replay["amber_savings_cr"]},
        ])
    else:
        comp_df = pd.DataFrame([
            {"Response Policy": "Naive Spot Scramble (Peak)", "Savings vs Naive Peak (INR Cr)": 0},
            {"Response Policy": f"Wait for RED ({replay['red_trigger_date']})", "Savings vs Naive Peak (INR Cr)": replay["red_savings_cr"]},
            {"Response Policy": f"Act Early at AMBER ({replay['amber_trigger_date']})", "Savings vs Naive Peak (INR Cr)": replay["amber_savings_cr"]},
        ])

    fig_early = px.bar(comp_df, x="Response Policy", y="Savings vs Naive Peak (INR Cr)", text="Savings vs Naive Peak (INR Cr)", color="Response Policy")
    fig_early.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig_early, width="stretch")
    st.caption("Evaluated with identical empirical AWRP scaling and strictly point-in-time FRED/PPAC & IMF PortWatch inputs on each historical date.")

# --- TAB 5: TRIGGER PLAYBOOK & CVC EXPORT ---
with tabs[4]:
    st.subheader("Actionable Trigger Playbook")
    st.dataframe(playbook_df, width="stretch", hide_index=True)

    st.subheader("Enterprise Handoff: SHA-256 CVC/COPC Audit Dossier & ERP Connectors")
    if solver_out["success"]:
        pdf_bytes, sha_hex = build_cvc_audit_pdf(solver_out, eff_div, replay, playbook_df)
        xml_str = build_aspen_pims_xml(solver_out)
        idoc_str = build_sap_idoc_json(solver_out, sha_hex)

        st.code(f"SHA-256 Tamper-Evident Audit Seal: {sha_hex}", language="text")
        e1, e2, e3 = st.columns(3)
        e1.download_button("Download Signed CVC/COPC Audit PDF", data=pdf_bytes, file_name="CrudeShield_CVC_Audit_Dossier.pdf", mime="application/pdf", width="stretch")
        e2.download_button("Export Aspen PIMS / AVEVA Spiral XML", data=xml_str, file_name="CrudeShield_PIMS_Slate.xml", mime="application/xml", width="stretch")
        e3.download_button("Export SAP S/4HANA IS-Oil IDoc JSON", data=idoc_str, file_name="CrudeShield_SAP_IDoc.json", mime="application/json", width="stretch")
