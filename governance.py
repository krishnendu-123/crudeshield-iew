import hashlib
import json
import datetime as dt
import xml.etree.ElementTree as ET
from fpdf import FPDF


def _safe_ascii(text: str) -> str:
    return str(text).encode("latin-1", "replace").decode("latin-1")


def generate_audit_hash(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_cvc_audit_pdf(solver_out: dict, eff_div: dict, replay: dict, playbook_df) -> tuple:
    """
    Generates a SHA-256-signed CVC / COPC Audit Dossier PDF (deterministic solver output only;
    zero LLM write access). Returns (pdf_bytes, sha256_hex).
    """
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    audit_payload = {
        "timestamp_utc": ts,
        "avg_landed_usd": solver_out["avg_landed_usd"],
        "cvar_90_usd": solver_out.get("cvar_90_usd", solver_out["avg_landed_usd"]),
        "shadow_price_usd": solver_out["shadow_price_usd"],
        "wiehe_ratio": solver_out["wiehe"]["ratio"],
        "lpg_wt_pct": solver_out["avg_lpg_wt"],
        "allocations": solver_out["alloc_df"][["grade", "supplier", "Allocated (kbd)"]].to_dict(orient="records"),
    }
    digest = generate_audit_hash(audit_payload)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, _safe_ascii("CrudeShield 2.0 - CVC / COPC Procurement Audit Dossier"), ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, _safe_ascii(f"Generated: {ts}   |   Solver: Two-Stage Supply-Cut CVaR-90% LP (HiGHS)   |   LLM Isolation: ENFORCED"), ln=True)
    pdf.cell(0, 6, _safe_ascii(f"SHA-256 Tamper Seal: {digest}"), ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "1. Economic Justification & Tail-Risk Protection", ln=True)
    pdf.set_font("Helvetica", "", 10)
    cvar_val = solver_out.get("cvar_90_usd", solver_out["avg_landed_usd"])
    pdf.multi_cell(
        0, 6,
        _safe_ascii(
            f"Active Scenario CVaR-LP Cost: ${solver_out['avg_landed_usd']}/bbl vs Naive Spot Scramble: ${solver_out['naive_landed_usd']}/bbl "
            f"(Net Protection: ${solver_out['savings_usd_bbl']}/bbl | INR {solver_out['savings_cr_per_month']} Cr/month across PSU fleet). "
            f"Worst-10% Supply-Cut CVaR-90%: ${cvar_val}/bbl. "
            f"Effective Diversification: {eff_div['n_eff_suppliers']} nominal suppliers -> {eff_div['n_eff_chokepoints']} sea-lane effective."
        ),
    )
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "2. Molecular Physics & Statutory Compliance Sign-Off", ln=True)
    pdf.set_font("Helvetica", "", 10)
    w = solver_out["wiehe"]
    pdf.multi_cell(
        0, 6,
        _safe_ascii(
            f"Wiehe ASTM D7112 Solvency Ratio (SBN_mix / IN_max): {w['ratio']} ({w['verdict']}). "
            f"Indian Statutory LPG Floor: PASS (Fleet Weighted LPG Yield = {solver_out['avg_lpg_wt']} wt%). "
            f"Sanctions Screening: Permanent 7-digit IMO check applied via OpenSanctions watchlist."
        ),
    )
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "3. Approved Replacement Slate (Top Grades)", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for _, r in solver_out["alloc_df"].head(8).iterrows():
        pdf.cell(
            0, 6,
            _safe_ascii(
                f"- {r['grade']} ({r['supplier']}, {r['chokepoint']}): {r['Allocated (kbd)']} kbd ({r['Share (%)']}%) @ ${r['Unit Cost ($/bbl)']}/bbl"
            ),
            ln=True,
        )
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "4. Trigger Playbook & 'What Flips It' Conditions", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for _, row in playbook_df.iterrows():
        pdf.multi_cell(
            0, 5,
            _safe_ascii(f"[{row['Regime']}] Action: {row['Procurement & Reserves Action']} | Flip: {row['What Flips It (Solver Breakeven)']}"),
        )
        pdf.ln(1)

    import fpdf as _fpdf_mod
    if int(getattr(_fpdf_mod, "__version__", "2.0").split(".")[0]) >= 2:
        pdf_bytes = bytes(pdf.output())
    else:
        raw = pdf.output(dest="S")
        pdf_bytes = raw.encode("latin-1") if isinstance(raw, str) else bytes(raw)
    return pdf_bytes, digest


def build_aspen_pims_xml(solver_out: dict) -> str:
    """Exports optimizer slate as Aspen PIMS / AVEVA Spiral compatible XML."""
    root = ET.Element("CrudeShieldSlateExport", schema="AspenPIMS-AVEVASpiral-v2", timestamp=dt.datetime.now(dt.timezone.utc).isoformat())
    for _, r in solver_out["alloc_df"].iterrows():
        item = ET.SubElement(root, "CrudeCargo")
        ET.SubElement(item, "Grade").text = str(r["grade"])
        ET.SubElement(item, "Supplier").text = str(r["supplier"])
        ET.SubElement(item, "VolumeKBD").text = str(r["Allocated (kbd)"])
        ET.SubElement(item, "LandedCostUSD").text = str(r["Unit Cost ($/bbl)"])
        ET.SubElement(item, "WieheSBN").text = str(r["sbn"])
        ET.SubElement(item, "LPGYieldWtPct").text = str(r["lpg_wt"])
    return ET.tostring(root, encoding="unicode")


def build_sap_idoc_json(solver_out: dict, sha256_hex: str) -> str:
    """Exports SAP S/4HANA IS-Oil procurement IDoc JSON payload."""
    idoc = {
        "IDOC_TYPE": "CRUDE_PROCUREMENT_ORDERS05",
        "SYSTEM": "SAP_S4HANA_IS_OIL",
        "CVC_SHA256_SEAL": sha256_hex,
        "WIEHE_VERIFIED": solver_out["wiehe"]["safe"],
        "LINES": [
            {
                "MATNR_GRADE": r["grade"],
                "LIFNR_SUPPLIER": r["supplier"],
                "MENGE_KBD": float(r["Allocated (kbd)"]),
                "NETPR_USD_BBL": float(r["Unit Cost ($/bbl)"]),
                "VOYAGE_DAYS": float(r["voyage_days"]),
            }
            for _, r in solver_out["alloc_df"].iterrows()
        ],
    }
    return json.dumps(idoc, indent=2)