import calendar
import glob
import os
import pandas as pd

DATA_DIR = "data"
RAW_DIR = os.path.join(DATA_DIR, "tradestat_raw")
PPAC_CSV = os.path.join(DATA_DIR, "ppac_icb_monthly.csv")
OUT_CSV = os.path.join(DATA_DIR, "imports_monthly.csv")

MONTH_MAP = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "may": "05", "jun": "06", "jul": "07", "aug": "08",
    "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}

SUPPLIER_CLEAN = {
    "iran": "Iran",
    "iraq": "Iraq",
    "brazil": "Brazil",
    "oman": "Oman",
    "angola": "Angola",
    "russia": "Russia",
    "nigeria": "Nigeria",
    "saudi arab": "Saudi Arabia",
    "saudi arabia": "Saudi Arabia",
    "saudiarabia": "Saudi Arabia",
    "u arab emts": "UAE",
    "uae": "UAE",
    "united arab emirates": "UAE",
    "u s a": "USA",
    "usa": "USA",
    "united states": "USA",
}

ppac = pd.read_csv(PPAC_CSV).set_index("month")["icb_usd_monthly"].to_dict()
files = sorted(glob.glob(os.path.join(RAW_DIR, "*.xls*")))
records = []

for path in files:
    xls = pd.ExcelFile(path)
    df = pd.read_excel(path, sheet_name=xls.sheet_names[0], header=None)

    stem = os.path.splitext(os.path.basename(path))[0].replace("_import", "")
    country_raw = stem
    for r in range(min(5, len(df))):
        row_txt = " ".join(df.iloc[r].dropna().astype(str))
        if "Country:" in row_txt:
            part = row_txt.split("Country:", 1)[1]
            country_raw = part.split("Commodity:", 1)[0].strip()
            break

    supplier = SUPPLIER_CLEAN.get(country_raw.strip().lower(), country_raw.strip().title())

    hdr_idx = None
    for r in range(min(10, len(df))):
        vals = [str(x).strip().lower() for x in df.iloc[r].tolist()]
        if "month" in vals and any("us$" in v for v in vals):
            hdr_idx = r
            break
    if hdr_idx is None:
        print(f"SKIPPED (no Month/US$ header found): {path}")
        continue

    sub = df.iloc[hdr_idx + 1 :].copy()
    sub.columns = [str(x).strip() for x in df.iloc[hdr_idx].tolist()]
    usd_col = [c for c in sub.columns if "us$" in c.lower()][0]

    for _, row in sub.iterrows():
        m_str = str(row.get("Month", "")).strip().lower()[:3]
        if m_str not in MONTH_MAP:
            continue
        yr = str(row.get("Year", "2026")).strip()[:4]
        if not yr.isdigit():
            yr = "2026"
        ym = f"{yr}-{MONTH_MAP[m_str]}"
        usd_m = pd.to_numeric(str(row[usd_col]).replace(",", ""), errors="coerce")
        if pd.isna(usd_m):
            usd_m = 0.0

        icb_px = ppac.get(ym, 95.0)
        days = calendar.monthrange(int(yr), int(MONTH_MAP[m_str]))[1]
        volume_kbd = round((float(usd_m) * 1e6 / float(icb_px)) / (days * 1000.0), 2)

        records.append({
            "month": ym,
            "supplier": supplier,
            "volume_kbd": volume_kbd,
        })

out = pd.DataFrame(records).drop_duplicates(subset=["month", "supplier"], keep="last")
out = out.sort_values(["month", "supplier"]).reset_index(drop=True)
out.to_csv(OUT_CSV, index=False)
print(f"Wrote {len(out)} rows across {out['supplier'].nunique()} suppliers -> {OUT_CSV}")
print(out.groupby("supplier")["volume_kbd"].last())