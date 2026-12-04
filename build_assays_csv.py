import glob
import os
import pandas as pd

RAW_DIR = os.path.join("data", "assays_raw")
OUT_CSV = os.path.join("data", "crude_assays_custom.csv")

COUNTRY_CLEAN = {
    "united arab emirates": "UAE",
    "u.a.e.": "UAE",
    "united states": "USA",
    "u.s.a.": "USA",
    "us": "USA",
    "united kingdom": "UK",
}


def first_num_right(df, r, c, ncols):
    for k in range(c + 1, min(ncols, c + 8)):
        val = df.iloc[r, k]
        if pd.notna(val):
            s = str(val).replace("<", "").replace(",", "").strip()
            num = pd.to_numeric(s, errors="coerce")
            if pd.notna(num):
                return float(num)
    return None


def first_text_right(df, r, c, ncols):
    for k in range(c + 1, min(ncols, c + 6)):
        val = df.iloc[r, k]
        if pd.notna(val) and str(val).strip() and str(val).strip().lower() != "nan":
            return str(val).strip()
    return None


def parse_assay_file(path):
    xls = pd.ExcelFile(path)
    stem = os.path.splitext(os.path.basename(path))[0]
    rec = {
        "grade": stem.replace("_", " ").replace("-", " ").title(),
        "supplier": "Unknown",
        "api": None,
        "sulphur_wt": None,
        "acidity_tan": None,
        "bbl_per_mt": None,
        "source_file": os.path.basename(path),
    }

    for sheet in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet, header=None)
        nrows, ncols = df.shape

        # Fast-path for TotalEnergies standard 'Assay' sheet
        if sheet.strip().lower() == "assay" and nrows >= 10 and ncols >= 8:
            if str(df.iloc[1, 5]).strip().lower() == "crude":
                rec["grade"] = str(df.iloc[1, 7]).strip().title()
                raw_sup = str(df.iloc[2, 7]).strip()
                rec["supplier"] = COUNTRY_CLEAN.get(raw_sup.lower(), raw_sup)
                rec["api"] = round(float(pd.to_numeric(df.iloc[5, 4], errors="coerce")), 2)
                rec["bbl_per_mt"] = round(float(pd.to_numeric(df.iloc[6, 4], errors="coerce")), 3)
                rec["acidity_tan"] = round(float(pd.to_numeric(df.iloc[7, 4], errors="coerce")), 3)
                rec["sulphur_wt"] = round(float(pd.to_numeric(df.iloc[8, 4], errors="coerce")), 3)
                return rec

        # Generic scan for Equinor & ExxonMobil spreadsheets
        for r in range(min(nrows, 80)):
            for c in range(min(ncols, 12)):
                cell = str(df.iloc[r, c]).strip()
                low = cell.lower()
                if not cell or low == "nan":
                    continue

                if rec["api"] is None and ("°api" in low or "api gravity" in low or low == "api"):
                    v = first_num_right(df, r, c, ncols)
                    if v is not None and 5 <= v <= 70:
                        rec["api"] = round(v, 2)

                if (
                    rec["sulphur_wt"] is None
                    and ("sulphur" in low or "sulfur" in low)
                    and "mercaptan" not in low
                    and "hydrogen" not in low
                    and "h2s" not in low
                ):
                    if "wt" in low or "%" in low or low in ("sulphur", "sulfur", "total sulfur", "total sulphur"):
                        v = first_num_right(df, r, c, ncols)
                        if v is not None and 0 <= v <= 10:
                            rec["sulphur_wt"] = round(v, 3)

                if rec["acidity_tan"] is None and ("acidity" in low or "acid number" in low or low == "tan"):
                    v = first_num_right(df, r, c, ncols)
                    if v is not None and 0 <= v <= 10:
                        rec["acidity_tan"] = round(v, 3)

                if rec["bbl_per_mt"] is None and ("bbl/mt" in low or "bbl/tonne" in low or "bbl per mt" in low):
                    v = first_num_right(df, r, c, ncols)
                    if v is not None and 5 <= v <= 10:
                        rec["bbl_per_mt"] = round(v, 3)

                if rec["supplier"] == "Unknown" and low in ("country", "origin", "country of origin"):
                    t = first_text_right(df, r, c, ncols)
                    if t:
                        rec["supplier"] = COUNTRY_CLEAN.get(t.lower(), t)

    return rec


def main():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.xls*")))
    rows = [parse_assay_file(f) for f in files]
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"Extracted {len(out)} assays -> {OUT_CSV}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()