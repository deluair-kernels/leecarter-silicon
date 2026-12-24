#!/usr/bin/env python3
"""Fetch, pin, parse, and verify primary US mortality, exposure, and Treasury yield data.

Primary public sources (all official US Federal Government endpoints):
  1. CDC NCHS National Vital Statistics Reports (NVSR) Complete United States Life Tables,
     2006-2024 (19 consecutive years x 101 single ages 0..100+ x Total/Male/Female = 57 XLSX).
  2. US Census Bureau National Single-Year-of-Age Resident Population Estimates:
     - 2000-2010 Intercensal (us-est00int-alldata.csv, July 1 mid-year exposures 2006-2009)
     - 2010-2020 Intercensal (nc-est2020int-agesex-res.csv, July 1 exposures 2010-2019)
     - Vintage 2024 Population Estimates (nc-est2024-agesex-res.csv, July 1 exposures 2020-2024)
  3. US Department of the Treasury Daily Par Yield Curve Rates (2026 CSV) for actuarial
     life-annuity discounting (10Y / 20Y / 30Y constant-maturity Treasury yields).

CLI contract:
  --download / --refresh : Download raw files, build processed panel, write data/manifest.json.
  --verify               : Strictly read-only, fail-closed exact-set SHA-256 verification
                           against data/manifest.json (rejects missing or extra files).
  (--verify is mutually exclusive with --download and --refresh.)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.json"

NCHS_BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/NVSR"
NCHS_VOLUMES: list[tuple[int, str, str]] = [
    (2006, "58_21", "Table{i:02d}_Intercensal.xlsx"),
    (2007, "59_09", "Table{i:02d}_Intercensal.xlsx"),
    (2008, "61_03", "Table{i:02d}_Intercensal.xlsx"),
    (2009, "62_07", "Table{i:02d}_Intercensal.xlsx"),
    (2010, "63_07", "Table{i:02d}.xlsx"),
    (2011, "64_11", "Table{i:02d}.xlsx"),
    (2012, "65_08", "Table{i:02d}.xlsx"),
    (2013, "66_03", "Table{i:02d}.xlsx"),
    (2014, "66_04", "Table{i:02d}.xlsx"),
    (2015, "67_07", "table{i:02d}.xlsx"),
    (2016, "68_04", "table{i:02d}.xlsx"),
    (2017, "68_07", "Table{i:02d}.xlsx"),
    (2018, "69-12", "Table{i:02d}.xlsx"),
    (2019, "70-19", "Table{i:02d}.xlsx"),
    (2020, "71-01", "table{i:02d}.xlsx"),
    (2021, "72-12", "Table{i:02d}.xlsx"),
    (2022, "74-02", "table{i:02d}.xlsx"),
    (2023, "74-06", "Table{i:02d}.xlsx"),
    (2024, "75-05", "Table{i:02d}.xlsx"),
]

SEX_TABLES: list[tuple[int, str]] = [(1, "total"), (2, "male"), (3, "female")]

AUX_SOURCES: list[tuple[str, str, str]] = [
    (
        "census_2000_2010_intercensal.csv",
        "https://www2.census.gov/programs-surveys/popest/datasets/2000-2010/intercensal/national/us-est00int-alldata.csv",
        "US Census Bureau 2000-2010 National Intercensal Resident Population (July 1, single ages 0-84 & 85+)",
    ),
    (
        "census_2010_2020_intercensal.csv",
        "https://www2.census.gov/programs-surveys/popest/datasets/2010-2020/intercensal/national/asrh/nc-est2020int-agesex-res.csv",
        "US Census Bureau 2010-2020 National Intercensal Resident Population (July 1, single ages 0-100+)",
    ),
    (
        "census_2020_2024_vintage2024.csv",
        "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/national/asrh/nc-est2024-agesex-res.csv",
        "US Census Bureau Vintage 2024 National Resident Population (July 1, single ages 0-100+)",
    ),
    (
        "treasury_yield_curve_2026.csv",
        "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/2026/all?type=daily_treasury_yield_curve&field_tdr_date_value=2026&page&_format=csv",
        "US Department of the Treasury Daily Par Yield Curve Rates (2026)",
    ),
]


def expected_raw_specs() -> list[tuple[str, str, str]]:
    specs: list[tuple[str, str, str]] = []
    for year, vol, pat in NCHS_VOLUMES:
        for idx, sex in SEX_TABLES:
            fname = f"nchs_us_lifetable_{year}_{sex}.xlsx"
            url = f"{NCHS_BASE}/{vol}/{pat.format(i=idx)}"
            desc = f"CDC NCHS NVSR {vol} United States Complete Life Table {year} ({sex})"
            specs.append((fname, url, desc))
    specs.extend(AUX_SOURCES)
    return specs


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def curl_fetch(url: str) -> bytes:
    r = subprocess.run(
        ["curl", "-4", "-fsSL", "--retry", "3", "--max-time", "25", "-A", "Mozilla/5.0", url],
        capture_output=True,
        check=False,
    )
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"curl failed ({r.returncode}) for {url}: {r.stderr.decode(errors='replace')}")
    return r.stdout


def parse_xlsx_lifetable(path: Path) -> dict[int, dict[str, float]]:
    """Parse an official CDC NCHS complete life table XLSX (ages 0..100+) using stdlib only."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path, "r") as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))

    age_re = re.compile(r"^\s*(\d+)\s*[-–—]\s*(\d+)\s*$")
    open_re = re.compile(r"^\s*100\s*(?:and\s+(?:over|older)|\+)\s*$", re.IGNORECASE)

    table: dict[int, dict[str, float]] = {}
    for row in sheet.findall(".//m:sheetData/m:row", ns):
        cells: dict[int, str] = {}
        for c in row.findall("m:c", ns):
            ref = c.attrib.get("r", "")
            col_letters = "".join(ch for ch in ref if ch.isalpha())
            col_idx = 0
            for ch in col_letters:
                col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
            col_idx -= 1
            t = c.attrib.get("t", "")
            v = c.find("m:v", ns)
            if v is not None and v.text is not None:
                val = shared[int(v.text)] if t == "s" else v.text
            else:
                inline = c.find("m:is", ns)
                val = "".join(tn.text or "" for tn in inline.findall(".//m:t", ns)) if inline is not None else ""
            cells[col_idx] = val.strip()

        label = cells.get(0, "")
        age: int | None = None
        m = age_re.match(label)
        if m:
            a0, a1 = int(m.group(1)), int(m.group(2))
            if a1 == a0 + 1 and 0 <= a0 <= 99:
                age = a0
        elif open_re.match(label):
            age = 100

        if age is None:
            continue

        try:
            qx = float(cells[1])
            lx = float(cells[2])
            dx = float(cells[3])
            Lx = float(cells[4])
            Tx = float(cells[5])
            ex = float(cells[6])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Malformed numeric row at age {age} in {path.name}: {cells}") from exc

        # Exact life-table central death rate m_x = d_x / L_x (for open interval 100+, d_100 = l_100 and L_100 = T_100)
        mx = (lx / Tx) if age == 100 else (dx / Lx)
        if not (mx > 0.0 and Lx > 0.0 and ex > 0.0):
            raise ValueError(f"Non-positive mortality/exposure at age {age} in {path.name}: mx={mx}, Lx={Lx}, ex={ex}")

        table[age] = {
            "qx": qx,
            "lx": lx,
            "dx": dx,
            "Lx": Lx,
            "Tx": Tx,
            "ex": ex,
            "mx": mx,
        }

    expected_ages = set(range(101))
    if set(table.keys()) != expected_ages:
        missing = sorted(expected_ages - set(table.keys()))
        raise ValueError(f"{path.name}: missing ages {missing[:10]} (got {len(table)} ages)")
    return table


def parse_census_exposures(
    lifetables: dict[str, dict[int, dict[int, dict[str, float]]]],
) -> dict[str, dict[int, list[float]]]:
    """Build exact July-1 mid-year US resident population exposures E_{x,t} for ages 0..100+ and years 2006..2024."""
    exposures: dict[str, dict[int, list[float]]] = {
        sex: {} for _, sex in SEX_TABLES
    }

    # 1) 2006-2009 from US Census 2000-2010 intercensal (single ages 0..84 + 85+ apportioned by exact NCHS L_x share)
    sex_col_00 = {"total": "TOT_POP", "male": "TOT_MALE", "female": "TOT_FEMALE"}
    raw_00: dict[str, dict[int, dict[int, float]]] = {s: {y: {} for y in range(2006, 2010)} for s in sex_col_00}
    with (RAW_DIR / "census_2000_2010_intercensal.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            yr = int(row["YEAR"])
            mo = int(row["MONTH"])
            age = int(row["AGE"])
            if 2006 <= yr <= 2009 and mo == 7 and 0 <= age <= 85:
                for sex, col in sex_col_00.items():
                    raw_00[sex][yr][age] = float(row[col])

    for sex in sex_col_00:
        for yr in range(2006, 2010):
            lt = lifetables[sex][yr]
            vec = [0.0] * 101
            for a in range(85):
                vec[a] = raw_00[sex][yr][a]
            pop85plus = raw_00[sex][yr][85]
            lx_tail = [lt[a]["Lx"] for a in range(85, 101)]
            lx_sum = sum(lx_tail)
            for idx, a in enumerate(range(85, 101)):
                vec[a] = pop85plus * (lx_tail[idx] / lx_sum)
            exposures[sex][yr] = vec

    # 2) 2010-2019 from US Census 2010-2020 intercensal (direct single ages 0..100+)
    sex_code_map = {0: "total", 1: "male", 2: "female"}
    for sex in ("total", "male", "female"):
        for yr in range(2010, 2020):
            exposures[sex][yr] = [0.0] * 101

    with (RAW_DIR / "census_2010_2020_intercensal.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            s_code = int(row["SEX"])
            age = int(row["AGE"])
            if s_code in sex_code_map and 0 <= age <= 100:
                sex = sex_code_map[s_code]
                for yr in range(2010, 2020):
                    exposures[sex][yr][age] = float(row[f"POPESTIMATE{yr}"])

    # 3) 2020-2024 from US Census Vintage 2024 (direct single ages 0..100+)
    for sex in ("total", "male", "female"):
        for yr in range(2020, 2025):
            exposures[sex][yr] = [0.0] * 101

    with (RAW_DIR / "census_2020_2024_vintage2024.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            s_code = int(row["SEX"])
            age = int(row["AGE"])
            if s_code in sex_code_map and 0 <= age <= 100:
                sex = sex_code_map[s_code]
                for yr in range(2020, 2025):
                    exposures[sex][yr][age] = float(row[f"POPESTIMATE{yr}"])

    # Sanity check: all exposures strictly positive
    for sex in ("total", "male", "female"):
        for yr in range(2006, 2025):
            vec = exposures[sex][yr]
            if len(vec) != 101 or any(v <= 0.0 for v in vec):
                raise ValueError(f"Invalid exposure vector for {sex} {yr}")
    return exposures


def parse_treasury_yields() -> dict[str, object]:
    """Parse latest US Treasury constant-maturity yield curve observation from 2026 CSV."""
    with (RAW_DIR / "treasury_yield_curve_2026.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty Treasury yield curve CSV")
    latest = rows[0]
    tenors = ["1 Yr", "2 Yr", "5 Yr", "10 Yr", "20 Yr", "30 Yr"]
    curve = {}
    for k in tenors:
        val = latest.get(k, "").strip()
        if not val:
            raise ValueError(f"Missing Treasury yield for tenor {k} on {latest.get('Date')}")
        curve[k] = round(float(val) / 100.0, 6)
    return {
        "observation_date": latest["Date"].strip(),
        "source": "US Department of the Treasury Daily Par Yield Curve (2026)",
        "yields_decimal": curve,
        "annuity_discount_tenor": "20 Yr",
        "annuity_discount_rate": curve["20 Yr"],
    }


def build_processed_panel() -> Path:
    """Parse all pinned raw files into data/processed/us_mortality_panel.json."""
    years = [yr for yr, _, _ in NCHS_VOLUMES]
    ages = list(range(101))

    lifetables: dict[str, dict[int, dict[int, dict[str, float]]]] = {
        sex: {} for _, sex in SEX_TABLES
    }
    for yr, _, _ in NCHS_VOLUMES:
        for _, sex in SEX_TABLES:
            p = RAW_DIR / f"nchs_us_lifetable_{yr}_{sex}.xlsx"
            lifetables[sex][yr] = parse_xlsx_lifetable(p)

    exposures = parse_census_exposures(lifetables)
    treasury = parse_treasury_yields()

    populations: dict[str, dict[str, object]] = {}
    for _, sex in SEX_TABLES:
        # Row-major A x T matrices (A=101 ages, T=19 years)
        E_mat: list[list[float]] = []
        D_mat: list[list[float]] = []
        mx_mat: list[list[float]] = []
        for a in ages:
            E_row: list[float] = []
            D_row: list[float] = []
            mx_row: list[float] = []
            for yr in years:
                e_val = exposures[sex][yr][a]
                m_val = lifetables[sex][yr][a]["mx"]
                d_val = m_val * e_val
                E_row.append(round(e_val, 4))
                mx_row.append(m_val)
                D_row.append(round(d_val, 6))
            E_mat.append(E_row)
            D_mat.append(D_row)
            mx_mat.append(mx_row)

        official_e0 = {str(yr): round(lifetables[sex][yr][0]["ex"], 6) for yr in years}
        official_e65 = {str(yr): round(lifetables[sex][yr][65]["ex"], 6) for yr in years}
        total_implied_deaths = {
            str(yr): round(sum(D_mat[a][t_idx] for a in ages), 1)
            for t_idx, yr in enumerate(years)
        }
        populations[sex] = {
            "exposure_E": E_mat,
            "deaths_D": D_mat,
            "central_rate_mx": mx_mat,
            "official_nchs_e0": official_e0,
            "official_nchs_e65": official_e65,
            "total_implied_deaths": total_implied_deaths,
        }

    panel = {
        "schema_version": "1.0",
        "description": (
            "United States Complete Single-Year-of-Age Mortality & Exposure Panel (2006-2024, "
            "ages 0..100+, Total / Male / Female) compiled from official CDC NCHS Complete "
            "US Life Tables (NVSR Vols. 58-75) and US Census Bureau Intercensal/Vintage 2024 "
            "National Resident Population Estimates, paired with US Treasury Par Yield Curve."
        ),
        "exposure_methodology_note": (
            "Years 2010-2024 use direct US Census single-year-of-age (0..100+) July 1 resident "
            "population estimates (2010-2020 Intercensal; 2020-2024 Vintage 2024). Years 2006-2009 "
            "use direct US Census 2000-2010 Intercensal single ages 0..84 and apportion the exact "
            "Census 85+ total across ages 85..100+ by each year's official NCHS life-table stationary "
            "distribution L_x / sum(L_{85..100+}), preserving exact NCHS central death rates m_{x,t} "
            "and exact Census 85+ exposure totals. Implied deaths D_{x,t} = m_{x,t} * E_{x,t}."
        ),
        "years": years,
        "ages": ages,
        "n_ages": len(ages),
        "n_years": len(years),
        "treasury_curve": treasury,
        "populations": populations,
    }

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROC_DIR / "us_mortality_panel.json"
    out_path.write_text(json.dumps(panel, indent=2) + "\n", encoding="utf-8")
    return out_path


def download_and_pin() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    specs = expected_raw_specs()

    print(f"Fetching {len(specs)} primary US Federal Government files (CDC NCHS, US Census, US Treasury)...")

    def _fetch_one(spec: tuple[str, str, str]) -> dict[str, object]:
        fname, url, desc = spec
        raw = curl_fetch(url)
        dest = RAW_DIR / fname
        dest.write_bytes(raw)
        return {
            "path": f"raw/{fname}",
            "url": url,
            "description": desc,
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        entries = list(ex.map(_fetch_one, specs))

    # Remove any unexpected stale files in raw/ before pinning manifest
    expected_raw_names = {fname for fname, _, _ in specs}
    for existing in list(RAW_DIR.iterdir()):
        if existing.name not in expected_raw_names:
            existing.unlink()

    panel_path = build_processed_panel()
    panel_bytes = panel_path.read_bytes()
    entries.append(
        {
            "path": "processed/us_mortality_panel.json",
            "url": "derived://from_pinned_raw_sources",
            "description": "Parsed US 2006-2024 single-age (0..100+) mortality, exposure & Treasury yield panel",
            "bytes": len(panel_bytes),
            "sha256": sha256_bytes(panel_bytes),
        }
    )

    entries.sort(key=lambda e: str(e["path"]))
    manifest = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(entries),
        "files": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Print demographic summary sanity check
    panel = json.loads(panel_bytes.decode("utf-8"))
    tot = panel["populations"]["total"]
    print(
        f"Pinned {len(entries)} files in data/manifest.json | "
        f"US Total e0: 2006={tot['official_nchs_e0']['2006']:.2f}, "
        f"2019={tot['official_nchs_e0']['2019']:.2f}, "
        f"2021={tot['official_nchs_e0']['2021']:.2f}, "
        f"2024={tot['official_nchs_e0']['2024']:.2f} | "
        f"US 20Y Treasury ({panel['treasury_curve']['observation_date']}): "
        f"{panel['treasury_curve']['annuity_discount_rate']*100:.2f}%"
    )
    return 0


def verify_manifest() -> int:
    """Strictly read-only, fail-closed exact-set SHA-256 verification."""
    if not MANIFEST_PATH.is_file():
        print("FAIL: data/manifest.json is missing", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: could not parse data/manifest.json: {exc}", file=sys.stderr)
        return 1

    if not isinstance(manifest, dict):
        print("FAIL: data/manifest.json root must be a JSON object", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        print("FAIL: data/manifest.json has empty or invalid 'files' list", file=sys.stderr)
        return 1

    expected_url_map: dict[str, str] = {
        f"raw/{fname}": url for fname, url, _ in expected_raw_specs()
    }
    expected_url_map["processed/us_mortality_panel.json"] = "derived://from_pinned_raw_sources"
    expected_set = set(expected_url_map.keys())

    file_count = manifest.get("file_count")
    if isinstance(file_count, bool) or not isinstance(file_count, int) or file_count != len(files) or file_count != len(expected_set):
        print(
            f"FAIL: manifest file_count mismatch: file_count={file_count!r}, "
            f"entries={len(files)}, expected={len(expected_set)}",
            file=sys.stderr,
        )
        return 1

    sha_re = re.compile(r"^[0-9a-f]{64}$")
    manifest_map: dict[str, dict[str, object]] = {}
    for item in files:
        if not isinstance(item, dict):
            print("FAIL: non-object entry in manifest 'files' list", file=sys.stderr)
            return 1
        rel = item.get("path")
        if not isinstance(rel, str) or rel in manifest_map:
            print(f"FAIL: invalid or duplicate manifest entry: {rel!r}", file=sys.stderr)
            return 1
        url = item.get("url")
        if not isinstance(url, str) or not url.strip():
            print(f"FAIL: missing or empty source URL on manifest entry {rel!r}", file=sys.stderr)
            return 1
        if rel in expected_url_map and url != expected_url_map[rel]:
            print(f"FAIL: source URL mismatch on {rel!r}: got {url!r}", file=sys.stderr)
            return 1
        desc = item.get("description")
        if not isinstance(desc, str) or not desc.strip():
            print(f"FAIL: missing description on manifest entry {rel!r}", file=sys.stderr)
            return 1
        nbytes = item.get("bytes")
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes <= 0:
            print(f"FAIL: invalid byte count on manifest entry {rel!r}: {nbytes!r}", file=sys.stderr)
            return 1
        sha = item.get("sha256")
        if not isinstance(sha, str) or not sha_re.match(sha):
            print(f"FAIL: invalid sha256 format on manifest entry {rel!r}", file=sys.stderr)
            return 1
        manifest_map[rel] = item

    if set(manifest_map.keys()) != expected_set:
        missing = sorted(expected_set - set(manifest_map.keys()))
        extra = sorted(set(manifest_map.keys()) - expected_set)
        print(f"FAIL: manifest file set mismatch | missing={missing[:5]} extra={extra[:5]}", file=sys.stderr)
        return 1

    # Discover actual entries on disk under data/raw and data/processed (reject symlinks & extra files!)
    actual_on_disk: set[str] = set()
    for sub in ("raw", "processed"):
        sub_dir = DATA_DIR / sub
        if sub_dir.is_symlink() or not sub_dir.is_dir():
            print(f"FAIL: missing or invalid directory data/{sub}", file=sys.stderr)
            return 1
        for p in sub_dir.rglob("*"):
            if p.is_symlink():
                print(f"FAIL: unexpected symlink in data tree: {p.relative_to(DATA_DIR).as_posix()}", file=sys.stderr)
                return 1
            if p.is_dir():
                continue
            if not p.is_file():
                print(f"FAIL: unexpected non-regular file in data tree: {p.relative_to(DATA_DIR).as_posix()}", file=sys.stderr)
                return 1
            actual_on_disk.add(p.relative_to(DATA_DIR).as_posix())

    if actual_on_disk != expected_set:
        missing = sorted(expected_set - actual_on_disk)
        extra = sorted(actual_on_disk - expected_set)
        print(f"FAIL: on-disk file set mismatch | missing={missing[:5]} extra={extra[:5]}", file=sys.stderr)
        return 1

    for rel, item in sorted(manifest_map.items()):
        p = DATA_DIR / rel
        actual_bytes = p.stat().st_size
        if actual_bytes != item.get("bytes"):
            print(f"FAIL: size mismatch on {rel}: expected {item.get('bytes')}, got {actual_bytes}", file=sys.stderr)
            return 1
        actual_sha = sha256_file(p)
        if actual_sha != item.get("sha256"):
            print(f"FAIL: SHA-256 mismatch on {rel}", file=sys.stderr)
            return 1

    print(f"PASS: verified exact set of {len(manifest_map)} pinned data files (read-only)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch, pin, and verify US mortality and Treasury data.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="Download raw files, process panel, write manifest.")
    group.add_argument("--refresh", action="store_true", help="Re-download all raw files and regenerate manifest.")
    group.add_argument("--verify", action="store_true", help="Read-only fail-closed exact-set SHA-256 check.")
    args = parser.parse_args()

    if args.verify:
        return verify_manifest()
    return download_and_pin()


if __name__ == "__main__":
    raise SystemExit(main())
