#!/usr/bin/env python3
"""
Scrape ALL local HKJC Double Trio (孖T), First 4 (四連環), and Quartet (四重彩)
results and full-field Win Odds across the 206 local meetings in
data/hkjc_tt_meetings.json (2024/25, 2025/26, and 2026/27 through 2026-12-20).

Reuses the 618 Triple Trio leg races already saved in data/hkjc_tt_runners.csv
and data/hkjc_tt_races.csv so only remaining races (~1,380) are fetched from
localresults.

Outputs:
  data/hkjc_dt_pools.json     - All Double Trio pools (~900+)
  data/hkjc_all_races.csv     - All local races (~2,000) with Win/Q/Trio/Tierce/F4/QT divs
  data/hkjc_all_runners.csv   - All runner rows (~24,000) with Win Odds & place (1..N)
"""
from __future__ import annotations

import csv
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_tls = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_tls, "session"):
        s = requests.Session()
        s.headers.update(HEADERS)
        _tls.session = s
    return _tls.session


def fetch_html(url: str, retries: int = 4, timeout: int = 25) -> str | None:
    s = get_session()
    for attempt in range(retries):
        try:
            resp = s.get(url, timeout=timeout)
            if resp.status_code == 200 and len(resp.text) > 1000:
                return resp.text
        except requests.RequestException:
            pass
        time.sleep(0.6 * (attempt + 1))
    return None


def parse_float(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    if not s or s in ("---", "-", "N/A", "Not Won", "REFUND", "VOID"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_place(raw: str) -> tuple[int | None, bool]:
    raw = raw.strip().upper()
    if not raw or raw in ("---", "-", "WV", "WX", "UR", "PU", "FE", "TNP", "DISQ", "DNF", "SCR"):
        return None, False
    is_dh = "DH" in raw
    m = re.search(r"(\d+)", raw)
    if not m:
        return None, is_dh
    return int(m.group(1)), is_dh


def parse_resultsall(racedate: str, season: str, venue: str, html: str) -> tuple[list[dict], list[dict]]:
    """Parse every race's dividends and every Double Trio pool from resultsall."""
    soup = BeautifulSoup(html, "lxml")
    races_out: list[dict] = []
    dts_out: list[dict] = []

    # Map each dividend table to its race number by checking preceding header text
    race_tables: list[tuple[int, dict[str, str], Any]] = []
    # Find race headers like "Race 1 (123)" or "Race 1" in divs/tables
    current_race_no = 0
    current_meta: dict[str, str] = {}

    for elem in soup.find_all(["div", "tr", "table"]):
        if elem.name == "tr":
            txt = elem.get_text(" ", strip=True)
            m = re.match(r"^Race\s+(\d+)\b(?:\s*\((\d+)\))?", txt, re.I)
            if m and len(txt) < 220:
                current_race_no = int(m.group(1))
                current_meta = {"race_index": m.group(2) or ""}
                # Extract class / distance / surface / going from next rows or text
                md = re.search(r"(\d{3,4})\s*M\b", txt, re.I)
                if md:
                    current_meta["distance"] = md.group(1)
        elif elem.name == "table":
            # Identify Dividend tables: contain "Winning Combination" and "Dividend (HK$)"
            head_txt = elem.get_text(" ", strip=True)
            if "Winning Combination" in head_txt and "Dividend" in head_txt:
                # Look upward for Race header if current_race_no didn't catch it
                rno = current_race_no
                if rno == 0:
                    prev = elem.find_previous(string=re.compile(r"Race\s+\d+", re.I))
                    if prev:
                        m = re.search(r"Race\s+(\d+)", prev, re.I)
                        if m:
                            rno = int(m.group(1))
                # Actually even safer: scan previous sibling/text with "Race N" and distance
                prev_race = elem.find_previous("tr", string=False)
                # Walk back up to find race header bar
                for tag in elem.find_all_previous(["tr", "td", "span", "p", "div"], limit=40):
                    t = tag.get_text(" ", strip=True)
                    m = re.match(r"^Race\s+(\d+)\b(?:\s*\((\d+)\))?", t, re.I)
                    if m and 4 <= len(t) <= 220:
                        rno = int(m.group(1))
                        current_meta = {"race_index": m.group(2) or ""}
                        md = re.search(r"(Class\s+\d|Group\s+\d|Griffins|Hong Kong|Cup|Trophy|Handicap|Restricted)", t, re.I)
                        if md:
                            current_meta["race_class_raw"] = t
                        break
                if rno > 0:
                    race_tables.append((rno, dict(current_meta), elem))

    # Deduplicate by race_no (keep largest dividend table per race)
    seen_r: dict[int, tuple[dict, Any]] = {}
    for rno, meta, tbl in race_tables:
        if rno not in seen_r or len(tbl.find_all("tr")) > len(seen_r[rno][1].find_all("tr")):
            seen_r[rno] = (meta, tbl)

    for rno in sorted(seen_r.keys()):
        meta, tbl = seen_r[rno]
        rec: dict[str, Any] = {
            "racedate": racedate,
            "season": season,
            "venue": venue,
            "race_no": rno,
            "race_index": meta.get("race_index", ""),
            "win_div": None,
            "place_min_div": None,
            "quinella_div": None,
            "forecast_div": None,
            "tierce_div": None,
            "trio_div": None,
            "trio_combo": "",
            "trio_n_winners": 0,
            "f4_div": None,
            "f4_combo": "",
            "f4_n_winners": 0,
            "f4_refund": False,
            "qt_div": None,
            "qt_combo": "",
            "qt_n_winners": 0,
            "qt_refund": False,
        }

        cur_pool = ""
        dt_buffer: dict[str, dict[str, Any]] = {}

        for tr in tbl.find_all("tr"):
            tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if not tds or tds[0] in ("Dividend", "Pool"):
                continue
            if len(tds) == 3:
                pool_name, combo, div_str = tds[0].upper().strip(), tds[1].strip(), tds[2].strip()
                cur_pool = pool_name
            elif len(tds) == 2:
                combo, div_str = tds[0].strip(), tds[1].strip()
                pool_name = cur_pool
            else:
                continue

            if "JOCKEY CHALLENGE" in pool_name or "TRAINER CHALLENGE" in pool_name:
                cur_pool = ""
                continue

            val = parse_float(div_str)
            is_refund = "REFUND" in div_str.upper()

            if pool_name == "WIN":
                if rec["win_div"] is None and val is not None:
                    rec["win_div"] = val
            elif pool_name == "PLACE":
                if val is not None:
                    if rec["place_min_div"] is None or val < rec["place_min_div"]:
                        rec["place_min_div"] = val
            elif pool_name == "QUINELLA":
                if rec["quinella_div"] is None and val is not None:
                    rec["quinella_div"] = val
            elif pool_name == "FORECAST":
                if rec["forecast_div"] is None and val is not None:
                    rec["forecast_div"] = val
            elif pool_name == "TIERCE":
                if rec["tierce_div"] is None and val is not None:
                    rec["tierce_div"] = val
            elif pool_name == "TRIO":
                if val is not None:
                    rec["trio_n_winners"] += 1
                    if rec["trio_div"] is None:
                        rec["trio_div"] = val
                        rec["trio_combo"] = combo
            elif pool_name == "FIRST 4":
                if is_refund:
                    rec["f4_refund"] = True
                elif val is not None:
                    rec["f4_n_winners"] += 1
                    if rec["f4_div"] is None:
                        rec["f4_div"] = val
                        rec["f4_combo"] = combo
            elif pool_name == "QUARTET":
                if is_refund:
                    rec["qt_refund"] = True
                elif val is not None:
                    rec["qt_n_winners"] += 1
                    if rec["qt_div"] is None:
                        rec["qt_div"] = val
                        rec["qt_combo"] = combo
            elif "DOUBLE TRIO" in pool_name and "TRIPLE" not in pool_name:
                # e.g., "1ST DOUBLE TRIO" .. "5TH DOUBLE TRIO" or "DOUBLE TRIO"
                if pool_name not in dt_buffer:
                    m_ord = re.search(r"(\d+)", pool_name)
                    dt_ord = int(m_ord.group(1)) if m_ord else 1
                    dt_buffer[pool_name] = {
                        "racedate": racedate,
                        "season": season,
                        "venue": venue,
                        "dt_name": pool_name,
                        "dt_ord": dt_ord,
                        "leg1": rno - 1,
                        "leg2": rno,
                        "is_rollover": False,
                        "is_refund": False,
                        "combos": [],
                        "dividends": [],
                        "n_rows": 0,
                    }
                dt_obj = dt_buffer[pool_name]
                dt_obj["n_rows"] += 1
                cu = combo.upper()
                if is_refund:
                    dt_obj["is_refund"] = True
                if "/F" in cu or "ANY COMBINATION" in cu or "NOT WON" in div_str.upper() or "NO WINNER" in div_str.upper():
                    dt_obj["is_rollover"] = True
                dt_obj["combos"].append(combo)
                dt_obj["dividends"].append(val)

        races_out.append(rec)
        for dt_obj in dt_buffer.values():
            dt_obj["has_dh"] = (len(dt_obj["dividends"]) > 1)
            dt_obj["main_dividend"] = None if dt_obj["is_rollover"] else (
                dt_obj["dividends"][0] if dt_obj["dividends"] else None
            )
            dt_obj["consolation_dividend"] = (
                dt_obj["dividends"][0] if (dt_obj["is_rollover"] and dt_obj["dividends"]) else None
            )
            dts_out.append(dt_obj)

    return races_out, dts_out


def parse_localresults_runners(racedate: str, venue: str, race_no: int, html: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract race metadata + runner win odds & finishing places from localresults."""
    soup = BeautifulSoup(html, "lxml")
    meta: dict[str, Any] = {
        "racedate": racedate,
        "venue": venue,
        "race_no": race_no,
        "race_class": "",
        "distance": None,
        "surface": "",
        "course": "",
        "going": "",
        "race_index": "",
        "field_size_total": 0,
        "field_size": 0,
        "win_overround": None,
    }

    # Header block inside div.race_tab
    rt = soup.find("div", class_="race_tab")
    if rt:
        rtxt = rt.get_text("\n", strip=True)
        mi = re.search(r"RACE\s+\d+\s*\((\d+)\)", rtxt, re.I)
        if mi:
            meta["race_index"] = mi.group(1)
        m_cd = re.search(r"^(.*?)-\s*(\d{3,4})M", rtxt, re.M)
        if m_cd:
            meta["race_class"] = m_cd.group(1).strip()
            meta["distance"] = int(m_cd.group(2))
        m_go = re.search(r"Going\s*:\s*\n?([A-Z\s/]+)", rtxt)
        if m_go:
            meta["going"] = m_go.group(1).split("\n")[0].strip()
        m_co = re.search(r"Course\s*:\s*\n?([^\n]+)", rtxt)
        if m_co:
            cs = m_co.group(1).strip()
            meta["course"] = cs
            meta["surface"] = "AWT" if "ALL WEATHER" in cs.upper() else "TURF"

    # Runner performance table (class_="table_bd")
    runners: list[dict[str, Any]] = []
    tbl = soup.find("table", class_="table_bd")
    if tbl:
        for tr in tbl.find_all("tr")[1:]:
            tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(tds) < 12:
                continue
            place_raw = tds[0].strip()
            hno_str = tds[1].strip()
            if not hno_str.isdigit():
                continue
            place, is_dh = parse_place(place_raw)
            odds_val = parse_float(tds[11])
            wt_val = parse_float(tds[5])
            draw_str = tds[7].strip()
            runners.append({
                "racedate": racedate,
                "venue": venue,
                "race_no": race_no,
                "horse_no": int(hno_str),
                "horse_name": tds[2].strip(),
                "jockey": tds[3].strip(),
                "trainer": tds[4].strip(),
                "act_wt": wt_val,
                "draw": draw_str,
                "place_raw": place_raw,
                "place": place if place is not None else "",
                "is_dh": is_dh,
                "win_odds": odds_val if odds_val is not None else "",
            })

    valid_odds = [r["win_odds"] for r in runners if isinstance(r["win_odds"], float) and r["win_odds"] > 1.0]
    meta["field_size_total"] = len(runners)
    meta["field_size"] = len(valid_odds)
    if valid_odds:
        meta["win_overround"] = round(sum(1.0 / o for o in valid_odds), 5)
    return meta, runners


def load_existing_tt() -> tuple[dict[tuple[str, str, int], list[dict]], dict[tuple[str, str, int], dict]]:
    existing_runners_by_race: dict[tuple[str, str, int], list[dict]] = {}
    with (DATA_DIR / "hkjc_tt_runners.csv").open() as f:
        for row in csv.DictReader(f):
            key = (row["racedate"], row["venue"], int(row["race_no"]))
            try:
                wo = float(row["win_odds"]) if row["win_odds"] else ""
            except ValueError:
                wo = ""
            row["race_no"] = int(row["race_no"])
            row["horse_no"] = int(row["horse_no"])
            row["act_wt"] = float(row["act_wt"]) if row["act_wt"] else ""
            row["place"] = int(row["place"]) if row["place"] else ""
            row["is_dh"] = str(row["is_dh"]).lower() == "true"
            row["win_odds"] = wo
            existing_runners_by_race.setdefault(key, []).append(row)

    existing_meta_by_race: dict[tuple[str, str, int], dict] = {}
    with (DATA_DIR / "hkjc_tt_races.csv").open() as f:
        for row in csv.DictReader(f):
            key = (row["racedate"], row["venue"], int(row["race_no"]))
            existing_meta_by_race[key] = {
                "race_class": row["race_class"],
                "distance": int(float(row["distance"])) if row["distance"] else None,
                "surface": row["surface"],
                "course": row["course"],
                "going": row["going"],
                "race_index": row["race_index"],
                "field_size_total": int(row["field_size_total"]),
                "field_size": int(row["field_size"]),
                "win_overround": float(row["win_overround"]) if row["win_overround"] else None,
            }
    return existing_runners_by_race, existing_meta_by_race


def main() -> None:
    cache_ra = DATA_DIR / "_cache_resultsall.json"
    cache_lr = DATA_DIR / "_cache_localresults.jsonl"

    phase = "all"
    limit = 0
    workers = 12
    for i, a in enumerate(sys.argv[1:], 1):
        if a == "--phase" and i < len(sys.argv) - 1:
            phase = sys.argv[i + 1]
        elif a == "--limit" and i < len(sys.argv) - 1:
            limit = int(sys.argv[i + 1])
        elif a == "--workers" and i < len(sys.argv) - 1:
            workers = int(sys.argv[i + 1])

    test_mode = "--test" in sys.argv
    meetings = json.loads((DATA_DIR / "hkjc_tt_meetings.json").read_text())
    if test_mode:
        meetings = [m for m in meetings if m["racedate"] in ("2026/12/20", "2026/12/16", "2026/12/13")]
        print(f"TEST MODE: {len(meetings)} meetings")

    # PHASE 1: resultsall
    if phase in ("all", "resultsall") or test_mode:
        all_races_div: list[dict] = []
        all_dt_pools: list[dict] = []
        failed_mtgs: list[str] = []

        print(f"Fetching resultsall for {len(meetings)} meetings (workers={workers})...")
        def job_mtg(m: dict) -> tuple[dict, list[dict], list[dict], bool]:
            url = f"https://racing.hkjc.com/en-us/local/information/resultsall?racedate={m['racedate']}"
            html = fetch_html(url)
            if not html:
                return m, [], [], False
            rr, dd = parse_resultsall(m["racedate"], m["season"], m["venue"], html)
            return m, rr, dd, True

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=min(workers, 10)) as ex:
            futs = [ex.submit(job_mtg, m) for m in meetings]
            done = 0
            for fut in as_completed(futs):
                done += 1
                m, rr, dd, ok = fut.result()
                if not ok or not rr:
                    failed_mtgs.append(m["racedate"])
                else:
                    all_races_div.extend(rr)
                    all_dt_pools.extend(dd)
                if done % 40 == 0 or done == len(meetings):
                    print(f"  resultsall progress: {done}/{len(meetings)} ({time.time()-t0:.1f}s) | races={len(all_races_div)} dt_pools={len(all_dt_pools)}", flush=True)

        print(f"resultsall done. Failed meetings: {len(failed_mtgs)} {failed_mtgs[:10]}")
        if test_mode:
            for d in all_dt_pools:
                print("  DT:", d["racedate"], d["dt_name"], f"R{d['leg1']},{d['leg2']}", "rollover=", d["is_rollover"], "dh=", d["has_dh"], "main=", d["main_dividend"], "con=", d["consolation_dividend"])
            return
        cache_ra.write_text(json.dumps({"races": all_races_div, "dts": all_dt_pools}, ensure_ascii=False))
        print(f"Cached resultsall -> {cache_ra}")

    if phase == "resultsall":
        return

    ra = json.loads(cache_ra.read_text())
    all_races_div = ra["races"]
    all_dt_pools = ra["dts"]
    existing_runners_by_race, existing_meta_by_race = load_existing_tt()

    # Load already cached localresults
    cached_keys: set[tuple[str, str, int]] = set()
    fetched_meta: dict[tuple[str, str, int], dict] = {}
    fetched_runners: list[dict] = []
    if cache_lr.exists():
        with cache_lr.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                k = (obj["k"][0], obj["k"][1], int(obj["k"][2]))
                cached_keys.add(k)
                if obj["ok"]:
                    fetched_meta[k] = obj["meta"]
                    fetched_runners.extend(obj["runners"])

    # PHASE 2: localresults
    if phase in ("all", "localresults"):
        need_fetch = [
            (r["racedate"], r["venue"], int(r["race_no"]))
            for r in all_races_div
            if (r["racedate"], r["venue"], int(r["race_no"])) not in existing_runners_by_race
            and (r["racedate"], r["venue"], int(r["race_no"])) not in cached_keys
        ]
        if limit > 0:
            need_fetch = need_fetch[:limit]
        print(f"Cached={len(cached_keys)}, existing={len(existing_runners_by_race)}, fetching={len(need_fetch)} (workers={workers})...", flush=True)

        if need_fetch:
            def job_race(key: tuple[str, str, int]) -> tuple[tuple[str, str, int], dict, list[dict], bool]:
                rd, vn, rno = key
                url = f"https://racing.hkjc.com/en-us/local/information/localresults?racedate={rd}&RaceNo={rno}"
                html = fetch_html(url)
                if not html:
                    return key, {}, [], False
                meta, rns = parse_localresults_runners(rd, vn, rno, html)
                return key, meta, rns, bool(rns)

            t1 = time.time()
            failed_cnt = 0
            buf: list[str] = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(job_race, k) for k in need_fetch]
                done = 0
                for fut in as_completed(futs):
                    done += 1
                    k, meta, rns, ok = fut.result()
                    if not ok:
                        failed_cnt += 1
                    else:
                        fetched_meta[k] = meta
                        fetched_runners.extend(rns)
                    buf.append(json.dumps({"k": list(k), "ok": ok, "meta": meta, "runners": rns}, ensure_ascii=False))
                    if len(buf) >= 50 or done == len(need_fetch):
                        with cache_lr.open("a") as f:
                            f.write("\n".join(buf) + "\n")
                        buf.clear()
                    if done % 150 == 0 or done == len(need_fetch):
                        print(f"  localresults progress: {done}/{len(need_fetch)} ({time.time()-t1:.1f}s) | failed={failed_cnt}", flush=True)

        if phase == "localresults":
            remaining = sum(
                1 for r in all_races_div
                if (r["racedate"], r["venue"], int(r["race_no"])) not in existing_runners_by_race
                and (r["racedate"], r["venue"], int(r["race_no"])) not in cached_keys
            ) - len(need_fetch)
            print(f"localresults batch complete. Remaining unfetched: {max(0, remaining)}")
            return

    # PHASE 3: merge
    all_runners: list[dict] = []
    for _, rns in existing_runners_by_race.items():
        all_runners.extend(rns)
    all_runners.extend(fetched_runners)
    all_runners.sort(key=lambda x: (x["racedate"], int(x["race_no"]), int(x["horse_no"])))

    all_races_div.sort(key=lambda x: (x["racedate"], int(x["race_no"])))
    for rec in all_races_div:
        k = (rec["racedate"], rec["venue"], int(rec["race_no"]))
        meta = existing_meta_by_race.get(k) or fetched_meta.get(k) or {}
        for col in ("race_class", "distance", "surface", "course", "going", "field_size_total", "field_size", "win_overround"):
            rec[col] = meta.get(col, "")
        if not rec["race_index"] and meta.get("race_index"):
            rec["race_index"] = meta["race_index"]

    all_dt_pools.sort(key=lambda x: (x["racedate"], int(x["dt_ord"])))

    (DATA_DIR / "hkjc_dt_pools.json").write_text(json.dumps(all_dt_pools, ensure_ascii=False, indent=2))

    race_cols = [
        "racedate", "season", "venue", "race_no", "race_index", "race_class",
        "distance", "surface", "course", "going", "field_size_total", "field_size",
        "win_overround", "win_div", "place_min_div", "quinella_div", "forecast_div",
        "tierce_div", "trio_div", "trio_combo", "trio_n_winners",
        "f4_div", "f4_combo", "f4_n_winners", "f4_refund",
        "qt_div", "qt_combo", "qt_n_winners", "qt_refund",
    ]
    with (DATA_DIR / "hkjc_all_races.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=race_cols)
        w.writeheader()
        for r in all_races_div:
            w.writerow({c: r.get(c, "") for c in race_cols})

    runner_cols = [
        "racedate", "venue", "race_no", "horse_no", "horse_name", "jockey",
        "trainer", "act_wt", "draw", "place_raw", "place", "is_dh", "win_odds",
    ]
    with (DATA_DIR / "hkjc_all_runners.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=runner_cols)
        w.writeheader()
        for r in all_runners:
            w.writerow({c: r.get(c, "") for c in runner_cols})

    # Clean up cache files? Keep ignored or remove after confirming
    print(f"\nDONE! Saved:")
    print(f"  data/hkjc_dt_pools.json   : {len(all_dt_pools)} DT pools ({sum(1 for d in all_dt_pools if d['is_rollover'])} rollovers)")
    print(f"  data/hkjc_all_races.csv   : {len(all_races_div)} races (with meta={sum(1 for r in all_races_div if r.get('field_size'))})")
    print(f"  data/hkjc_all_runners.csv : {len(all_runners)} runner rows")


if __name__ == "__main__":
    main()
