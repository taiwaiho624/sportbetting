#!/usr/bin/env python3
"""
Scrape historical HKJC Triple Trio results and full-field Win Odds
for the 2024/25, 2025/26, and 2026/27 (through 2026-12-20) seasons.

Outputs:
  data/hkjc_tt_meetings.json  - Meeting-level Triple Trio results + leg metadata
  data/hkjc_tt_runners.csv    - Runner-level Win Odds and finishing positions
  data/hkjc_tt_races.csv      - Race-level Trio/Win/Place dividends and metadata
"""
from __future__ import annotations

import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def fetch_html(url: str, retries: int = 3, timeout: int = 20) -> str | None:
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, timeout=timeout)
            if resp.status_code == 200 and len(resp.text) > 1000:
                return resp.text
        except requests.RequestException:
            pass
        time.sleep(0.8 * (attempt + 1))
    return None


def parse_float(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    if not s or s in ("---", "-", "N/A", "Not Won"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_int_set(s: str) -> list[int]:
    return sorted(int(x) for x in re.findall(r"\d+", s))


def get_dropdown_dates() -> list[str]:
    """Fetch exact dropdown dates (covering 2025/26 and 2026/27)."""
    html = fetch_html(
        "https://racing.hkjc.com/en-us/local/information/localresults?racedate=2026/12/20&Racecourse=ST&RaceNo=1"
    )
    if not html:
        raise RuntimeError("Failed to fetch dropdown dates from HKJC")
    opts = re.findall(r'<option[^>]*value=\'([^\']+)\'', html)
    dates = []
    for o in opts:
        try:
            d = json.loads(o)
            if "date" in d:
                dd, mm, yyyy = d["date"].split("/")
                dates.append(f"{yyyy}/{mm}/{dd}")
        except Exception:
            continue
    return sorted(set(dates))


def get_candidate_dates_2024_25() -> list[str]:
    """Candidate dates for 2024/25 season (Sep 2024 - Jul 2025) and late 2023/24 if needed."""
    start = date(2024, 9, 1)
    end = date(2025, 7, 25)
    extra_holidays = {
        date(2024, 10, 1),
        date(2024, 12, 26),
        date(2025, 1, 1),
        date(2025, 1, 31),
        date(2025, 4, 4),
        date(2025, 4, 18),
        date(2025, 4, 21),
        date(2025, 5, 1),
        date(2025, 5, 5),
        date(2025, 7, 1),
        date(2025, 7, 16),
    }
    dates = []
    cur = start
    while cur <= end:
        # Wed (2), Sat (5), Sun (6), or Thu/Tue holidays
        if cur.weekday() in (2, 5, 6) or cur in extra_holidays:
            dates.append(cur.strftime("%Y/%m/%d"))
        cur += timedelta(days=1)
    return sorted(set(dates))


def parse_resultsall_for_tt(html: str, racedate: str, venue: str) -> dict[str, Any] | None:
    """Detect whether a local meeting exists and extract Triple Trio info & leg numbers."""
    if "TRIPLE TRIO" not in html.upper():
        return None
    soup = BeautifulSoup(html, "lxml")

    # Quick check that this page actually corresponds to the requested date (avoid fallback redirect)
    dd_mm_yyyy = f"{racedate[8:10]}/{racedate[5:7]}/{racedate[0:4]}"
    page_text = soup.get_text("\n", strip=True)
    if dd_mm_yyyy not in page_text and racedate not in page_text:
        return None

    # Walk lines to track current Race number when we hit TRIPLE TRIO rows
    lines = [l.strip() for l in page_text.split("\n") if l.strip()]
    cur_race = None
    tt_last_leg = None
    tt_main: list[dict[str, Any]] = []
    tt_con: list[dict[str, Any]] = []
    race_headers: dict[int, str] = {}

    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^Race\s+(\d+)$", line)
        if m:
            cur_race = int(m.group(1))
            if i + 1 < len(lines) and cur_race not in race_headers:
                race_headers[cur_race] = lines[i + 1]
        elif re.match(r"^TRIPLE TRIO$", line, re.I):
            tt_last_leg = cur_race
            combo = lines[i + 1] if i + 1 < len(lines) else ""
            div_str = lines[i + 2] if i + 2 < len(lines) else ""
            div_val = parse_float(div_str)
            # Only treat as dividend row if combo looks like legs separated by '/'
            if "/" in combo:
                tt_main.append({"combo_raw": combo, "dividend": div_val})
                i += 2
        elif re.match(r"^TRIPLE TRIO\s*\(Consolation\)$", line, re.I):
            if tt_last_leg is None:
                tt_last_leg = cur_race
            combo = lines[i + 1] if i + 1 < len(lines) else ""
            div_str = lines[i + 2] if i + 2 < len(lines) else ""
            div_val = parse_float(div_str)
            if "/" in combo:
                tt_con.append({"combo_raw": combo, "dividend": div_val})
                i += 2
        i += 1

    if tt_last_leg is None or tt_last_leg < 3:
        return None

    # Double-check venue from header text
    if venue == "ST" and "Happy Valley" in page_text[:4000] and "Sha Tin" not in page_text[:4000]:
        return None
    if venue == "HV" and "Sha Tin" in page_text[:4000] and "Happy Valley" not in page_text[:4000]:
        return None

    legs = [tt_last_leg - 2, tt_last_leg - 1, tt_last_leg]

    # Parse actual winning/consolation dividends carefully from HTML tables too (more robust for blank cells)
    tt_main_tbl = []
    tt_con_tbl = []
    for tr in soup.find_all("tr"):
        tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(tds) >= 3:
            pool = tds[0].upper().strip()
            if pool == "TRIPLE TRIO":
                tt_main_tbl.append({"combo_raw": tds[1], "dividend": parse_float(tds[2])})
            elif pool.startswith("TRIPLE TRIO") and "CONSOLATION" in pool:
                tt_con_tbl.append({"combo_raw": tds[1], "dividend": parse_float(tds[2])})

    if tt_main_tbl:
        tt_main = tt_main_tbl
    if tt_con_tbl:
        tt_con = tt_con_tbl

    # Infer winning leg combos from tt_main if available, else leg1/leg2 from tt_con
    has_main_winner = any(x["dividend"] is not None for x in tt_main)
    main_combos = []
    for x in tt_main:
        parts = x["combo_raw"].split("/")
        if len(parts) == 3:
            main_combos.append({
                "legs": [parse_int_set(p) for p in parts],
                "dividend": x["dividend"],
                "raw": x["combo_raw"],
            })

    con_combos = []
    for x in tt_con:
        parts = x["combo_raw"].split("/")
        if len(parts) >= 2:
            con_combos.append({
                "leg1": parse_int_set(parts[0]),
                "leg2": parse_int_set(parts[1]),
                "dividend": x["dividend"],
                "raw": x["combo_raw"],
            })

    # Determine racing season
    y, m_num, _ = [int(x) for x in racedate.split("/")]
    season = f"{y}/{str(y + 1)[-2:]}" if m_num >= 9 else f"{y - 1}/{str(y)[-2:]}"

    return {
        "racedate": racedate,
        "season": season,
        "venue": venue,
        "legs": legs,
        "n_races_meeting": max(race_headers.keys()) if race_headers else None,
        "has_main_winner": has_main_winner,
        "tt_main_combos": main_combos,
        "tt_con_combos": con_combos,
        "tt_main_dividend": tt_main[0]["dividend"] if has_main_winner else None,
        "tt_con_dividend": tt_con[0]["dividend"] if tt_con else None,
    }


def parse_race_page(html: str, racedate: str, venue: str, race_no: int) -> dict[str, Any] | None:
    soup = BeautifulSoup(html, "lxml")

    # Verify race metadata
    race_meta = {
        "racedate": racedate,
        "venue": venue,
        "race_no": race_no,
        "race_class": "",
        "distance": None,
        "surface": "",
        "course": "",
        "going": "",
        "race_index": None,
    }

    # Find race header table
    race_tab = soup.find("div", class_="race_tab")
    if race_tab:
        txt = race_tab.get_text("\n", strip=True)
        m_idx = re.search(r"RACE\s+\d+\s*\((\d+)\)", txt, re.I)
        if m_idx:
            race_meta["race_index"] = int(m_idx.group(1))
        m_cd = re.search(r"^(.*?)-\s*(\d{3,4})M", txt, re.M)
        if m_cd:
            race_meta["race_class"] = m_cd.group(1).strip()
            race_meta["distance"] = int(m_cd.group(2))
        m_go = re.search(r"Going\s*:\s*\n?([A-Z\s/]+)", txt)
        if m_go:
            race_meta["going"] = m_go.group(1).split("\n")[0].strip()
        m_co = re.search(r"Course\s*:\s*\n?([^\n]+)", txt)
        if m_co:
            co = m_co.group(1).strip()
            race_meta["course"] = co
            race_meta["surface"] = "AWT" if "ALL WEATHER" in co.upper() else "TURF"

    # Find performance table (table_bd)
    runners = []
    tbl = soup.find("table", class_="table_bd")
    if tbl:
        for tr in tbl.find_all("tr")[1:]:
            tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(tds) < 12:
                continue
            pla_raw = tds[0].strip()
            horse_no_str = tds[1].strip()
            if not horse_no_str.isdigit():
                continue
            horse_no = int(horse_no_str)
            horse_name = tds[2].strip()
            jockey = tds[3].strip()
            trainer = tds[4].strip()
            act_wt = parse_float(tds[5])
            draw = tds[7].strip()
            win_odds = parse_float(tds[11])

            # Parse placement (handle "1 DH", "2 DH", numeric, or non-finishers)
            is_dh = "DH" in pla_raw.upper()
            m_pla = re.match(r"^(\d+)", pla_raw)
            place = int(m_pla.group(1)) if m_pla else None

            runners.append({
                "racedate": racedate,
                "venue": venue,
                "race_no": race_no,
                "horse_no": horse_no,
                "horse_name": horse_name,
                "jockey": jockey,
                "trainer": trainer,
                "act_wt": act_wt,
                "draw": draw,
                "place_raw": pla_raw,
                "place": place,
                "is_dh": is_dh,
                "win_odds": win_odds,
            })

    # Parse dividend table
    dividends: dict[str, list[dict[str, Any]]] = {}
    div_div = soup.find("div", class_="dividend_tab")
    if div_div:
        last_pool = None
        for tr in div_div.find_all("tr"):
            tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(tds) == 3:
                pool = tds[0].upper().strip()
                last_pool = pool
                dividends.setdefault(pool, []).append({
                    "combo": tds[1].strip(),
                    "dividend": parse_float(tds[2]),
                })
            elif len(tds) == 2 and last_pool:
                dividends.setdefault(last_pool, []).append({
                    "combo": tds[0].strip(),
                    "dividend": parse_float(tds[1]),
                })

    # Extract key dividends
    trio_rows = dividends.get("TRIO", [])
    win_rows = dividends.get("WIN", [])
    tierce_rows = dividends.get("TIERCE", [])
    qin_rows = dividends.get("QUINELLA", [])

    # Valid starters = runners with numeric win_odds (excludes WV/WX scratched before off)
    valid_runners = [r for r in runners if r["win_odds"] is not None]
    race_meta["field_size_total"] = len(runners)
    race_meta["field_size"] = len(valid_runners)
    race_meta["win_div"] = win_rows[0]["dividend"] if win_rows else None
    race_meta["trio_div"] = trio_rows[0]["dividend"] if trio_rows else None
    race_meta["trio_combo"] = trio_rows[0]["combo"] if trio_rows else ""
    race_meta["tierce_div"] = tierce_rows[0]["dividend"] if tierce_rows else None
    race_meta["quinella_div"] = qin_rows[0]["dividend"] if qin_rows else None
    race_meta["trio_n_winners"] = len(trio_rows)
    race_meta["dividends_tt"] = dividends.get("TRIPLE TRIO", [])
    race_meta["dividends_tt_con"] = dividends.get("TRIPLE TRIO (CONSOLATION)", []) or dividends.get("TRIPLE TRIO(CONSOLATION)", [])

    # Compute overround
    if valid_runners:
        race_meta["win_overround"] = round(sum(1.0 / r["win_odds"] for r in valid_runners), 5)
    else:
        race_meta["win_overround"] = None

    return {"meta": race_meta, "runners": runners}


def probe_meeting(d: str) -> dict[str, Any] | None:
    """Try ST then HV on a given date via archive/resultsall."""
    for venue in ("ST", "HV"):
        url = f"https://racing.hkjc.com/en-us/local/information/archive/resultsall?racedate={d}&racecourse={venue}"
        html = fetch_html(url, retries=2, timeout=15)
        if not html:
            continue
        info = parse_resultsall_for_tt(html, d, venue)
        if info is not None:
            return info
    return None


def main() -> None:
    t0 = time.time()
    print("Fetching dropdown dates...")
    dd_dates = get_dropdown_dates()
    print(f"  Dropdown dates: {len(dd_dates)} ({dd_dates[0]} .. {dd_dates[-1]})")

    cand_2425 = get_candidate_dates_2024_25()
    all_dates = sorted(set(dd_dates + cand_2425))
    print(f"Probing {len(all_dates)} candidate dates for local Triple Trio meetings...")

    meetings: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(probe_meeting, d): d for d in all_dates}
        done_cnt = 0
        for fut in as_completed(futs):
            done_cnt += 1
            res = fut.result()
            if res is not None:
                meetings.append(res)
            if done_cnt % 50 == 0 or done_cnt == len(all_dates):
                print(f"  Probed {done_cnt}/{len(all_dates)} dates -> {len(meetings)} TT meetings found")

    meetings.sort(key=lambda x: x["racedate"])
    by_season: dict[str, int] = {}
    for m in meetings:
        by_season[m["season"]] = by_season.get(m["season"], 0) + 1
    print(f"Total TT meetings found: {len(meetings)} | By season: {by_season}")

    # Fetch the 3 leg race pages for every meeting
    leg_tasks = []
    for m in meetings:
        for race_no in m["legs"]:
            leg_tasks.append((m["racedate"], m["venue"], race_no))
    print(f"Fetching {len(leg_tasks)} individual Triple Trio leg race pages...")

    races_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        def _fetch_leg(item):
            d, v, rno = item
            url = f"https://racing.hkjc.com/en-us/local/information/archive/localresults?racedate={d}&racecourse={v}&raceno={rno}"
            html = fetch_html(url, retries=3, timeout=18)
            if not html:
                return item, None
            return item, parse_race_page(html, d, v, rno)

        futs = [ex.submit(_fetch_leg, item) for item in leg_tasks]
        done_cnt = 0
        for fut in as_completed(futs):
            done_cnt += 1
            item, res = fut.result()
            if res is not None:
                races_map[item] = res
            if done_cnt % 100 == 0 or done_cnt == len(leg_tasks):
                print(f"  Fetched {done_cnt}/{len(leg_tasks)} leg races ({len(races_map)} parsed)")

    # Attach leg verification and write outputs
    all_runners = []
    all_races = []
    for m in meetings:
        leg_metas = []
        for rno in m["legs"]:
            key = (m["racedate"], m["venue"], rno)
            rec = races_map.get(key)
            if rec:
                rm = rec["meta"].copy()
                # Also backfill TT dividend from final leg if resultsall missed it
                if rno == m["legs"][-1] and not m["has_main_winner"] and rm.get("dividends_tt"):
                    vals = [x["dividend"] for x in rm["dividends_tt"] if x["dividend"] is not None]
                    if vals:
                        m["has_main_winner"] = True
                        m["tt_main_dividend"] = vals[0]
                rm.pop("dividends_tt", None)
                rm.pop("dividends_tt_con", None)
                leg_metas.append(rm)
                all_races.append(rm)
                all_runners.extend(rec["runners"])
        m["leg_meta"] = leg_metas

    with open(DATA_DIR / "hkjc_tt_meetings.json", "w", encoding="utf-8") as f:
        json.dump(meetings, f, indent=2, ensure_ascii=False)

    if all_races:
        race_fields = list(all_races[0].keys())
        with open(DATA_DIR / "hkjc_tt_races.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=race_fields)
            w.writeheader()
            w.writerows(all_races)

    if all_runners:
        runner_fields = list(all_runners[0].keys())
        with open(DATA_DIR / "hkjc_tt_runners.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=runner_fields)
            w.writeheader()
            w.writerows(all_runners)

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s! Saved {len(meetings)} meetings, {len(all_races)} races, {len(all_runners)} runners.")


if __name__ == "__main__":
    main()
