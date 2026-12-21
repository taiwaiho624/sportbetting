#!/usr/bin/env python3
"""
Core quantitative pricing engine, HKJC live fetchers, historical replay presets,
and paper-trading settlement store for the First 4 & Quartet Monitor App.
"""
from __future__ import annotations

import csv
import json
import math
import re
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SUMMARY_PATH = BASE_DIR / "reports" / "dt_f4_summary.json"
RACES_CSV = DATA_DIR / "hkjc_all_races.csv"
RUNNERS_CSV = DATA_DIR / "hkjc_all_runners.csv"
TRADES_PATH = DATA_DIR / "f4_paper_trades.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

VENUE_NAMES_ZH = {
    "HV": "快活谷",
    "ST": "沙田",
}

# Fallback constants from 2024/25-2026/27 study in case summary JSON is absent
DEFAULT_PARAMS = {
    "g1": 1.0916,
    "g2": 0.9540,
    "g3": 0.7605,
    "g4": 0.6691,
    "f4_a": 2.5408,
    "f4_b": 0.9053,
    "test_nll_disc": 8.2931,
    "test_r2": 0.8987,
    "n_f4_clean": 1970,
    "date_max": "2026/12/20",
}

_trades_lock = threading.Lock()
_cache_lock = threading.Lock()
_http_cache: dict[str, tuple[float, Any]] = {}
_presets_cache: tuple[list[dict[str, Any]], dict[str, dict[str, Any]]] | None = None


def load_model_params() -> dict[str, Any]:
    params = dict(DEFAULT_PARAMS)
    if SUMMARY_PATH.exists():
        try:
            raw = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            qt = raw.get("models", {}).get("qt_disc_train", {})
            f4 = raw.get("models", {}).get("public_f4_loglin", {})
            ds = raw.get("dataset", {})
            params.update({
                "g1": float(qt.get("g1", params["g1"])),
                "g2": float(qt.get("g2", params["g2"])),
                "g3": float(qt.get("g3", params["g3"])),
                "g4": float(qt.get("g4", params["g4"])),
                "f4_a": float(f4.get("a", params["f4_a"])),
                "f4_b": float(f4.get("b", params["f4_b"])),
                "test_nll_disc": float(qt.get("test_nll_disc", params["test_nll_disc"])),
                "test_r2": float(f4.get("test_r2", params["test_r2"])),
                "n_f4_clean": int(ds.get("n_f4_qt_clean", params["n_f4_clean"])),
                "date_max": str(ds.get("date_max", params["date_max"])),
            })
        except Exception:
            pass
    return params


MODEL_PARAMS = load_model_params()


# -------------------- PROBABILITY & DILUTION MATH --------------------

def expected_share_poisson(s: float, lam_dollars: float, unit: float = 10.0) -> float:
    """Exact HKJC Rule 3.7(b) expected pool share under Poisson(lam_dollars/unit) public units."""
    if s <= 0:
        return 0.0
    mu = lam_dollars / unit
    if mu <= 0:
        return s / max(unit, s)
    if mu > 60.0:
        return s / max(unit, lam_dollars + s)
    k_max = int(math.ceil(mu + 6.5 * math.sqrt(mu + 1.0) + 12))
    log_mu = math.log(mu)
    total = 0.0
    for k in range(k_max + 1):
        lp = k * log_mu - mu - math.lgamma(k + 1)
        if lp < -30.0:
            continue
        total += math.exp(lp) * (s / max(unit, unit * k + s))
    return total


def f4_and_qt_top(
    p: np.ndarray,
    g1: float,
    g2: float,
    g3: float,
    g4: float,
    top_horses: int = 11,
    max_f4: int = 60,
    max_qt: int = 20,
) -> tuple[list[tuple[float, tuple[int, int, int, int]]], list[tuple[float, tuple[int, int, int, int]]]]:
    """Compute top-K First 4 (unordered) and Quartet (ordered) combos using top_horses by win prob."""
    p1 = p ** g1
    p1 /= p1.sum()
    p2 = p ** g2
    s2 = float(p2.sum())
    p3 = p ** g3
    s3 = float(p3.sum())
    p4 = p ** g4
    s4 = float(p4.sum())

    m = min(top_horses, len(p))
    order = np.argsort(-p)[:m]
    qt_list: list[tuple[float, tuple[int, int, int, int]]] = []
    f4_dict: dict[tuple[int, int, int, int], float] = {}

    for a in range(m):
        x = int(order[a])
        px = float(p1[x])
        d2 = s2 - float(p2[x])
        if d2 <= 0:
            continue
        f1 = px / d2
        for b in range(m):
            if b == a:
                continue
            y = int(order[b])
            d3 = s3 - float(p3[x]) - float(p3[y])
            if d3 <= 0:
                continue
            f2 = f1 * float(p2[y]) / d3
            for c in range(m):
                if c == a or c == b:
                    continue
                z = int(order[c])
                d4 = s4 - float(p4[x]) - float(p4[y]) - float(p4[z])
                if d4 <= 0:
                    continue
                f3 = f2 * float(p3[z]) / d4
                for d in range(m):
                    if d == a or d == b or d == c:
                        continue
                    w = int(order[d])
                    pr = f3 * float(p4[w])
                    qt_list.append((pr, (x, y, z, w)))
                    key = tuple(sorted((x, y, z, w)))
                    f4_dict[key] = f4_dict.get(key, 0.0) + pr

    qt_list.sort(key=lambda t: -t[0])
    f4_list = sorted(((v, k) for k, v in f4_dict.items()), key=lambda t: -t[0])
    return f4_list[:max_f4], qt_list[:max_qt]


def _ticket_eval_for_stake(
    s: float,
    items: list[dict[str, Any]],
    K: int,
    T: float,
    J: float,
    crowd: float,
) -> tuple[float, float, list[float]]:
    """Return (roi_frac, ev_dollars, per_line_payouts_if_hit)."""
    B = K * s
    P = 0.75 * (T + B) + J
    ev_rev = 0.0
    payouts = []
    for it in items:
        lam = T * it["m_pub"] * crowd
        share = expected_share_poisson(s, lam, 10.0)
        pay_hit = P * share
        payouts.append(pay_hit)
        ev_rev += it["prob"] * pay_hit
    ev_dollars = ev_rev - B
    roi = ev_dollars / B if B > 0 else 0.0
    return roi, ev_dollars, payouts


def _kelly_line_stake(
    items: list[dict[str, Any]],
    K: int,
    T: float,
    J: float,
    crowd: float,
    bankroll: float,
) -> dict[str, Any]:
    """Single-race exact expected log-wealth maximizer across mutually exclusive F4 outcomes."""
    if bankroll <= 0 or K <= 0:
        return {"full_s": 0.0, "full_B": 0.0, "quarter_s": 0.0, "quarter_B": 0.0}
    hit_prob = sum(it["prob"] for it in items)
    miss_prob = max(0.0, 1.0 - hit_prob)
    max_s = (bankroll * 0.95) / K
    # Quick check at small s: is EV positive at all?
    roi_tiny, _, _ = _ticket_eval_for_stake(1.0, items, K, T, J, crowd)
    if roi_tiny <= 0:
        return {"full_s": 0.0, "full_B": 0.0, "quarter_s": 0.0, "quarter_B": 0.0}

    # Log-spaced grid from $0.50 up to max_s
    lo = math.log(max(0.5, bankroll * 1e-4 / K))
    hi = math.log(max(1.0, max_s))
    grid = np.exp(np.linspace(lo, hi, 48))
    best_s = 0.0
    best_g = 0.0
    log_w0 = math.log(bankroll)

    for s_val in grid:
        s = float(s_val)
        B = K * s
        if B >= bankroll:
            continue
        _, _, pays = _ticket_eval_for_stake(s, items, K, T, J, crowd)
        g = miss_prob * (math.log(bankroll - B) - log_w0)
        for it, pay in zip(items, pays):
            w_hit = bankroll - B + pay
            if w_hit <= 0:
                g = -1e9
                break
            g += it["prob"] * (math.log(w_hit) - log_w0)
        if g > best_g:
            best_g = g
            best_s = s

    q_s = best_s * 0.25
    return {
        "full_s": round(best_s, 2),
        "full_B": round(best_s * K, 2),
        "quarter_s": round(q_s, 2),
        "quarter_B": round(q_s * K, 2),
    }


def _find_optimal_profit_stake(
    items: list[dict[str, Any]],
    K: int,
    T: float,
    J: float,
    crowd: float,
) -> dict[str, Any]:
    """Find unique stake s* maximizing expected HK$ profit E[Profit(s)]."""
    roi_1, ev_1, _ = _ticket_eval_for_stake(1.0, items, K, T, J, crowd)
    if ev_1 <= 0:
        return {"s_star": 0, "B_star": 0, "ev_dollars": 0.0, "roi": 0.0, "at_cap": False}

    # Coarse log grid from $10 to $200,000 per line
    grid = np.unique(np.round(np.exp(np.linspace(math.log(10), math.log(200000), 60))))
    best_s = 0.0
    best_ev = -1e18
    best_roi = 0.0
    for sv in grid:
        s = float(sv)
        roi, ev, _ = _ticket_eval_for_stake(s, items, K, T, J, crowd)
        if ev > best_ev:
            best_ev = ev
            best_s = s
            best_roi = roi

    # Fine golden-style local search around best_s
    lo = max(10.0, best_s / 1.45)
    hi = min(250000.0, best_s * 1.45)
    for sv in np.linspace(lo, hi, 35):
        s = float(round(sv / 10.0) * 10.0)
        if s < 10.0:
            s = 10.0
        roi, ev, _ = _ticket_eval_for_stake(s, items, K, T, J, crowd)
        if ev > best_ev:
            best_ev = ev
            best_s = s
            best_roi = roi

    return {
        "s_star": int(round(best_s)),
        "B_star": int(round(best_s * K)),
        "ev_dollars": round(best_ev, 2),
        "roi": round(best_roi, 4),
        "at_cap": best_s >= 195000.0,
    }


def analyze_first4(
    runners: list[dict[str, Any]],
    jackpot_dollars: float,
    turnover_dollars: float,
    K: int = 15,
    crowd: float = 1.0,
    stake_per_line: float = 10.0,
    bankroll: float = 100000.0,
    sort_by: str = "prob",
) -> dict[str, Any]:
    """Run full First 4 & Quartet quantitative evaluation on a race's runners & odds."""
    params = MODEL_PARAMS
    g1, g2, g3, g4 = params["g1"], params["g2"], params["g3"], params["g4"]
    f4_a, f4_b = params["f4_a"], params["f4_b"]

    active = []
    for r in runners:
        if r.get("scratched"):
            continue
        try:
            odds = float(r.get("win_odds", 0))
        except (TypeError, ValueError):
            odds = 0.0
        if odds > 1.0:
            active.append({
                "horse_no": int(r["horse_no"]),
                "horse_name": str(r.get("horse_name", "")).strip(),
                "draw": r.get("draw", ""),
                "jockey": str(r.get("jockey", "")).strip(),
                "trainer": str(r.get("trainer", "")).strip(),
                "win_odds": odds,
            })

    if len(active) < 4:
        return {"ok": False, "error": "最少需要 4 匹有效出賽馬匹及大於 1.0 的獨贏賠率。"}

    active.sort(key=lambda x: x["horse_no"])
    odds_arr = np.array([x["win_odds"] for x in active], dtype=np.float64)
    inv_sum = float(np.sum(1.0 / odds_arr))
    p = (1.0 / odds_arr) / inv_sum

    for r, pv in zip(active, p):
        r["win_prob"] = round(float(pv), 5)

    J = max(0.0, float(jackpot_dollars))
    T = max(100000.0, float(turnover_dollars))
    crowd = max(0.5, min(3.0, float(crowd)))
    K = max(1, min(60, int(K)))
    s_cur = max(1.0, float(stake_per_line))
    bankroll = max(1000.0, float(bankroll))

    top_horses = min(len(active), 11 if len(active) >= 11 else len(active))
    f4_list, qt_list = f4_and_qt_top(p, g1, g2, g3, g4, top_horses=top_horses, max_f4=60, max_qt=15)

    K_eff = min(K, len(f4_list))
    selected = f4_list[:K_eff]
    f4_prob_lookup = {comb: pr for pr, comb in f4_list}

    # Build ticket items with public market pricing
    items: list[dict[str, Any]] = []
    for pr, comb in selected:
        pred_div10 = math.exp(f4_a + f4_b * math.log(1.0 / max(1e-12, pr)))
        m_pub = 7.5 / max(1.0, pred_div10)
        hnos = [active[i]["horse_no"] for i in comb]
        hnames = [active[i]["horse_name"] for i in comb]
        items.append({
            "combo": hnos,
            "combo_str": "-".join(str(h) for h in hnos),
            "horses": hnames,
            "prob": float(pr),
            "pred_div10_base": pred_div10,
            "m_pub": m_pub,
            "public_dollars": T * m_pub * crowd,
        })

    # Evaluate at requested stake_per_line
    roi_cur, ev_dollars_cur, pays_cur = _ticket_eval_for_stake(s_cur, items, K_eff, T, J, crowd)
    B_cur = K_eff * s_cur
    P_cur = 0.75 * (T + B_cur) + J
    hit_prob = sum(it["prob"] for it in items)

    combos_out = []
    for rank, (it, pay_hit) in enumerate(zip(items, pays_cur), start=1):
        ev_line = it["prob"] * pay_hit - s_cur
        ev_pct = ev_line / s_cur
        div10_diluted = pay_hit * (10.0 / s_cur)
        # Scale base div to reflect J/T boost (no self-dilution) for comparison
        div10_no_self = it["pred_div10_base"] * ((0.75 * T + J) / (0.75 * T)) / crowd
        combos_out.append({
            "rank": rank,
            "combo": it["combo"],
            "combo_str": it["combo_str"],
            "horses": it["horses"],
            "prob": round(it["prob"], 6),
            "one_in": round(1.0 / max(1e-12, it["prob"]), 1),
            "public_dollars": round(it["public_dollars"], 0),
            "pred_div10_j0": round(it["pred_div10_base"], 1),
            "pred_div10_noself": round(div10_no_self, 1),
            "pred_div10_diluted": round(div10_diluted, 1),
            "ev_line_dollars": round(ev_line, 2),
            "ev_line_pct": round(ev_pct, 4),
        })

    if sort_by == "ev":
        combos_out.sort(key=lambda c: -c["ev_line_pct"])

    # Quartet reference (top 10 ordered)
    qt_out = []
    for rank, (pr, comb) in enumerate(qt_list[:10], start=1):
        hnos = [active[i]["horse_no"] for i in comb]
        key_set = tuple(sorted(comb))
        p_f4 = f4_prob_lookup.get(key_set)
        if p_f4 is None:
            # Approximate via exact permutations sum
            p_f4 = max(pr * 12.0, pr)
        ratio = p_f4 / max(1e-12, pr)
        fair_div10 = 7.5 / max(1e-12, pr)
        qt_out.append({
            "rank": rank,
            "combo_str": "→".join(str(h) for h in hnos),
            "prob": round(float(pr), 6),
            "one_in": round(1.0 / max(1e-12, pr), 0),
            "fair_div10": round(fair_div10, 0),
            "qt_f4_ratio": round(ratio, 2),
        })

    # Stake dilution sweep
    sweep_stakes = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]
    sweep = []
    for sv in sweep_stakes:
        s = float(sv)
        roi_s, ev_s, _ = _ticket_eval_for_stake(s, items, K_eff, T, J, crowd)
        B_s = K_eff * s
        flexi_ok = (s >= 10.0) or (B_s >= 100.0)
        sweep.append({
            "stake_per_line": sv,
            "total_bet": round(B_s, 0),
            "roi": round(roi_s, 4),
            "ev_dollars": round(ev_s, 2),
            "flexi_valid": flexi_ok,
        })

    optimal = _find_optimal_profit_stake(items, K_eff, T, J, crowd)
    kelly = _kelly_line_stake(items, K_eff, T, J, crowd, bankroll)

    gross_payout_pct = (0.75 * T + J) / T
    t_lt_4j = T < (4.0 * J) if J > 0 else False

    # Flexi legality check for HKJC First 4: >= $100 -> $1 min, < $100 -> $10 min
    flexi_valid = (s_cur >= 10.0) or (B_cur >= 100.0)
    flexi_msg = ""
    if not flexi_valid:
        flexi_msg = f"HKJC 四連環 Flexi 規則：總注額少於 $100 時每注最低 $10（目前 {K_eff} × ${s_cur:g} = ${B_cur:g}）。建議改買 $10/注（${K_eff*10}）或增加組合數至總額 ≥ $100。"

    # Signal classification
    if t_lt_4j and roi_cur >= 0.05:
        signal = {"code": "STRONG_BUY", "label": "T < 4J 溢出警報 · 正 EV", "tone": "turf"}
    elif roi_cur >= 0.05:
        signal = {"code": "POSITIVE_EV", "label": "正 EV · 值得留意", "tone": "turf"}
    elif roi_cur >= 0.0:
        signal = {"code": "MARGINAL", "label": "邊際正值 · 易被賠率漂移抵消", "tone": "gold"}
    else:
        signal = {"code": "PASS", "label": "負 EV · 建議跳過", "tone": "crimson"}

    # Compare vs J=$0 baseline on the exact same race
    roi_j0, _, _ = _ticket_eval_for_stake(s_cur, items, K_eff, T, 0.0, crowd)

    return {
        "ok": True,
        "params": params,
        "summary": {
            "n_runners": len(active),
            "overround": round(inv_sum, 4),
            "K": K_eff,
            "stake_per_line": s_cur,
            "total_bet": round(B_cur, 2),
            "jackpot_dollars": J,
            "turnover_dollars": T,
            "net_pool_dollars": round(P_cur, 0),
            "crowd": crowd,
            "gross_payout_pct": round(gross_payout_pct, 4),
            "t_lt_4j": t_lt_4j,
            "breakeven_turnover_4j": round(4.0 * J, 0),
            "hit_prob": round(hit_prob, 4),
            "roi": round(roi_cur, 4),
            "roi_j0_same_race": round(roi_j0, 4),
            "ev_dollars": round(ev_dollars_cur, 2),
            "flexi_valid": flexi_valid,
            "flexi_msg": flexi_msg,
            "signal": signal,
            "optimal": optimal,
            "kelly": kelly,
            "bankroll": bankroll,
        },
        "runners": active,
        "combos": combos_out,
        "quartet_ref": qt_out,
        "sweep": sweep,
    }


# -------------------- HTTP CACHING & HKJC FETCHERS --------------------

def _cached_get(url: str, ttl: float = 120.0, timeout: int = 15) -> bytes:
    now = time.time()
    with _cache_lock:
        hit = _http_cache.get(url)
        if hit and now - hit[0] < ttl:
            return hit[1]
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    data = resp.content
    with _cache_lock:
        _http_cache[url] = (now, data)
    return data


def clear_http_cache() -> None:
    with _cache_lock:
        _http_cache.clear()


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def fetch_racecard(
    racedate: str | None = None,
    venue: str | None = None,
    race_no: int = 1,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch upcoming or specified HKJC racecard (auth-free server-rendered HTML)."""
    if force:
        clear_http_cache()

    base = "https://racing.hkjc.com/en-us/local/information/racecard"
    if racedate and venue:
        rd_norm = racedate.replace("-", "/")
        url = f"{base}?racedate={rd_norm}&Racecourse={venue.upper()}&RaceNo={int(race_no)}"
    else:
        url = base

    try:
        raw = _cached_get(url, ttl=60.0 if not force else 0.0, timeout=18)
    except Exception as exc:
        return {"ok": False, "error": f"無法連線 HKJC 排位表：{exc}", "url": url}

    html = raw.decode("utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")

    # Auto-detect racedate, venue, and all available race numbers
    found_date = racedate.replace("-", "/") if racedate else ""
    found_venue = venue.upper() if venue else ""
    race_nos: set[int] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "RaceNo=" in href and "racedate=" in href:
            qs = parse_qs(urlparse(href).query)
            if "RaceNo" in qs and qs["RaceNo"][0].isdigit():
                race_nos.add(int(qs["RaceNo"][0]))
            if not found_date and "racedate" in qs:
                found_date = qs["racedate"][0]
            if not found_venue and "Racecourse" in qs:
                found_venue = qs["Racecourse"][0].upper()

    # Fallback scan in page text
    meta_div = soup.find("div", class_="f_fs13")
    meta_lines = []
    if meta_div:
        meta_lines = [_clean_text(x) for x in meta_div.get_text("\n").splitlines() if _clean_text(x)]
    meta_joined = " | ".join(meta_lines)

    if not found_date:
        md = re.search(r"([A-Za-z]+ \d{1,2}, \d{4})", meta_joined)
        if md:
            try:
                found_date = datetime.strptime(md.group(1), "%B %d, %Y").strftime("%Y/%m/%d")
            except ValueError:
                pass
    if not found_venue:
        if "Happy Valley" in meta_joined:
            found_venue = "HV"
        elif "Sha Tin" in meta_joined:
            found_venue = "ST"

    # Extract current race number from header
    detected_rno = int(race_no)
    if meta_lines:
        mr = re.match(r"Race\s+(\d+)", meta_lines[0], re.I)
        if mr:
            detected_rno = int(mr.group(1))
    race_nos.add(detected_rno)

    # Parse starters table
    tbl = soup.find("table", class_="starter")
    runners: list[dict[str, Any]] = []
    if tbl:
        rows = tbl.find_all("tr")
        if rows:
            hdrs = [_clean_text(th.get_text(" ")) for th in rows[0].find_all(["th", "td"])]
            col_idx = {h: i for i, h in enumerate(hdrs)}

            def col(row_tds: list[str], name: str, fallback: int) -> str:
                idx = col_idx.get(name, fallback)
                return row_tds[idx] if 0 <= idx < len(row_tds) else ""

            for tr in rows[1:]:
                tds = [_clean_text(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
                if len(tds) < 6:
                    continue
                hno_raw = col(tds, "Horse No.", 0)
                if not hno_raw.isdigit():
                    continue
                runners.append({
                    "horse_no": int(hno_raw),
                    "last6": col(tds, "Last 6 Runs", 1),
                    "horse_name": col(tds, "Horse", 3),
                    "wt": col(tds, "Wt.", 5),
                    "jockey": col(tds, "Jockey", 6),
                    "draw": col(tds, "Draw", 8),
                    "trainer": col(tds, "Trainer", 9),
                    "rating": col(tds, "Rtg.", 11),
                    "win_odds": None,
                    "scratched": False,
                })

    if not runners:
        return {"ok": False, "error": "排位表暫時未有出賽馬匹資料（可能正值賽馬日更新或休賽期）。", "url": url}

    # Estimate simple placeholder status; never fabricate real odds silently
    race_title = meta_lines[0] if meta_lines else f"Race {detected_rno}"
    race_time_line = meta_lines[1] if len(meta_lines) > 1 else ""
    course_line = meta_lines[2] if len(meta_lines) > 2 else ""
    class_line = meta_lines[3] if len(meta_lines) > 3 else ""

    # Determine venue display
    venue_zh = VENUE_NAMES_ZH.get(found_venue, found_venue or "—")

    return {
        "ok": True,
        "source": "hkjc_racecard",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "url": url,
        "racedate": found_date,
        "venue": found_venue,
        "venue_zh": venue_zh,
        "race_no": detected_rno,
        "available_races": sorted(race_nos),
        "race_title": race_title,
        "race_time": race_time_line,
        "course_info": course_line,
        "class_info": class_line,
        "runners": runners,
        "has_live_odds": False,
        "note": "HKJC 排位表不附即時賠率；請手動輸入／貼上獨贏賠率，或切換至「歷史賽例」一鍵測試。",
    }


def _extract_jackpot_hints(text: str) -> list[str]:
    hints = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = _clean_text(sent)
        if not s or len(s) > 260 or len(s) < 20:
            continue
        low = s.lower()
        if any(k in low for k in ["quartet", "first 4", "double trio", "triple trio", "jackpot", "dividend"]):
            if any(k in low for k in ["hk$", "million", "jackpot", "quartet", "first 4", "trio"]):
                hints.append(s)
    # Deduplicate while preserving order
    seen = set()
    out = []
    for h in hints:
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out[:6]


def fetch_jackpot_news(force: bool = False) -> dict[str, Any]:
    """Scan HKJC Racing News RSS feeds for Quartet & First 4 / Trio jackpot announcements."""
    if force:
        clear_http_cache()

    feeds = [
        ("search_f4_qt", "https://racingnews.hkjc.com/english/?s=Quartet+First+4&feed=rss2"),
        ("latest", "https://racingnews.hkjc.com/english/feed/"),
    ]
    items_map: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for tag, url in feeds:
        try:
            raw = _cached_get(url, ttl=300.0 if not force else 0.0, timeout=14)
            root = ET.fromstring(raw)
            for node in root.findall("./channel/item")[:12]:
                title = _clean_text(node.findtext("title", ""))
                link = _clean_text(node.findtext("link", ""))
                pub = _clean_text(node.findtext("pubDate", ""))
                desc_html = node.findtext("description", "")
                desc = _clean_text(BeautifulSoup(desc_html, "lxml").get_text(" "))
                if not link or link in items_map:
                    continue
                low = (title + " " + desc).lower()
                is_prize = any(k in low for k in ["jackpot", "prize", "million", "quartet", "first 4", "double trio", "triple trio"])
                is_f4_qt = ("quartet" in low and "first 4" in low) or ("merged pool" in low)
                items_map[link] = {
                    "title": title,
                    "link": link,
                    "pub_date": pub,
                    "source_feed": tag,
                    "is_prize": is_prize,
                    "is_f4_qt": is_f4_qt,
                    "hints": [],
                    "parsed_amounts_M": [],
                }
        except Exception as exc:
            errors.append(f"{tag}: {exc}")

    items = list(items_map.values())
    # Compute article age in days from pubDate
    now_utc = datetime.now(timezone.utc)
    for it in items:
        age_days = 999.0
        pub = it.get("pub_date", "")
        if pub:
            for fmt in ("%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S GMT"):
                try:
                    dt = datetime.strptime(pub, fmt)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_days = max(0.0, (now_utc - dt.astimezone(timezone.utc)).total_seconds() / 86400.0)
                    break
                except ValueError:
                    pass
        it["age_days"] = round(age_days, 1)
        it["is_recent"] = age_days <= 6.0

    # Prioritize prize/jackpot items and inspect up to 4 newest article bodies
    candidates = [it for it in items if it["is_prize"]][:4]
    f4_alerts = []
    for it in candidates:
        try:
            art_raw = _cached_get(it["link"], ttl=900.0 if not force else 0.0, timeout=12)
            asoup = BeautifulSoup(art_raw.decode("utf-8", errors="ignore"), "lxml")
            article_node = asoup.find("article") or asoup.find("div", class_=re.compile("entry-content|article")) or asoup
            body = article_node.get_text("\n", strip=True)
            hints = _extract_jackpot_hints(body)
            it["hints"] = hints
            low_body = body.lower()
            if "quartet" in low_body and "first 4" in low_body:
                it["is_f4_qt"] = True
            # Parse HK$X million mentions
            amounts = []
            for m in re.finditer(r"HK\$\s*([\d,.]+)\s*(million|m\b)", " ".join(hints), re.I):
                try:
                    amounts.append(float(m.group(1).replace(",", "")))
                except ValueError:
                    pass
            it["parsed_amounts_M"] = sorted(set(amounts), reverse=True)
            if it["is_f4_qt"] and it["is_recent"] and hints:
                f4_alerts.append(it)
        except Exception:
            pass

    # Return jackpot/prize items first, then latest general notices
    prize_items = [it for it in items if it["is_prize"]][:6]
    other_items = [it for it in items if not it["is_prize"]][:4]

    return {
        "ok": len(items) > 0 or not errors,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "has_active_f4_alert": len(f4_alerts) > 0,
        "f4_alerts": f4_alerts,
        "items": prize_items + other_items,
        "errors": errors,
    }


# -------------------- HISTORICAL REPLAY PRESETS --------------------

def _load_presets() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    global _presets_cache
    if _presets_cache is not None:
        return _presets_cache

    presets_list: list[dict[str, Any]] = []
    presets_map: dict[str, dict[str, Any]] = {}

    if not RACES_CSV.exists() or not RUNNERS_CSV.exists():
        _presets_cache = ([], {})
        return _presets_cache

    # Load last ~40 races from hkjc_all_races.csv
    races_rows: list[dict[str, str]] = []
    with RACES_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("f4_div") and row.get("f4_refund", "").lower() != "true":
                races_rows.append(row)

    # Sort descending by date then ascending by race_no within most recent meetings
    races_rows.sort(key=lambda r: (r["racedate"], -int(r["race_no"])), reverse=True)
    selected_races = races_rows[:24]
    wanted_keys = {(r["racedate"], r["venue"], int(r["race_no"])) for r in selected_races}

    runners_by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    with RUNNERS_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                k = (row["racedate"], row["venue"], int(row["race_no"]))
            except (KeyError, ValueError):
                continue
            if k not in wanted_keys:
                continue
            try:
                odds = float(row["win_odds"]) if row.get("win_odds") else None
            except ValueError:
                odds = None
            runners_by_key.setdefault(k, []).append({
                "horse_no": int(row["horse_no"]),
                "horse_name": row.get("horse_name", ""),
                "jockey": row.get("jockey", ""),
                "trainer": row.get("trainer", ""),
                "wt": row.get("act_wt", ""),
                "draw": row.get("draw", ""),
                "rating": "",
                "last6": f"名次 {row.get('place_raw', '-')}",
                "win_odds": odds if odds and odds > 1.0 else None,
                "scratched": odds is None or odds <= 1.0,
            })

    for r in selected_races:
        k = (r["racedate"], r["venue"], int(r["race_no"]))
        rns = sorted(runners_by_key.get(k, []), key=lambda x: x["horse_no"])
        if len([x for x in rns if not x["scratched"]]) < 6:
            continue
        pid = f"{r['racedate'].replace('/', '')}-{r['venue']}-R{r['race_no']}"
        venue_zh = VENUE_NAMES_ZH.get(r["venue"], r["venue"])
        meta = {
            "id": pid,
            "racedate": r["racedate"],
            "venue": r["venue"],
            "venue_zh": venue_zh,
            "race_no": int(r["race_no"]),
            "label": f"{r['racedate']} {venue_zh} R{r['race_no']} · {r.get('race_class', '')} {r.get('distance', '')}m",
            "race_class": r.get("race_class", ""),
            "distance": r.get("distance", ""),
            "course": r.get("course", ""),
            "going": r.get("going", ""),
            "f4_div": float(r["f4_div"]) if r.get("f4_div") else None,
            "f4_combo": r.get("f4_combo", ""),
            "qt_div": float(r["qt_div"]) if r.get("qt_div") else None,
            "qt_combo": r.get("qt_combo", ""),
        }
        presets_list.append(meta)
        presets_map[pid] = {**meta, "runners": rns}

    _presets_cache = (presets_list, presets_map)
    return _presets_cache


def list_presets() -> list[dict[str, Any]]:
    lst, _ = _load_presets()
    return lst


def get_preset(preset_id: str) -> dict[str, Any] | None:
    _, mp = _load_presets()
    return mp.get(preset_id)


# -------------------- PAPER TRADING & AUTO-SETTLEMENT --------------------

def _read_trades() -> list[dict[str, Any]]:
    if not TRADES_PATH.exists():
        return []
    try:
        return json.loads(TRADES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _write_trades(trades: list[dict[str, Any]]) -> None:
    TRADES_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRADES_PATH.write_text(json.dumps(trades, ensure_ascii=False, indent=2), encoding="utf-8")


def _summarize_trades(trades: list[dict[str, Any]]) -> dict[str, Any]:
    settled = [t for t in trades if t.get("status") == "settled"]
    total_staked = sum(float(t.get("total_bet", 0)) for t in settled)
    total_payout = sum(float(t.get("official_payout", 0)) for t in settled)
    hits = sum(1 for t in settled if t.get("hit"))
    exp_hits = sum(float(t.get("hit_prob", 0)) for t in settled)
    pnl = total_payout - total_staked
    roi = pnl / total_staked if total_staked > 0 else 0.0
    pred_pnl = sum(float(t.get("pred_ev_dollars", 0)) for t in settled)
    pred_roi = pred_pnl / total_staked if total_staked > 0 else 0.0
    return {
        "total_trades": len(trades),
        "pending_count": len(trades) - len(settled),
        "settled_count": len(settled),
        "hits": hits,
        "exp_hits": round(exp_hits, 2),
        "total_staked": round(total_staked, 2),
        "total_payout": round(total_payout, 2),
        "realized_pnl": round(pnl, 2),
        "realized_roi": round(roi, 4),
        "pred_pnl": round(pred_pnl, 2),
        "pred_roi": round(pred_roi, 4),
    }


def list_trades() -> dict[str, Any]:
    with _trades_lock:
        trades = _read_trades()
    return {"ok": True, "trades": trades, "summary": _summarize_trades(trades)}


def add_trade(payload: dict[str, Any]) -> dict[str, Any]:
    combos = payload.get("combos") or []
    if not combos:
        return {"ok": False, "error": "沒有可記錄的注項組合。"}
    stake_per_line = float(payload.get("stake_per_line", 10.0))
    total_bet = stake_per_line * len(combos)
    trade = {
        "id": uuid.uuid4().hex[:10],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "racedate": str(payload.get("racedate", "")).replace("-", "/"),
        "venue": str(payload.get("venue", "")).upper(),
        "race_no": int(payload.get("race_no", 1)),
        "label": str(payload.get("label", "")).strip(),
        "source": str(payload.get("source", "live")),
        "jackpot_dollars": float(payload.get("jackpot_dollars", 0.0)),
        "turnover_dollars": float(payload.get("turnover_dollars", 0.0)),
        "crowd": float(payload.get("crowd", 1.0)),
        "K": len(combos),
        "stake_per_line": stake_per_line,
        "total_bet": round(total_bet, 2),
        "hit_prob": float(payload.get("hit_prob", 0.0)),
        "pred_roi": float(payload.get("pred_roi", 0.0)),
        "pred_ev_dollars": float(payload.get("pred_ev_dollars", 0.0)),
        "combos": [str(c) for c in combos],
        "status": "pending",
        "result": None,
        "hit": False,
        "official_payout": 0.0,
        "pnl": None,
    }
    with _trades_lock:
        trades = _read_trades()
        trades.insert(0, trade)
        _write_trades(trades)
        summary = _summarize_trades(trades)
    return {"ok": True, "trade": trade, "summary": summary}


def delete_trade(trade_id: str) -> dict[str, Any]:
    with _trades_lock:
        trades = _read_trades()
        new_trades = [t for t in trades if t.get("id") != trade_id]
        if len(new_trades) == len(trades):
            return {"ok": False, "error": "找不到該筆紀錄。"}
        _write_trades(new_trades)
        summary = _summarize_trades(new_trades)
    return {"ok": True, "summary": summary}


def _parse_combo_key(combo_str: str) -> tuple[int, ...] | None:
    nums = [int(x) for x in re.findall(r"\d+", combo_str or "")]
    if len(nums) != 4:
        return None
    return tuple(sorted(nums))


def _parse_resultsall_f4(html: str) -> dict[int, dict[str, Any]]:
    """Parse official FIRST 4 and QUARTET payouts per race number from HKJC resultsall HTML."""
    soup = BeautifulSoup(html, "lxml")
    div_tables = []
    for tbl in soup.find_all("table"):
        txt = tbl.get_text(" ", strip=True)
        if "Winning Combination" in txt and "Dividend" in txt:
            div_tables.append(tbl)

    seen_tbl: dict[int, Any] = {}
    for idx, tbl in enumerate(div_tables, start=1):
        rno = 0
        for tag in tbl.find_all_previous(["tr", "div", "p", "h2", "h3", "h4"], limit=120):
            t = _clean_text(tag.get_text(" "))
            m = re.match(r"^Race\s+(\d+)\b", t, re.I)
            if m and 4 <= len(t) <= 220:
                rno = int(m.group(1))
                break
        if rno == 0:
            prev_txt = tbl.find_previous(string=re.compile(r"^\s*Race\s+\d+\b", re.I))
            if prev_txt:
                m = re.search(r"Race\s+(\d+)", prev_txt, re.I)
                if m:
                    rno = int(m.group(1))
        if rno == 0:
            rno = idx
        if rno not in seen_tbl or len(tbl.find_all("tr")) > len(seen_tbl[rno].find_all("tr")):
            seen_tbl[rno] = tbl

    out: dict[int, dict[str, Any]] = {}
    for rno, tbl in seen_tbl.items():
        f4_winners: list[dict[str, Any]] = []
        qt_winners: list[dict[str, Any]] = []
        f4_refund = False
        cur_pool = ""
        for tr in tbl.find_all("tr"):
            tds = [_clean_text(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
            if not tds or tds[0] in ("Dividend", "Pool"):
                continue
            if len(tds) == 3:
                pool_name, combo, div_str = tds[0].upper(), tds[1], tds[2]
                cur_pool = pool_name
            elif len(tds) == 2:
                combo, div_str = tds[0], tds[1]
                pool_name = cur_pool
            else:
                continue
            if "JOCKEY CHALLENGE" in pool_name or "TRAINER CHALLENGE" in pool_name:
                cur_pool = ""
                continue
            if pool_name == "FIRST 4":
                if "REFUND" in div_str.upper():
                    f4_refund = True
                else:
                    clean_div = div_str.replace(",", "").replace("$", "").strip()
                    try:
                        f4_winners.append({"combo": combo, "div": float(clean_div)})
                    except ValueError:
                        pass
            elif pool_name == "QUARTET":
                clean_div = div_str.replace(",", "").replace("$", "").strip()
                try:
                    qt_winners.append({"combo": combo, "div": float(clean_div)})
                except ValueError:
                    pass
        if f4_winners or f4_refund:
            out[rno] = {"f4_winners": f4_winners, "qt_winners": qt_winners, "f4_refund": f4_refund}
    return out


def settle_pending_trades(trade_id: str | None = None) -> dict[str, Any]:
    """Auto-settle pending paper trades against HKJC resultsall (or local CSV fallback)."""
    with _trades_lock:
        trades = _read_trades()

    # Cache local CSV fallback by (racedate, venue, race_no)
    local_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    if RACES_CSV.exists():
        with RACES_CSV.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    k = (row["racedate"], row["venue"].upper(), int(row["race_no"]))
                except (KeyError, ValueError):
                    continue
                if row.get("f4_div"):
                    local_map[k] = {
                        "f4_winners": [{"combo": row.get("f4_combo", ""), "div": float(row["f4_div"])}],
                        "qt_winners": [{"combo": row.get("qt_combo", ""), "div": float(row["qt_div"])}] if row.get("qt_div") else [],
                        "f4_refund": row.get("f4_refund", "").lower() == "true",
                    }

    settled_now = 0
    errors: list[str] = []
    date_results_cache: dict[str, dict[int, dict[str, Any]]] = {}

    for t in trades:
        if trade_id and t.get("id") != trade_id:
            continue
        if t.get("status") == "settled":
            continue
        rdate = str(t.get("racedate", "")).replace("-", "/")
        venue = str(t.get("venue", "")).upper()
        rno = int(t.get("race_no", 0))
        if not rdate or rno <= 0:
            continue

        res = local_map.get((rdate, venue, rno))
        source_used = "local_csv"
        if res is None:
            if rdate not in date_results_cache:
                url = f"https://racing.hkjc.com/en-us/local/information/resultsall?racedate={rdate}"
                try:
                    raw = _cached_get(url, ttl=60.0, timeout=18)
                    date_results_cache[rdate] = _parse_resultsall_f4(raw.decode("utf-8", errors="ignore"))
                except Exception as exc:
                    errors.append(f"{rdate}: {exc}")
                    date_results_cache[rdate] = {}
            res = date_results_cache[rdate].get(rno)
            source_used = "hkjc_resultsall"

        if not res:
            continue

        ticket_sets = {_parse_combo_key(c) for c in t.get("combos", [])}
        ticket_sets.discard(None)
        payout = 0.0
        matched_combos = []
        s_line = float(t.get("stake_per_line", 10.0))

        if res.get("f4_refund"):
            payout = float(t.get("total_bet", 0.0))
        else:
            for w in res.get("f4_winners", []):
                wkey = _parse_combo_key(w["combo"])
                if wkey and wkey in ticket_sets:
                    payout += (float(w["div"]) / 10.0) * s_line
                    matched_combos.append(w["combo"])

        total_bet = float(t.get("total_bet", 0.0))
        t["status"] = "settled"
        t["settled_at"] = datetime.now(timezone.utc).isoformat()
        t["settle_source"] = source_used
        t["hit"] = len(matched_combos) > 0
        t["matched_combos"] = matched_combos
        t["official_payout"] = round(payout, 2)
        t["pnl"] = round(payout - total_bet, 2)
        t["result"] = res
        settled_now += 1

    with _trades_lock:
        _write_trades(trades)
        summary = _summarize_trades(trades)

    return {
        "ok": True,
        "settled_now": settled_now,
        "trades": trades,
        "summary": summary,
        "errors": errors,
    }
