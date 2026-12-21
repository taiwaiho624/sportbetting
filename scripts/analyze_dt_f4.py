#!/usr/bin/env python3
"""
Comprehensive empirical study of HKJC Double Trio (孖T) and
Quartet & First 4 Merged Pool (四重彩及四連環合併彩池) using real
2024/25 - 2026/27 local racing data (through 2026-12-20).

Also re-runs Win (10% rebate) & Quinella (12% rebate) checks on the
full ~1,900-race sample for direct comparison across all HKJC pools.

Outputs:
  reports/dt_f4_summary.json
  reports/figures/fig6_dt_overview.png
  reports/figures/fig7_dt_ev_dilution.png
  reports/figures/fig8_f4_qt_calibration.png
  reports/figures/fig9_pool_comparison.png
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

plt.rcParams["text.parse_math"] = False
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REP_DIR = BASE_DIR / "reports"
FIG_DIR = REP_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# -------------------- PROBABILITY HELPERS --------------------

def norm_win_probs(odds: np.ndarray, beta: float = 1.0) -> np.ndarray:
    q = (1.0 / odds) ** beta
    return q / q.sum()


def trio_probs_all(p: np.ndarray, g1: float, g2: float, g3: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (triples_idx (M,3), probs (M,)) for unordered 3-horse Trio combos."""
    n = len(p)
    p1 = p ** g1
    p1 /= p1.sum()
    p2 = p ** g2
    s2 = p2.sum()
    p3 = p ** g3
    s3 = p3.sum()

    # Vectorized ordered probabilities (a,b,c)
    # P(a,b,c) = p1[a] * p2[b]/(s2-p2[a]) * p3[c]/(s3-p3[a]-p3[b])
    M = n * (n - 1) * (n - 2) // 6
    idx = np.empty((M, 3), dtype=np.int16)
    probs = np.empty(M, dtype=np.float64)
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            for l in range(j + 1, n):
                a, b, c = i, j, l
                tot = 0.0
                for x, y, z in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)):
                    d2 = s2 - p2[x]
                    d3 = s3 - p3[x] - p3[y]
                    if d2 > 0 and d3 > 0:
                        tot += p1[x] * (p2[y] / d2) * (p3[z] / d3)
                idx[k] = (a, b, c)
                probs[k] = tot
                k += 1
    probs /= probs.sum()
    return idx, probs


def single_trio_prob(p: np.ndarray, tri: tuple[int, int, int], g1: float, g2: float, g3: float) -> float:
    p1 = p ** g1
    p1 /= p1.sum()
    p2 = p ** g2
    s2 = p2.sum()
    p3 = p ** g3
    s3 = p3.sum()
    a, b, c = tri
    tot = 0.0
    for x, y, z in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)):
        d2 = s2 - p2[x]
        d3 = s3 - p3[x] - p3[y]
        if d2 > 0 and d3 > 0:
            tot += p1[x] * (p2[y] / d2) * (p3[z] / d3)
    return tot


def single_qt_prob(p: np.ndarray, ord4: tuple[int, int, int, int], g1: float, g2: float, g3: float, g4: float) -> float:
    p1 = p ** g1; p1 /= p1.sum()
    p2 = p ** g2; s2 = p2.sum()
    p3 = p ** g3; s3 = p3.sum()
    p4 = p ** g4; s4 = p4.sum()
    x, y, z, w = ord4
    d2 = s2 - p2[x]
    d3 = s3 - p3[x] - p3[y]
    d4 = s4 - p4[x] - p4[y] - p4[z]
    if d2 <= 0 or d3 <= 0 or d4 <= 0:
        return 1e-18
    return max(1e-18, p1[x] * (p2[y] / d2) * (p3[z] / d3) * (p4[w] / d4))


def f4_and_qt_top(p: np.ndarray, g1: float, g2: float, g3: float, g4: float, top_horses: int = 10, max_f4: int = 60, max_qt: int = 150):
    """Compute top-K First 4 (unordered) and Quartet (ordered) combos using top_horses ranked by win prob."""
    p1 = p ** g1; p1 /= p1.sum()
    p2 = p ** g2; s2 = p2.sum()
    p3 = p ** g3; s3 = p3.sum()
    p4 = p ** g4; s4 = p4.sum()

    order = np.argsort(-p)[:min(top_horses, len(p))]
    # Compute ordered probs for all permutations of 4 from top_horses (10*9*8*7 = 5040)
    # Fast numpy loop
    m = len(order)
    qt_list = []
    f4_dict = {}
    for a in range(m):
        x = int(order[a])
        px = p1[x]
        d2 = s2 - p2[x]
        if d2 <= 0:
            continue
        f1 = px / d2
        for b in range(m):
            if b == a:
                continue
            y = int(order[b])
            d3 = s3 - p3[x] - p3[y]
            if d3 <= 0:
                continue
            f2 = f1 * p2[y] / d3
            for c in range(m):
                if c == a or c == b:
                    continue
                z = int(order[c])
                d4 = s4 - p4[x] - p4[y] - p4[z]
                if d4 <= 0:
                    continue
                f3 = f2 * p3[z] / d4
                for d in range(m):
                    if d == a or d == b or d == c:
                        continue
                    w = int(order[d])
                    pr = f3 * p4[w]
                    qt_list.append((pr, (x, y, z, w)))
                    key = tuple(sorted((x, y, z, w)))
                    f4_dict[key] = f4_dict.get(key, 0.0) + pr

    qt_list.sort(key=lambda t: -t[0])
    f4_list = sorted(((v, k) for k, v in f4_dict.items()), key=lambda t: -t[0])
    return f4_list[:max_f4], qt_list[:max_qt], f4_dict


def expected_share_poisson(s: float, lam_dollars: float, unit: float = 10.0) -> float:
    """Exact HKJC Rule 3.7(b) expected pool share under Poisson(lam_dollars/unit) public units."""
    if s <= 0:
        return 0.0
    mu = lam_dollars / unit
    if mu <= 0:
        return s / max(unit, s)
    if mu > 60:
        return s / max(unit, lam_dollars + s)
    k_max = int(math.ceil(mu + 6.5 * math.sqrt(mu + 1.0) + 12))
    log_mu = math.log(mu)
    total = 0.0
    for k in range(k_max + 1):
        lp = k * log_mu - mu - math.lgamma(k + 1)
        if lp < -30:
            continue
        total += math.exp(lp) * (s / max(unit, unit * k + s))
    return total


def parse_combo_set(s: str) -> tuple[int, ...] | None:
    s = str(s).strip()
    if not s or "F" in s.upper() or "/" in s:
        return None
    parts = [p.strip() for p in s.split(",") if p.strip().isdigit()]
    if not parts:
        return None
    return tuple(sorted(int(x) for x in parts))


def parse_combo_ordered(s: str) -> tuple[int, ...] | None:
    s = str(s).strip()
    if not s or "F" in s.upper() or "/" in s:
        return None
    parts = [p.strip() for p in s.split(",") if p.strip().isdigit()]
    if not parts:
        return None
    return tuple(int(x) for x in parts)


def top_k_dt_combos(p1: np.ndarray, p2: np.ndarray, K: int, keep: int = 120):
    """Exact unconstrained Top-K for 2-leg Double Trio."""
    n1 = min(keep, len(p1))
    n2 = min(keep, len(p2))
    o1 = np.argsort(-p1)[:n1]
    o2 = np.argsort(-p2)[:n2]
    mat = np.outer(p1[o1], p2[o2])
    flat = mat.ravel()
    k_eff = min(K, len(flat))
    sel = np.argpartition(-flat, k_eff - 1)[:k_eff]
    sel = sel[np.argsort(-flat[sel])]
    i1 = o1[sel // n2]
    i2 = o2[sel % n2]
    return i1, i2, flat[sel]


def main() -> None:
    t0 = time.time()
    print("Loading scraped datasets...")
    races = pd.read_csv(DATA_DIR / "hkjc_all_races.csv")
    runners = pd.read_csv(DATA_DIR / "hkjc_all_runners.csv")
    dt_pools = json.loads((DATA_DIR / "hkjc_dt_pools.json").read_text())

    # Build clean per-race dict
    runners["win_odds"] = pd.to_numeric(runners["win_odds"], errors="coerce")
    runners["place"] = pd.to_numeric(runners["place"], errors="coerce")
    runners["is_dh"] = runners["is_dh"].astype(str).str.lower() == "true"
    runners["draw_num"] = pd.to_numeric(runners["draw"], errors="coerce")

    race_data: dict[tuple[str, str, int], dict[str, Any]] = {}
    for key, grp in runners.groupby(["racedate", "venue", "race_no"]):
        valid = grp[grp["win_odds"] > 1.0].copy()
        if len(valid) < 6:
            continue
        valid = valid.sort_values("horse_no").reset_index(drop=True)
        hn = valid["horse_no"].astype(int).values
        hn_to_idx = {int(h): idx for idx, h in enumerate(hn)}
        odds = valid["win_odds"].values.astype(np.float64)
        p_raw = norm_win_probs(odds, 1.0)
        has_dh_top4 = bool(valid[valid["place"].isin([1, 2, 3, 4])]["is_dh"].any())
        has_dh_top3 = bool(valid[valid["place"].isin([1, 2, 3])]["is_dh"].any())
        pl_map = {}
        for _, rr in valid.iterrows():
            if pd.notna(rr["place"]) and int(rr["place"]) in (1, 2, 3, 4):
                pl_map.setdefault(int(rr["place"]), []).append(int(rr["horse_no"]))
        top3_idx = None
        if not has_dh_top3 and all(p in pl_map and len(pl_map[p]) == 1 for p in (1, 2, 3)):
            top3_idx = tuple(sorted(hn_to_idx[pl_map[p][0]] for p in (1, 2, 3)))
        top4_ord_idx = None
        top4_set_idx = None
        if not has_dh_top4 and all(p in pl_map and len(pl_map[p]) == 1 for p in (1, 2, 3, 4)):
            top4_ord_idx = tuple(hn_to_idx[pl_map[p][0]] for p in (1, 2, 3, 4))
            top4_set_idx = tuple(sorted(top4_ord_idx))
        race_data[key] = {
            "racedate": key[0],
            "venue": key[1],
            "race_no": int(key[2]),
            "season": "2024/25" if key[0] < "2025/09/01" else ("2025/26" if key[0] < "2026/09/01" else "2026/27"),
            "hn": hn,
            "hn_to_idx": hn_to_idx,
            "odds": odds,
            "p": p_raw,
            "n": len(odds),
            "has_dh_top3": has_dh_top3,
            "has_dh_top4": has_dh_top4,
            "top3_idx": top3_idx,
            "top4_ord_idx": top4_ord_idx,
            "top4_set_idx": top4_set_idx,
            "entropy": float(-np.sum(p_raw * np.log(p_raw))),
        }

    # Attach race dividends
    race_div_map = {}
    for _, row in races.iterrows():
        key = (row["racedate"], row["venue"], int(row["race_no"]))
        race_div_map[key] = row.to_dict()

    clean_trio_keys = [k for k, d in race_data.items() if d["top3_idx"] is not None and pd.notna(race_div_map.get(k, {}).get("trio_div"))]
    clean_f4_keys = [
        k for k, d in race_data.items()
        if d["top4_ord_idx"] is not None
        and pd.notna(race_div_map.get(k, {}).get("f4_div"))
        and pd.notna(race_div_map.get(k, {}).get("qt_div"))
    ]
    train_trio_keys = [k for k in clean_trio_keys if k[0] < "2025/09/01"]
    test_trio_keys = [k for k in clean_trio_keys if k[0] >= "2025/09/01"]
    train_f4_keys = [k for k in clean_f4_keys if k[0] < "2025/09/01"]
    test_f4_keys = [k for k in clean_f4_keys if k[0] >= "2025/09/01"]

    print(f"Loaded {len(race_data)} races | Trio clean: {len(clean_trio_keys)} (tr={len(train_trio_keys)}, te={len(test_trio_keys)}) | F4/QT clean: {len(clean_f4_keys)} (tr={len(train_f4_keys)}, te={len(test_f4_keys)}) | DT pools: {len(dt_pools)}")

    # =====================================================================
    # 1. FIT 3-PLACE & 4-PLACE DISCOUNTED HARVILLE MLE (TRAIN 2024/25 ONLY)
    # =====================================================================
    print("\n[1] Fitting Discounted Harville (g1,g2,g3) & (g1,g2,g3,g4) strictly on 2024/25 train...")

    def trio_nll(params, keys):
        g1, g2, g3 = params
        if not (0.5 <= g1 <= 1.5 and 0.5 <= g2 <= 1.3 and 0.5 <= g3 <= 1.3):
            return 1e9
        s = 0.0
        for k in keys:
            d = race_data[k]
            pr = single_trio_prob(d["p"], d["top3_idx"], g1, g2, g3)
            s -= math.log(max(1e-18, pr))
        return s / len(keys)

    res_trio = minimize(trio_nll, [0.95, 0.90, 0.90], args=(train_trio_keys,), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 300})
    g1_t, g2_t, g3_t = [float(x) for x in res_trio.x]
    trio_nll_naive_te = trio_nll((1.0, 1.0, 1.0), test_trio_keys)
    trio_nll_disc_te = trio_nll((g1_t, g2_t, g3_t), test_trio_keys)
    print(f"  Trio MLE (train n={len(train_trio_keys)}): g=({g1_t:.4f}, {g2_t:.4f}, {g3_t:.4f}) | Test NLL: Naive={trio_nll_naive_te:.4f} vs Disc={trio_nll_disc_te:.4f}")

    def qt_nll(params, keys):
        g1, g2, g3, g4 = params
        if not (0.5 <= g1 <= 1.5 and 0.5 <= g2 <= 1.3 and 0.5 <= g3 <= 1.3 and 0.5 <= g4 <= 1.3):
            return 1e9
        s = 0.0
        for k in keys:
            d = race_data[k]
            pr = single_qt_prob(d["p"], d["top4_ord_idx"], g1, g2, g3, g4)
            s -= math.log(pr)
        return s / len(keys)

    res_qt = minimize(qt_nll, [1.0, 0.90, 0.90, 0.85], args=(train_f4_keys,), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400})
    g1_q, g2_q, g3_q, g4_q = [float(x) for x in res_qt.x]
    qt_nll_naive_tr = qt_nll((1.0, 1.0, 1.0, 1.0), train_f4_keys)
    qt_nll_disc_tr = qt_nll((g1_q, g2_q, g3_q, g4_q), train_f4_keys)
    qt_nll_naive_te = qt_nll((1.0, 1.0, 1.0, 1.0), test_f4_keys)
    qt_nll_disc_te = qt_nll((g1_q, g2_q, g3_q, g4_q), test_f4_keys)
    print(f"  Quartet MLE (train n={len(train_f4_keys)}): g=({g1_q:.4f}, {g2_q:.4f}, {g3_q:.4f}, {g4_q:.4f})")
    print(f"    Train QT NLL: Naive={qt_nll_naive_tr:.4f} vs Disc={qt_nll_disc_tr:.4f}")
    print(f"    Test  QT NLL: Naive={qt_nll_naive_te:.4f} vs Disc={qt_nll_disc_te:.4f}")

    # =====================================================================
    # 2. PUBLIC TRIO PRICING MODEL (for DT crowding & dilution benchmarks)
    # =====================================================================
    def trio_pub_loss(params, keys):
        d1, d2, d3, bias = params
        if not (0.4 <= d1 <= 1.2 and 0.4 <= d2 <= 1.2 and 0.4 <= d3 <= 1.2):
            return 1e9
        errs = []
        for k in keys:
            d = race_data[k]
            div = float(race_div_map[k]["trio_div"])
            pr = single_trio_prob(d["p"], d["top3_idx"], d1, d2, d3)
            pred_log = math.log(7.7 / max(1e-12, pr)) + bias
            errs.append((pred_log - math.log(div)) ** 2)
        return float(np.mean(errs))

    res_pub_trio = minimize(trio_pub_loss, [0.75, 0.80, 0.85, 0.0], args=(train_trio_keys,), method="Nelder-Mead", options={"maxiter": 250})
    d1_t, d2_t, d3_t, bias_t = [float(x) for x in res_pub_trio.x]
    print(f"  Public Trio model: d=({d1_t:.3f}, {d2_t:.3f}, {d3_t:.3f}), bias={bias_t:.4f}")

    # =====================================================================
    # 3. DOUBLE TRIO (孖T) EMPIRICAL ANALYSIS
    # =====================================================================
    print("\n[2] Analyzing Double Trio (孖T) pools...")
    dt_df = pd.DataFrame(dt_pools)
    dt_df = dt_df[~dt_df["is_refund"]].copy()

    def dt_regime(rd: str) -> str:
        if rd < "2024/12/01":
            return "2024/09-11 (0.5%)"
        elif rd < "2025/09/01":
            return "2024/12-25/07 (5.0% Anniv)"
        else:
            return "2025/09-26/12 (0.5% Restored)"

    dt_df["regime"] = dt_df["racedate"].apply(dt_regime)

    def summarize_dt(sub: pd.DataFrame) -> dict[str, Any]:
        paid = sub[~sub["is_rollover"] & sub["main_dividend"].notna()]["main_dividend"].astype(float)
        con = sub[sub["is_rollover"] & sub["consolation_dividend"].notna()]["consolation_dividend"].astype(float)
        return {
            "n_pools": int(len(sub)),
            "n_paid": int((~sub["is_rollover"]).sum()),
            "n_rollover": int(sub["is_rollover"].sum()),
            "rollover_rate": round(float(sub["is_rollover"].mean()), 4) if len(sub) else 0.0,
            "main_min": round(float(paid.min()), 1) if len(paid) else None,
            "main_p25": round(float(paid.quantile(0.25)), 1) if len(paid) else None,
            "main_median": round(float(paid.median()), 1) if len(paid) else None,
            "main_mean": round(float(paid.mean()), 1) if len(paid) else None,
            "main_p75": round(float(paid.quantile(0.75)), 1) if len(paid) else None,
            "main_p90": round(float(paid.quantile(0.90)), 1) if len(paid) else None,
            "main_max": round(float(paid.max()), 1) if len(paid) else None,
            "con_median": round(float(con.median()), 1) if len(con) else None,
            "con_mean": round(float(con.mean()), 1) if len(con) else None,
        }

    dt_stats = {
        "overall": summarize_dt(dt_df),
        "by_season": {s: summarize_dt(g) for s, g in dt_df.groupby("season")},
        "by_venue": {v: summarize_dt(g) for v, g in dt_df.groupby("venue")},
        "by_ord": {int(o): summarize_dt(g) for o, g in dt_df.groupby("dt_ord")},
        "by_regime": {reg: summarize_dt(g) for reg, g in dt_df.groupby("regime")},
    }
    print("  DT overall:", dt_stats["overall"])
    print("  DT by regime:")
    for reg, st in dt_stats["by_regime"].items():
        print(f"    {reg:30s}: n={st['n_pools']:3d} roll={st['rollover_rate']*100:4.1f}% med=${st['main_median']:,.0f} mean=${st['main_mean']:,.0f}")
    print("  DT by venue:")
    for vn, st in dt_stats["by_venue"].items():
        print(f"    {vn}: n={st['n_pools']:3d} roll={st['rollover_rate']*100:4.1f}% med=${st['main_median']:,.0f} mean=${st['main_mean']:,.0f}")

    # Infer implied DT/Trio pool ratio from rollover consolation payouts
    # con_div / leg1_trio_div ≈ (0.375 * T_DT) / (0.77 * T_Trio)
    con_ratios = []
    for _, row in dt_df[dt_df["is_rollover"] & dt_df["consolation_dividend"].notna() & (~dt_df["has_dh"])].iterrows():
        k1 = (row["racedate"], row["venue"], int(row["leg1"]))
        t1_div = race_div_map.get(k1, {}).get("trio_div")
        if t1_div and pd.notna(t1_div) and float(t1_div) > 0:
            con_ratios.append(float(row["consolation_dividend"]) / float(t1_div))
    med_con_ratio = float(np.median(con_ratios)) if con_ratios else 0.0
    print(f"  DT rollover consolation / Leg1 Trio ratio (n={len(con_ratios)}): median={med_con_ratio:.2f}×, p25={np.percentile(con_ratios,25):.2f}×, p75={np.percentile(con_ratios,75):.2f}× (implies T_DT ≈ {med_con_ratio * 0.77 / 0.375:.2f}× T_Trio)")

    # DT crowding & Top-K backtest
    dt_clean_rows = []
    for _, row in dt_df[~dt_df["has_dh"]].iterrows():
        k1 = (row["racedate"], row["venue"], int(row["leg1"]))
        k2 = (row["racedate"], row["venue"], int(row["leg2"]))
        if k1 not in race_data or k2 not in race_data:
            continue
        r1, r2 = race_data[k1], race_data[k2]
        if r1["top3_idx"] is None or r2["top3_idx"] is None:
            continue
        t1_div = race_div_map.get(k1, {}).get("trio_div")
        t2_div = race_div_map.get(k2, {}).get("trio_div")
        if pd.isna(t1_div) or pd.isna(t2_div):
            continue
        t1_div, t2_div = float(t1_div), float(t2_div)
        p1_win = single_trio_prob(r1["p"], r1["top3_idx"], g1_t, g2_t, g3_t)
        p2_win = single_trio_prob(r2["p"], r2["top3_idx"], g1_t, g2_t, g3_t)
        m1_pub = 7.7 / max(1e-12, single_trio_prob(r1["p"], r1["top3_idx"], d1_t, d2_t, d3_t)) * math.exp(bias_t)
        m2_pub = 7.7 / max(1e-12, single_trio_prob(r2["p"], r2["top3_idx"], d1_t, d2_t, d3_t)) * math.exp(bias_t)
        dt_p = p1_win * p2_win
        m_dt_trio = (7.7 / m1_pub) * (7.7 / m2_pub)  # implied public share fraction per combo
        m_dt_actual = (7.7 / t1_div) * (7.7 / t2_div)  # actual Trio-implied public share fraction
        main_div = float(row["main_dividend"]) if (not row["is_rollover"] and pd.notna(row["main_dividend"])) else None
        con_div = float(row["consolation_dividend"]) if (row["is_rollover"] and pd.notna(row["consolation_dividend"])) else None
        dt_clean_rows.append({
            "racedate": row["racedate"],
            "season": row["season"],
            "venue": row["venue"],
            "dt_ord": int(row["dt_ord"]),
            "k1": k1, "k2": k2,
            "is_rollover": bool(row["is_rollover"]),
            "main_div": main_div,
            "con_div": con_div,
            "t1_div": t1_div, "t2_div": t2_div,
            "dt_p": dt_p,
            "p1_win": p1_win, "p2_win": p2_win,
            "m_dt_trio": m_dt_trio,
            "m_dt_actual": m_dt_actual,
            "fair_div_10": 10.0 / max(1e-12, dt_p),
            "dt_over_trio_prod": (main_div / (t1_div * t2_div / 10.0)) if main_div else None,
        })

    dtc = pd.DataFrame(dt_clean_rows)
    dt_paid = dtc[~dtc["is_rollover"] & dtc["main_div"].notna()].copy()
    dt_paid["p_bin"] = pd.qcut(dt_paid["dt_p"], 5, labels=["Q1_Longshot", "Q2_MedLong", "Q3_Mid", "Q4_ModFav", "Q5_HeavyChalk"])
    # Compare actual main_div vs theoretical 0.75 / m_dt_actual (no extra crowding vs Trio actual)
    dt_paid["trio_pred_div"] = 7.5 / dt_paid["m_dt_actual"]
    dt_paid["crowd_vs_trio_act"] = dt_paid["trio_pred_div"] / dt_paid["main_div"]
    dt_paid["crowd_vs_trio_mod"] = (7.5 / dt_paid["m_dt_trio"]) / dt_paid["main_div"]
    dt_paid["actual_over_fair"] = dt_paid["main_div"] * dt_paid["dt_p"] / 10.0
    dt_paid["p_over_m_trio"] = (dt_paid["dt_p"] / dt_paid["m_dt_trio"]) * 0.75

    dt_crowding = []
    print(f"\n  DT Crowding Quintiles (non-DH paid n={len(dt_paid)}):")
    for q in ["Q1_Longshot", "Q2_MedLong", "Q3_Mid", "Q4_ModFav", "Q5_HeavyChalk"]:
        sub = dt_paid[dt_paid["p_bin"] == q]
        rec = {
            "q": q,
            "n": int(len(sub)),
            "med_div": round(float(sub["main_div"].median()), 0),
            "med_p_over_m": round(float(sub["p_over_m_trio"].median()), 3),
            "med_crowd_vs_trio_act": round(float(sub["crowd_vs_trio_act"].median()), 3),
            "med_crowd_vs_trio_mod": round(float(sub["crowd_vs_trio_mod"].median()), 3),
            "med_actual_over_fair": round(float(sub["actual_over_fair"].median()), 3),
            "mean_actual_over_fair": round(float(sub["actual_over_fair"].mean()), 3),
        }
        dt_crowding.append(rec)
        print(f"    {q:14s}: n={rec['n']:3d} medDiv=${rec['med_div']:>9,.0f} | P/m={rec['med_p_over_m']:.2f}x | crowd_act={rec['med_crowd_vs_trio_act']:.2f}x | crowd_mod={rec['med_crowd_vs_trio_mod']:.2f}x | mean D*P/10={rec['mean_actual_over_fair']:.2f}x")

    q5_dt_crowd_mod = float(dt_crowding[-1]["med_crowd_vs_trio_mod"])
    q5_dt_crowd_act = float(dt_crowding[-1]["med_crowd_vs_trio_act"])

    # Precompute Trio prob arrays for every race used in DT
    print("  Precomputing Trio distributions for DT Top-K backtest & self-dilution...")
    dt_needed_keys = set(dtc["k1"]).union(set(dtc["k2"]))
    trio_cache: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    for k in dt_needed_keys:
        rd = race_data[k]
        idx, pr_true = trio_probs_all(rd["p"], g1_t, g2_t, g3_t)
        _, pr_pub = trio_probs_all(rd["p"], d1_t, d2_t, d3_t)
        win_pos = -1
        ti = rd["top3_idx"]
        for pos in range(len(idx)):
            if idx[pos, 0] == ti[0] and idx[pos, 1] == ti[1] and idx[pos, 2] == ti[2]:
                win_pos = pos
                break
        trio_cache[k] = (idx, pr_true, pr_pub, win_pos)

    # Top-K backtest (realized ROI with rollover consolation handled!)
    K_dt_list = [1, 10, 25, 36, 50, 100, 216, 500, 1000]
    bt_dt_acc = {sl: {K: {"pm": 0.0, "h": 0, "ch": 0, "r_n": [], "r_1": [], "r_10": [], "n": 0} for K in K_dt_list} for sl in ("train", "test", "all")}
    # Structured comparisons: Box 4x4 (16), 1B4L x2 (36), Box 5x5 (100), 1B5L x2 (100)
    st_dt_names = ["Box 4x4 (16)", "1B4L x2 (36)", "Box 5x5 (100)", "1B5L x2 (100)"]
    st_dt_acc = {nm: {"K": 0, "pm": 0.0, "h": 0, "ch": 0, "r_10": []} for nm in st_dt_names}

    # Pre-select 40 evenly spaced test DT pools for exact Poisson jackpot sweep
    dt_test_rows = dtc[dtc["racedate"] >= "2025/09/01"].reset_index(drop=True)
    sweep_idx = np.linspace(0, len(dt_test_rows) - 1, min(40, len(dt_test_rows)), dtype=int)
    dt_sweep_samples = []  # store (p_sel, m_sel) for K=36, 100, 216

    for idx_row, row in dtc.iterrows():
        sl = "train" if row["racedate"] < "2025/09/01" else "test"
        i1_arr, p1_t, p1_pub, wp1 = trio_cache[row["k1"]]
        i2_arr, p2_t, p2_pub, wp2 = trio_cache[row["k2"]]
        ii1, ii2, pp = top_k_dt_combos(p1_t, p2_t, max(K_dt_list), keep=100)
        mp = p1_pub[ii1] * p2_pub[ii2]

        # Realized DT payoff helper (no dilution vs exact stake s dilution on assumed T_DT = $2.5M)
        T_assume = 2.5e6
        hit_pos = np.where((ii1 == wp1) & (ii2 == wp2))[0]
        hit_rank = int(hit_pos[0]) if len(hit_pos) else -1
        hit_leg1_ranks = np.where(ii1 == wp1)[0]

        for K in K_dt_list:
            pm = float(pp[:K].sum())
            hit = (not row["is_rollover"]) and (0 <= hit_rank < K)
            con_hit = row["is_rollover"] and len(hit_leg1_ranks[hit_leg1_ranks < K]) > 0
            n_con = int(np.sum(hit_leg1_ranks < K)) if row["is_rollover"] else 0

            r_nodil = 0.0
            r_1 = 0.0
            r_10 = 0.0
            if hit and row["main_div"] is not None:
                div = row["main_div"]
                s_pub_est = max(10.0, 0.75 * T_assume * 10.0 / div)
                r_nodil = div / (10.0 * K)
                r_1 = (0.75 * (T_assume + 1.0 * K) * (1.0 / (s_pub_est + 1.0))) / (1.0 * K)
                r_10 = (0.75 * (T_assume + 10.0 * K) * (10.0 / (s_pub_est + 10.0))) / (10.0 * K)
            elif con_hit and row["con_div"] is not None:
                cdiv = row["con_div"]
                s_pub_est = max(10.0, 0.375 * T_assume * 10.0 / cdiv)
                r_nodil = (cdiv * n_con) / (10.0 * K)
                r_1 = (0.375 * (T_assume + 1.0 * K) * (n_con * 1.0 / (s_pub_est + n_con * 1.0))) / (1.0 * K)
                r_10 = (0.375 * (T_assume + 10.0 * K) * (n_con * 10.0 / (s_pub_est + n_con * 10.0))) / (10.0 * K)

            for bucket in (sl, "all"):
                a = bt_dt_acc[bucket][K]
                a["pm"] += pm
                a["h"] += int(hit)
                a["ch"] += int(con_hit)
                a["r_n"].append(r_nodil)
                a["r_1"].append(r_1)
                a["r_10"].append(r_10)
                a["n"] += 1

        # Structured tickets on ALL pools
        o1_h = set(np.argsort(-race_data[row["k1"]]["p"])[:5].tolist())
        o2_h = set(np.argsort(-race_data[row["k2"]]["p"])[:5].tolist())
        b1_4 = set(np.argsort(-race_data[row["k1"]]["p"])[:4].tolist())
        b2_4 = set(np.argsort(-race_data[row["k2"]]["p"])[:4].tolist())
        bk1 = int(np.argsort(-race_data[row["k1"]]["p"])[0])
        bk2 = int(np.argsort(-race_data[row["k2"]]["p"])[0])
        f1_4 = set(np.argsort(-race_data[row["k1"]]["p"])[1:5].tolist())
        f2_4 = set(np.argsort(-race_data[row["k2"]]["p"])[1:5].tolist())
        f1_5 = set(np.argsort(-race_data[row["k1"]]["p"])[1:6].tolist())
        f2_5 = set(np.argsort(-race_data[row["k2"]]["p"])[1:6].tolist())

        def eval_struct(leg1_pred, leg2_pred, K_s):
            def mask_of(spec, arr):
                if isinstance(spec, set):
                    return np.array([set(x).issubset(spec) for x in arr], dtype=bool)
                b, feet = spec
                return np.array([(b in x) and len((set(x) - {b}) - feet) == 0 for x in arr], dtype=bool)
            m1 = mask_of(leg1_pred, i1_arr)
            m2 = mask_of(leg2_pred, i2_arr)
            pm_s = float(p1_t[m1].sum() * p2_t[m2].sum())
            hit_s = (not row["is_rollover"]) and bool(m1[wp1] and m2[wp2])
            ch_s = row["is_rollover"] and bool(m1[wp1])
            n_c = int(m2.sum()) if ch_s else 0
            r10_s = 0.0
            if hit_s and row["main_div"] is not None:
                s_pub_e = max(10.0, 0.75 * 2.5e6 * 10.0 / row["main_div"])
                r10_s = (0.75 * (2.5e6 + 10.0 * K_s) * (10.0 / (s_pub_e + 10.0))) / (10.0 * K_s)
            elif ch_s and row["con_div"] is not None:
                s_pub_e = max(10.0, 0.375 * 2.5e6 * 10.0 / row["con_div"])
                r10_s = (0.375 * (2.5e6 + 10.0 * K_s) * (n_c * 10.0 / (s_pub_e + n_c * 10.0))) / (10.0 * K_s)
            return pm_s, hit_s, ch_s, r10_s

        specs = [
            ("Box 4x4 (16)", b1_4, b2_4, 16),
            ("1B4L x2 (36)", (bk1, f1_4), (bk2, f2_4), 36),
            ("Box 5x5 (100)", o1_h, o2_h, 100),
            ("1B5L x2 (100)", (bk1, f1_5), (bk2, f2_5), 100),
        ]
        for nm, sp1, sp2, Ks in specs:
            pm_s, h_s, ch_s, r10_s = eval_struct(sp1, sp2, Ks)
            st_dt_acc[nm]["K"] = Ks
            st_dt_acc[nm]["pm"] += pm_s
            st_dt_acc[nm]["h"] += int(h_s)
            st_dt_acc[nm]["ch"] += int(ch_s)
            st_dt_acc[nm]["r_10"].append(r10_s)

    def pack_dt_bt(sl_name: str) -> list[dict]:
        out = []
        for K in K_dt_list:
            a = bt_dt_acc[sl_name][K]
            n = a["n"]
            rn, r1, r10 = np.array(a["r_n"]), np.array(a["r_1"]), np.array(a["r_10"])
            se1 = float(r1.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
            out.append({
                "K": K,
                "n": n,
                "cost_1": K * 1,
                "cost_10": K * 10,
                "avg_p_main": round(a["pm"] / n, 5),
                "exp_hits": round(a["pm"], 2),
                "hits_main": a["h"],
                "hits_con": a["ch"],
                "roi_nodil": round(float(rn.mean() - 1), 4),
                "roi_dil_1": round(float(r1.mean() - 1), 4),
                "roi_dil_1_se": round(se1, 4),
                "roi_dil_10": round(float(r10.mean() - 1), 4),
            })
        return out

    dt_bt_train = pack_dt_bt("train")
    dt_bt_test = pack_dt_bt("test")
    dt_bt_all = pack_dt_bt("all")
    print(f"\n  DT Backtest ALL (n={len(dtc)} pools):")
    for r in dt_bt_all:
        if r["K"] in (10, 36, 100, 216, 500):
            rt_tr = next(x for x in dt_bt_train if x["K"] == r["K"])
            rt_te = next(x for x in dt_bt_test if x["K"] == r["K"])
            print(f"    Top-{r['K']:3d} ($1=${r['cost_1']:3d}): cov={r['avg_p_main']*100:5.2f}% hits={r['hits_main']:2d}/{r['exp_hits']:4.1f} con={r['hits_con']:2d} | All Dil$1={r['roi_dil_1']*100:+6.1f}%±{r['roi_dil_1_se']*100:4.1f}% (Tr={rt_tr['roi_dil_1']*100:+6.1f}%, Te={rt_te['roi_dil_1']*100:+6.1f}%) | Dil$10={r['roi_dil_10']*100:+6.1f}%")
    # Check median & top-5 outlier contribution on Top-100 $1
    r100_arr = np.array(bt_dt_acc["all"][100]["r_1"])
    top5_idx = np.argsort(-r100_arr)[:5]
    print("    Top-100 ($1) top-5 payouts (multiples of $100 cost):", [round(float(r100_arr[i]), 1) for i in top5_idx])
    print("    Top-100 ($1) ROI excluding top-3 outliers:", f"{(np.delete(r100_arr, top5_idx[:3]).mean()-1)*100:+.1f}%")

    dt_struct_all = []
    for nm in st_dt_names:
        a = st_dt_acc[nm]
        n = len(a["r_10"])
        arr = np.array(a["r_10"])
        dt_struct_all.append({
            "name": nm,
            "K": a["K"],
            "avg_p_main": round(a["pm"] / n, 5),
            "hits_main": a["h"],
            "hits_con": a["ch"],
            "roi_dil_10": round(float(arr.mean() - 1), 4),
        })
    print("  DT Structured vs Top-K:")
    for s in dt_struct_all:
        print(f"    {s['name']:16s}: cover={s['avg_p_main']*100:5.2f}% hits={s['hits_main']:2d} con={s['hits_con']:2d} Dil$10={s['roi_dil_10']*100:+6.1f}%")

    # DT Exact Poisson Rule 3.7(b) Jackpot Sweep (40 evenly spaced test DT pools, K=100)
    print("\n  Running DT exact Poisson self-dilution sweep (K=100, 40 OOS pools)...")
    # Collect (p_sel, m_sel) for K=100
    dt_sweep_buckets = []
    for si in sweep_idx:
        row = dt_test_rows.iloc[si]
        _, p1_t, p1_pub, _ = trio_cache[row["k1"]]
        _, p2_t, p2_pub, _ = trio_cache[row["k2"]]
        ii1, ii2, pp = top_k_dt_combos(p1_t, p2_t, 100, keep=100)
        mp = p1_pub[ii1] * p2_pub[ii2]
        # Compress into 20 log-quantile buckets for fast exact Poisson
        q_edges = np.quantile(mp, np.linspace(0, 1, 21))
        bk = []
        for bi in range(20):
            lo, hi = q_edges[bi], q_edges[bi + 1]
            mask = (mp >= lo) & (mp <= hi if bi == 19 else mp < hi)
            if mask.any():
                bk.append((float(np.mean(mp[mask])), float(np.sum(pp[mask]))))
        dt_sweep_buckets.append(bk)

    # Use empirical Q5 crowding factor (floor at 1.0)
    dt_crowd = max(1.0, q5_dt_crowd_mod)
    print(f"    Using DT crowding factor (vs Trio model): {dt_crowd:.3f}x")
    dt_jackpot_sweep = []
    for J_M in [0.0, 0.3, 0.5, 1.0, 2.0, 5.0]:
        J = J_M * 1e6
        # Typical DT pool turnover ~ $2.0M normal + modest surge 0.5*J
        T = 2.0e6 + 0.5 * J
        res_row = {"jackpot_M": J_M, "turnover_M": round(T / 1e6, 2)}
        for s_lbl, s in [("nodil", None), ("s1", 1.0), ("s2", 2.0), ("s10", 10.0), ("s50", 50.0)]:
            evs = []
            for bk in dt_sweep_buckets:
                ev = 0.0
                if s is None:
                    P = 0.75 * T + J
                    for m_val, wp in bk:
                        lam = T * m_val * dt_crowd
                        ev += wp * P * (10.0 / max(10.0, lam))
                    evs.append(ev / (10.0 * 100) - 1.0)
                else:
                    B = s * 100
                    P = 0.75 * (T + B) + J
                    for m_val, wp in bk:
                        lam = T * m_val * dt_crowd
                        ev += wp * P * expected_share_poisson(s, lam, 10.0)
                    evs.append(ev / B - 1.0)
            res_row[f"roi_{s_lbl}"] = round(float(np.mean(evs)), 4)
        # Also naive no-crowding $1 reference
        evs_nc = []
        for bk in dt_sweep_buckets:
            B = 100.0
            P = 0.75 * (T + B) + J
            ev = sum(wp * P * expected_share_poisson(1.0, T * m_val, 10.0) for m_val, wp in bk)
            evs_nc.append(ev / B - 1.0)
        res_row["roi_nocrowd_s1"] = round(float(np.mean(evs_nc)), 4)
        dt_jackpot_sweep.append(res_row)
        print(f"    J=${J_M:3.1f}M T=${T/1e6:3.1f}M | NoCrowd$1={res_row['roi_nocrowd_s1']*100:+6.1f}% | Crowd: $1={res_row['roi_s1']*100:+6.1f}% $2={res_row['roi_s2']*100:+6.1f}% $10={res_row['roi_s10']*100:+6.1f}% $50={res_row['roi_s50']*100:+6.1f}%")

    # =====================================================================
    # 4. FIRST 4 (四連環) & QUARTET (四重彩) MERGED POOL ANALYSIS
    # =====================================================================
    print(f"\n[3] Analyzing First 4 & Quartet Merged Pool ({len(clean_f4_keys)} non-DH races)...")
    f4_rows = []
    for k in clean_f4_keys:
        d = race_data[k]
        rv = race_div_map[k]
        f4_div = float(rv["f4_div"])
        qt_div = float(rv["qt_div"])
        p_qt_n = single_qt_prob(d["p"], d["top4_ord_idx"], 1.0, 1.0, 1.0, 1.0)
        p_qt_d = single_qt_prob(d["p"], d["top4_ord_idx"], g1_q, g2_q, g3_q, g4_q)
        # Sum over 24 perms for First 4 prob
        a, b, c, w = d["top4_ord_idx"]
        p_f4_n = sum(single_qt_prob(d["p"], perm, 1.0, 1.0, 1.0, 1.0) for perm in itertools.permutations((a, b, c, w)))
        p_f4_d = sum(single_qt_prob(d["p"], perm, g1_q, g2_q, g3_q, g4_q) for perm in itertools.permutations((a, b, c, w)))
        f4_rows.append({
            "racedate": d["racedate"],
            "season": d["season"],
            "venue": d["venue"],
            "race_no": d["race_no"],
            "n_runners": d["n"],
            "f4_div": f4_div,
            "qt_div": qt_div,
            "qt_over_f4": qt_div / f4_div,
            "p_f4_n": p_f4_n, "p_f4_d": p_f4_d,
            "p_qt_n": p_qt_n, "p_qt_d": p_qt_d,
            "ev_f4_n": p_f4_n * f4_div / 10.0 - 1.0,
            "ev_f4_d": p_f4_d * f4_div / 10.0 - 1.0,
            "ev_qt_n": p_qt_n * qt_div / 10.0 - 1.0,
            "ev_qt_d": p_qt_d * qt_div / 10.0 - 1.0,
            "order_ratio_mod": p_f4_d / p_qt_d,  # expected qt/f4 ratio under model
        })

    f4df = pd.DataFrame(f4_rows)
    f4_stats = {
        "n_races": int(len(f4df)),
        "f4_min": round(float(f4df["f4_div"].min()), 0),
        "f4_p25": round(float(f4df["f4_div"].quantile(0.25)), 0),
        "f4_median": round(float(f4df["f4_div"].median()), 0),
        "f4_mean": round(float(f4df["f4_div"].mean()), 0),
        "f4_max": round(float(f4df["f4_div"].max()), 0),
        "qt_min": round(float(f4df["qt_div"].min()), 0),
        "qt_p25": round(float(f4df["qt_div"].quantile(0.25)), 0),
        "qt_median": round(float(f4df["qt_div"].median()), 0),
        "qt_mean": round(float(f4df["qt_div"].mean()), 0),
        "qt_max": round(float(f4df["qt_div"].max()), 0),
        "qt_over_f4_median": round(float(f4df["qt_over_f4"].median()), 2),
        "qt_over_f4_mean": round(float(f4df["qt_over_f4"].mean()), 2),
    }
    print(f"  F4 stats: med=${f4_stats['f4_median']:,.0f}, mean=${f4_stats['f4_mean']:,.0f}, max=${f4_stats['f4_max']:,.0f}")
    print(f"  QT stats: med=${f4_stats['qt_median']:,.0f}, mean=${f4_stats['qt_mean']:,.0f}, max=${f4_stats['qt_max']:,.0f}")
    print(f"  QT / F4 ratio: median={f4_stats['qt_over_f4_median']}x, mean={f4_stats['qt_over_f4_mean']}x (theoretical uniform=24x)")

    # Quintiles for F4 & QT implied EV
    f4df["f4_bin"] = pd.qcut(f4df["p_f4_d"], 5, labels=["Q1_Longshot", "Q2_MedLong", "Q3_Mid", "Q4_ModFav", "Q5_Fav"])
    f4df["qt_bin"] = pd.qcut(f4df["p_qt_d"], 5, labels=["Q1_Longshot", "Q2_MedLong", "Q3_Mid", "Q4_ModFav", "Q5_Fav"])

    f4_quintiles = []
    print("\n  First 4 Implied EV Quintiles (n=1,900+, 25% takeout, NO rebate):")
    for q in ["Q1_Longshot", "Q2_MedLong", "Q3_Mid", "Q4_ModFav", "Q5_Fav"]:
        sub = f4df[f4df["f4_bin"] == q]
        rec = {
            "q": q, "n": int(len(sub)),
            "med_div": round(float(sub["f4_div"].median()), 0),
            "med_ev_n": round(float(sub["ev_f4_n"].median()), 4),
            "med_ev_d": round(float(sub["ev_f4_d"].median()), 4),
            "mean_ev_d": round(float(sub["ev_f4_d"].mean()), 4),
        }
        f4_quintiles.append(rec)
        print(f"    {q:12s}: medDiv=${rec['med_div']:>7,.0f} | Naive medEV={rec['med_ev_n']*100:+6.1f}% | Disc medEV={rec['med_ev_d']*100:+6.1f}% (mean {rec['mean_ev_d']*100:+6.1f}%)")

    qt_quintiles = []
    print("\n  Quartet Implied EV Quintiles (25% takeout, NO rebate):")
    for q in ["Q1_Longshot", "Q2_MedLong", "Q3_Mid", "Q4_ModFav", "Q5_Fav"]:
        sub = f4df[f4df["qt_bin"] == q]
        rec = {
            "q": q, "n": int(len(sub)),
            "med_div": round(float(sub["qt_div"].median()), 0),
            "med_ev_n": round(float(sub["ev_qt_n"].median()), 4),
            "med_ev_d": round(float(sub["ev_qt_d"].median()), 4),
            "mean_ev_d": round(float(sub["ev_qt_d"].mean()), 4),
            "med_qt_f4_act": round(float(sub["qt_over_f4"].median()), 2),
            "med_qt_f4_mod": round(float(sub["order_ratio_mod"].median()), 2),
        }
        qt_quintiles.append(rec)
        print(f"    {q:12s}: medDiv=${rec['med_div']:>9,.0f} | Naive medEV={rec['med_ev_n']*100:+6.1f}% | Disc medEV={rec['med_ev_d']*100:+6.1f}% | QT/F4 act={rec['med_qt_f4_act']:5.1f}x vs mod={rec['med_qt_f4_mod']:5.1f}x")

    # Public F4/QT pricing model fit (on 2024/25 train) to estimate R^2 & public crowding for jackpot sweep
    def f4_pub_fit():
        xs = -np.log(np.maximum(1e-12, f4df["p_f4_d"].values))
        ys = np.log(f4df["f4_div"].values)
        tr_mask = (f4df["racedate"] < "2025/09/01").values
        b, a = np.polyfit(xs[tr_mask], ys[tr_mask], 1)
        pred_te = a + b * xs[~tr_mask]
        ss_res = np.sum((ys[~tr_mask] - pred_te) ** 2)
        ss_tot = np.sum((ys[~tr_mask] - ys[~tr_mask].mean()) ** 2)
        return float(a), float(b), float(1 - ss_res / ss_tot), float(np.sqrt(np.mean((ys[~tr_mask] - pred_te) ** 2)))

    f4_a, f4_b, f4_r2, f4_rmse = f4_pub_fit()
    print(f"  Public F4 log-linear model: log(div) = {f4_a:.3f} + {f4_b:.3f}*log(1/p_d) | OOS Test R²={f4_r2:.4f}, log-RMSE={f4_rmse:.4f}")

    # Top-K Backtest for First 4 & Quartet (strictly Train g!)
    print("\n  Running First 4 & Quartet Top-K backtests across all clean races...")
    K_f4 = [1, 5, 10, 15, 20, 30, 50]
    K_qt = [1, 6, 12, 24, 60, 120]
    bt_f4 = {sl: {K: {"rets": [], "h": 0, "ep": 0.0} for K in K_f4} for sl in ("train", "test", "all")}
    bt_qt = {sl: {K: {"rets": [], "h": 0, "ep": 0.0} for K in K_qt} for sl in ("train", "test", "all")}
    box_f4 = {"Box 5 (5)": [], "Box 6 (15)": [], "Box 7 (35)": []}

    f4_sweep_samples = []  # store (p_sel, m_pub_sel) for K=15 First 4
    f4_test_count = 0
    for k in clean_f4_keys:
        d = race_data[k]
        rv = race_div_map[k]
        sl = "train" if d["racedate"] < "2025/09/01" else "test"
        f4_top, qt_top, _ = f4_and_qt_top(d["p"], g1_q, g2_q, g3_q, g4_q, top_horses=9, max_f4=50, max_qt=120)
        f4_div1 = float(rv["f4_div"]) / 10.0
        qt_div1 = float(rv["qt_div"]) / 10.0
        wset = d["top4_set_idx"]
        word = d["top4_ord_idx"]

        for K in K_f4:
            sub = f4_top[:K]
            hit = any(comb == wset for _, comb in sub)
            ep = sum(pr for pr, _ in sub)
            ret = (f4_div1 / K) if hit else 0.0
            for bkt in (sl, "all"):
                bt_f4[bkt][K]["rets"].append(ret)
                bt_f4[bkt][K]["h"] += int(hit)
                bt_f4[bkt][K]["ep"] += ep

        for K in K_qt:
            sub = qt_top[:K]
            hit = any(comb == word for _, comb in sub)
            ep = sum(pr for pr, _ in sub)
            ret = (qt_div1 / K) if hit else 0.0
            for bkt in (sl, "all"):
                bt_qt[bkt][K]["rets"].append(ret)
                bt_qt[bkt][K]["h"] += int(hit)
                bt_qt[bkt][K]["ep"] += ep

        # Structured First 4 Boxes
        top_o = np.argsort(-d["p"])
        for nm, nh, K_b in [("Box 5 (5)", 5, 5), ("Box 6 (15)", 6, 15), ("Box 7 (35)", 7, 35)]:
            hs = set(top_o[:nh].tolist())
            hit = set(wset).issubset(hs)
            box_f4[nm].append((f4_div1 / K_b) if hit else 0.0)

        # Sample every 10th test race for First 4 Jackpot sweep (K=15)
        if sl == "test":
            f4_test_count += 1
            if f4_test_count % 10 == 0:
                sub15 = f4_top[:15]
                items = []
                for pr, _ in sub15:
                    pred_div10 = math.exp(f4_a + f4_b * math.log(1.0 / max(1e-12, pr)))
                    m_pub = 7.5 / max(1.0, pred_div10)
                    items.append((pr, m_pub))
                f4_sweep_samples.append(items)

    def summarize_bt_dict(bt_d, Ks):
        res = {}
        for sl in ("train", "test", "all"):
            arr_out = []
            for K in Ks:
                a = np.array(bt_d[sl][K]["rets"])
                n = len(a)
                roi = float(a.mean() - 1)
                se = float(a.std(ddof=1) / math.sqrt(n))
                arr_out.append({
                    "K": K, "n": n,
                    "hits": bt_d[sl][K]["h"],
                    "exp_hits": round(bt_d[sl][K]["ep"], 1),
                    "roi": round(roi, 4),
                    "se": round(se, 4),
                    "t_stat": round(roi / se, 2) if se > 0 else 0.0,
                })
            res[sl] = arr_out
        return res

    f4_bt_res = summarize_bt_dict(bt_f4, K_f4)
    qt_bt_res = summarize_bt_dict(bt_qt, K_qt)

    print("  First 4 Top-K (ALL, 25% takeout, J=$0):")
    for r in f4_bt_res["all"]:
        print(f"    F4 Top-{r['K']:2d}: hits={r['hits']:4d}/{r['exp_hits']:5.1f} | ROI={r['roi']*100:+6.1f}% ± {r['se']*100:4.1f}% (t={r['t_stat']:+.2f}) | Test={next(x['roi'] for x in f4_bt_res['test'] if x['K']==r['K'])*100:+6.1f}%")
    print("  First 4 Boxes (ALL):")
    box_f4_res = []
    for nm, vals in box_f4.items():
        a = np.array(vals)
        roi = float(a.mean() - 1)
        se = float(a.std(ddof=1) / math.sqrt(len(a)))
        box_f4_res.append({"name": nm, "roi": round(roi, 4), "se": round(se, 4)})
        print(f"    {nm:12s}: ROI={roi*100:+6.1f}% ± {se*100:4.1f}%")

    print("  Quartet Top-K (ALL, 25% takeout, J=$0):")
    for r in qt_bt_res["all"]:
        print(f"    QT Top-{r['K']:3d}: hits={r['hits']:3d}/{r['exp_hits']:5.1f} | ROI={r['roi']*100:+6.1f}% ± {r['se']*100:4.1f}% (t={r['t_stat']:+.2f}) | Test={next(x['roi'] for x in qt_bt_res['test'] if x['K']==r['K'])*100:+6.1f}%")

    # First 4 Jackpot Overlay Sweep (K=15, real HKJC jackpot sizes $0.5M - $2.0M!)
    # Print Q1-Q5 empirical residual check (predicted div vs actual div) for F4
    f4_top15_hits = next(x for x in f4_bt_res["all"] if x["K"] == 15)
    print(f"    [F4 Top-15 hit rate: {f4_top15_hits['hits']}/{f4_top15_hits['n']} = {f4_top15_hits['hits']/f4_top15_hits['n']*100:.1f}%, exp {f4_top15_hits['exp_hits']}]")
    print(f"\n  First 4 Jackpot Sweep (K=15, {len(f4_sweep_samples)} OOS races, exact Poisson Rule 3.7(b)):")
    f4_jackpot_sweep = []
    # Also note when HKJC puts $1M-$2M jackpot on a race, turnover surges from ~$2.5M-$3.5M to ~$4M-$6M
    for J_M in [0.0, 0.5, 1.0, 1.5, 2.0]:
        J = J_M * 1e6
        T = 2.8e6 + 1.1 * J  # baseline local race F4/QT pool ~ $2.8M, surges with jackpot
        row = {"jackpot_M": J_M, "turnover_M": round(T / 1e6, 2), "gross_payout_pct": round((0.75 * T + J) / T, 4)}
        for s_lbl, s in [("s1", 1.0), ("s10", 10.0), ("s50", 50.0), ("s100", 100.0)]:
            B = s * 15
            P = 0.75 * (T + B) + J
            evs = []
            for items in f4_sweep_samples:
                ev = sum(pr * P * expected_share_poisson(s, T * m_pub, 10.0) for pr, m_pub in items)
                evs.append(ev / B - 1.0)
            row[f"roi_{s_lbl}"] = round(float(np.mean(evs)), 4)
        f4_jackpot_sweep.append(row)
        print(f"    J=${J_M:3.1f}M T=${T/1e6:3.1f}M (gross={row['gross_payout_pct']*100:5.1f}%) | $1={row['roi_s1']*100:+6.1f}% $10={row['roi_s10']*100:+6.1f}% $50={row['roi_s50']*100:+6.1f}% $100={row['roi_s100']*100:+6.1f}%")

    # =====================================================================
    # 5. BONUS RE-CHECK: WIN (10% REBATE) & QUINELLA (12% REBATE) ON FULL SAMPLE
    # =====================================================================
    print(f"\n[4] Re-checking Win (10% rebate) & Quinella (12% rebate) on FULL ~1,900-race sample...")
    top2_by_race = {}
    for k, grp in runners[(runners["place"].isin([1, 2])) & (runners["win_odds"] > 1.0)].groupby(["racedate", "venue", "race_no"]):
        if len(grp) == 2 and not grp["is_dh"].any():
            top2_by_race[k] = tuple(sorted(grp["horse_no"].astype(int).tolist()))

    q_res = []
    for K in [1, 2, 5, 10]:
        r0_all, r12_all, r12_te, hits, exps = [], [], [], 0, 0.0
        for k, d in race_data.items():
            rv = race_div_map.get(k, {})
            qdiv = rv.get("quinella_div")
            wpair = top2_by_race.get(k)
            if pd.isna(qdiv) or wpair is None:
                continue
            p = d["p"]; hn = d["hn"]; n = d["n"]
            s2 = float(np.sum(p ** g2_t))
            pairs = []
            for i in range(n):
                for j in range(i + 1, n):
                    pr = p[i] * (p[j] ** g2_t) / (s2 - p[i] ** g2_t) + p[j] * (p[i] ** g2_t) / (s2 - p[j] ** g2_t)
                    pairs.append((pr, tuple(sorted((int(hn[i]), int(hn[j]))))))
            pairs.sort(reverse=True)
            chosen = pairs[:K]
            qd = float(qdiv) / 10.0
            hit = any(pr == wpair for _, pr in chosen)
            exps += sum(x for x, _ in chosen)
            hits += int(hit)
            r0 = (qd / K) if hit else 0.0
            r12 = ((qd + 0.12 * (K - 1)) / K) if hit else 0.12
            r0_all.append(r0); r12_all.append(r12)
            if k[0] >= "2025/09/01":
                r12_te.append(r12)
        a0, a12, ate = np.array(r0_all), np.array(r12_all), np.array(r12_te)
        se = float(a12.std(ddof=1) / math.sqrt(len(a12)))
        roi = float(a12.mean() - 1)
        rec = {
            "K": K, "n": int(len(a12)), "hits": hits, "exp_hits": round(exps, 1),
            "roi_noreb": round(float(a0.mean() - 1), 4),
            "roi_reb12": round(roi, 4), "se_reb12": round(se, 4),
            "t_stat": round(roi / se, 2),
            "test_reb12": round(float(ate.mean() - 1), 4),
        }
        q_res.append(rec)
        print(f"  Q Top-{K:2d} (n={rec['n']}): NoReb={rec['roi_noreb']*100:+6.1f}% | Reb12%={rec['roi_reb12']*100:+6.1f}% ± {rec['se_reb12']*100:4.1f}% (t={rec['t_stat']:+.2f}) | Test={rec['test_reb12']*100:+6.1f}%")

    # Full-sample Win Top-1 Favorite
    fav_r = runners[(runners["win_odds"] > 1.0)].sort_values(["racedate", "venue", "race_no", "win_odds"]).groupby(["racedate", "venue", "race_no"]).head(1)
    fav_win = ((fav_r["place"] == 1) & (~fav_r["is_dh"])).values
    fav_ret0 = np.where(fav_win, fav_r["win_odds"].values, 0.0)
    fav_ret10 = np.where(fav_win, fav_r["win_odds"].values, 0.10)
    win_fav_res = {
        "n": int(len(fav_r)),
        "win_rate": round(float(fav_win.mean()), 4),
        "roi_noreb": round(float(fav_ret0.mean() - 1), 4),
        "roi_reb10": round(float(fav_ret10.mean() - 1), 4),
        "se_reb10": round(float(fav_ret10.std(ddof=1) / math.sqrt(len(fav_ret10))), 4),
        "t_reb10": round(float((fav_ret10.mean() - 1) / (fav_ret10.std(ddof=1) / math.sqrt(len(fav_ret10)))), 2),
    }
    print(f"  Win Top-1 Fav (n={win_fav_res['n']}, win%={win_fav_res['win_rate']*100:.1f}%): NoReb={win_fav_res['roi_noreb']*100:+6.2f}% | Reb10%={win_fav_res['roi_reb10']*100:+6.2f}% ± {win_fav_res['se_reb10']*100:.2f}% (t={win_fav_res['t_reb10']:+.2f})")

    # =====================================================================
    # 6. SAVE SUMMARY JSON & GENERATE 4 CHARTS
    # =====================================================================
    summary = {
        "dataset": {
            "n_meetings": int(dt_df["racedate"].nunique()),
            "n_races_all": int(len(races)),
            "n_races_with_odds": int(len(race_data)),
            "n_runners_valid": int((runners["win_odds"] > 1.0).sum()),
            "n_dt_pools": int(len(dt_df)),
            "n_dt_clean_non_dh": int(len(dtc)),
            "n_f4_qt_clean": int(len(clean_f4_keys)),
            "date_min": str(races["racedate"].min()),
            "date_max": str(races["racedate"].max()),
        },
        "models": {
            "trio_disc_train": {"g1": round(g1_t, 4), "g2": round(g2_t, 4), "g3": round(g3_t, 4), "test_nll_naive": round(trio_nll_naive_te, 4), "test_nll_disc": round(trio_nll_disc_te, 4)},
            "qt_disc_train": {"g1": round(g1_q, 4), "g2": round(g2_q, 4), "g3": round(g3_q, 4), "g4": round(g4_q, 4), "train_nll_naive": round(qt_nll_naive_tr, 4), "train_nll_disc": round(qt_nll_disc_tr, 4), "test_nll_naive": round(qt_nll_naive_te, 4), "test_nll_disc": round(qt_nll_disc_te, 4)},
            "public_trio": {"d1": round(d1_t, 4), "d2": round(d2_t, 4), "d3": round(d3_t, 4), "bias": round(bias_t, 4)},
            "public_f4_loglin": {"a": round(f4_a, 4), "b": round(f4_b, 4), "test_r2": round(f4_r2, 4), "test_rmse": round(f4_rmse, 4)},
        },
        "double_trio": {
            "stats": dt_stats,
            "con_over_leg1_trio_median": round(med_con_ratio, 3),
            "con_over_leg1_trio_n": int(len(con_ratios)),
            "crowding_quintiles": dt_crowding,
            "crowding_factor_used": round(dt_crowd, 3),
            "backtest_train": dt_bt_train,
            "backtest_test": dt_bt_test,
            "backtest_all": dt_bt_all,
            "structured_all": dt_struct_all,
            "jackpot_sweep_k100": dt_jackpot_sweep,
        },
        "f4_quartet": {
            "stats": f4_stats,
            "f4_quintiles": f4_quintiles,
            "qt_quintiles": qt_quintiles,
            "f4_backtest": f4_bt_res,
            "f4_boxes_all": box_f4_res,
            "qt_backtest": qt_bt_res,
            "f4_jackpot_sweep_k15": f4_jackpot_sweep,
        },
        "full_sample_rebate_recheck": {
            "win_top1_fav": win_fav_res,
            "quinella_topk": q_res,
        },
    }
    (REP_DIR / "dt_f4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nSaved reports/dt_f4_summary.json")

    # ---- CHART 6: Double Trio Payouts & Rollover Rates ----
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    paid_vals = dt_df[~dt_df["is_rollover"] & dt_df["main_dividend"].notna()]["main_dividend"].astype(float).values
    log_bins = np.logspace(np.log10(max(100, paid_vals.min())), np.log10(paid_vals.max()), 26)
    axes[0].hist(paid_vals, bins=log_bins, color="#1e3a5f", edgecolor="white", alpha=0.9)
    from matplotlib.ticker import FixedLocator, FuncFormatter
    axes[0].set_xscale("log")
    axes[0].xaxis.set_major_locator(FixedLocator([1000, 5000, 10000, 50000, 100000, 500000, 1000000, 5000000]))
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x/1e6:.0f}M" if x >= 1e6 else f"${x/1e3:.0f}k"))
    axes[0].tick_params(axis="x", labelsize=8.5)
    med_v = float(np.median(paid_vals))
    axes[0].axvline(med_v, color="#a62b2b", ls="--", lw=1.8, label=f"Median: HK${med_v:,.0f}")
    axes[0].set_title(f"Double Trio Dividend Distribution (n={len(paid_vals)} paid)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("HK$10 Unit Main Dividend (HK$, log scale)")
    axes[0].set_ylabel("Number of DT Pools")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)

    # Rollover rate by venue + ordinal
    cats = ["All", "ST", "HV", "1st DT", "2nd DT", "3rd DT", "4th DT", "5th DT"]
    vals = [
        dt_stats["overall"]["rollover_rate"] * 100,
        dt_stats["by_venue"]["ST"]["rollover_rate"] * 100,
        dt_stats["by_venue"]["HV"]["rollover_rate"] * 100,
    ] + [dt_stats["by_ord"].get(i, {"rollover_rate": 0})["rollover_rate"] * 100 for i in (1, 2, 3, 4, 5)]
    colors_bar = ["#626873", "#0e5a36", "#9a7222"] + ["#1e3a5f"] * 5
    bars = axes[1].bar(cats, vals, color=colors_bar, alpha=0.9)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_title("Double Trio Unbacked Rollover Rate ('F' / 50% Consolation)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Rollover Rate (%)")
    axes[1].set_ylim(0, max(vals) * 1.28 + 2)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_dt_overview.png", dpi=150)
    plt.close(fig)

    # ---- CHART 7: Double Trio EV vs Jackpot & Crowding ----
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    js = [r["jackpot_M"] for r in dt_jackpot_sweep]
    axes[0].plot(js, [r["roi_nocrowd_s1"] * 100 for r in dt_jackpot_sweep], "--", color="#626873", lw=1.8, label="No extra crowding ($1)")
    axes[0].plot(js, [r["roi_s1"] * 100 for r in dt_jackpot_sweep], "o-", color="#0e5a36", lw=2.2, label=f"Crowding {dt_crowd:.2f}x · $1 Flexi")
    axes[0].plot(js, [r["roi_s10"] * 100 for r in dt_jackpot_sweep], "s-", color="#1e3a5f", lw=2.0, label=f"Crowding {dt_crowd:.2f}x · $10 Unit")
    axes[0].plot(js, [r["roi_s50"] * 100 for r in dt_jackpot_sweep], "^-", color="#a62b2b", lw=2.0, label=f"Crowding {dt_crowd:.2f}x · $50 Unit")
    axes[0].axhline(0, color="#333", lw=1.0, ls=":")
    axes[0].set_title("Double Trio Top-100 EV vs Jackpot (Rule 3.7b Poisson)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Injected / Rollover Jackpot J (HK$M; T = $2M + 0.5J)")
    axes[0].set_ylabel("Expected ROI (%)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    qlbls = ["Q1\nLong", "Q2", "Q3", "Q4\nModFav", "Q5\nChalk"]
    x = np.arange(5)
    w = 0.36
    axes[1].bar(x - w/2, [r["med_p_over_m"] for r in dt_crowding], w, color="#0e5a36", label="Trio Model Edge (P/m)")
    axes[1].bar(x + w/2, [r["mean_actual_over_fair"] for r in dt_crowding], w, color="#1e3a5f", label="Actual Mean D*P/10")
    axes[1].axhline(1.0, color="#a62b2b", ls="--", lw=1.3, label="Break-even (1.0x)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(qlbls)
    axes[1].set_title("Double Trio Crowding & Payout vs Fair Value", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Multiple vs Fair Value (x)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_dt_ev_dilution.png", dpi=150)
    plt.close(fig)

    # ---- CHART 8: First 4 & Quartet Implied EV Quintiles + Jackpot Sweep ----
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    x = np.arange(5)
    w = 0.27
    axes[0].bar(x - w, [r["med_ev_n"] * 100 for r in f4_quintiles], w, color="#9a7222", label="First 4 (Naive Harville)")
    axes[0].bar(x, [r["med_ev_d"] * 100 for r in f4_quintiles], w, color="#0e5a36", label="First 4 (Disc Harville)")
    axes[0].bar(x + w, [r["med_ev_d"] * 100 for r in qt_quintiles], w, color="#1e3a5f", label="Quartet (Disc Harville)")
    axes[0].axhline(0, color="#a62b2b", ls="--", lw=1.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(qlbls)
    axes[0].set_title(f"First 4 & Quartet Implied Median EV (n={len(f4df)}, J=$0)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Median Implied EV (%)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    fj = [r["jackpot_M"] for r in f4_jackpot_sweep]
    axes[1].plot(fj, [r["roi_s1"] * 100 for r in f4_jackpot_sweep], "o-", color="#0e5a36", lw=2.2, label="$1 Flexi (B=$15)")
    axes[1].plot(fj, [r["roi_s10"] * 100 for r in f4_jackpot_sweep], "s-", color="#1e3a5f", lw=2.0, label="$10 Unit (B=$150)")
    axes[1].plot(fj, [r["roi_s50"] * 100 for r in f4_jackpot_sweep], "^-", color="#9a7222", lw=2.0, label="$50/line (B=$750)")
    axes[1].plot(fj, [r["roi_s100"] * 100 for r in f4_jackpot_sweep], "d-", color="#a62b2b", lw=2.0, label="$100/line (B=$1,500)")
    axes[1].axhline(0, color="#333", lw=1.0, ls=":")
    axes[1].set_title("First 4 Top-15 EV vs Jackpot (T = $2.8M + 1.1J)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Race Jackpot Top-up J (HK$M)")
    axes[1].set_ylabel("Expected ROI (%)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_f4_qt_calibration.png", dpi=150)
    plt.close(fig)

    # ---- CHART 9: Cross-Pool Empirical Comparison (Full Sample!) ----
    fig, ax = plt.subplots(figsize=(10.8, 4.9))
    labels_cmp = [
        "Win Top-1\n(No Reb)",
        "Win Top-1\n(10% Reb)",
        "Q Top-10\n(No Reb)",
        "Q Top-10\n(12% Reb)",
        "Trio Top-10\n(No Reb)",
        "F4 Top-15\n(J=$0)",
        "QT Top-24\n(J=$0)",
        "DT Top-100\n(J=$0 mod)",
        "DT Top-100\n(J=$1M mod)",
        "F4 Top-15\n(J=$1M mod)",
    ]
    q10 = next(x for x in q_res if x["K"] == 10)
    f4_15 = next(x for x in f4_bt_res["all"] if x["K"] == 15)
    qt_24 = next(x for x in qt_bt_res["all"] if x["K"] == 24)
    dt_j0 = next(x for x in dt_jackpot_sweep if x["jackpot_M"] == 0.0)
    dt_j1 = next(x for x in dt_jackpot_sweep if x["jackpot_M"] == 1.0)
    f4_j1 = next(x for x in f4_jackpot_sweep if x["jackpot_M"] == 1.0)
    # Load single_trio_ev_summary.json Top-10 if available
    st_path = REP_DIR / "single_trio_ev_summary.json"
    trio10_roi = -0.109
    if st_path.exists():
        st_j = json.loads(st_path.read_text())
        for item in st_j["topk_results"]["disc_harville_train"]:
            if item["K"] == 10:
                trio10_roi = item["all"]["roi"]
    vals_cmp = [
        win_fav_res["roi_noreb"] * 100,
        win_fav_res["roi_reb10"] * 100,
        q10["roi_noreb"] * 100,
        q10["roi_reb12"] * 100,
        trio10_roi * 100,
        f4_15["roi"] * 100,
        qt_24["roi"] * 100,
        dt_j0["roi_s1"] * 100,
        dt_j1["roi_s1"] * 100,
        f4_j1["roi_s10"] * 100,
    ]
    bar_cols = ["#0e5a36" if v >= 0 else "#a62b2b" for v in vals_cmp]
    bars = ax.bar(labels_cmp, vals_cmp, color=bar_cols, alpha=0.88, width=0.66)
    ax.axhline(0, color="#222", lw=1.0)
    ax.axvline(6.5, color="#888", lw=0.9, ls="--", alpha=0.6)
    for b, v in zip(bars, vals_cmp):
        ax.text(b.get_x() + b.get_width() / 2, v + (1.0 if v >= 0 else -1.3), f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, fontweight="bold")
    ax.set_ylim(-27, 50)
    ax.set_title("HKJC Cross-Pool ROI: Realized (J=$0) vs Jackpot Model EV (Win Odds Only)", fontsize=11.8, fontweight="bold")
    ax.set_ylabel("ROI (%)")
    ax.tick_params(axis="x", labelsize=7.8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_pool_comparison.png", dpi=150)
    plt.close(fig)

    print(f"\nALL DONE in {time.time() - t0:.1f}s! Figures written to reports/figures/fig6..9_*.png")


if __name__ == "__main__":
    main()
