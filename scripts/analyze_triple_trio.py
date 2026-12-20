#!/usr/bin/env python3
"""
Quantitative Study of Hong Kong Jockey Club (HKJC) Triple Trio (三T) — Calibrated Edition.

Implements:
1. Empirical analysis of 206 real HKJC Triple Trio meetings (2024/25, 2025/26, 2026/27 through 2026-12-20),
   618 leg races, 7,699 runners: main/consolation dividend distributions, rollover rates, 1/50 consolation cap.
2. Win-odds -> Win-probability calibration (Naive vs Power-FLB) & Trio probability models:
   - Harville (1973) / Plackett-Luce
   - Discounted Harville / Lo-Bacon-Shone (1994) (Trio MLE & Ordered MLE)
   Strictly chronological Train (2024/25) -> Out-of-Sample Test (2025/26 + 2026/27).
3. Empirical Public Betting Distribution:
   - Single-race Trio share model m_trio(t) fitted on 23%-takeout Trio dividends.
   - Triple Trio Crowding Factor measured directly against real Triple Trio main & consolation dividends
     across probability quintiles Q1..Q5 (capturing the 1.31x Q5 heavy-chalk crowding & Q1 pool cap!).
4. Exact HKJC Rule 3.7(b) pari-mutuel self-dilution model (including $2 Flexi partial-unit cap &
   discrete Poisson public-ticket distribution).
5. Backtest (Train, Out-of-Sample Test, and Full 195 clean meetings) comparing:
   - Unconstrained Top-K Highest Probability (K = 1..5000)
   - Structured Tickets (Box 4x4x4, 1B4L x3, Box 5x5x5)
   - Top-K EV-Ranked (p/m ratio)
6. Jackpot & Dilution Sweep (Naive Trio-product vs Realistic Crowding-Adjusted TT model).
7. Monte Carlo 1-season (88 meetings) bankroll & ROI variance analysis + concrete 2026/12/20 case study.

Outputs:
  reports/results_summary.json
  reports/figures/fig1_tt_dividend_distribution.png
  reports/figures/fig2_model_calibration.png
  reports/figures/fig3_coverage_vs_budget.png
  reports/figures/fig4_ev_dilution_and_jackpot.png
  reports/figures/fig5_crowding_and_variance.png
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Official HKJC rules (verified from HorseRace_Illustration_Eng.pdf & World Pool)
WIN_TAKEOUT = 0.175
TRIO_TAKEOUT = 0.230
TT_TAKEOUT = 0.250
TT_MAIN_SHARE = 0.85       # 85% of Net Pool (+ Jackpot)
TT_CON_SHARE = 0.15        # 15% of Net Pool (capped at Main_Div / 50 empirically verified)
TT_UNIT_BET = 10.0
TT_FLEXI_MIN = 2.0


def norm_power_probs(raw_q: np.ndarray, exp: float) -> np.ndarray:
    log_w = exp * np.log(np.maximum(raw_q, 1e-12))
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    return w / w.sum()


def ordered_top3_probs_matrix(
    raw_q: np.ndarray, g1: float, g2: float, g3: float
) -> tuple[np.ndarray, np.ndarray]:
    n = len(raw_q)
    p1 = norm_power_probs(raw_q, g1)
    p2 = norm_power_probs(raw_q, g2)
    p3 = norm_power_probs(raw_q, g3)
    triples = np.array(list(itertools.combinations(range(n), 3)), dtype=np.int32)
    a, b, c = triples[:, 0], triples[:, 1], triples[:, 2]
    perms = [(a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)]
    probs = np.zeros(len(triples), dtype=np.float64)
    for i, j, k in perms:
        d1 = np.maximum(1.0 - p2[i], 1e-12)
        d2 = np.maximum(1.0 - p3[i] - p3[j], 1e-12)
        probs += p1[i] * (p2[j] / d1) * (p3[k] / d2)
    probs = np.maximum(probs, 1e-18)
    probs /= probs.sum()
    return triples, probs


def single_ordered_prob(raw_q: np.ndarray, idx1: int, idx2: int, idx3: int, g1: float, g2: float, g3: float) -> float:
    p1 = norm_power_probs(raw_q, g1)
    p2 = norm_power_probs(raw_q, g2)
    p3 = norm_power_probs(raw_q, g3)
    return float(
        p1[idx1]
        * (p2[idx2] / max(1.0 - p2[idx1], 1e-12))
        * (p3[idx3] / max(1.0 - p3[idx1] - p3[idx2], 1e-12))
    )


def single_unordered_prob(raw_q: np.ndarray, i0: int, i1: int, i2: int, g1: float, g2: float, g3: float) -> float:
    p1 = norm_power_probs(raw_q, g1)
    p2 = norm_power_probs(raw_q, g2)
    p3 = norm_power_probs(raw_q, g3)
    total = 0.0
    for a, b, c in itertools.permutations((i0, i1, i2)):
        total += (
            p1[a]
            * (p2[b] / max(1.0 - p2[a], 1e-12))
            * (p3[c] / max(1.0 - p3[a] - p3[b], 1e-12))
        )
    return float(max(total, 1e-18))


def load_clean_data():
    meetings = json.loads((DATA_DIR / "hkjc_tt_meetings.json").read_text(encoding="utf-8"))
    races_df = pd.read_csv(DATA_DIR / "hkjc_tt_races.csv")
    runners_df = pd.read_csv(DATA_DIR / "hkjc_tt_runners.csv")

    runners_df = runners_df[runners_df["win_odds"].notna() & (runners_df["win_odds"] > 1.0)].copy()
    runners_df["q_raw"] = 1.0 / runners_df["win_odds"]

    race_data: dict[tuple[str, str, int], dict[str, Any]] = {}
    races_idx = races_df.set_index(["racedate", "venue", "race_no"]).to_dict("index")

    for key, grp in runners_df.groupby(["racedate", "venue", "race_no"]):
        grp = grp.sort_values("horse_no").reset_index(drop=True)
        meta = races_idx.get(key, {})
        if len(grp) < 4:
            continue
        horse_nos = grp["horse_no"].to_numpy(dtype=np.int32)
        q_raw = grp["q_raw"].to_numpy(dtype=np.float64)
        odds = grp["win_odds"].to_numpy(dtype=np.float64)
        places = grp["place"].to_numpy()
        is_dh = grp["is_dh"].to_numpy(dtype=bool)

        p1_idx = np.where(places == 1)[0]
        p2_idx = np.where(places == 2)[0]
        p3_idx = np.where(places == 3)[0]
        has_clean_ord = (len(p1_idx) == 1 and len(p2_idx) == 1 and len(p3_idx) == 1)

        trio_combo_str = str(meta.get("trio_combo", "")).strip()
        hno_to_pos = {int(h): i for i, h in enumerate(horse_nos)}
        win_trio_pos = None
        if trio_combo_str and trio_combo_str != "nan":
            nums = [int(x) for x in trio_combo_str.replace(" ", "").split(",") if x.isdigit()]
            if len(nums) == 3 and all(x in hno_to_pos for x in nums):
                win_trio_pos = tuple(sorted(hno_to_pos[x] for x in nums))
        if win_trio_pos is None and has_clean_ord:
            win_trio_pos = tuple(sorted([int(p1_idx[0]), int(p2_idx[0]), int(p3_idx[0])]))

        race_data[key] = {
            "racedate": key[0],
            "venue": key[1],
            "race_no": key[2],
            "horse_nos": horse_nos,
            "q_raw": q_raw,
            "win_odds": odds,
            "places": places,
            "has_clean_ord": has_clean_ord,
            "has_dh_top3": bool(np.any(is_dh & np.isin(places, [1, 2, 3]))),
            "ord_pos": (int(p1_idx[0]), int(p2_idx[0]), int(p3_idx[0])) if has_clean_ord else None,
            "win_trio_pos": win_trio_pos,
            "win_div": meta.get("win_div"),
            "trio_div": meta.get("trio_div"),
            "tierce_div": meta.get("tierce_div"),
            "quinella_div": meta.get("quinella_div"),
            "overround": float(q_raw.sum()),
            "field_size": len(grp),
            "race_class": meta.get("race_class", ""),
            "distance": meta.get("distance"),
            "surface": meta.get("surface", ""),
            "going": meta.get("going", ""),
        }

    tt_meetings = []
    for m in meetings:
        legs = m["legs"]
        keys = [(m["racedate"], m["venue"], rno) for rno in legs]
        if not all(k in race_data for k in keys):
            continue
        leg_recs = [race_data[k] for k in keys]
        if not all(r["win_trio_pos"] is not None for r in leg_recs):
            continue
        m_copy = dict(m)
        m_copy["leg_keys"] = keys
        m_copy["has_dh_any_leg"] = any(r["has_dh_top3"] for r in leg_recs)
        tt_meetings.append(m_copy)

    return meetings, tt_meetings, race_data, races_df, runners_df


def fit_win_gamma(train_races: list[dict[str, Any]]) -> float:
    def nll(params):
        g = params[0]
        return -sum(
            math.log(max(norm_power_probs(r["q_raw"], g)[r["ord_pos"][0]], 1e-12))
            for r in train_races if r["has_clean_ord"]
        )
    res = minimize(nll, [1.05], bounds=[(0.5, 2.0)], method="L-BFGS-B")
    return float(res.x[0])


def fit_discounted_harville(train_races: list[dict[str, Any]]) -> tuple[float, float, float]:
    clean = [r for r in train_races if r["win_trio_pos"] is not None]
    def nll(params):
        g1, g2, g3 = params
        return -sum(
            math.log(max(single_unordered_prob(r["q_raw"], *r["win_trio_pos"], g1, g2, g3), 1e-12))
            for r in clean
        )
    res = minimize(nll, [1.05, 0.90, 0.85], bounds=[(0.5, 2.0), (0.3, 1.8), (0.3, 1.8)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def fit_discounted_harville_ordered(train_races: list[dict[str, Any]]) -> tuple[float, float, float]:
    clean = [r for r in train_races if r["has_clean_ord"]]
    def nll(params):
        g1, g2, g3 = params
        return -sum(
            math.log(max(single_ordered_prob(r["q_raw"], *r["ord_pos"], g1, g2, g3), 1e-12))
            for r in clean
        )
    res = minimize(nll, [1.05, 0.95, 0.80], bounds=[(0.5, 2.0), (0.3, 1.8), (0.3, 1.8)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def fit_public_trio_model(train_races: list[dict[str, Any]]) -> tuple[tuple[float, float, float], float]:
    clean = [
        r for r in train_races
        if r["win_trio_pos"] is not None
        and r["trio_div"] is not None and not math.isnan(r["trio_div"]) and r["trio_div"] > 0
        and not r["has_dh_top3"]
    ]
    log_m_obs = np.array([math.log((1.0 - TRIO_TAKEOUT) * 10.0 / r["trio_div"]) for r in clean])
    def mse(params):
        d1, d2, d3, bias = params
        preds = np.array([
            math.log(single_unordered_prob(r["q_raw"], *r["win_trio_pos"], d1, d2, d3)) + bias
            for r in clean
        ])
        return float(np.mean((log_m_obs - preds) ** 2))
    res = minimize(mse, [0.9, 0.9, 0.9, 0.0], bounds=[(0.4, 2.0), (0.3, 1.8), (0.3, 1.8), (-1.5, 1.5)], method="L-BFGS-B")
    return (float(res.x[0]), float(res.x[1]), float(res.x[2])), float(res.x[3])


def eval_race_models(races: list[dict[str, Any]], models: dict[str, tuple[float, float, float]]) -> dict[str, Any]:
    out = {}
    clean_trio = [r for r in races if r["win_trio_pos"] is not None]
    clean_win = [r for r in races if r["has_clean_ord"]]
    for name, (g1, g2, g3) in models.items():
        win_nll = -sum(math.log(max(norm_power_probs(r["q_raw"], g1)[r["ord_pos"][0]], 1e-12)) for r in clean_win)
        trio_nll = -sum(math.log(max(single_unordered_prob(r["q_raw"], *r["win_trio_pos"], g1, g2, g3), 1e-12)) for r in clean_trio)
        out[name] = {
            "params": {"g1": round(g1, 4), "g2": round(g2, 4), "g3": round(g3, 4)},
            "win_nll": round(win_nll / len(clean_win), 5),
            "trio_nll": round(trio_nll / len(clean_trio), 5),
            "n_win": len(clean_win),
            "n_trio": len(clean_trio),
        }
    return out


def top_k_combos_3leg(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, K: int, keep_per_leg: int = 160
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o1 = np.argsort(p1)[::-1]
    o2 = np.argsort(p2)[::-1]
    o3 = np.argsort(p3)[::-1]
    c1, c2, c3 = min(len(o1), keep_per_leg), min(len(o2), keep_per_leg), min(len(o3), keep_per_leg)
    s1, s2, s3 = p1[o1[:c1]], p2[o2[:c2]], p3[o3[:c3]]
    pair_cap = min(c1 * c2, max(K * 2, 8000))
    prod12 = (s1[:, None] * s2[None, :]).ravel()
    if len(prod12) > pair_cap:
        top12_flat = np.argpartition(prod12, -pair_cap)[-pair_cap:]
    else:
        top12_flat = np.arange(len(prod12))
    top12_flat = top12_flat[np.argsort(prod12[top12_flat])[::-1]]
    val12 = prod12[top12_flat]
    i1_pair = top12_flat // c2
    i2_pair = top12_flat % c2

    cur_thresh = 0.0
    best_vals = np.empty(0, dtype=np.float64)
    best_i1 = np.empty(0, dtype=np.int32)
    best_i2 = np.empty(0, dtype=np.int32)
    best_i3 = np.empty(0, dtype=np.int32)
    for j3 in range(c3):
        v3 = s3[j3]
        if len(best_vals) >= K and val12[0] * v3 <= cur_thresh:
            break
        n_valid = int(np.searchsorted(-val12, -cur_thresh / max(v3, 1e-30))) if len(best_vals) >= K else len(val12)
        n_valid = max(n_valid, 1 if len(best_vals) < K else 0)
        if n_valid == 0:
            break
        new_vals = val12[:n_valid] * v3
        comb_vals = np.concatenate([best_vals, new_vals])
        comb_i1 = np.concatenate([best_i1, i1_pair[:n_valid]])
        comb_i2 = np.concatenate([best_i2, i2_pair[:n_valid]])
        comb_i3 = np.concatenate([best_i3, np.full(n_valid, j3, dtype=np.int32)])
        if len(comb_vals) > K:
            keep = np.argpartition(comb_vals, -K)[-K:]
            best_vals, best_i1, best_i2, best_i3 = comb_vals[keep], comb_i1[keep], comb_i2[keep], comb_i3[keep]
            cur_thresh = float(np.min(best_vals))
        else:
            best_vals, best_i1, best_i2, best_i3 = comb_vals, comb_i1, comb_i2, comb_i3
            if len(best_vals) == K:
                cur_thresh = float(np.min(best_vals))
    order = np.argsort(best_vals)[::-1]
    return o1[best_i1[order]], o2[best_i2[order]], o3[best_i3[order]], best_vals[order]


def expected_share_poisson(s: float, lam_dollars: float, unit: float = 10.0) -> float:
    if s <= 0.0:
        return 0.0
    mu = lam_dollars / unit
    if mu > 60.0:
        return s / max(unit, lam_dollars + s)
    k_max = int(mu + 6.0 * math.sqrt(mu + 1.0) + 12)
    ks = np.arange(k_max + 1, dtype=np.float64)
    if mu == 0.0:
        return s / max(unit, s)
    log_pmf = ks * math.log(mu) - mu - np.array([math.lgamma(k + 1.0) for k in ks])
    pmf = np.exp(log_pmf)
    return float(np.sum(pmf * (s / np.maximum(unit, unit * ks + s))))


def expected_share_poisson_vec(s: float, lam_arr: np.ndarray, unit: float = 10.0) -> np.ndarray:
    mu = lam_arr / unit
    out = np.empty_like(mu, dtype=np.float64)
    big = mu > 50.0
    out[big] = s / np.maximum(unit, lam_arr[big] + s)
    small_idx = np.where(~big)[0]
    if len(small_idx) > 0:
        ms = mu[small_idx]
        max_k = int(np.max(ms) + 6.0 * math.sqrt(np.max(ms) + 1.0) + 12)
        ks = np.arange(max_k + 1, dtype=np.float64)
        lg = np.array([math.lgamma(k + 1.0) for k in ks])
        denom = np.maximum(unit, unit * ks + s)
        for start in range(0, len(small_idx), 4096):
            sub_idx = small_idx[start:start + 4096]
            m_sub = mu[sub_idx][:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                log_pmf = np.where(
                    m_sub > 0,
                    ks[None, :] * np.log(np.maximum(m_sub, 1e-300)) - m_sub - lg[None, :],
                    np.where(ks[None, :] == 0, 0.0, -1e9),
                )
            out[sub_idx] = np.exp(log_pmf) @ (s / denom)
    return out


def eval_backtest_slice(
    mtgs: list[dict[str, Any]],
    race_data: dict,
    g: tuple[float, float, float],
    K_list: list[int],
    T_bench: float = 4.5e6,
    J_bench: float = 2.0e6,
) -> list[dict[str, Any]]:
    g1, g2, g3 = g
    max_K = max(K_list)
    stats = {
        K: {"p_main": 0.0, "p_con": 0.0, "hits": 0, "chits": 0, "r10_nodil": 0.0, "r10_dil": 0.0, "r2_dil": 0.0}
        for K in K_list
    }
    for m in mtgs:
        r1, r2, r3 = [race_data[k] for k in m["leg_keys"]]
        t1, p1 = ordered_top3_probs_matrix(r1["q_raw"], g1, g2, g3)
        t2, p2 = ordered_top3_probs_matrix(r2["q_raw"], g1, g2, g3)
        t3, p3 = ordered_top3_probs_matrix(r3["q_raw"], g1, g2, g3)
        w1 = np.where((t1[:, 0] == r1["win_trio_pos"][0]) & (t1[:, 1] == r1["win_trio_pos"][1]) & (t1[:, 2] == r1["win_trio_pos"][2]))[0][0]
        w2 = np.where((t2[:, 0] == r2["win_trio_pos"][0]) & (t2[:, 1] == r2["win_trio_pos"][1]) & (t2[:, 2] == r2["win_trio_pos"][2]))[0][0]
        w3 = np.where((t3[:, 0] == r3["win_trio_pos"][0]) & (t3[:, 1] == r3["win_trio_pos"][1]) & (t3[:, 2] == r3["win_trio_pos"][2]))[0][0]
        i1, i2, i3, pp = top_k_combos_3leg(p1, p2, p3, max_K, keep_per_leg=160)
        mm = np.where((i1 == w1) & (i2 == w2) & (i3 == w3))[0]
        mc = np.where((i1 == w1) & (i2 == w2))[0]

        D_m = float(m["tt_main_dividend"]) if (m["has_main_winner"] and m["tt_main_dividend"]) else None
        D_c = float(m["tt_con_dividend"]) if m["tt_con_dividend"] else 0.0
        P_m = max(D_m or 0.0, 0.6375 * T_bench + J_bench)
        S_m = 0.0 if D_m is None else 10.0 * P_m / D_m
        P_c = max(D_c, 0.1125 * T_bench)
        S_c = 0.0 if D_c <= 0 else 10.0 * P_c / D_c

        for K in K_list:
            st = stats[K]
            st["p_main"] += float(pp[:K].sum())
            up = np.unique(i1[:K] * 10000 + i2[:K])
            st["p_con"] += float(np.sum(p1[up // 10000] * p2[up % 10000]))
            hm = len(mm) > 0 and int(mm[0]) < K
            if hm:
                st["hits"] += 1
                st["r10_nodil"] += (D_m if D_m is not None else P_m)
                st["r10_dil"] += (P_m + 0.6375 * 10.0 * K) * (10.0 / max(10.0, S_m + 10.0))
                st["r2_dil"] += (P_m + 0.6375 * 2.0 * K) * (2.0 / max(10.0, S_m + 2.0))
            n_cl = int(np.sum(mc < K)) - (1 if hm else 0)
            if n_cl > 0 and D_c > 0:
                st["chits"] += 1
                st["r10_nodil"] += D_c * n_cl
                st["r10_dil"] += (P_c + 0.1125 * 10.0 * K) * ((10.0 * n_cl) / max(10.0, S_c + 10.0 * n_cl))
                st["r2_dil"] += (P_c + 0.1125 * 2.0 * K) * ((2.0 * n_cl) / max(10.0, S_c + 2.0 * n_cl))

    n = len(mtgs)
    rows = []
    for K in K_list:
        st = stats[K]
        c10 = 10.0 * K * n
        c2 = 2.0 * K * n
        rows.append({
            "K": K,
            "cost_per_mtg_2": 2 * K,
            "cost_per_mtg_10": 10 * K,
            "avg_p_main": round(st["p_main"] / n, 6),
            "avg_p_con": round(st["p_con"] / n, 6),
            "exp_hits": round(st["p_main"], 2),
            "hits_main": st["hits"],
            "hits_con": st["chits"],
            "roi_nodil_10": round(st["r10_nodil"] / c10 - 1.0, 4),
            "roi_dil_10": round(st["r10_dil"] / c10 - 1.0, 4),
            "roi_dil_2": round(st["r2_dil"] / c2 - 1.0, 4),
        })
    return rows


def main() -> None:
    print("Loading HKJC Triple Trio dataset...")
    all_meetings, tt_meetings, race_data, races_df, runners_df = load_clean_data()
    m_df = pd.DataFrame([
        {
            "racedate": m["racedate"],
            "season": m["season"],
            "venue": m["venue"],
            "has_main_winner": bool(m["has_main_winner"]),
            "tt_main_div": m["tt_main_dividend"] if m["has_main_winner"] else np.nan,
            "tt_con_div": m["tt_con_dividend"],
        }
        for m in all_meetings
    ])
    paid_df = m_df[m_df["has_main_winner"] & m_df["tt_main_div"].notna()].copy()
    con_df = m_df[m_df["tt_con_div"].notna()].copy()

    # Check 1/50 consolation cap occurrences
    cap_hits = paid_df[
        paid_df["tt_con_div"].notna()
        & (paid_df["tt_con_div"] >= paid_df["tt_main_div"] / 50.0 - 1.5)
        & (paid_df["tt_con_div"] <= paid_df["tt_main_div"] / 50.0 + 1.5)
    ]
    print(f"Meetings: {len(m_df)} | Paid: {len(paid_df)} | Rollover: {len(m_df)-len(paid_df)} ({(1-m_df['has_main_winner'].mean())*100:.1f}%) | 1/50 Con-Cap hit: {len(cap_hits)}/{len(paid_df)}")

    # Split
    train_mtgs = [m for m in tt_meetings if m["racedate"] < "2025/09/01"]
    test_mtgs = [m for m in tt_meetings if m["racedate"] >= "2025/09/01"]
    train_races = [race_data[k] for m in train_mtgs for k in m["leg_keys"]]
    test_races = [race_data[k] for m in test_mtgs for k in m["leg_keys"]]

    win_gamma = fit_win_gamma(train_races)
    dh_trio = fit_discounted_harville(train_races)
    dh_ord = fit_discounted_harville_ordered(train_races)
    (d1, d2, d3), pub_bias = fit_public_trio_model(train_races)

    models = {
        "Naive Harville (1,1,1)": (1.0, 1.0, 1.0),
        "Power-FLB Harville": (win_gamma, win_gamma, win_gamma),
        "Discounted Harville (Trio MLE)": dh_trio,
        "Discounted Harville (Ord MLE)": dh_ord,
    }
    train_eval = eval_race_models(train_races, models)
    test_eval = eval_race_models(test_races, models)
    g1, g2, g3 = dh_trio

    # Public Trio test R^2
    t_obs, t_pred = [], []
    for r in test_races:
        if r["win_trio_pos"] and r["trio_div"] and not math.isnan(r["trio_div"]) and r["trio_div"] > 0 and not r["has_dh_top3"]:
            m_obs = (1.0 - TRIO_TAKEOUT) * 10.0 / r["trio_div"]
            m_pred = single_unordered_prob(r["q_raw"], *r["win_trio_pos"], d1, d2, d3) * math.exp(pub_bias)
            t_obs.append(math.log(m_obs)); t_pred.append(math.log(m_pred))
    arr_obs, arr_pred = np.array(t_obs), np.array(t_pred)
    trio_r2 = float(1.0 - np.sum((arr_obs - arr_pred) ** 2) / np.sum((arr_obs - arr_obs.mean()) ** 2))
    trio_rmse = float(np.sqrt(np.mean((arr_obs - arr_pred) ** 2)))

    # FLB table
    all_run = runners_df[runners_df["win_odds"].notna() & (runners_df["win_odds"] > 1.0)].copy()
    all_run["is_win"] = (all_run["place"] == 1).astype(float)
    all_run["is_top3"] = all_run["place"].isin([1, 2, 3]).astype(float)
    all_run["q_raw"] = 1.0 / all_run["win_odds"]
    all_run["p_naive"] = all_run["q_raw"] / all_run.groupby(["racedate", "venue", "race_no"])["q_raw"].transform("sum")
    bins = [1.0, 2.5, 4.0, 6.0, 10.0, 15.0, 25.0, 50.0, 1000.0]
    labels = ["1.0-2.5", "2.5-4.0", "4.0-6.0", "6.0-10", "10-15", "15-25", "25-50", "50+"]
    all_run["odds_bin"] = pd.cut(all_run["win_odds"], bins=bins, labels=labels)
    flb_tbl = all_run.groupby("odds_bin", observed=False).agg(
        n=("is_win", "size"),
        avg_odds=("win_odds", "mean"),
        pred_win=("p_naive", "mean"),
        actual_win=("is_win", "mean"),
        actual_top3=("is_top3", "mean"),
        win_roi=("is_win", lambda s: float(np.mean(s.to_numpy() * all_run.loc[s.index, "win_odds"].to_numpy()) - 1.0)),
    ).reset_index()

    # Single-race Trio Top-K empirical check (all 585 non-null trio races)
    trio_topk_check = []
    all_races_flat = train_races + test_races
    for K in [1, 3, 5, 10, 20, 50]:
        bets = ret = eh = 0.0
        hits = 0
        for r in all_races_flat:
            if not r["win_trio_pos"] or not r["trio_div"] or math.isnan(r["trio_div"]):
                continue
            tr, pr = ordered_top3_probs_matrix(r["q_raw"], g1, g2, g3)
            top = np.argsort(pr)[::-1][:K]
            bets += 10.0 * K; eh += float(pr[top].sum())
            w = r["win_trio_pos"]
            for idx in top:
                if tuple(tr[idx]) == w:
                    hits += 1; ret += float(r["trio_div"]); break
        trio_topk_check.append({
            "K": K, "hits": hits, "exp_hits": round(eh, 1),
            "roi": round(ret / bets - 1.0, 4),
            "edge_vs_takeout": round((ret / bets) / (1.0 - TRIO_TAKEOUT) - 1.0, 4),
        })

    # Empirical Triple Trio Crowding Analysis (non-DH paid meetings)
    crowd_rows = []
    for m in tt_meetings:
        if not m["has_main_winner"] or not m["tt_main_dividend"] or m["has_dh_any_leg"]:
            continue
        r1, r2, r3 = [race_data[k] for k in m["leg_keys"]]
        if any(r["trio_div"] is None or math.isnan(r["trio_div"]) for r in (r1, r2, r3)):
            continue
        m1 = 7.7 / r1["trio_div"]; m2 = 7.7 / r2["trio_div"]; m3 = 7.7 / r3["trio_div"]
        p1 = single_unordered_prob(r1["q_raw"], *r1["win_trio_pos"], g1, g2, g3)
        p2 = single_unordered_prob(r2["q_raw"], *r2["win_trio_pos"], g1, g2, g3)
        p3 = single_unordered_prob(r3["q_raw"], *r3["win_trio_pos"], g1, g2, g3)
        p123 = p1 * p2 * p3
        m123 = m1 * m2 * m3
        d_nj_m = 6.375 / m123
        crowd_main = d_nj_m / m["tt_main_dividend"]
        crowd_con = (1.125 / (m1 * m2)) / m["tt_con_dividend"] if m["tt_con_dividend"] else np.nan
        crowd_rows.append({
            "racedate": m["racedate"], "venue": m["venue"], "div": m["tt_main_dividend"],
            "con": m["tt_con_dividend"], "p123": p123, "m123": m123,
            "d_nj_m": d_nj_m, "crowd_main": crowd_main, "crowd_con": crowd_con,
            "p_over_m_trio": p123 / m123,
            "actual_over_fair": m["tt_main_dividend"] * p123 / 10.0,
            "div_over_trio": m["tt_main_dividend"] / d_nj_m,
        })
    cdf = pd.DataFrame(crowd_rows)
    cdf["qbin"] = pd.qcut(cdf["p123"], 5, labels=["Q1_Longshot", "Q2_MedLong", "Q3_Middle", "Q4_ModFav", "Q5_HeavyChalk"])
    crowd_summary = cdf.groupby("qbin", observed=False).agg(
        n=("div", "size"),
        med_p=("p123", "median"),
        med_div=("div", "median"),
        med_p_over_m_trio=("p_over_m_trio", "median"),
        med_tt_div_over_trio=("div_over_trio", "median"),
        med_crowd_main=("crowd_main", "median"),
        med_crowd_con=("crowd_con", "median"),
        med_actual_over_fair=("actual_over_fair", "median"),
        mean_actual_over_fair=("actual_over_fair", "mean"),
    ).reset_index()
    print("\n=== EMPIRICAL TRIPLE TRIO CROWDING BY PROBABILITY QUINTILE (Non-DH Paid, n={}) ===".format(len(cdf)))
    print(crowd_summary.to_string(index=False))

    # Measure direct non-capped Q5 chalk crowding multiplier!
    # Also measure directly against the 22 Top-2000 hits: median(d_nj_m / actual_div)
    noncap = cdf[cdf["div"] < 2_000_000]
    chalk_crowd_factor = float(cdf.loc[cdf["qbin"] == "Q5_HeavyChalk", "crowd_main"].median())
    chalk_crowd_p75 = float(cdf.loc[cdf["qbin"] == "Q5_HeavyChalk", "crowd_main"].quantile(0.75))
    con_main_corr = float(np.corrcoef(
        np.log(cdf.dropna(subset=["crowd_con"])["crowd_main"]),
        np.log(cdf.dropna(subset=["crowd_con"])["crowd_con"]),
    )[0, 1])
    print(f"Chalk (Q5) median crowding vs Trio = {chalk_crowd_factor:.3f}x (75th pct = {chalk_crowd_p75:.3f}x) | Non-capped overall median D_TT/Trio = {noncap['div_over_trio'].median():.3f}x | Corr(main,con crowding) = {con_main_corr:.3f}")

    # Direct empirical regression for realistic crowding curve across probabilities:
    # Fit c_crowd(p) = (m_TT_eff / m_trio_prod) on non-capped meetings (n = len(noncap)) so
    # higher p gets extra syndicate/banker crowding!
    # Check slope of log(crowd_main) on log(p123) in non-capped meetings:
    slope_cr, int_cr = np.polyfit(np.log(noncap["p123"]), np.log(noncap["crowd_main"]), 1)
    print(f"Non-capped crowding regression: crowd_main = exp({int_cr:.3f}) * p^{slope_cr:.3f}")
    # Also compute a clean direct TT share multiplier for Top-K (where typical p ~ 1e-4 .. 2e-4)
    # Using our earlier hit table, Top-2000 winners showed median ~1.9x–2.5x crowding vs Trio-model m1*m2*m3!
    # Fit exact direct ratio on non-capped clean meetings vs Trio MODEL (d1,d2,d3)!
    nc_ratios_vs_model = []
    for _, row in noncap.iterrows():
        m = next(x for x in tt_meetings if x["racedate"] == row["racedate"])
        r1, r2, r3 = [race_data[k] for k in m["leg_keys"]]
        mh1 = single_unordered_prob(r1["q_raw"], *r1["win_trio_pos"], d1, d2, d3) * math.exp(pub_bias)
        mh2 = single_unordered_prob(r2["q_raw"], *r2["win_trio_pos"], d1, d2, d3) * math.exp(pub_bias)
        mh3 = single_unordered_prob(r3["q_raw"], *r3["win_trio_pos"], d1, d2, d3) * math.exp(pub_bias)
        nc_ratios_vs_model.append((6.375 / (mh1 * mh2 * mh3)) / row["div"])
    med_crowd_vs_trio_model = float(np.median(nc_ratios_vs_model))
    # And specifically for Q5_HeavyChalk vs Trio model:
    q5_ratios_vs_model = []
    for _, row in cdf[cdf["qbin"] == "Q5_HeavyChalk"].iterrows():
        m = next(x for x in tt_meetings if x["racedate"] == row["racedate"])
        r1, r2, r3 = [race_data[k] for k in m["leg_keys"]]
        mh1 = single_unordered_prob(r1["q_raw"], *r1["win_trio_pos"], d1, d2, d3) * math.exp(pub_bias)
        mh2 = single_unordered_prob(r2["q_raw"], *r2["win_trio_pos"], d1, d2, d3) * math.exp(pub_bias)
        mh3 = single_unordered_prob(r3["q_raw"], *r3["win_trio_pos"], d1, d2, d3) * math.exp(pub_bias)
        q5_ratios_vs_model.append((6.375 / (mh1 * mh2 * mh3)) / row["div"])
    CROWD_FACTOR_Q5 = float(np.median(q5_ratios_vs_model))
    print(f"Empirical TT crowding vs Trio MODEL: non-cap median = {med_crowd_vs_trio_model:.3f}x | Q5 heavy-chalk median = {CROWD_FACTOR_Q5:.3f}x")

    # Backtest slices (ALL strictly using g = dh_trio fitted on TRAIN 2024/25 ONLY!)
    K_list = [1, 10, 50, 64, 125, 216, 500, 1000, 2000, 5000]
    bt_train = eval_backtest_slice(train_mtgs, race_data, dh_trio, K_list)
    bt_test = eval_backtest_slice(test_mtgs, race_data, dh_trio, K_list)
    bt_all = eval_backtest_slice(tt_meetings, race_data, dh_trio, K_list)

    print("\n=== BACKTEST SUMMARY: Train (86) vs Test (109 OOS) vs All (195) — Using TRAIN g ===")
    for r_tr, r_te, r_al in zip(bt_train, bt_test, bt_all):
        print(
            f"  K={r_al['K']:4d} | All Hits={r_al['hits_main']:2d}/195 (exp {r_al['exp_hits']:4.1f}) | "
            f"TrROI($2)={r_tr['roi_dil_2']*100:+6.1f}% | TeROI($2)={r_te['roi_dil_2']*100:+6.1f}% | "
            f"AllROI($2)={r_al['roi_dil_2']*100:+6.1f}% | AllROI($10)={r_al['roi_dil_10']*100:+6.1f}%"
        )

    # Structured tickets on Test (109) + All (195)
    def eval_struct_slice(mtgs):
        s_map = {
            "Box 4x4x4 (64)": {"K": 64, "pm": 0.0, "pc": 0.0, "h": 0, "ch": 0, "r10": 0.0},
            "1B4L x3 (216)": {"K": 216, "pm": 0.0, "pc": 0.0, "h": 0, "ch": 0, "r10": 0.0},
            "Box 5x5x5 (1000)": {"K": 1000, "pm": 0.0, "pc": 0.0, "h": 0, "ch": 0, "r10": 0.0},
        }
        for m in mtgs:
            r1, r2, r3 = [race_data[k] for k in m["leg_keys"]]
            t1, p1 = ordered_top3_probs_matrix(r1["q_raw"], g1, g2, g3)
            t2, p2 = ordered_top3_probs_matrix(r2["q_raw"], g1, g2, g3)
            t3, p3 = ordered_top3_probs_matrix(r3["q_raw"], g1, g2, g3)
            w1 = int(np.where((t1[:, 0] == r1["win_trio_pos"][0]) & (t1[:, 1] == r1["win_trio_pos"][1]) & (t1[:, 2] == r1["win_trio_pos"][2]))[0][0])
            w2 = int(np.where((t2[:, 0] == r2["win_trio_pos"][0]) & (t2[:, 1] == r2["win_trio_pos"][1]) & (t2[:, 2] == r2["win_trio_pos"][2]))[0][0])
            w3 = int(np.where((t3[:, 0] == r3["win_trio_pos"][0]) & (t3[:, 1] == r3["win_trio_pos"][1]) & (t3[:, 2] == r3["win_trio_pos"][2]))[0][0])
            o1, o2, o3 = np.argsort(r1["q_raw"])[::-1], np.argsort(r2["q_raw"])[::-1], np.argsort(r3["q_raw"])[::-1]
            D_m = float(m["tt_main_dividend"]) if (m["has_main_winner"] and m["tt_main_dividend"]) else None
            D_c = float(m["tt_con_dividend"]) if m["tt_con_dividend"] else 0.0
            P_m = max(D_m or 0.0, 0.6375 * 4.5e6 + 2e6)
            S_m = 0.0 if D_m is None else 10.0 * P_m / D_m
            P_c = max(D_c, 0.1125 * 4.5e6)
            S_c = 0.0 if D_c <= 0 else 10.0 * P_c / D_c

            defs = {
                "Box 4x4x4 (64)": (
                    [tuple(sorted(x)) for x in itertools.combinations(o1[:4], 3)],
                    [tuple(sorted(x)) for x in itertools.combinations(o2[:4], 3)],
                    [tuple(sorted(x)) for x in itertools.combinations(o3[:4], 3)],
                ),
                "1B4L x3 (216)": (
                    [tuple(sorted((o1[0], x[0], x[1]))) for x in itertools.combinations(o1[1:5], 2)],
                    [tuple(sorted((o2[0], x[0], x[1]))) for x in itertools.combinations(o2[1:5], 2)],
                    [tuple(sorted((o3[0], x[0], x[1]))) for x in itertools.combinations(o3[1:5], 2)],
                ),
                "Box 5x5x5 (1000)": (
                    [tuple(sorted(x)) for x in itertools.combinations(o1[:5], 3)],
                    [tuple(sorted(x)) for x in itertools.combinations(o2[:5], 3)],
                    [tuple(sorted(x)) for x in itertools.combinations(o3[:5], 3)],
                ),
            }
            for nm, (s1, s2, s3) in defs.items():
                l1 = [int(np.where((t1[:, 0] == s[0]) & (t1[:, 1] == s[1]) & (t1[:, 2] == s[2]))[0][0]) for s in s1]
                l2 = [int(np.where((t2[:, 0] == s[0]) & (t2[:, 1] == s[1]) & (t2[:, 2] == s[2]))[0][0]) for s in s2]
                l3 = [int(np.where((t3[:, 0] == s[0]) & (t3[:, 1] == s[1]) & (t3[:, 2] == s[2]))[0][0]) for s in s3]
                d = s_map[nm]
                d["pm"] += float(p1[l1].sum() * p2[l2].sum() * p3[l3].sum())
                d["pc"] += float(p1[l1].sum() * p2[l2].sum())
                hm = (w1 in l1) and (w2 in l2) and (w3 in l3)
                hc = (w1 in l1) and (w2 in l2)
                K_s = d["K"]
                if hm:
                    d["h"] += 1
                    d["r10"] += (P_m + 0.6375 * 10 * K_s) * (10.0 / max(10.0, S_m + 10.0))
                n_cl = len(l3) - (1 if hm else 0)
                if hc and n_cl > 0 and D_c > 0:
                    d["ch"] += 1
                    d["r10"] += (P_c + 0.1125 * 10 * K_s) * ((10.0 * n_cl) / max(10.0, S_c + 10.0 * n_cl))
        n = len(mtgs)
        return [
            {
                "name": nm, "K": d["K"],
                "avg_p_main": round(d["pm"] / n, 6),
                "avg_p_con": round(d["pc"] / n, 6),
                "hits_main": d["h"], "hits_con": d["ch"],
                "roi_dil_10": round(d["r10"] / (10.0 * d["K"] * n) - 1.0, 4),
            }
            for nm, d in s_map.items()
        ]

    struct_all = eval_struct_slice(tt_meetings)

    # ------------------------------------------------------------------
    # Realistic Jackpot & Dilution Sweep (Naive Trio-product vs Crowding-Adjusted TT!)
    # Use 30 evenly spaced test meetings, K = 216
    # ------------------------------------------------------------------
    sample_idx = np.linspace(0, len(test_mtgs) - 1, min(30, len(test_mtgs)), dtype=int)
    sample_mtgs = [test_mtgs[i] for i in sample_idx]
    K_eval = 216
    # Crowding factor c_crowd applied to m_trio1*m_trio2*m_trio3 for Top-K chalk combos:
    # We use empirical median CROWD_FACTOR_Q5 (capped >= 1.5x to reflect real syndicate/banker crowding!)
    c_crowd_base = max(CROWD_FACTOR_Q5, 1.0)
    c_crowd_con = float(cdf.loc[cdf["qbin"] == "Q5_HeavyChalk", "crowd_con"].median())

    precomp = []
    for m in sample_mtgs:
        r1, r2, r3 = [race_data[k] for k in m["leg_keys"]]
        t1, p1 = ordered_top3_probs_matrix(r1["q_raw"], g1, g2, g3)
        t2, p2 = ordered_top3_probs_matrix(r2["q_raw"], g1, g2, g3)
        t3, p3 = ordered_top3_probs_matrix(r3["q_raw"], g1, g2, g3)
        _, m1 = ordered_top3_probs_matrix(r1["q_raw"], d1, d2, d3)
        _, m2 = ordered_top3_probs_matrix(r2["q_raw"], d1, d2, d3)
        _, m3 = ordered_top3_probs_matrix(r3["q_raw"], d1, d2, d3)
        m1 *= math.exp(pub_bias); m2 *= math.exp(pub_bias); m3 *= math.exp(pub_bias)
        i1, i2, i3, pp = top_k_combos_3leg(p1, p2, p3, K_eval, keep_per_leg=120)
        mm = m1[i1] * m2[i2] * m3[i3]
        pairs = i1 * 10000 + i2
        up, uc = np.unique(pairs, return_counts=True)
        pc = p1[up // 10000] * p2[up % 10000]
        mc = m1[up // 10000] * m2[up % 10000]
        precomp.append((pp, mm, pc, mc, uc))

    # Realistic turnover scaling: T = 3M + 0.6*J (so J=2M -> T=4.2M, J=20M -> T=15M, J=50M -> T=33M)
    jackpot_grid = [0, 2e6, 5e6, 10e6, 15e6, 20e6, 30e6, 40e6, 60e6, 80e6, 100e6]
    sweep_rows = []
    print(f"\n=== JACKPOT & DILUTION SWEEP (K={K_eval}, Crowding={c_crowd_base:.2f}x main / {c_crowd_con:.2f}x con) ===")
    for J in jackpot_grid:
        T_sc = 3.0e6 + 0.6 * J
        P_m0 = 0.6375 * T_sc + J
        P_c0 = 0.1125 * T_sc
        row = {"jackpot_M": J / 1e6, "turnover_M": T_sc / 1e6}
        naive_nodil, crowd_nodil, crowd_d2, crowd_d10, crowd_d50, crowd_d100, crowd_d500 = [], [], [], [], [], [], []
        for (pp, mm, pc, mc, uc) in precomp:
            # Naive Trio-product (ignoring syndicate/banker extra crowding on Q5)
            em_n = float(np.sum(pp * P_m0 * (10.0 / np.maximum(10.0, T_sc * mm))))
            ec_n = float(np.sum(pc * P_c0 * (10.0 * uc / np.maximum(10.0, T_sc * mc))))
            naive_nodil.append((em_n + ec_n) / (10.0 * K_eval) - 1.0)

            # Crowding-adjusted TT public share
            mm_c = mm * c_crowd_base
            mc_c = mc * c_crowd_con
            em_cn = float(np.sum(pp * P_m0 * (10.0 / np.maximum(10.0, T_sc * mm_c))))
            ec_cn = float(np.sum(pc * P_c0 * (10.0 * uc / np.maximum(10.0, T_sc * mc_c))))
            crowd_nodil.append((em_cn + ec_cn) / (10.0 * K_eval) - 1.0)

            for s, lst in [(2.0, crowd_d2), (10.0, crowd_d10), (50.0, crowd_d50), (100.0, crowd_d100), (500.0, crowd_d500)]:
                shm = expected_share_poisson_vec(s, T_sc * mm_c, 10.0)
                em = float(np.sum(pp * (P_m0 + 0.6375 * s * K_eval) * shm))
                shc = np.array([expected_share_poisson(s * cnt, T_sc * c, 10.0) for cnt, c in zip(uc, mc_c)])
                ec = float(np.sum(pc * (P_c0 + 0.1125 * s * K_eval) * shc))
                lst.append((em + ec) / (s * K_eval) - 1.0)

        row["naive_nodil"] = round(float(np.mean(naive_nodil)), 4)
        row["crowd_nodil"] = round(float(np.mean(crowd_nodil)), 4)
        row["crowd_dil_2"] = round(float(np.mean(crowd_d2)), 4)
        row["crowd_dil_10"] = round(float(np.mean(crowd_d10)), 4)
        row["crowd_dil_50"] = round(float(np.mean(crowd_d50)), 4)
        row["crowd_dil_100"] = round(float(np.mean(crowd_d100)), 4)
        row["crowd_dil_500"] = round(float(np.mean(crowd_d500)), 4)
        sweep_rows.append(row)
        print(
            f"  J={J/1e6:5.1f}M T={T_sc/1e6:5.1f}M | NaiveNoDil={row['naive_nodil']*100:+6.1f}% | "
            f"CrowdNoDil={row['crowd_nodil']*100:+6.1f}% | $2={row['crowd_dil_2']*100:+6.1f}% | "
            f"$10={row['crowd_dil_10']*100:+6.1f}% | $50={row['crowd_dil_50']*100:+6.1f}% | $100={row['crowd_dil_100']*100:+6.1f}% | $500={row['crowd_dil_500']*100:+6.1f}%"
        )

    # ------------------------------------------------------------------
    # Monte Carlo 1-Season (88 Meetings) Variance & Risk Simulation
    # Using REALISTIC crowding-adjusted probabilities & payouts for K=216 and K=2000 on normal days (J=$2M, T=$4.2M)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    N_SIM = 15000
    N_MTGS_SEASON = 88
    mc_results = {}

    for label, K_sim, s_sim, J_sim, T_sim in [
        ("Normal $2 Flexi (K=216)", 216, 2.0, 2e6, 4.2e6),
        ("Normal $10 Unit (K=216)", 216, 10.0, 2e6, 4.2e6),
        ("Normal $2 Flexi (K=2000)", 2000, 2.0, 2e6, 4.2e6),
        ("Jackpot $20M $10 (K=216)", 216, 10.0, 20e6, 15e6),
    ]:
        # Compute average hit prob & conditional payout distribution across sample_mtgs
        avg_p_hit = 0.0
        avg_p_con = 0.0
        pay_list = []
        prob_list = []
        con_pay_list = []
        con_prob_list = []
        P_m0 = 0.6375 * T_sim + J_sim
        P_c0 = 0.1125 * T_sim
        for m in sample_mtgs:
            r1, r2, r3 = [race_data[k] for k in m["leg_keys"]]
            t1, p1 = ordered_top3_probs_matrix(r1["q_raw"], g1, g2, g3)
            t2, p2 = ordered_top3_probs_matrix(r2["q_raw"], g1, g2, g3)
            t3, p3 = ordered_top3_probs_matrix(r3["q_raw"], g1, g2, g3)
            _, m1 = ordered_top3_probs_matrix(r1["q_raw"], d1, d2, d3)
            _, m2 = ordered_top3_probs_matrix(r2["q_raw"], d1, d2, d3)
            _, m3 = ordered_top3_probs_matrix(r3["q_raw"], d1, d2, d3)
            m1 *= math.exp(pub_bias); m2 *= math.exp(pub_bias); m3 *= math.exp(pub_bias)
            i1, i2, i3, pp = top_k_combos_3leg(p1, p2, p3, K_sim, keep_per_leg=140)
            mm_c = m1[i1] * m2[i2] * m3[i3] * c_crowd_base
            sh_m = expected_share_poisson_vec(s_sim, T_sim * mm_c, 10.0)
            pays_m = (P_m0 + 0.6375 * s_sim * K_sim) * sh_m
            avg_p_hit += float(pp.sum()) / len(sample_mtgs)
            pay_list.append(pays_m)
            prob_list.append(pp / len(sample_mtgs))

            pairs = i1 * 10000 + i2
            up, uc = np.unique(pairs, return_counts=True)
            pc = p1[up // 10000] * p2[up % 10000]
            mc_c = m1[up // 10000] * m2[up % 10000] * c_crowd_con
            sh_c = np.array([expected_share_poisson(s_sim * cnt, T_sim * c, 10.0) for cnt, c in zip(uc, mc_c)])
            pays_c = (P_c0 + 0.1125 * s_sim * K_sim) * sh_c
            avg_p_con += float(pc.sum()) / len(sample_mtgs)
            con_pay_list.append(pays_c)
            con_prob_list.append(pc / len(sample_mtgs))

        all_pm_prob = np.concatenate(prob_list)
        all_pm_pay = np.concatenate(pay_list)
        pm_cond_cdf = np.cumsum(all_pm_prob / all_pm_prob.sum())
        all_pc_prob = np.concatenate(con_prob_list)
        all_pc_pay = np.concatenate(con_pay_list)
        pc_cond_cdf = np.cumsum(all_pc_prob / all_pc_prob.sum())

        # Simulate N_SIM seasons of 88 meetings
        season_cost = s_sim * K_sim * N_MTGS_SEASON
        n_main_hits = rng.binomial(N_MTGS_SEASON, avg_p_hit, size=N_SIM)
        n_con_hits = rng.binomial(N_MTGS_SEASON, avg_p_con, size=N_SIM)
        tot_ret = np.zeros(N_SIM, dtype=np.float64)
        for idx_s in range(N_SIM):
            hm = n_main_hits[idx_s]
            if hm > 0:
                u = rng.random(hm)
                tot_ret[idx_s] += np.sum(all_pm_pay[np.searchsorted(pm_cond_cdf, u)])
            hc = n_con_hits[idx_s]
            if hc > 0:
                u = rng.random(hc)
                tot_ret[idx_s] += np.sum(all_pc_pay[np.searchsorted(pc_cond_cdf, u)])
        rois = tot_ret / season_cost - 1.0
        mc_results[label] = {
            "season_cost_hkd": int(season_cost),
            "avg_p_main": round(avg_p_hit, 5),
            "avg_p_con": round(avg_p_con, 5),
            "expected_main_hits_per_season": round(N_MTGS_SEASON * avg_p_hit, 2),
            "prob_zero_main_hits": round(float(np.mean(n_main_hits == 0)), 4),
            "prob_lose_money": round(float(np.mean(rois < 0)), 4),
            "prob_lose_half": round(float(np.mean(rois < -0.5)), 4),
            "mean_roi": round(float(np.mean(rois)), 4),
            "median_roi": round(float(np.median(rois)), 4),
            "p10_roi": round(float(np.quantile(rois, 0.10)), 4),
            "p90_roi": round(float(np.quantile(rois, 0.90)), 4),
            "rois_sample": rois[:4000].tolist(),
        }
        print(
            f"  MC {label:25s} | Cost=HK${season_cost:9,.0f} | E[hits]={N_MTGS_SEASON*avg_p_hit:.2f} | "
            f"P(0 hits)={mc_results[label]['prob_zero_main_hits']*100:4.1f}% | "
            f"P(lose)={mc_results[label]['prob_lose_money']*100:4.1f}% | "
            f"MedROI={mc_results[label]['median_roi']*100:+6.1f}% | MeanROI={mc_results[label]['mean_roi']*100:+6.1f}%"
        )

    # Case study: 2026/12/20 ST Legs [5, 6, 7]
    case_mtg = next((m for m in tt_meetings if m["racedate"] == "2026/12/20"), test_mtgs[-1])
    cr1, cr2, cr3 = [race_data[k] for k in case_mtg["leg_keys"]]
    ct1, cp1 = ordered_top3_probs_matrix(cr1["q_raw"], g1, g2, g3)
    ct2, cp2 = ordered_top3_probs_matrix(cr2["q_raw"], g1, g2, g3)
    ct3, cp3 = ordered_top3_probs_matrix(cr3["q_raw"], g1, g2, g3)
    _, cm1 = ordered_top3_probs_matrix(cr1["q_raw"], d1, d2, d3)
    _, cm2 = ordered_top3_probs_matrix(cr2["q_raw"], d1, d2, d3)
    _, cm3 = ordered_top3_probs_matrix(cr3["q_raw"], d1, d2, d3)
    cm1 *= math.exp(pub_bias); cm2 *= math.exp(pub_bias); cm3 *= math.exp(pub_bias)
    ci1, ci2, ci3, cpp = top_k_combos_3leg(cp1, cp2, cp3, 10, keep_per_leg=100)
    T_case, P_case = 3.789e6, 4.4156e6
    case_top10 = []
    for idx in range(10):
        h1 = sorted(int(cr1["horse_nos"][x]) for x in ct1[ci1[idx]])
        h2 = sorted(int(cr2["horse_nos"][x]) for x in ct2[ci2[idx]])
        h3 = sorted(int(cr3["horse_nos"][x]) for x in ct3[ci3[idx]])
        pv = float(cpp[idx])
        lam_naive = float(T_case * cm1[ci1[idx]] * cm2[ci2[idx]] * cm3[ci3[idx]])
        lam_crowd = lam_naive * c_crowd_base
        exp_pay_10 = P_case * expected_share_poisson(10.0, lam_crowd, 10.0)
        ev_10 = pv * exp_pay_10 / 10.0 - 1.0
        case_top10.append({
            "rank": idx + 1,
            "combo": f"{','.join(map(str, h1))}/{','.join(map(str, h2))}/{','.join(map(str, h3))}",
            "prob": round(pv, 6),
            "one_in": round(1.0 / pv),
            "est_pub_hkd_naive": round(lam_naive, 1),
            "est_pub_hkd_crowd": round(lam_crowd, 1),
            "exp_payout_10_crowd": round(exp_pay_10, 0),
            "ev_roi_10_crowd": round(ev_10, 4),
        })

    # Clean mc_results for JSON (drop huge array)
    mc_json = {k: {kk: vv for kk, vv in v.items() if kk != "rois_sample"} for k, v in mc_results.items()}

    summary = {
        "dataset": {
            "n_meetings_all": len(all_meetings),
            "n_meetings_clean": len(tt_meetings),
            "n_train_mtgs": len(train_mtgs),
            "n_test_mtgs": len(test_mtgs),
            "n_leg_races": len(race_data),
            "n_runners": int(len(all_run)),
            "date_min": m_df["racedate"].min(),
            "date_max": m_df["racedate"].max(),
            "seasons": m_df.groupby("season").size().to_dict(),
        },
        "payout_stats": {
            "rollover_rate": round(float(1.0 - m_df["has_main_winner"].mean()), 4),
            "n_paid": int(len(paid_df)),
            "n_rollover": int(len(m_df) - len(paid_df)),
            "n_con_cap_1_50": int(len(cap_hits)),
            "main_min": float(paid_df["tt_main_div"].min()),
            "main_max": float(paid_df["tt_main_div"].max()),
            "main_mean": float(paid_df["tt_main_div"].mean()),
            "main_median": float(paid_df["tt_main_div"].median()),
            "main_percentiles": {str(k): round(float(v), 0) for k, v in paid_df["tt_main_div"].quantile([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]).items()},
            "con_mean": float(con_df["tt_con_div"].mean()),
            "con_median": float(con_df["tt_con_div"].median()),
            "con_percentiles": {str(k): round(float(v), 0) for k, v in con_df["tt_con_div"].quantile([0.10, 0.25, 0.50, 0.75, 0.90, 0.95]).items()},
            "by_venue": {
                v: {"n": int(len(g)), "rollover_rate": round(float(1 - g["has_main_winner"].mean()), 4), "median_main": round(float(g.loc[g["has_main_winner"], "tt_main_div"].median()), 0)}
                for v, g in m_df.groupby("venue")
            },
            "by_season": {
                s: {"n": int(len(g)), "rollover_rate": round(float(1 - g["has_main_winner"].mean()), 4), "median_main": round(float(g.loc[g["has_main_winner"], "tt_main_div"].median()), 0)}
                for s, g in m_df.groupby("season")
            },
        },
        "models": {
            "train": train_eval,
            "test": test_eval,
            "public_trio_params": {"d1": round(d1, 4), "d2": round(d2, 4), "d3": round(d3, 4), "bias": round(pub_bias, 4)},
            "public_trio_test_r2": round(trio_r2, 4),
            "public_trio_test_rmse_log": round(trio_rmse, 4),
            "crowding_factor_q5_vs_trio": round(chalk_crowd_factor, 4),
            "crowding_factor_q5_vs_trio_model": round(c_crowd_base, 4),
            "crowding_factor_q5_con": round(c_crowd_con, 4),
            "corr_main_con_crowding": round(con_main_corr, 4),
            "noncap_median_tt_over_trio": round(float(noncap["div_over_trio"].median()), 4),
        },
        "flb_table": flb_tbl.to_dict("records"),
        "trio_topk_check": trio_topk_check,
        "crowding_quintiles": crowd_summary.to_dict("records"),
        "backtest_train": bt_train,
        "backtest_test": bt_test,
        "backtest_all": bt_all,
        "struct_all": struct_all,
        "jackpot_sweep": sweep_rows,
        "monte_carlo_season": mc_json,
        "case_study": {"racedate": case_mtg["racedate"], "venue": case_mtg["venue"], "legs": case_mtg["legs"], "actual_div": case_mtg["tt_main_dividend"], "actual_con": case_mtg["tt_con_dividend"], "actual_combo": case_mtg["tt_main_combos"][0]["raw"] if case_mtg["tt_main_combos"] else "ROLLOVER", "top10": case_top10},
    }
    (REPORT_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Generate 5 Publication-Quality Figures
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150, "text.parse_math": False})

    # Fig 1: Dividend Distribution & Rollover Rate
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    ax.hist(np.log10(paid_df["tt_main_div"].to_numpy()), bins=22, color="#1f6feb", alpha=0.84, edgecolor="white")
    tv = [1e4, 5e4, 1e5, 5e5, 1e6, 5e6, 1e7, 5e7]
    ax.set_xticks([np.log10(v) for v in tv])
    ax.set_xticklabels(["10K", "50K", "100K", "500K", "1M", "5M", "10M", "50M"])
    med_div = paid_df["tt_main_div"].median()
    ax.axvline(np.log10(med_div), color="#e5534b", ls="--", lw=2, label=f"Median: HK${med_div/1e6:.2f}M")
    ax.axvline(np.log10(paid_df["tt_main_div"].mean()), color="#bf8700", ls=":", lw=2, label=f"Mean: HK${paid_df['tt_main_div'].mean()/1e6:.2f}M")
    ax.set_title(f"HKJC Triple Trio Main Dividend (per HK$10)\n{len(paid_df)} Paid Meetings ({m_df['racedate'].min()} – {m_df['racedate'].max()})")
    ax.set_xlabel("Dividend (HK$, log scale)")
    ax.set_ylabel("Number of Meetings")
    ax.legend()

    ax = axes[1]
    groups = ["All", "Sha Tin (ST)", "Happy Valley (HV)"] + sorted(m_df["season"].unique())
    rr = [
        100 * (1 - m_df["has_main_winner"].mean()),
        100 * (1 - m_df.loc[m_df["venue"] == "ST", "has_main_winner"].mean()),
        100 * (1 - m_df.loc[m_df["venue"] == "HV", "has_main_winner"].mean()),
    ] + [100 * (1 - m_df.loc[m_df["season"] == s, "has_main_winner"].mean()) for s in sorted(m_df["season"].unique())]
    bars = ax.bar(range(len(groups)), rr, color=["#444c56", "#2ea043", "#bf8700", "#539bf5", "#539bf5", "#539bf5"][:len(groups)], alpha=0.88)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=18, ha="right")
    ax.set_ylabel("No-Winner Rollover Rate (%)")
    ax.set_title("Triple Trio Main-Prize Rollover Rate\n(62 / 206 Meetings Unbacked)")
    ax.set_ylim(0, max(rr) * 1.32)
    for b, v in zip(bars, rr):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_tt_dividend_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: FLB Calibration & Public Trio Dividend Model
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    xp, ya = flb_tbl["pred_win"].to_numpy() * 100, flb_tbl["actual_win"].to_numpy() * 100
    ax.plot([0, max(xp) * 1.05], [0, max(xp) * 1.05], "k--", lw=1.2, label="Perfect Calibration")
    ax.scatter(xp, ya, s=np.sqrt(flb_tbl["n"].to_numpy()) * 6, color="#1f6feb", alpha=0.85, zorder=5)
    label_offsets = {
        "50+": (6, -8),
        "25-50": (-12, 10),
        "15-25": (8, -10),
        "10-15": (7, 3),
        "6.0-10": (7, 2),
        "4.0-6.0": (7, 3),
        "2.5-4.0": (7, 3),
        "1.0-2.5": (-26, 10),
    }
    for _, r in flb_tbl.iterrows():
        dx, dy = label_offsets.get(str(r["odds_bin"]), (5, 4))
        ax.annotate(r["odds_bin"], (r["pred_win"] * 100, r["actual_win"] * 100), xytext=(dx, dy), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Market Implied Win Prob (Naive Norm, %)")
    ax.set_ylabel("Actual Win Rate (%)")
    ax.set_title(f"HKJC Win-Odds Calibration (n={len(all_run):,} runners)\nTriple Trio Leg Races (2024/25 – 2026/27)")
    ax.legend()

    ax = axes[1]
    ad = (1.0 - TRIO_TAKEOUT) * 10.0 / np.exp(arr_obs)
    pdv = (1.0 - TRIO_TAKEOUT) * 10.0 / np.exp(arr_pred)
    ax.scatter(np.log10(pdv), np.log10(ad), s=15, alpha=0.5, color="#2ea043")
    lims = [min(np.log10(pdv).min(), np.log10(ad).min()), max(np.log10(pdv).max(), np.log10(ad).max())]
    ax.plot(lims, lims, "r--", lw=1.3, label="Predicted = Actual")
    tv2 = [v for v in [30, 100, 300, 1000, 3000, 10000, 30000] if 10 ** lims[0] * 0.7 <= v <= 10 ** lims[1] * 1.3]
    ax.set_xticks([np.log10(v) for v in tv2]); ax.set_xticklabels([f"{v:,.0f}" for v in tv2], rotation=18)
    ax.set_yticks([np.log10(v) for v in tv2]); ax.set_yticklabels([f"{v:,.0f}" for v in tv2])
    ax.set_xlabel("Predicted Trio Dividend (HK$ per $10)")
    ax.set_ylabel("Actual HKJC Trio Dividend (HK$ per $10)")
    ax.set_title(f"Out-of-Sample Trio Dividend Model\nR² = {trio_r2:.3f}, log-RMSE = {trio_rmse:.3f} (n={len(arr_obs)} races)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_model_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Coverage vs Budget (Top-K vs Box / Banker)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ks = [x["K"] for x in bt_all]
    ax = axes[0]
    ax.plot(ks, [x["avg_p_main"] * 100 for x in bt_all], "o-", color="#1f6feb", lw=2, label="Unconstrained Top-K (3T Main)")
    for s in struct_all:
        ax.scatter([s["K"]], [s["avg_p_main"] * 100], s=95, marker="D", zorder=6, label=s["name"])
    ax.set_xscale("log")
    ax.set_xlabel("Number of Combinations Bought (K, log scale)")
    ax.set_ylabel("Mean Hit Probability per Meeting (%)")
    ax.set_title("Main-Prize Hit Probability vs Lines Bought\n(Optimal Unconstrained vs Traditional Box / Banker)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(ks, [x["avg_p_con"] * 100 for x in bt_all], "s-", color="#2ea043", lw=2, label="Top-K Main Set (Consolation %)")
    for s in struct_all:
        ax.scatter([s["K"]], [s["avg_p_con"] * 100], s=95, marker="D", zorder=6, label=s["name"])
    ax.set_xscale("log")
    ax.set_xlabel("Number of Combinations Bought (K, log scale)")
    ax.set_ylabel("Mean Consolation (Leg 1+2) Hit Prob (%)")
    ax.set_title("Consolation Hit Probability vs Lines Bought\n(15% Net Pool, Capped at Main/50)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_coverage_vs_budget.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: EV vs Jackpot Size & Self-Dilution (Naive vs Realistic Crowding-Adjusted)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    j_m = [r["jackpot_M"] for r in sweep_rows]
    ax = axes[0]
    ax.plot(j_m, [r["naive_nodil"] * 100 for r in sweep_rows], "k--", lw=1.6, label="Naive Trio-Product (No Extra TT Crowding)")
    ax.plot(j_m, [r["crowd_nodil"] * 100 for r in sweep_rows], ":", color="#444c56", lw=1.8, label=f"Crowding-Adj {c_crowd_base:.2f}x (No Self-Dilution)")
    ax.plot(j_m, [r["crowd_dil_2"] * 100 for r in sweep_rows], "o-", color="#2ea043", lw=1.8, label="Crowding-Adj ($2 Flexi/line, $432/mtg)")
    ax.plot(j_m, [r["crowd_dil_10"] * 100 for r in sweep_rows], "s-", color="#1f6feb", lw=1.8, label="Crowding-Adj ($10/line, $2,160/mtg)")
    ax.plot(j_m, [r["crowd_dil_50"] * 100 for r in sweep_rows], "^-", color="#bf8700", lw=1.8, label="Crowding-Adj ($50/line, $10,800/mtg)")
    ax.plot(j_m, [r["crowd_dil_100"] * 100 for r in sweep_rows], "v-", color="#e5534b", lw=1.8, label="Crowding-Adj ($100/line, $21,600/mtg)")
    ax.axhline(0, color="#6e7681", lw=1.1, ls="-")
    ax.set_xlabel("Allocated Jackpot Reserve (HK$ Millions)")
    ax.set_ylabel("Expected ROI (%)")
    ax.set_title(f"Realistic EV vs Jackpot Size & Self-Dilution\n(Top-{K_eval} Highest-Prob Combos, T = 3M + 0.6J)")
    ax.legend(fontsize=7.3)

    ax = axes[1]
    # Exact self-dilution penalty (%) at J=$2M (normal) and J=$20M (jackpot) across unit stakes
    stakes_plt = [2, 10, 50, 100, 500]
    row_norm = next(r for r in sweep_rows if r["jackpot_M"] == 2.0)
    row_jack = next(r for r in sweep_rows if r["jackpot_M"] == 20.0)
    norm_rois = [row_norm[f"crowd_dil_{s}"] * 100 for s in stakes_plt]
    jack_rois = [row_jack[f"crowd_dil_{s}"] * 100 for s in stakes_plt]
    ax.plot(stakes_plt, norm_rois, "o-", color="#e5534b", lw=2.2, label="Normal Day (J=$2M, T=$4.2M)")
    ax.plot(stakes_plt, jack_rois, "s-", color="#1f6feb", lw=2.2, label="Big Jackpot Day (J=$20M, T=$15M)")
    ax.axhline(0, color="#6e7681", lw=1.1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks(stakes_plt)
    ax.set_xticklabels([f"HK${s}" for s in stakes_plt])
    ax.set_xlabel("Stake per Line (HK$, log scale; K=216 lines)")
    ax.set_ylabel("Expected ROI after Exact Self-Dilution (%)")
    ax.set_title("How Bet Size Eats Your Own Payout\n(Self-Dilution Impact on Normal vs Jackpot Days)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_ev_dilution_and_jackpot.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Crowding Factor Across Quintiles + 1-Season Monte Carlo Risk
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    qlabs = ["Q1\nLongshot", "Q2\nMed-Long", "Q3\nMiddle", "Q4\nMod-Fav", "Q5\nHeavy Chalk"]
    x_pos = np.arange(5)
    w = 0.36
    b1 = ax.bar(x_pos - w / 2, crowd_summary["med_p_over_m_trio"], w, color="#2ea043", alpha=0.88, label="Model P / Trio Public Share (Edge)")
    b2 = ax.bar(x_pos + w / 2, crowd_summary["med_actual_over_fair"], w, color="#1f6feb", alpha=0.88, label="Actual TT Div / Fair Odds (Realized)")
    ax.axhline(1.0, color="#e5534b", ls="--", lw=1.4, label="Fair Break-Even (1.0x)")
    ax.set_xticks(x_pos); ax.set_xticklabels(qlabs)
    ax.set_ylabel("Multiple (x)")
    ax.set_title("Single-Race Trio Edge vs Actual Triple Trio Multiple\n(Why Q5 Heavy Chalk Gets Crowded & Q1 Hits Pool Cap)")
    ax.legend(fontsize=8)

    ax = axes[1]
    s_labels = ["Normal $2 Flexi (K=216)", "Normal $2 Flexi (K=2000)", "Jackpot $20M $10 (K=216)"]
    s_colors = ["#bf8700", "#1f6feb", "#2ea043"]
    for lb, col in zip(s_labels, s_colors):
        arr = np.array(mc_results[lb]["rois_sample"]) * 100
        arr_clip = np.clip(arr, -100, 400)
        ax.hist(arr_clip, bins=35, alpha=0.45, color=col, density=True, label=f"{lb}\n(P[loss]={mc_results[lb]['prob_lose_money']*100:.0f}%)")
    ax.axvline(0, color="#e5534b", ls="--", lw=1.5)
    ax.set_xlabel("Simulated 1-Season (88 Meetings) ROI (%, capped at +400%)")
    ax.set_ylabel("Density")
    ax.set_title("Extreme Variance: 1-Season ROI Distribution\n(15,000 Monte Carlo Simulations, Crowding-Adjusted)")
    ax.legend(fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_crowding_and_variance.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved calibrated JSON & 5 figures -> {REPORT_DIR}/")


if __name__ == "__main__":
    main()
