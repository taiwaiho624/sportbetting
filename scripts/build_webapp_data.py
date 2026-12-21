#!/usr/bin/env python3
"""
Build docs/data.js for the self-contained HKJC Triple Trio static web app.
Inlines real processed data + compact histogram buckets so the live browser
EV & Self-Dilution simulator runs exact HKJC Rule 3.7(b) Poisson math in < 5ms.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_triple_trio as att

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def aggregate_buckets(pairs: list[tuple[float, float, float]], n_bins: int = 40) -> list[list[float]]:
    """
    Aggregate (weight_p, m_share, count_mult) into log-spaced m_share bins so JS simulation is tiny & exact.
    Returns list of [mean_m_share, sum_weight_p, avg_count_mult].
    """
    ms = np.array([x[1] for x in pairs], dtype=np.float64)
    ps = np.array([x[0] for x in pairs], dtype=np.float64)
    cs = np.array([x[2] for x in pairs], dtype=np.float64)
    lo, hi = np.log10(np.maximum(ms.min(), 1e-12)), np.log10(np.maximum(ms.max(), 1e-12))
    edges = np.linspace(lo, hi + 1e-9, n_bins + 1)
    log_m = np.log10(np.maximum(ms, 1e-12))
    out = []
    for i in range(n_bins):
        mask = (log_m >= edges[i]) & (log_m < edges[i + 1])
        if not np.any(mask):
            continue
        w = ps[mask]
        w_sum = float(w.sum())
        if w_sum <= 0:
            continue
        mean_m = float(np.sum(w * ms[mask]) / w_sum)
        mean_c = float(np.sum(w * cs[mask]) / w_sum)
        out.append([round(mean_m, 10), round(w_sum, 9), round(mean_c, 4)])
    return out


def main() -> None:
    summary = json.loads((BASE_DIR / "reports" / "results_summary.json").read_text(encoding="utf-8"))
    single_trio = json.loads((BASE_DIR / "reports" / "single_trio_ev_summary.json").read_text(encoding="utf-8"))
    all_meetings, tt_meetings, race_data, _, _ = att.load_clean_data()

    # Compact meeting ledger (206 rows)
    meetings_compact = []
    for m in all_meetings:
        paid = bool(m["has_main_winner"] and m["tt_main_dividend"] is not None)
        md = float(m["tt_main_dividend"]) if paid else None
        cd = float(m["tt_con_dividend"]) if m["tt_con_dividend"] is not None else None
        is_cap = bool(paid and cd is not None and abs(cd - md / 50.0) <= 1.5)
        combo_raw = m["tt_main_combos"][0]["raw"] if m["tt_main_combos"] else (
            m["tt_con_combos"][0]["raw"] if m["tt_con_combos"] else ""
        )
        meetings_compact.append({
            "d": m["racedate"],
            "s": m["season"],
            "v": m["venue"],
            "l": m["legs"],
            "p": paid,
            "m": round(md) if md is not None else None,
            "c": round(cd) if cd is not None else None,
            "k": combo_raw,
            "cap": is_cap,
        })

    # Real out-of-sample Trio dividend scatter points
    train_mtgs = [m for m in tt_meetings if m["racedate"] < "2025/09/01"]
    test_mtgs = [m for m in tt_meetings if m["racedate"] >= "2025/09/01"]
    train_races = [race_data[k] for m in train_mtgs for k in m["leg_keys"]]
    test_races = [race_data[k] for m in test_mtgs for k in m["leg_keys"]]
    g1, g2, g3 = att.fit_discounted_harville(train_races)
    (d1, d2, d3), pub_bias = att.fit_public_trio_model(train_races)

    trio_scatter = []
    for r in test_races:
        if r["win_trio_pos"] and r["trio_div"] and not math.isnan(r["trio_div"]) and r["trio_div"] > 0 and not r["has_dh_top3"]:
            m_pred = att.single_unordered_prob(r["q_raw"], *r["win_trio_pos"], d1, d2, d3) * math.exp(pub_bias)
            pred_div = 7.7 / max(m_pred, 1e-12)
            trio_scatter.append({
                "x": round(pred_div, 1),
                "y": round(float(r["trio_div"]), 1),
                "d": r["racedate"],
                "v": r["venue"],
                "r": int(r["race_no"]),
            })

    # Precompute compact empirical simulation buckets for K in [50, 125, 216, 500, 1000, 2000]
    sample_idx = np.linspace(0, len(test_mtgs) - 1, min(30, len(test_mtgs)), dtype=int)
    sample_mtgs = [test_mtgs[i] for i in sample_idx]
    n_s = len(sample_mtgs)
    K_options = [50, 125, 216, 500, 1000, 2000]
    max_K = max(K_options)

    raw_main = {K: [] for K in K_options}
    raw_con = {K: [] for K in K_options}
    for m in sample_mtgs:
        r1, r2, r3 = [race_data[k] for k in m["leg_keys"]]
        _, p1 = att.ordered_top3_probs_matrix(r1["q_raw"], g1, g2, g3)
        _, p2 = att.ordered_top3_probs_matrix(r2["q_raw"], g1, g2, g3)
        _, p3 = att.ordered_top3_probs_matrix(r3["q_raw"], g1, g2, g3)
        _, m1 = att.ordered_top3_probs_matrix(r1["q_raw"], d1, d2, d3)
        _, m2 = att.ordered_top3_probs_matrix(r2["q_raw"], d1, d2, d3)
        _, m3 = att.ordered_top3_probs_matrix(r3["q_raw"], d1, d2, d3)
        m1 *= math.exp(pub_bias)
        m2 *= math.exp(pub_bias)
        m3 *= math.exp(pub_bias)
        i1, i2, i3, pp = att.top_k_combos_3leg(p1, p2, p3, max_K, keep_per_leg=140)
        mm = m1[i1] * m2[i2] * m3[i3]
        for K in K_options:
            for pv, mv in zip(pp[:K], mm[:K]):
                raw_main[K].append((float(pv) / n_s, float(mv), 1.0))
            pairs = i1[:K] * 10000 + i2[:K]
            up, uc = np.unique(pairs, return_counts=True)
            for pair_key, cnt in zip(up, uc):
                u1, u2 = int(pair_key // 10000), int(pair_key % 10000)
                raw_con[K].append((float(p1[u1] * p2[u2]) / n_s, float(m1[u1] * m2[u2]), float(cnt)))

    sim_buckets = {
        str(K): {
            "main": aggregate_buckets(raw_main[K], n_bins=36),
            "con": aggregate_buckets(raw_con[K], n_bins=30),
        }
        for K in K_options
    }

    dt_f4_path = BASE_DIR / "reports" / "dt_f4_summary.json"
    dt_f4 = json.loads(dt_f4_path.read_text(encoding="utf-8")) if dt_f4_path.exists() else None

    payload = {
        "summary": summary,
        "singleTrio": single_trio,
        "dtF4": dt_f4,
        "meetings": meetings_compact,
        "trioScatter": trio_scatter,
        "simBuckets": sim_buckets,
    }
    out_file = DOCS_DIR / "data.js"
    out_file.write_text(
        "window.HKJC_DATA = " + json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")
    print(f"  meetings={len(meetings_compact)}, trioScatter={len(trio_scatter)}, simK={list(sim_buckets.keys())}")


if __name__ == "__main__":
    main()
