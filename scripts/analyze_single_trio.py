#!/usr/bin/env python3
"""
Standalone reproducibility script for single-race HKJC Trio (單T, 23% takeout) EV test.
Uses the scraped dataset in data/ (600 clean non-DH races: 260 train 2024/25, 340 test 2025/26-26/27).

Output:
  reports/single_trio_ev_summary.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_triple_trio as att

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    _, _, race_data, _, _ = att.load_clean_data()
    all_races = [
        r for r in race_data.values()
        if r["win_trio_pos"] is not None
        and r["trio_div"] is not None
        and not math.isnan(r["trio_div"])
        and r["trio_div"] > 0
        and not r["has_dh_top3"]
    ]
    train_races = [r for r in all_races if r["racedate"] < "2025/09/01"]
    test_races = [r for r in all_races if r["racedate"] >= "2025/09/01"]

    g_tr = att.fit_discounted_harville(train_races)
    g_ord = att.fit_discounted_harville_ordered(train_races)
    (d1, d2, d3), pb = att.fit_public_trio_model(train_races)

    # 1. Top-K Trio backtest with SE and t-stat
    topk_results = {}
    for mname, g in [
        ("naive_harville", (1.0, 1.0, 1.0)),
        ("disc_harville_train", g_tr),
        ("ord_harville_train", g_ord),
    ]:
        topk_results[mname] = []
        for K in [1, 2, 3, 5, 10, 20]:
            entry = {"K": K}
            for lbl, rlist in [("train", train_races), ("test", test_races), ("all", all_races)]:
                pnl = []
                hits = 0
                eh = 0.0
                for r in rlist:
                    tr, pr = att.ordered_top3_probs_matrix(r["q_raw"], *g)
                    top = np.argsort(pr)[::-1][:K]
                    eh += float(pr[top].sum())
                    ret = 0.0
                    w = r["win_trio_pos"]
                    for idx in top:
                        if tuple(tr[idx]) == w:
                            hits += 1
                            ret = float(r["trio_div"])
                            break
                    pnl.append(ret / (10.0 * K) - 1.0)
                arr = np.array(pnl)
                mean_roi = float(arr.mean())
                se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
                entry[lbl] = {
                    "n": len(rlist),
                    "hits": hits,
                    "exp_hits": round(eh, 2),
                    "roi": round(mean_roi, 4),
                    "se": round(se, 4),
                    "t_stat": round(mean_roi / se if se > 0 else 0.0, 3),
                }
            topk_results[mname].append(entry)

    # 2. Implied EV by probability quintile & Top-1 EV filter
    rows = []
    for r in all_races:
        tr, pr_h = att.ordered_top3_probs_matrix(r["q_raw"], 1.0, 1.0, 1.0)
        _, pr_d = att.ordered_top3_probs_matrix(r["q_raw"], *g_tr)
        _, pr_o = att.ordered_top3_probs_matrix(r["q_raw"], *g_ord)
        _, mr = att.ordered_top3_probs_matrix(r["q_raw"], d1, d2, d3)
        mr *= math.exp(pb)
        w = r["win_trio_pos"]
        wi = int(np.where((tr[:, 0] == w[0]) & (tr[:, 1] == w[1]) & (tr[:, 2] == w[2]))[0][0])
        t1_idx = int(np.argmax(pr_d))
        rows.append({
            "split": "train" if r["racedate"] < "2025/09/01" else "test",
            "field_size": r["field_size"],
            "fav_odds": float(np.min(r["win_odds"])),
            "p_d": float(pr_d[wi]),
            "trio_div": float(r["trio_div"]),
            "ev_h": float(r["trio_div"] * pr_h[wi] / 10.0 - 1.0),
            "ev_d": float(r["trio_div"] * pr_d[wi] / 10.0 - 1.0),
            "ev_o": float(r["trio_div"] * pr_o[wi] / 10.0 - 1.0),
            "t1_hit": int(t1_idx == wi),
            "t1_prob": float(pr_d[t1_idx]),
            "t1_pnl": float((r["trio_div"] / 10.0 - 1.0) if t1_idx == wi else -1.0),
            "t1_ev_hat": float(0.77 * pr_d[t1_idx] / max(mr[t1_idx], 1e-12) - 1.0),
        })
    df = pd.DataFrame(rows)
    df["p_bin"] = pd.qcut(df["p_d"], 5, labels=["Q1_Longshot", "Q2_MedLong", "Q3_Mid", "Q4_ModFav", "Q5_Fav"])
    quintiles = (
        df.groupby("p_bin", observed=False)
        .agg(
            n=("trio_div", "size"),
            med_div=("trio_div", "median"),
            med_ev_h=("ev_h", "median"),
            med_ev_d=("ev_d", "median"),
            med_ev_o=("ev_o", "median"),
            mean_ev_d=("ev_d", "mean"),
        )
        .reset_index()
    )

    # 3. Unconstrained EV > +5% (P >= 1%) filter check
    ev_filter = {}
    for mname, g in [
        ("disc_harville_train", g_tr),
        ("ord_harville_train", g_ord),
        ("naive_harville", (1.0, 1.0, 1.0)),
    ]:
        ev_filter[mname] = {}
        for lbl, rlist in [("train", train_races), ("test", test_races), ("all", all_races)]:
            n_bets = n_races_bet = hits = 0
            cost = ret = eh = 0.0
            pnl_r = []
            for r in rlist:
                tr, pr = att.ordered_top3_probs_matrix(r["q_raw"], *g)
                _, mr = att.ordered_top3_probs_matrix(r["q_raw"], d1, d2, d3)
                mr *= math.exp(pb)
                ev_est = 0.77 * pr / np.maximum(mr, 1e-12) - 1.0
                mask = (ev_est > 0.05) & (pr >= 0.01)
                k = int(mask.sum())
                if k == 0:
                    continue
                n_races_bet += 1
                n_bets += k
                cost += 10.0 * k
                eh += float(pr[mask].sum())
                w = r["win_trio_pos"]
                r_ret = 0.0
                for idx in np.where(mask)[0]:
                    if tuple(tr[idx]) == w:
                        hits += 1
                        r_ret = float(r["trio_div"])
                        ret += r_ret
                        break
                pnl_r.append(r_ret - 10.0 * k)
            if cost > 0:
                arr = np.array(pnl_r) / (cost / n_races_bet)
                ev_filter[mname][lbl] = {
                    "races": n_races_bet,
                    "bets": n_bets,
                    "hits": hits,
                    "exp_hits": round(eh, 2),
                    "roi": round(ret / cost - 1.0, 4),
                    "se": round(float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0, 4),
                }
            else:
                ev_filter[mname][lbl] = {"races": 0, "bets": 0, "hits": 0, "exp_hits": 0.0, "roi": None, "se": None}

    # 4. Field size breakdown for Top-1 Trio
    field_size_breakdown = []
    for f_lbl, cond in [
        ("<=10 runners", df["field_size"] <= 10),
        ("11-12 runners", df["field_size"].between(11, 12)),
        ("13-14 runners", df["field_size"] >= 13),
    ]:
        sub = df[cond]
        arr = sub["t1_pnl"].to_numpy()
        se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
        field_size_breakdown.append({
            "group": f_lbl,
            "n": int(len(sub)),
            "hits": int(sub["t1_hit"].sum()),
            "exp_hits": round(float(sub["t1_prob"].sum()), 2),
            "avg_pred_ev": round(float(sub["t1_ev_hat"].mean()), 4),
            "roi": round(float(arr.mean()), 4),
            "se": round(se, 4),
        })

    out = {
        "n_races_total": len(all_races),
        "n_train": len(train_races),
        "n_test": len(test_races),
        "params": {
            "disc_harville_train": [round(x, 4) for x in g_tr],
            "ord_harville_train": [round(x, 4) for x in g_ord],
            "public_trio": [round(x, 4) for x in (d1, d2, d3)],
            "public_trio_bias": round(pb, 4),
        },
        "topk_results": topk_results,
        "implied_ev_quintiles": quintiles.to_dict("records"),
        "ev_gt_5pct_filter": ev_filter,
        "field_size_top1": field_size_breakdown,
    }
    out_path = REPORT_DIR / "single_trio_ev_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved single-race Trio EV summary -> {out_path}")
    print(f"Clean non-DH races: {len(all_races)} (train={len(train_races)}, test={len(test_races)})")
    print("Disc-Harville EV>5% qualifying bets (all):", ev_filter["disc_harville_train"]["all"]["bets"])
    print("Naive-Harville EV>5% ALL ROI:", ev_filter["naive_harville"]["all"]["roi"])


if __name__ == "__main__":
    main()
