/* HKJC Triple Trio Quantitative Study — Interactive Client Logic */
(function () {
  "use strict";

  const D = window.HKJC_DATA;
  if (!D) {
    document.body.innerHTML = "<p style='padding:24px'>無法載入研究數據 data.js。</p>";
    return;
  }

  const S = D.summary;
  const ST = D.singleTrio;
  const MEETINGS = D.meetings;
  const SCATTER = D.trioScatter;
  const BUCKETS = D.simBuckets;
  const DTF4 = D.dtF4;

  const COLORS = {
    turf: "#0E5A36",
    turfAlpha: "rgba(14, 90, 54, 0.16)",
    crimson: "#A62B2B",
    crimsonAlpha: "rgba(166, 43, 43, 0.16)",
    gold: "#9A7222",
    goldAlpha: "rgba(154, 114, 34, 0.18)",
    navy: "#1E3A5F",
    navyAlpha: "rgba(30, 58, 95, 0.18)",
    slate: "#626873",
    grid: "#E7E4DC",
  };

  if (window.Chart) {
    Chart.defaults.font.family = "'Inter', 'Noto Sans TC', sans-serif";
    Chart.defaults.font.size = 11.5;
    Chart.defaults.color = "#4A5059";
    Chart.defaults.borderColor = COLORS.grid;
  }

  const fmtHKD = (n) => {
    if (n == null || Number.isNaN(n)) return "—";
    if (Math.abs(n) >= 1e6) return "HK$" + (n / 1e6).toFixed(2) + "M";
    if (Math.abs(n) >= 1e4) return "HK$" + Math.round(n).toLocaleString("en-US");
    return "HK$" + Math.round(n).toLocaleString("en-US");
  };
  const fmtInt = (n) => (n == null ? "—" : Math.round(n).toLocaleString("en-US"));
  const fmtPct = (v, d = 1, plus = true) => {
    if (v == null || Number.isNaN(v)) return "—";
    const s = (v * 100).toFixed(d) + "%";
    return plus && v > 0 ? "+" + s : s;
  };
  const roiClass = (v) => (v >= 0 ? "val-pos" : "val-neg");

  const charts = {};
  const destroyChart = (id) => {
    if (charts[id]) {
      charts[id].destroy();
      delete charts[id];
    }
  };

  /* -------------------- EXACT POISSON RULE 3.7(b) MATH -------------------- */
  function lgamma(z) {
    // Lanczos approximation (accurate to ~1e-12 for z >= 0.5)
    const p = [
      676.5203681218851, -1259.1392167224028, 771.32342877765313,
      -176.61502916214059, 12.507343278686905, -0.13857109526572012,
      9.9843695780195716e-6, 1.5056327351493116e-7,
    ];
    if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
    z -= 1;
    let x = 0.99999999999980993;
    for (let i = 0; i < p.length; i++) x += p[i] / (z + i + 1);
    const t = z + p.length - 0.5;
    return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
  }

  const lgCache = [0];
  function logFact(k) {
    if (k < lgCache.length) return lgCache[k];
    for (let i = lgCache.length; i <= k; i++) lgCache[i] = lgCache[i - 1] + Math.log(i);
    return lgCache[k];
  }

  function expectedSharePoisson(s, lamDollars, unit = 10.0) {
    if (s <= 0) return 0;
    const mu = lamDollars / unit;
    if (mu <= 0) return s / Math.max(unit, s);
    if (mu > 55) return s / Math.max(unit, lamDollars + s);
    const kMax = Math.ceil(mu + 6.0 * Math.sqrt(mu + 1.0) + 12);
    const logMu = Math.log(mu);
    let sum = 0;
    for (let k = 0; k <= kMax; k++) {
      const logP = k * logMu - mu - logFact(k);
      if (logP < -30) continue;
      sum += Math.exp(logP) * (s / Math.max(unit, unit * k + s));
    }
    return sum;
  }

  function evalSimEV(J_dollars, T_dollars, K, s, crowdFactor) {
    const bData = BUCKETS[String(K)];
    const B = s * K;
    const P_m0 = 0.6375 * T_dollars + J_dollars;
    const P_c0 = 0.1125 * T_dollars;
    const P_m = P_m0 + 0.6375 * B;
    const P_c = P_c0 + 0.1125 * B;
    const crowdCon = 1.0 + (crowdFactor - 1.0) * 0.68;

    let evMainNoDil = 0, evMainDil = 0, covMain = 0;
    for (const [m, wp] of bData.main) {
      const lam = T_dollars * m * crowdFactor;
      covMain += wp;
      evMainNoDil += wp * P_m0 * (10.0 / Math.max(10.0, lam));
      evMainDil += wp * P_m * expectedSharePoisson(s, lam, 10.0);
    }

    let evConNoDil = 0, evConDil = 0, covCon = 0;
    for (const [m, wp, cnt] of bData.con) {
      const lam = T_dollars * m * crowdCon;
      covCon += wp;
      evConNoDil += wp * P_c0 * ((10.0 * cnt) / Math.max(10.0, lam));
      evConDil += wp * P_c * expectedSharePoisson(s * cnt, lam, 10.0);
    }

    return {
      cost: B,
      poolMain: P_m0,
      poolCon: P_c0,
      covMain,
      covCon,
      roiNoDil: (evMainNoDil + evConNoDil) / (10.0 * K) - 1.0,
      roiDil: (evMainDil + evConDil) / B - 1.0,
    };
  }

  function findBreakEvenJackpot(T_fixed_or_auto, useAutoT, K, s, crowdFactor) {
    const f = (J_M) => {
      const J = J_M * 1e6;
      const T = useAutoT ? 3e6 + 0.6 * J : T_fixed_or_auto;
      return evalSimEV(J, T, K, s, crowdFactor).roiDil;
    };
    if (f(0) >= 0) return 0;
    if (f(150) < 0) return null;
    let lo = 0, hi = 150;
    for (let i = 0; i < 22; i++) {
      const mid = (lo + hi) / 2;
      if (f(mid) >= 0) hi = mid;
      else lo = mid;
    }
    return hi;
  }

  /* -------------------- TAB NAVIGATION -------------------- */
  const renderedTabs = new Set();
  function activateTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const isActive = b.dataset.tab === tabId;
      b.classList.toggle("active", isActive);
      if (isActive && b.scrollIntoView) {
        b.scrollIntoView({ behavior: "auto", inline: "center", block: "nearest" });
      }
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === "panel-" + tabId);
    });
    if (!renderedTabs.has(tabId)) {
      renderedTabs.add(tabId);
      if (tabId === "overview") renderOverview();
      if (tabId === "payouts") renderPayouts();
      if (tabId === "calibration") renderCalibration();
      if (tabId === "simulator") renderSimulatorInit();
      if (tabId === "backtest") renderBacktest();
      if (tabId === "trio") renderTrioTab();
      if (tabId === "dtf4") renderDtF4Tab();
    } else {
      // Trigger Chart.js resize on visible tab
      setTimeout(() => {
        Object.values(charts).forEach((c) => c && c.resize());
      }, 30);
    }
  }

  document.getElementById("main-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".tab-btn");
    if (!btn) return;
    activateTab(btn.dataset.tab);
    if (history.replaceState) history.replaceState(null, "", "#" + btn.dataset.tab);
  });

  /* -------------------- TAB 1: OVERVIEW -------------------- */
  function renderOverview() {
    const ps = S.payout_stats;
    const kpis = [
      { label: "實證樣本（本地賽日）", val: `${S.dataset.n_meetings_all}`, note: `${S.dataset.n_leg_races} 場分關 · ${fmtInt(S.dataset.n_runners)} 匹馬`, cls: "" },
      { label: "三T無人中滾存率", val: fmtPct(ps.rollover_rate, 1, false), note: `${ps.n_rollover} 次滾存 / ${ps.n_paid} 次派彩`, cls: "gold" },
      { label: "正獎中位數派彩 ($10)", val: fmtHKD(ps.main_median), note: `均值 ${fmtHKD(ps.main_mean)} · 最高 ${fmtHKD(ps.main_max)}`, cls: "" },
      { label: "Top-216 常態理論 EV", val: fmtPct(S.jackpot_sweep[1].crowd_dil_2, 1, true), note: "J=$2M, $2/注（$100/注跌至 +0.4%）", cls: "pos" },
    ];
    document.getElementById("overview-kpis").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-item">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value ${k.cls}">${k.val}</div>
        <div class="kpi-note">${k.note}</div>
      </div>`
      )
      .join("");

    const sw = S.jackpot_sweep;
    charts["ov-ev"] = new Chart(document.getElementById("chart-overview-ev"), {
      type: "line",
      data: {
        labels: sw.map((r) => "$" + r.jackpot_M + "M"),
        datasets: [
          { label: "未計額外擠迫 (單T連乘)", data: sw.map((r) => +(r.naive_nodil * 100).toFixed(1)), borderColor: COLORS.slate, borderDash: [5, 4], borderWidth: 1.8, pointRadius: 0, tension: 0.25 },
          { label: "擠迫修正 · $2/注", data: sw.map((r) => +(r.crowd_dil_2 * 100).toFixed(1)), borderColor: COLORS.turf, backgroundColor: COLORS.turfAlpha, borderWidth: 2.3, pointRadius: 3, tension: 0.25 },
          { label: "擠迫修正 · $10/注", data: sw.map((r) => +(r.crowd_dil_10 * 100).toFixed(1)), borderColor: COLORS.navy, borderWidth: 2, pointRadius: 2.5, tension: 0.25 },
          { label: "擠迫修正 · $100/注", data: sw.map((r) => +(r.crowd_dil_100 * 100).toFixed(1)), borderColor: COLORS.crimson, borderWidth: 2, pointRadius: 2.5, tension: 0.25 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12, padding: 10 } },
          tooltip: { callbacks: { label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y > 0 ? "+" : ""}${ctx.parsed.y}%` } },
        },
        scales: {
          x: { title: { display: true, text: "撥入多寶 J (HK$)" } },
          y: {
            title: { display: true, text: "期望 ROI (%)" },
            ticks: { callback: (v) => v + "%" },
            grid: { color: (c) => (c.tick.value === 0 ? "#9C9688" : COLORS.grid) },
          },
        },
      },
    });

    const btAll = S.backtest_all;
    const structPts = S.struct_all.map((s) => ({ x: s.K, y: +(s.avg_p_main * 100).toFixed(3), label: s.name }));
    charts["ov-cov"] = new Chart(document.getElementById("chart-overview-cov"), {
      type: "line",
      data: {
        datasets: [
          {
            label: "無約束 Top-K (最佳覆蓋)",
            data: btAll.map((r) => ({ x: r.K, y: +(r.avg_p_main * 100).toFixed(3) })),
            borderColor: COLORS.turf,
            backgroundColor: COLORS.turfAlpha,
            borderWidth: 2.3,
            pointRadius: 3.5,
            tension: 0.2,
          },
          {
            type: "scatter",
            label: "傳統複式／馬膽飛",
            data: structPts,
            backgroundColor: COLORS.gold,
            borderColor: "#fff",
            borderWidth: 1.5,
            pointRadius: 7,
            pointStyle: "rectRot",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12, padding: 10 } },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const raw = ctx.raw;
                return raw.label
                  ? `${raw.label}: ${raw.y.toFixed(2)}%`
                  : `Top-${raw.x}: ${raw.y.toFixed(2)}%`;
              },
            },
          },
        },
        scales: {
          x: {
            type: "logarithmic",
            min: 1,
            max: 6000,
            title: { display: true, text: "買入注數 K（對數座標）" },
            ticks: { callback: (v) => ([1, 10, 50, 100, 216, 500, 1000, 5000].includes(v) ? v : "") },
          },
          y: {
            title: { display: true, text: "平均每場正獎命中率 (%)" },
            ticks: { callback: (v) => v + "%" },
          },
        },
      },
    });
  }

  /* -------------------- TAB 2: PAYOUT LEDGER -------------------- */
  let sortCol = "d";
  let sortDir = -1; // desc

  function renderPayouts() {
    // Log-spaced histogram of paid main dividends
    const paidVals = MEETINGS.filter((m) => m.p && m.m > 0).map((m) => m.m);
    const binEdges = [1e4, 5e4, 1e5, 2.5e5, 5e5, 1e6, 2e6, 4e6, 8e6, 1.5e7, 4e7];
    const binLabels = ["1–5萬", "5–10萬", "10–25萬", "25–50萬", "50–100萬", "100–200萬", "200–400萬", "400–800萬", "800–1,500萬", "1,500萬+"];
    const counts = new Array(binLabels.length).fill(0);
    for (const v of paidVals) {
      for (let i = 0; i < binLabels.length; i++) {
        if (v >= binEdges[i] && (i === binLabels.length - 1 || v < binEdges[i + 1])) {
          counts[i]++;
          break;
        }
      }
    }
    charts["div-hist"] = new Chart(document.getElementById("chart-div-hist"), {
      type: "bar",
      data: {
        labels: binLabels,
        datasets: [{ label: "賽日數", data: counts, backgroundColor: COLORS.navy, borderRadius: 3 }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { maxRotation: 30, minRotation: 15 } },
          y: { beginAtZero: true, title: { display: true, text: "賽日數量" } },
        },
      },
    });

    const ps = S.payout_stats;
    const rLabels = ["全部", "沙田 (ST)", "快活谷 (HV)", "2024/25", "2025/26", "2026/27"];
    const rVals = [
      ps.rollover_rate * 100,
      ps.by_venue.ST.rollover_rate * 100,
      ps.by_venue.HV.rollover_rate * 100,
      ps.by_season["2024/25"].rollover_rate * 100,
      ps.by_season["2025/26"].rollover_rate * 100,
      ps.by_season["2026/27"].rollover_rate * 100,
    ].map((x) => +x.toFixed(1));
    charts["rollover"] = new Chart(document.getElementById("chart-rollover"), {
      type: "bar",
      data: {
        labels: rLabels,
        datasets: [
          {
            label: "無人中滾存率 (%)",
            data: rVals,
            backgroundColor: [COLORS.slate, COLORS.turf, COLORS.gold, COLORS.navy, COLORS.navy, COLORS.navy],
            borderRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (ctx) => `${ctx.parsed.y}%` } },
        },
        scales: {
          y: { beginAtZero: true, max: 45, ticks: { callback: (v) => v + "%" } },
        },
      },
    });

    ["filter-season", "filter-venue", "filter-status"].forEach((id) => {
      document.getElementById(id).addEventListener("change", updateLedgerTable);
    });
    document.getElementById("filter-search").addEventListener("input", updateLedgerTable);
    document.querySelectorAll("#ledger-table th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (sortCol === col) sortDir *= -1;
        else {
          sortCol = col;
          sortDir = -1;
        }
        document.querySelectorAll("#ledger-table th.sortable .sort-indicator").forEach((s) => (s.textContent = ""));
        th.querySelector(".sort-indicator").textContent = sortDir === 1 ? "▲" : "▼";
        updateLedgerTable();
      });
    });

    updateLedgerTable();
  }

  function updateLedgerTable() {
    const fS = document.getElementById("filter-season").value;
    const fV = document.getElementById("filter-venue").value;
    const fSt = document.getElementById("filter-status").value;
    const q = document.getElementById("filter-search").value.trim().toLowerCase();

    const rows = MEETINGS.filter((m) => {
      if (fS !== "all" && m.s !== fS) return false;
      if (fV !== "all" && m.v !== fV) return false;
      if (fSt === "paid" && !m.p) return false;
      if (fSt === "rollover" && m.p) return false;
      if (fSt === "cap" && !m.cap) return false;
      if (q && !(m.d.toLowerCase().includes(q) || (m.k || "").toLowerCase().includes(q))) return false;
      return true;
    }).sort((a, b) => {
      const av = a[sortCol] ?? -1;
      const bv = b[sortCol] ?? -1;
      if (typeof av === "string") return av.localeCompare(bv) * sortDir;
      return (av - bv) * sortDir;
    });

    document.getElementById("ledger-count").textContent = `顯示 ${rows.length} / ${MEETINGS.length} 個賽日`;
    document.getElementById("ledger-tbody").innerHTML = rows
      .map((m) => {
        const badge = m.p
          ? `<span class="tag tag-paid">正獎派彩</span>${m.cap ? '<span class="tag tag-cap">1/50上限</span>' : ""}`
          : `<span class="tag tag-roll">滾存</span>`;
        return `
        <tr>
          <td class="num">${m.d}</td>
          <td>${m.s}</td>
          <td>${m.v === "ST" ? "沙田" : "快活谷"}</td>
          <td class="num">R${m.l.join(",")}</td>
          <td>${badge}</td>
          <td class="num">${m.m != null ? "HK$" + fmtInt(m.m) : "—"}</td>
          <td class="num">${m.c != null ? "HK$" + fmtInt(m.c) : "—"}</td>
          <td class="num" style="color:var(--muted)">${m.k || "—"}</td>
        </tr>`;
      })
      .join("");
  }

  /* -------------------- TAB 3: CALIBRATION & CROWDING -------------------- */
  function renderCalibration() {
    const flb = S.flb_table;
    charts["flb"] = new Chart(document.getElementById("chart-flb"), {
      type: "scatter",
      data: {
        datasets: [
          {
            type: "line",
            label: "完美校準線",
            data: [{ x: 0, y: 0 }, { x: 45, y: 45 }],
            borderColor: COLORS.slate,
            borderDash: [4, 4],
            borderWidth: 1.4,
            pointRadius: 0,
          },
          {
            label: "獨贏賠率區間",
            data: flb.map((r) => ({ x: +(r.pred_win * 100).toFixed(2), y: +(r.actual_win * 100).toFixed(2), bin: r.odds_bin, n: r.n })),
            backgroundColor: COLORS.turf,
            pointRadius: flb.map((r) => Math.max(4, Math.min(11, Math.sqrt(r.n) * 0.25))),
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12 } },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const raw = ctx.raw;
                return raw.bin ? `賠率 ${raw.bin} (n=${raw.n}): 隱含 ${raw.x}% / 實際 ${raw.y}%` : "完美校準";
              },
            },
          },
        },
        scales: {
          x: { title: { display: true, text: "市場隱含勝率（%）" }, min: 0, max: 45 },
          y: { title: { display: true, text: "實際勝率（%）" }, min: 0, max: 45 },
        },
      },
    });

    charts["trio-scatter"] = new Chart(document.getElementById("chart-trio-scatter"), {
      type: "scatter",
      data: {
        datasets: [
          {
            type: "line",
            label: "預測 = 實際",
            data: [{ x: 30, y: 30 }, { x: 35000, y: 35000 }],
            borderColor: COLORS.crimson,
            borderDash: [5, 4],
            borderWidth: 1.5,
            pointRadius: 0,
          },
          {
            label: "樣本外賽事 (n=323)",
            data: SCATTER,
            backgroundColor: "rgba(14, 90, 54, 0.45)",
            pointRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12 } },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const r = ctx.raw;
                return r.d ? `${r.d} ${r.v} R${r.r}: 預測 $${fmtInt(r.x)} / 實際 $${fmtInt(r.y)}` : "預測 = 實際";
              },
            },
          },
        },
        scales: {
          x: {
            type: "logarithmic",
            min: 30,
            max: 40000,
            title: { display: true, text: "預測單T派彩 ($10 · 對數)" },
            ticks: { callback: (v) => ([50, 100, 200, 500, 1000, 2000, 5000, 10000, 30000].includes(v) ? "$" + v.toLocaleString("en-US") : "") },
          },
          y: {
            type: "logarithmic",
            min: 30,
            max: 40000,
            title: { display: true, text: "實際單T派彩 ($10 · 對數)" },
            ticks: { callback: (v) => ([50, 100, 200, 500, 1000, 2000, 5000, 10000, 30000].includes(v) ? "$" + v.toLocaleString("en-US") : "") },
          },
        },
      },
    });

    const cq = S.crowding_quintiles;
    const qLabels = ["Q1 大冷", "Q2 中冷", "Q3 中間", "Q4 中熱", "Q5 超熱"];
    charts["crowding"] = new Chart(document.getElementById("chart-crowding"), {
      type: "bar",
      data: {
        labels: qLabels,
        datasets: [
          { label: "單T優勢 (P / m_trio)", data: cq.map((r) => +r.med_p_over_m_trio.toFixed(2)), backgroundColor: COLORS.turf, borderRadius: 3 },
          { label: "實測三T中位倍數 (D×P/10)", data: cq.map((r) => +r.med_actual_over_fair.toFixed(2)), backgroundColor: COLORS.navy, borderRadius: 3 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12 } } },
        scales: {
          y: { beginAtZero: true, max: 2.0, title: { display: true, text: "相對公平值倍數 (×)" } },
        },
      },
    });

    document.getElementById("crowding-tbody").innerHTML = cq
      .map((r, i) => `
      <tr>
        <td><strong>${qLabels[i]}</strong></td>
        <td class="num">${fmtHKD(r.med_div)}</td>
        <td class="num">${r.med_p_over_m_trio.toFixed(2)}×</td>
        <td class="num">${r.med_tt_div_over_trio.toFixed(2)}×</td>
        <td class="num ${r.med_crowd_main > 1.2 ? "val-neg" : ""}">${r.med_crowd_main.toFixed(2)}×</td>
        <td class="num">${r.med_crowd_con.toFixed(2)}×</td>
        <td class="num ${r.mean_actual_over_fair >= 1 ? "val-pos" : "val-neg"}">${r.mean_actual_over_fair.toFixed(2)}×</td>
      </tr>`)
      .join("");

    const mNames = Object.keys(S.models.train);
    document.getElementById("model-comp-tbody").innerHTML = mNames
      .map((nm) => {
        const tr = S.models.train[nm];
        const te = S.models.test[nm];
        const p = tr.params;
        return `
        <tr>
          <td><strong>${nm}</strong></td>
          <td class="num">(${p.g1.toFixed(3)}, ${p.g2.toFixed(3)}, ${p.g3.toFixed(3)})</td>
          <td class="num">${tr.trio_nll.toFixed(4)}</td>
          <td class="num">${te.trio_nll.toFixed(4)}</td>
          <td class="num">${te.win_nll.toFixed(4)}</td>
        </tr>`;
      })
      .join("");

    document.getElementById("flb-tbody").innerHTML = flb
      .map(
        (r) => `
      <tr>
        <td class="num">${r.odds_bin}</td>
        <td class="num">${fmtInt(r.n)}</td>
        <td class="num">${r.avg_odds.toFixed(2)}</td>
        <td class="num">${(r.pred_win * 100).toFixed(1)}%</td>
        <td class="num">${(r.actual_win * 100).toFixed(1)}%</td>
        <td class="num">${(r.actual_top3 * 100).toFixed(1)}%</td>
        <td class="num ${roiClass(r.win_roi)}">${fmtPct(r.win_roi, 1, true)}</td>
      </tr>`
      )
      .join("");
  }

  /* -------------------- TAB 4: LIVE SELF-DILUTION SIMULATOR -------------------- */
  let simState = { J_M: 2.0, T_M: 4.2, autoT: true, K: 216, s: 10, crowd: 1.46 };

  function renderSimulatorInit() {
    const jInput = document.getElementById("sim-jackpot");
    const tInput = document.getElementById("sim-turnover");
    const autoT = document.getElementById("sim-auto-t");
    const cInput = document.getElementById("sim-crowd");

    jInput.addEventListener("input", () => {
      simState.J_M = parseFloat(jInput.value);
      if (simState.autoT) {
        simState.T_M = Math.min(80, +(3.0 + 0.6 * simState.J_M).toFixed(1));
        tInput.value = simState.T_M;
      }
      updateSimulator();
    });
    tInput.addEventListener("input", () => {
      simState.T_M = parseFloat(tInput.value);
      if (simState.autoT) {
        simState.autoT = false;
        autoT.checked = false;
      }
      updateSimulator();
    });
    autoT.addEventListener("change", () => {
      simState.autoT = autoT.checked;
      if (simState.autoT) {
        simState.T_M = Math.min(80, +(3.0 + 0.6 * simState.J_M).toFixed(1));
        tInput.value = simState.T_M;
      }
      updateSimulator();
    });
    cInput.addEventListener("input", () => {
      simState.crowd = parseFloat(cInput.value);
      updateSimulator();
    });

    document.getElementById("sim-k-chips").addEventListener("click", (e) => {
      const b = e.target.closest(".chip-btn");
      if (!b) return;
      simState.K = parseInt(b.dataset.k, 10);
      document.querySelectorAll("#sim-k-chips .chip-btn").forEach((x) => x.classList.toggle("active", x === b));
      updateSimulator();
    });
    document.getElementById("sim-stake-chips").addEventListener("click", (e) => {
      const b = e.target.closest(".chip-btn");
      if (!b) return;
      simState.s = parseFloat(b.dataset.s);
      document.querySelectorAll("#sim-stake-chips .chip-btn").forEach((x) => x.classList.toggle("active", x === b));
      updateSimulator();
    });

    updateSimulator();
  }

  function updateSimulator() {
    document.getElementById("val-jackpot").textContent = `HK$${simState.J_M.toFixed(1)}M`;
    document.getElementById("val-turnover").textContent = `HK$${simState.T_M.toFixed(1)}M`;
    document.getElementById("val-k").textContent = `${simState.K} 注`;
    document.getElementById("val-stake").textContent = `HK$${simState.s} / 注`;
    document.getElementById("val-crowd").textContent = `${simState.crowd.toFixed(2)}×`;

    const res = evalSimEV(simState.J_M * 1e6, simState.T_M * 1e6, simState.K, simState.s, simState.crowd);
    const dragPP = (res.roiDil - res.roiNoDil) * 100;
    const jStar = findBreakEvenJackpot(simState.T_M * 1e6, simState.autoT, simState.K, simState.s, simState.crowd);

    document.getElementById("sim-kpi-cost").textContent = fmtHKD(res.cost);
    document.getElementById("sim-kpi-pool").textContent = `淨正獎池 ${fmtHKD(res.poolMain)}`;

    const elNoDil = document.getElementById("sim-kpi-nodil");
    elNoDil.textContent = fmtPct(res.roiNoDil, 1, true);
    elNoDil.className = "kpi-value " + (res.roiNoDil >= 0 ? "pos" : "neg");

    const elDil = document.getElementById("sim-kpi-dil");
    elDil.textContent = fmtPct(res.roiDil, 1, true);
    elDil.className = "kpi-value " + (res.roiDil >= 0 ? "pos" : "neg");
    document.getElementById("sim-kpi-drag").textContent =
      `自稀釋影響：${dragPP >= 0 ? "+" : ""}${dragPP.toFixed(1)} 個百分點`;

    document.getElementById("sim-kpi-breakeven").textContent =
      jStar === null ? "> $150M" : jStar === 0 ? "HK$0M" : `HK$${jStar.toFixed(1)}M`;
    document.getElementById("sim-kpi-cov").textContent =
      `覆蓋正獎 ${(res.covMain * 100).toFixed(2)}% / 安慰 ${(res.covCon * 100).toFixed(1)}%`;

    const insightEl = document.getElementById("sim-insight");
    if (res.roiDil >= 0.4) {
      insightEl.className = "callout turf";
      insightEl.innerHTML = `<strong>正 EV 區間：</strong>喺 J = HK$${simState.J_M.toFixed(1)}M、總投注額 T = HK$${simState.T_M.toFixed(1)}M 下，買入 Top-${simState.K} 每注 $${simState.s}（總本 ${fmtHKD(res.cost)}）之精確稀釋後 EV 為 <strong>${fmtPct(res.roiDil, 1, true)}</strong>。留意每場命中率只有 <strong>${(res.covMain * 100).toFixed(2)}%</strong>，單季波動極大。`;
    } else if (res.roiDil >= 0) {
      insightEl.className = "callout";
      insightEl.innerHTML = `<strong>邊際微利：</strong>目前設定下 EV 為 <strong>${fmtPct(res.roiDil, 1, true)}</strong>，距離零線好近；若實戰賠率漂移或實際擠迫度高於 ${simState.crowd.toFixed(2)}×，很容易跌回負 EV。`;
    } else {
      insightEl.className = "callout crimson";
      insightEl.innerHTML = `<strong>負 EV 區間：</strong>目前設定預期回報為 <strong>${fmtPct(res.roiDil, 1, true)}</strong>。可以嘗試調高多寶門檻 J、改用 <strong>$2 靈活玩</strong>（減輕自稀釋），或降低擠迫風險。`;
    }

    // Curve 1: EV vs Stake
    const stakes = [2, 10, 20, 50, 100, 200, 500];
    const stakeRois = stakes.map((sv) => +(evalSimEV(simState.J_M * 1e6, simState.T_M * 1e6, simState.K, sv, simState.crowd).roiDil * 100).toFixed(1));
    destroyChart("sim-stake");
    charts["sim-stake"] = new Chart(document.getElementById("chart-sim-stake"), {
      type: "line",
      data: {
        labels: stakes.map((sv) => "$" + sv),
        datasets: [
          {
            label: "稀釋後 EV (%)",
            data: stakeRois,
            borderColor: COLORS.turf,
            backgroundColor: COLORS.turfAlpha,
            fill: true,
            borderWidth: 2.2,
            pointRadius: stakes.map((sv) => (sv === simState.s ? 7 : 3.5)),
            pointBackgroundColor: stakes.map((sv) => (sv === simState.s ? COLORS.gold : COLORS.turf)),
            tension: 0.22,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (ctx) => `${ctx.parsed.y > 0 ? "+" : ""}${ctx.parsed.y}%` } } },
        scales: {
          x: { title: { display: true, text: "每注金額 (HK$)" } },
          y: { ticks: { callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 0 ? "#9C9688" : COLORS.grid) } },
        },
      },
    });

    // Curve 2: EV vs Jackpot
    const js = [0, 2, 5, 10, 15, 20, 30, 40, 60, 80, 100];
    const jRois = js.map((jm) => {
      const T = simState.autoT ? 3e6 + 0.6 * jm * 1e6 : simState.T_M * 1e6;
      return +(evalSimEV(jm * 1e6, T, simState.K, simState.s, simState.crowd).roiDil * 100).toFixed(1);
    });
    destroyChart("sim-jackpot");
    charts["sim-jackpot"] = new Chart(document.getElementById("chart-sim-jackpot"), {
      type: "line",
      data: {
        labels: js.map((jm) => "$" + jm + "M"),
        datasets: [
          {
            label: "稀釋後 EV (%)",
            data: jRois,
            borderColor: COLORS.navy,
            backgroundColor: COLORS.navyAlpha,
            fill: true,
            borderWidth: 2.2,
            pointRadius: 3,
            tension: 0.25,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (ctx) => `${ctx.parsed.y > 0 ? "+" : ""}${ctx.parsed.y}%` } } },
        scales: {
          x: { title: { display: true, text: "多寶金額 J (HK$)" } },
          y: { ticks: { callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 0 ? "#9C9688" : COLORS.grid) } },
        },
      },
    });
  }

  /* -------------------- TAB 5: BACKTEST & VARIANCE -------------------- */
  function renderBacktestTable(slice) {
    const map = { all: S.backtest_all, test: S.backtest_test, train: S.backtest_train };
    document.getElementById("bt-tbody").innerHTML = map[slice]
      .map(
        (r) => `
      <tr>
        <td class="num"><strong>${fmtInt(r.K)}</strong></td>
        <td class="num">$${fmtInt(r.cost_per_mtg_2)} / $${fmtInt(r.cost_per_mtg_10)}</td>
        <td class="num">${(r.avg_p_main * 100).toFixed(2)}%</td>
        <td class="num">${(r.avg_p_con * 100).toFixed(2)}%</td>
        <td class="num">${r.hits_main} / ${r.exp_hits.toFixed(1)}</td>
        <td class="num">${r.hits_con}</td>
        <td class="num ${roiClass(r.roi_nodil_10)}">${fmtPct(r.roi_nodil_10, 1, true)}</td>
        <td class="num ${roiClass(r.roi_dil_2)}">${fmtPct(r.roi_dil_2, 1, true)}</td>
        <td class="num ${roiClass(r.roi_dil_10)}">${fmtPct(r.roi_dil_10, 1, true)}</td>
      </tr>`
      )
      .join("");
  }

  function renderBacktest() {
    renderBacktestTable("all");
    document.getElementById("bt-slice-group").addEventListener("click", (e) => {
      const b = e.target.closest(".seg-btn");
      if (!b) return;
      document.querySelectorAll("#bt-slice-group .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderBacktestTable(b.dataset.slice);
    });

    const st = S.struct_all;
    const btLookup = Object.fromEntries(S.backtest_all.map((r) => [r.K, r]));
    document.getElementById("struct-tbody").innerHTML = st
      .map(
        (s) => `
      <tr>
        <td><strong>${s.name}</strong></td>
        <td class="num">${fmtInt(s.K)}</td>
        <td class="num">${(s.avg_p_main * 100).toFixed(2)}%</td>
        <td class="num">${(s.avg_p_con * 100).toFixed(2)}%</td>
        <td class="num">${s.hits_main} (${s.hits_con})</td>
        <td class="num ${roiClass(s.roi_dil_10)}">${fmtPct(s.roi_dil_10, 1, true)}</td>
      </tr>`
      )
      .join("");

    charts["struct-compare"] = new Chart(document.getElementById("chart-struct-compare"), {
      type: "bar",
      data: {
        labels: ["64 注 (vs 4×4×4)", "216 注 (vs 1B4L×3)", "1000 注 (vs 5×5×5)"],
        datasets: [
          { label: "傳統複式／膽拖", data: st.map((s) => +(s.avg_p_main * 100).toFixed(2)), backgroundColor: COLORS.gold, borderRadius: 3 },
          { label: "無約束 Top-K", data: [64, 216, 1000].map((k) => +(btLookup[k].avg_p_main * 100).toFixed(2)), backgroundColor: COLORS.turf, borderRadius: 3 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12 } } },
        scales: { y: { beginAtZero: true, ticks: { callback: (v) => v + "%" }, title: { display: true, text: "正獎覆蓋率 (%)" } } },
      },
    });

    const mcEntries = Object.entries(S.monte_carlo_season);
    const shortLabels = {
      "Normal $2 Flexi (K=216)": "常態 $2 (K=216)",
      "Normal $10 Unit (K=216)": "常態 $10 (K=216)",
      "Normal $2 Flexi (K=2000)": "常態 $2 (K=2000)",
      "Jackpot $20M $10 (K=216)": "多寶$20M $10 (K=216)",
    };
    document.getElementById("mc-tbody").innerHTML = mcEntries
      .map(
        ([k, v]) => `
      <tr>
        <td><strong>${shortLabels[k] || k}</strong></td>
        <td class="num">${fmtHKD(v.season_cost_hkd)}</td>
        <td class="num">${v.expected_main_hits_per_season.toFixed(2)}</td>
        <td class="num">${(v.prob_zero_main_hits * 100).toFixed(1)}%</td>
        <td class="num val-neg">${(v.prob_lose_money * 100).toFixed(1)}%</td>
        <td class="num ${roiClass(v.median_roi)}">${fmtPct(v.median_roi, 1, true)}</td>
        <td class="num ${roiClass(v.mean_roi)}">${fmtPct(v.mean_roi, 1, true)}</td>
      </tr>`
      )
      .join("");

    charts["mc-bars"] = new Chart(document.getElementById("chart-mc-bars"), {
      type: "bar",
      data: {
        labels: mcEntries.map(([k]) => shortLabels[k] || k),
        datasets: [
          { label: "蝕錢機率 (%)", data: mcEntries.map(([, v]) => +(v.prob_lose_money * 100).toFixed(1)), backgroundColor: COLORS.crimson, borderRadius: 3 },
          { label: "中位 ROI (%)", data: mcEntries.map(([, v]) => +(v.median_roi * 100).toFixed(1)), backgroundColor: COLORS.navy, borderRadius: 3 },
          { label: "均值 ROI (%)", data: mcEntries.map(([, v]) => +(v.mean_roi * 100).toFixed(1)), backgroundColor: COLORS.turf, borderRadius: 3 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12 } } },
        scales: { y: { ticks: { callback: (v) => v + "%" } } },
      },
    });
  }

  /* -------------------- TAB 6: SINGLE TRIO & CASE STUDY -------------------- */
  function renderTrioStatTable(modelKey) {
    const arr = ST.topk_results[modelKey];
    document.getElementById("trio-stat-tbody").innerHTML = arr
      .map(
        (r) => `
      <tr>
        <td class="num"><strong>Top-${r.K}</strong></td>
        <td class="num ${roiClass(r.train.roi)}">${fmtPct(r.train.roi, 1, true)}</td>
        <td class="num ${roiClass(r.test.roi)}">${fmtPct(r.test.roi, 1, true)}</td>
        <td class="num">${r.all.hits} / ${r.all.exp_hits.toFixed(1)}</td>
        <td class="num ${roiClass(r.all.roi)}">${fmtPct(r.all.roi, 1, true)} ± ${(r.all.se * 100).toFixed(1)}%</td>
        <td class="num">${r.all.t_stat >= 0 ? "+" : ""}${r.all.t_stat.toFixed(2)}</td>
      </tr>`
      )
      .join("");
  }

  function renderTrioTab() {
    const disc = ST.topk_results.disc_harville_train;
    charts["trio-roi"] = new Chart(document.getElementById("chart-trio-roi"), {
      type: "bar",
      data: {
        labels: disc.map((r) => "Top-" + r.K),
        datasets: [
          { label: "訓練 260 場", data: disc.map((r) => +(r.train.roi * 100).toFixed(1)), backgroundColor: COLORS.gold, borderRadius: 3 },
          { label: "測試 340 場 (樣本外)", data: disc.map((r) => +(r.test.roi * 100).toFixed(1)), backgroundColor: COLORS.navy, borderRadius: 3 },
          { label: "全 600 場", data: disc.map((r) => +(r.all.roi * 100).toFixed(1)), backgroundColor: COLORS.crimson, borderRadius: 3 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12 } } },
        scales: { y: { ticks: { callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 0 ? "#9C9688" : COLORS.grid) } } },
      },
    });

    const tq = ST.implied_ev_quintiles;
    charts["trio-quint"] = new Chart(document.getElementById("chart-trio-quint"), {
      type: "bar",
      data: {
        labels: ["Q1 大冷", "Q2 中冷", "Q3 中間", "Q4 中熱", "Q5 最熱"],
        datasets: [
          { label: "Naive Harville (誤導)", data: tq.map((r) => +(r.med_ev_h * 100).toFixed(1)), backgroundColor: COLORS.gold, borderRadius: 3 },
          { label: "Discounted Harville (模型隱含中位)", data: tq.map((r) => +(r.med_ev_d * 100).toFixed(1)), backgroundColor: COLORS.turf, borderRadius: 3 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12 } } },
        scales: { y: { ticks: { callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 0 ? "#9C9688" : COLORS.grid) } } },
      },
    });

    renderTrioStatTable("disc_harville_train");
    document.getElementById("trio-model-group").addEventListener("click", (e) => {
      const b = e.target.closest(".seg-btn");
      if (!b) return;
      document.querySelectorAll("#trio-model-group .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderTrioStatTable(b.dataset.tmodel);
    });

    const cs = S.case_study;
    document.getElementById("case-strip").innerHTML = `
      <div class="case-box"><div class="cb-l">賽事日期 / 場地</div><div class="cb-v">${cs.racedate} 沙田 R${cs.legs.join(",")}</div></div>
      <div class="case-box"><div class="cb-l">實際開出組合</div><div class="cb-v">${cs.actual_combo}</div></div>
      <div class="case-box"><div class="cb-l">官方正獎派彩 ($10)</div><div class="cb-v" style="color:var(--turf)">HK$${fmtInt(cs.actual_div)}</div></div>
      <div class="case-box"><div class="cb-l">官方安慰獎 ($10)</div><div class="cb-v">HK$${fmtInt(cs.actual_con)}</div></div>
    `;
    document.getElementById("case-tbody").innerHTML = cs.top10
      .map(
        (r) => `
      <tr>
        <td class="num">#${r.rank}</td>
        <td class="num"><strong>${r.combo}</strong></td>
        <td class="num">${(r.prob * 100).toFixed(4)}%</td>
        <td class="num">${fmtInt(r.one_in)}</td>
        <td class="num">HK$${r.est_pub_hkd_naive.toFixed(0)}</td>
        <td class="num">HK$${r.est_pub_hkd_crowd.toFixed(0)}</td>
        <td class="num">HK$${fmtInt(r.exp_payout_10_crowd)}</td>
        <td class="num ${roiClass(r.ev_roi_10_crowd)}">${fmtPct(r.ev_roi_10_crowd, 1, true)}</td>
      </tr>`
      )
      .join("");
  }

  /* -------------------- TAB 7: DOUBLE TRIO, FIRST 4 & QUARTET -------------------- */
  function renderDtF4Tab() {
    if (!DTF4) return;
    const dt = DTF4.double_trio;
    const fq = DTF4.f4_quartet;
    const f4_j1 = fq.f4_jackpot_sweep_k15.find((x) => x.jackpot_M === 1.0);
    const f4_j2 = fq.f4_jackpot_sweep_k15.find((x) => x.jackpot_M === 2.0);
    const qg = DTF4.models.qt_disc_train;

    const kpis = [
      { label: "孖T有效彩池", val: fmtInt(dt.stats.overall.n_pools), note: `滾存率 ${fmtPct(dt.stats.overall.rollover_rate, 2, false)}（遠低於三T 30.1%）`, cls: "" },
      { label: "孖T正獎中位數 ($10)", val: fmtHKD(dt.stats.overall.main_median), note: `Q5 擠迫 ${dt.crowding_factor_used.toFixed(2)}×（三T 為 1.46×）`, cls: "gold" },
      { label: "四連環／四重彩樣本", val: fmtInt(fq.stats.n_races), note: `MLE g=(${qg.g1.toFixed(2)}, ${qg.g2.toFixed(2)}, ${qg.g3.toFixed(2)}, ${qg.g4.toFixed(2)})`, cls: "" },
      { label: "四連環 Top-15 ($1M / $2M)", val: `${fmtPct(f4_j1.roi_s10, 1, true)} / ${fmtPct(f4_j2.roi_s10, 1, true)}`, note: "命中率 31.6% · 自稀釋僅 ~0.1–0.2pp", cls: "pos" },
    ];
    document.getElementById("dtf4-kpis").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-item">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value ${k.cls}">${k.val}</div>
        <div class="kpi-note">${k.note}</div>
      </div>`
      )
      .join("");

    // DT EV vs Jackpot
    const djs = dt.jackpot_sweep_k100;
    charts["dt-ev"] = new Chart(document.getElementById("chart-dt-ev"), {
      type: "line",
      data: {
        labels: djs.map((r) => "$" + r.jackpot_M + "M"),
        datasets: [
          { label: "無額外擠迫 ($1)", data: djs.map((r) => +(r.roi_nocrowd_s1 * 100).toFixed(1)), borderColor: COLORS.slate, borderDash: [5, 4], borderWidth: 1.8, pointRadius: 0, tension: 0.25 },
          { label: `擠迫 ${dt.crowding_factor_used.toFixed(2)}× · $1 靈活玩`, data: djs.map((r) => +(r.roi_s1 * 100).toFixed(1)), borderColor: COLORS.turf, borderWidth: 2.3, pointRadius: 3.5, tension: 0.25 },
          { label: `擠迫 ${dt.crowding_factor_used.toFixed(2)}× · $10 正注`, data: djs.map((r) => +(r.roi_s10 * 100).toFixed(1)), borderColor: COLORS.navy, borderWidth: 2, pointRadius: 3, tension: 0.25 },
          { label: `擠迫 ${dt.crowding_factor_used.toFixed(2)}× · $50/注`, data: djs.map((r) => +(r.roi_s50 * 100).toFixed(1)), borderColor: COLORS.crimson, borderWidth: 2, pointRadius: 3, tension: 0.25 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12, padding: 8 } } },
        scales: {
          x: { title: { display: true, text: "注入／滾存多寶 J (HK$)" } },
          y: { ticks: { callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 0 ? "#9C9688" : COLORS.grid) } },
        },
      },
    });

    // First 4 EV vs Jackpot
    const fjs = fq.f4_jackpot_sweep_k15;
    charts["f4-ev"] = new Chart(document.getElementById("chart-f4-ev"), {
      type: "line",
      data: {
        labels: fjs.map((r) => "$" + r.jackpot_M + "M"),
        datasets: [
          { label: "$1 靈活玩 (B=$15)", data: fjs.map((r) => +(r.roi_s1 * 100).toFixed(1)), borderColor: COLORS.turf, borderWidth: 2.4, pointRadius: 4, tension: 0.25 },
          { label: "$10 正注 (B=$150)", data: fjs.map((r) => +(r.roi_s10 * 100).toFixed(1)), borderColor: COLORS.navy, borderDash: [4, 3], borderWidth: 2, pointRadius: 3, tension: 0.25 },
          { label: "$100/注 (B=$1,500)", data: fjs.map((r) => +(r.roi_s100 * 100).toFixed(1)), borderColor: COLORS.crimson, borderDash: [2, 2], borderWidth: 2, pointRadius: 3, tension: 0.25 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12, padding: 8 } } },
        scales: {
          x: { title: { display: true, text: "單場多寶注入 J (HK$)" } },
          y: { ticks: { callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 0 ? "#9C9688" : COLORS.grid) } },
        },
      },
    });

    // First 4 & Quartet Quintiles
    const qLbls = ["Q1 大冷", "Q2 中冷", "Q3 中間", "Q4 中熱", "Q5 超熱"];
    charts["f4-quint"] = new Chart(document.getElementById("chart-f4-quint"), {
      type: "bar",
      data: {
        labels: qLbls,
        datasets: [
          { label: "四連環 (Naive 誤導)", data: fq.f4_quintiles.map((r) => +(r.med_ev_n * 100).toFixed(1)), backgroundColor: COLORS.gold, borderRadius: 3 },
          { label: "四連環 (Disc 校準)", data: fq.f4_quintiles.map((r) => +(r.med_ev_d * 100).toFixed(1)), backgroundColor: COLORS.turf, borderRadius: 3 },
          { label: "四重彩 (Disc 校準)", data: fq.qt_quintiles.map((r) => +(r.med_ev_d * 100).toFixed(1)), backgroundColor: COLORS.navy, borderRadius: 3 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12, padding: 8 } } },
        scales: { y: { ticks: { callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 0 ? "#9C9688" : COLORS.grid) } } },
      },
    });

    // Cross-pool comparison
    const rb = DTF4.full_sample_rebate_recheck;
    const q10 = rb.quinella_topk.find((x) => x.K === 10);
    const f4_15 = fq.f4_backtest.all.find((x) => x.K === 15);
    const qt_24 = fq.qt_backtest.all.find((x) => x.K === 24);
    const dt_j0 = djs.find((x) => x.jackpot_M === 0.0);
    const dt_j1 = djs.find((x) => x.jackpot_M === 1.0);
    const trio10 = ST.topk_results.disc_harville_train.find((x) => x.K === 10).all.roi;
    const cmpVals = [
      rb.win_top1_fav.roi_noreb, rb.win_top1_fav.roi_reb10,
      q10.roi_noreb, q10.roi_reb12, trio10, f4_15.roi, qt_24.roi,
      dt_j0.roi_s1, dt_j1.roi_s1, f4_j1.roi_s10,
    ].map((v) => +(v * 100).toFixed(1));
    charts["pool-cmp"] = new Chart(document.getElementById("chart-pool-compare"), {
      type: "bar",
      data: {
        labels: ["Win(無)", "Win(10%)", "Q10(無)", "Q10(12%)", "單T10", "F4-15", "QT-24", "DT(J=0)", "DT($1M)", "F4($1M)"],
        datasets: [
          {
            label: "ROI (%)",
            data: cmpVals,
            backgroundColor: cmpVals.map((v) => (v >= 0 ? COLORS.turf : COLORS.crimson)),
            borderRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (ctx) => `${ctx.parsed.y > 0 ? "+" : ""}${ctx.parsed.y}%` } } },
        scales: { y: { ticks: { callback: (v) => v + "%" }, grid: { color: (c) => (c.tick.value === 0 ? "#9C9688" : COLORS.grid) } } },
      },
    });

    // DT Regime Table
    const regRows = [
      ["全部孖T", dt.stats.overall],
      ["沙田（ST）", dt.stats.by_venue.ST],
      ["快活谷（HV）", dt.stats.by_venue.HV],
      ...Object.entries(dt.stats.by_regime),
    ];
    document.getElementById("dt-regime-tbody").innerHTML = regRows
      .map(
        ([lbl, st]) => `
      <tr>
        <td><strong>${lbl}</strong></td>
        <td class="num">${fmtInt(st.n_pools)}</td>
        <td class="num">${fmtInt(st.n_rollover)}</td>
        <td class="num">${(st.rollover_rate * 100).toFixed(2)}%</td>
        <td class="num">${fmtHKD(st.main_median)}</td>
        <td class="num">${fmtHKD(st.main_mean)}</td>
      </tr>`
      )
      .join("");

    // DT Crowding Table
    document.getElementById("dt-crowd-tbody").innerHTML = dt.crowding_quintiles
      .map(
        (r, i) => `
      <tr>
        <td><strong>${qLbls[i]}</strong></td>
        <td class="num">${fmtHKD(r.med_div)}</td>
        <td class="num">${r.med_p_over_m.toFixed(2)}×</td>
        <td class="num">${r.med_crowd_vs_trio_act.toFixed(2)}×</td>
        <td class="num">${r.med_crowd_vs_trio_mod.toFixed(2)}×</td>
        <td class="num ${r.mean_actual_over_fair >= 1 ? "val-pos" : "val-neg"}">${r.mean_actual_over_fair.toFixed(2)}×</td>
      </tr>`
      )
      .join("");

    // Full-sample rebate recheck table
    const wf = rb.win_top1_fav;
    const rebRows = [
      { name: "獨贏 Top-1 大熱門（10% 回扣）", n: wf.n, r0: wf.roi_noreb, r1: wf.roi_reb10, se: wf.se_reb10, t: wf.t_reb10, te: null },
      ...rb.quinella_topk.map((q) => ({ name: `連贏 Q Top-${q.K}（12% 回扣）`, n: q.n, r0: q.roi_noreb, r1: q.roi_reb12, se: q.se_reb12, t: q.t_stat, te: q.test_reb12 })),
    ];
    document.getElementById("rebate-recheck-tbody").innerHTML = rebRows
      .map(
        (r) => `
      <tr>
        <td><strong>${r.name}</strong></td>
        <td class="num">${fmtInt(r.n)}</td>
        <td class="num ${roiClass(r.r0)}">${fmtPct(r.r0, 1, true)}</td>
        <td class="num ${roiClass(r.r1)}">${fmtPct(r.r1, 1, true)} ± ${(r.se * 100).toFixed(1)}%</td>
        <td class="num">${r.t >= 0 ? "+" : ""}${r.t.toFixed(2)}</td>
        <td class="num ${r.te !== null ? roiClass(r.te) : ""}">${r.te !== null ? fmtPct(r.te, 1, true) : "—"}</td>
      </tr>`
      )
      .join("");
  }

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      Object.values(charts).forEach((c) => c && c.resize());
    }, 100);
  });

  /* -------------------- BOOT -------------------- */
  const hashTab = location.hash.replace("#", "");
  const validTabs = ["overview", "payouts", "calibration", "simulator", "backtest", "trio", "dtf4"];
  activateTab(validTabs.includes(hashTab) ? hashTab : "overview");
})();
