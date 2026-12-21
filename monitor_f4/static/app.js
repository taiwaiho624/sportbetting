/* HKJC First 4 & Quartet EV Monitor — Frontend App */
(() => {
  const state = {
    sourceMode: "live", // "live" | "preset"
    meeting: { racedate: "", venue: "", venue_zh: "", race_no: 1, available_races: [] },
    raceMeta: { title: "", subtitle: "", label: "" },
    runners: [],
    oddsOrigin: "none", // "none" | "sample" | "manual" | "historical"
    presets: [],
    currentPreset: null,
    spoilerVisible: false,
    analysis: null,
    chartMode: "profit", // "profit" | "roi"
    chart: null,
    trades: [],
    analyzeTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function fmtMoney(v, showSign = false) {
    const n = Number(v || 0);
    const abs = Math.abs(n).toLocaleString("en-HK", { maximumFractionDigits: n % 1 === 0 ? 0 : 1 });
    if (showSign) return (n > 0 ? "+$" : n < 0 ? "-$" : "$") + abs;
    return (n < 0 ? "-$" : "$") + abs;
  }

  function fmtPct(v, digits = 1, showSign = false) {
    const pct = Number(v || 0) * 100;
    const s = pct.toFixed(digits) + "%";
    return showSign && pct > 0 ? "+" + s : s;
  }

  function toast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove("show"), 2600);
  }

  function showNotice(msg) {
    const el = $("noticeBar");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // -------------------- TAB SWITCHING --------------------
  function switchView(view) {
    const isMonitor = view === "monitor";
    $("tabMonitorBtn").classList.toggle("active", isMonitor);
    $("tabLedgerBtn").classList.toggle("active", !isMonitor);
    $("viewMonitor").classList.toggle("active", isMonitor);
    $("viewLedger").classList.toggle("active", !isMonitor);
    if (!isMonitor) {
      loadTrades();
    } else if (state.chart) {
      setTimeout(() => state.chart.resize(), 40);
    }
  }

  // -------------------- DATA LOADERS --------------------
  async function loadLiveRacecard(racedate = null, venue = null, raceNo = 1, force = false) {
    showNotice("");
    $("connStatus").textContent = "載入排位中…";
    const qs = new URLSearchParams();
    if (racedate && venue) {
      qs.set("racedate", racedate);
      qs.set("venue", venue);
      qs.set("race_no", String(raceNo));
    }
    if (force) qs.set("force", "1");

    try {
      const resp = await fetch(`/api/racecard?${qs.toString()}`);
      const data = await resp.json();
      if (!data.ok) {
        $("connStatus").textContent = "排位連線失敗";
        $("connStatus").className = "status-chip";
        showNotice(data.error || "無法讀取 HKJC 排位表");
        return;
      }
      state.sourceMode = "live";
      state.meeting = {
        racedate: data.racedate,
        venue: data.venue,
        venue_zh: data.venue_zh,
        race_no: data.race_no,
        available_races: data.available_races || [1],
      };
      state.raceMeta = {
        title: data.race_title,
        subtitle: [data.race_time, data.course_info, data.class_info].filter(Boolean).join(" · "),
        label: `${data.racedate} ${data.venue_zh} R${data.race_no} · ${data.race_title}`,
      };
      state.runners = data.runners.map((r) => ({ ...r, win_odds: r.win_odds || null, scratched: Boolean(r.scratched) }));
      state.oddsOrigin = "none";
      state.currentPreset = null;

      $("connStatus").textContent = `即時排位 · ${data.racedate}`;
      $("connStatus").className = "status-chip online";
      $("meetingLabel").textContent = `${data.racedate} ${data.venue_zh} (${data.venue})`;
      renderRacePills();
      renderRunners();
      clearOutputsWithHint("HKJC 排位表不附即時賠率：請輸入／貼上獨贏賠率，或按「填入模擬賠率」快速預覽。");
    } catch (err) {
      $("connStatus").textContent = "離線";
      showNotice(`連線伺服器失敗：${err.message}`);
    }
  }

  function renderRacePills() {
    const wrap = $("racePills");
    wrap.innerHTML = "";
    (state.meeting.available_races || []).forEach((rno) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "race-pill" + (rno === state.meeting.race_no ? " active" : "");
      btn.textContent = `R${rno}`;
      btn.addEventListener("click", () => {
        if (rno !== state.meeting.race_no) {
          loadLiveRacecard(state.meeting.racedate, state.meeting.venue, rno, false);
        }
      });
      wrap.appendChild(btn);
    });
  }

  async function loadPresets() {
    try {
      const resp = await fetch("/api/presets");
      const data = await resp.json();
      if (!data.ok) return;
      state.presets = data.presets || [];
      const sel = $("presetSelect");
      sel.innerHTML = state.presets
        .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.label)}</option>`)
        .join("");
    } catch (err) {
      console.error("Failed to load presets:", err);
    }
  }

  async function loadPresetById(id) {
    if (!id) return;
    showNotice("");
    try {
      const resp = await fetch(`/api/presets/${encodeURIComponent(id)}`);
      const data = await resp.json();
      if (!data.ok || !data.preset) {
        showNotice(data.error || "無法載入歷史賽例");
        return;
      }
      const p = data.preset;
      state.sourceMode = "preset";
      state.currentPreset = p;
      state.meeting = {
        racedate: p.racedate,
        venue: p.venue,
        venue_zh: p.venue_zh,
        race_no: p.race_no,
        available_races: [],
      };
      state.raceMeta = {
        title: `${p.venue_zh} R${p.race_no} · ${p.race_class}`,
        subtitle: `${p.racedate} · ${p.course} · ${p.distance}m · ${p.going}`,
        label: p.label,
      };
      state.runners = p.runners.map((r) => ({ ...r }));
      state.oddsOrigin = "historical";
      state.spoilerVisible = false;
      updateSpoiler();

      $("connStatus").textContent = `歷史重播 · ${p.racedate}`;
      $("connStatus").className = "status-chip replay";
      renderRunners();
      scheduleAnalyze(0);
    } catch (err) {
      showNotice(`載入賽例失敗：${err.message}`);
    }
  }

  function updateSpoiler() {
    const btn = $("toggleSpoilerBtn");
    const pill = $("presetSpoiler");
    if (!state.currentPreset || !state.spoilerVisible) {
      btn.textContent = "顯示官方賽果";
      pill.classList.add("hidden");
      return;
    }
    btn.textContent = "隱藏官方賽果";
    const p = state.currentPreset;
    const f4 = p.f4_div ? `F4 ${p.f4_combo} · $${p.f4_div.toLocaleString()}` : "F4 —";
    const qt = p.qt_div ? ` | QT ${p.qt_combo} · $${p.qt_div.toLocaleString()}` : "";
    pill.textContent = f4 + qt;
    pill.classList.remove("hidden");
  }

  async function loadNews(force = false) {
    try {
      const resp = await fetch(`/api/news${force ? "?force=1" : ""}`);
      const data = await resp.json();
      const banner = $("newsBanner");
      const items = data.items || [];
      if (data.has_active_f4_alert) {
        banner.classList.add("has-alert");
        const top = data.f4_alerts[0];
        $("newsHeadline").textContent = `偵測到近 6 日四重彩／四連環多寶公告：${top.title}`;
        $("newsSub").textContent = top.parsed_amounts_M?.length
          ? `提及金額：HK$${top.parsed_amounts_M.join("M / $")}M`
          : "";
      } else {
        banner.classList.remove("has-alert");
        $("newsHeadline").textContent = "近 6 日 HKJC Racing News 未見最新四重彩／四連環多寶公告";
        const latestPrize = items.find((it) => it.is_f4_qt);
        $("newsSub").textContent = latestPrize
          ? `最近相關紀錄（${latestPrize.age_days} 日前）：${latestPrize.title.slice(0, 48)}…`
          : `已掃描 ${items.length} 則最新公告`;
      }

      const drawer = $("newsDrawer");
      if (!items.length) {
        drawer.innerHTML = `<div class="news-item">暫無公告或 RSS 連線失敗。</div>`;
      } else {
        drawer.innerHTML = items.map((it) => {
          const badge = it.is_f4_qt ? (it.is_recent ? " [近期 F4/QT]" : ` [過往 ${it.age_days} 日前]`) : "";
          const hintsHtml = (it.hints || []).length
            ? `<ul class="news-hints">${it.hints.map((h) => `<li>${escapeHtml(h)}</li>`).join("")}</ul>`
            : "";
          return `
            <div class="news-item">
              <div class="news-item-head">
                <a href="${escapeHtml(it.link)}" target="_blank" rel="noopener noreferrer">${escapeHtml(it.title)}${escapeHtml(badge)}</a>
                <span class="news-date">${escapeHtml((it.pub_date || "").slice(0, 22))}</span>
              </div>
              ${hintsHtml}
            </div>`;
        }).join("");
      }
    } catch (err) {
      $("newsHeadline").textContent = "無法掃描 HKJC Racing News RSS";
      $("newsSub").textContent = err.message;
    }
  }

  // -------------------- RUNNERS & ODDS --------------------
  function renderRunners() {
    $("raceTitle").textContent = state.raceMeta.title || "參賽馬匹與獨贏賠率";
    $("raceSubtitle").textContent = state.raceMeta.subtitle || "—";

    const originBadge = $("oddsOriginBadge");
    if (state.oddsOrigin === "sample") {
      originBadge.textContent = "模擬示意賠率";
      originBadge.classList.remove("hidden");
    } else if (state.oddsOrigin === "historical") {
      originBadge.textContent = "歷史最終獨贏賠率";
      originBadge.classList.remove("hidden");
    } else if (state.oddsOrigin === "manual") {
      originBadge.textContent = "手動／即時賠率";
      originBadge.classList.remove("hidden");
    } else {
      originBadge.classList.add("hidden");
    }

    const tbody = $("runnerTbody");
    tbody.innerHTML = "";
    const probMap = {};
    if (state.analysis && state.analysis.ok) {
      (state.analysis.runners || []).forEach((r) => { probMap[r.horse_no] = r.win_prob; });
    }

    state.runners.forEach((r, idx) => {
      const tr = document.createElement("tr");
      if (r.scratched) tr.classList.add("scratched");
      const pVal = probMap[r.horse_no];
      tr.innerHTML = `
        <td class="num"><strong>${r.horse_no}</strong></td>
        <td>
          <div class="horse-name">${escapeHtml(r.horse_name)}</div>
          <div class="horse-meta">${escapeHtml(r.jockey || "—")} · 檔 ${escapeHtml(r.draw || "—")}${r.wt ? ` · ${escapeHtml(r.wt)}磅` : ""}${r.last6 ? ` · ${escapeHtml(r.last6)}` : ""}</div>
        </td>
        <td class="num">
          <input class="odds-input" type="number" step="0.1" min="1.1" placeholder="—" value="${r.win_odds ?? ""}" data-idx="${idx}" ${r.scratched ? "disabled" : ""} aria-label="馬號 ${r.horse_no} 獨贏賠率" />
        </td>
        <td class="num" id="wp-${r.horse_no}">${pVal ? (pVal * 100).toFixed(1) + "%" : "—"}</td>
        <td class="center">
          <input type="checkbox" class="scr-chk" data-idx="${idx}" ${r.scratched ? "checked" : ""} aria-label="馬號 ${r.horse_no} 退賽" />
        </td>
      `;
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll(".odds-input").forEach((inp) => {
      inp.addEventListener("input", (e) => {
        const i = Number(e.target.dataset.idx);
        const v = parseFloat(e.target.value);
        state.runners[i].win_odds = Number.isFinite(v) && v > 1.0 ? v : null;
        if (state.oddsOrigin === "none" || state.oddsOrigin === "sample") {
          state.oddsOrigin = "manual";
          $("oddsOriginBadge").textContent = "手動／即時賠率";
          $("oddsOriginBadge").classList.remove("hidden");
        }
        scheduleAnalyze(200);
      });
    });

    tbody.querySelectorAll(".scr-chk").forEach((chk) => {
      chk.addEventListener("change", (e) => {
        const i = Number(e.target.dataset.idx);
        state.runners[i].scratched = e.target.checked;
        renderRunners();
        scheduleAnalyze(80);
      });
    });
  }

  function applySampleOdds() {
    // Realistic HKJC-like overround ~122% curve for quick preview on pre-race cards
    const template = [3.1, 4.8, 6.5, 8.2, 11.0, 14.0, 18.0, 24.0, 31.0, 42.0, 56.0, 75.0, 99.0, 125.0];
    // Deterministic shuffle per race number so horses vary across R1-R9
    const seed = (state.meeting.race_no || 1) * 7 + state.runners.length;
    const indices = state.runners.map((_, i) => i);
    indices.sort((a, b) => Math.sin((a + 1) * seed * 12.9898) - Math.sin((b + 1) * seed * 12.9898));
    indices.forEach((rIdx, rank) => {
      if (!state.runners[rIdx].scratched) {
        state.runners[rIdx].win_odds = template[Math.min(rank, template.length - 1)];
      }
    });
    state.oddsOrigin = "sample";
    renderRunners();
    scheduleAnalyze(0);
    toast("已填入模擬獨贏賠率（僅供測試計算，非即時真賠率）");
  }

  function parseAndApplyPastedOdds() {
    const raw = $("pasteInput").value.trim();
    if (!raw) return;
    let applied = 0;

    if (raw.includes(":") || raw.includes("=")) {
      const pairs = raw.match(/(\d{1,2})\s*[:=]\s*(\d+(?:\.\d+)?)/g) || [];
      pairs.forEach((pair) => {
        const m = pair.match(/(\d{1,2})\s*[:=]\s*(\d+(?:\.\d+)?)/);
        if (!m) return;
        const hno = Number(m[1]);
        const odds = parseFloat(m[2]);
        const target = state.runners.find((r) => r.horse_no === hno);
        if (target && odds > 1.0) {
          target.win_odds = odds;
          target.scratched = false;
          applied++;
        }
      });
    } else {
      const nums = raw.split(/[\s,;|\n]+/).map(parseFloat).filter((v) => Number.isFinite(v) && v > 1.0);
      state.runners.forEach((r, i) => {
        if (i < nums.length && !r.scratched) {
          r.win_odds = nums[i];
          applied++;
        }
      });
    }

    if (applied > 0) {
      state.oddsOrigin = "manual";
      $("pastePanel").classList.add("hidden");
      renderRunners();
      scheduleAnalyze(0);
      toast(`已套用 ${applied} 匹馬獨贏賠率`);
    } else {
      toast("未能解析賠率，請確認格式");
    }
  }

  // -------------------- ANALYZE ENGINE --------------------
  function scheduleAnalyze(delay = 180) {
    clearTimeout(state.analyzeTimer);
    state.analyzeTimer = setTimeout(runAnalyze, delay);
  }

  function clearOutputsWithHint(hint) {
    state.analysis = null;
    $("overroundBadge").textContent = "Overround —";
    $("verdictCard").className = "verdict-card tone-neutral";
    $("verdictLabel").textContent = "等待輸入賠率";
    $("verdictDetail").textContent = hint;
    ["kpiGross", "kpiRoi", "kpiEvDollars", "kpiSStar", "kpiHit"].forEach((id) => {
      $(id).textContent = "—";
      $(id).className = "kpi-value num";
    });
    $("kpiThreshold").textContent = "4J 門檻：—";
    $("kpiRoiJ0").textContent = "無多寶對照：—";
    $("kpiTicketTotal").textContent = "總注額：—";
    $("kpiBStar").textContent = "總額 B*：—";
    $("kpiKelly").textContent = "¼-Kelly：—";
    $("applySStarBtn").classList.add("hidden");
    $("flexiWarn").classList.add("hidden");
    $("combosTbody").innerHTML = `<tr><td colspan="7" class="empty-cell">${escapeHtml(hint)}</td></tr>`;
    $("qtTbody").innerHTML = `<tr><td colspan="6" class="empty-cell">—</td></tr>`;
    if (state.chart) {
      state.chart.destroy();
      state.chart = null;
    }
  }

  async function runAnalyze() {
    const validCount = state.runners.filter((r) => !r.scratched && r.win_odds && r.win_odds > 1.0).length;
    if (validCount < 4) {
      clearOutputsWithHint(`目前只有 ${validCount} 匹馬有有效賠率（最少需要 4 匹）。`);
      return;
    }

    const payload = {
      runners: state.runners,
      jackpot_M: parseFloat($("inputJ").value) || 0,
      turnover_M: parseFloat($("inputT").value) || 3.9,
      crowd: parseFloat($("inputCrowd").value) || 1.0,
      K: parseInt($("inputK").value, 10) || 15,
      stake_per_line: parseFloat($("inputStake").value) || 10,
      bankroll: parseFloat($("inputBankroll").value) || 100000,
      sort_by: $("comboSort").value,
    };

    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!data.ok) {
        clearOutputsWithHint(data.error || "計算失敗");
        return;
      }
      state.analysis = data;
      renderAnalysis(data);
    } catch (err) {
      showNotice(`計算 API 錯誤：${err.message}`);
    }
  }

  function renderAnalysis(data) {
    const s = data.summary;
    // Update runner win probabilities inline without re-rendering inputs
    (data.runners || []).forEach((r) => {
      const cell = $(`wp-${r.horse_no}`);
      if (cell) cell.textContent = (r.win_prob * 100).toFixed(1) + "%";
    });

    $("overroundBadge").textContent = `Overround ${(s.overround * 100).toFixed(1)}%`;

    // Signal card
    const vc = $("verdictCard");
    vc.className = `verdict-card tone-${s.signal.tone}`;
    $("verdictLabel").textContent = s.signal.label;
    $("verdictDetail").textContent = s.t_lt_4j
      ? `T = $${(s.turnover_dollars / 1e6).toFixed(2)}M < 4J ($${(s.breakeven_turnover_4j / 1e6).toFixed(2)}M)，毛派彩溢出！`
      : `J=$${(s.jackpot_dollars / 1e6).toFixed(2)}M · T=$${(s.turnover_dollars / 1e6).toFixed(2)}M · 擠擁度 ${s.crowd.toFixed(2)}×`;

    // KPIs
    const grossEl = $("kpiGross");
    grossEl.textContent = fmtPct(s.gross_payout_pct, 1);
    grossEl.className = "kpi-value num " + (s.gross_payout_pct >= 1.0 ? "pos" : s.gross_payout_pct >= 0.9 ? "warn" : "");
    $("kpiThreshold").textContent = s.jackpot_dollars > 0 ? `4J 門檻：$${(s.breakeven_turnover_4j / 1e6).toFixed(2)}M` : "無多寶 · 標準 75%";

    const roiEl = $("kpiRoi");
    roiEl.textContent = fmtPct(s.roi, 2, true);
    roiEl.className = "kpi-value num " + (s.roi >= 0.05 ? "pos" : s.roi >= 0 ? "warn" : "neg");
    $("kpiRoiJ0").textContent = `無多寶對照：${fmtPct(s.roi_j0_same_race, 1, true)}`;

    const evEl = $("kpiEvDollars");
    evEl.textContent = fmtMoney(s.ev_dollars, true);
    evEl.className = "kpi-value num " + (s.ev_dollars > 0 ? "pos" : s.ev_dollars < 0 ? "neg" : "");
    $("kpiTicketTotal").textContent = `總額：${s.K} × $${s.stake_per_line.toLocaleString()} = ${fmtMoney(s.total_bet)}`;

    const opt = s.optimal;
    $("kpiSStar").textContent = opt.s_star > 0 ? `$${opt.s_star.toLocaleString()}/注` : "不投注";
    $("kpiBStar").textContent = opt.s_star > 0
      ? `總額 ${fmtMoney(opt.B_star)} · 峰利 ${fmtMoney(opt.ev_dollars, true)}`
      : "目前為負 EV";
    const applyBtn = $("applySStarBtn");
    if (opt.s_star > 0) {
      applyBtn.classList.remove("hidden");
      applyBtn.onclick = () => {
        $("inputStake").value = opt.s_star;
        syncChipActive("inputStake", opt.s_star);
        scheduleAnalyze(0);
      };
    } else {
      applyBtn.classList.add("hidden");
    }

    $("kpiHit").textContent = `${fmtPct(s.hit_prob, 1)} · 1 in ${(1 / Math.max(1e-9, s.hit_prob)).toFixed(1)}`;
    $("kpiKelly").textContent = s.kelly.quarter_s > 0
      ? `¼-Kelly：$${s.kelly.quarter_s.toLocaleString()}/注 (${fmtMoney(s.kelly.quarter_B)})`
      : "¼-Kelly：$0（負 EV）";

    // Flexi Warning
    const fw = $("flexiWarn");
    if (!s.flexi_valid && s.flexi_msg) {
      fw.textContent = s.flexi_msg;
      fw.classList.remove("hidden");
    } else {
      fw.classList.add("hidden");
    }

    // Model param note
    const mp = data.params;
    $("modelParamNote").textContent = `g = (${mp.g1.toFixed(2)}, ${mp.g2.toFixed(2)}, ${mp.g3.toFixed(2)}, ${mp.g4.toFixed(2)})`;

    // First 4 combos table
    $("combosTbody").innerHTML = (data.combos || []).map((c) => {
      const evClass = c.ev_line_pct >= 0.05 ? "pos" : c.ev_line_pct < 0 ? "neg" : "neutral";
      return `
        <tr>
          <td class="num">${c.rank}</td>
          <td><span class="combo-pill">${escapeHtml(c.combo_str)}</span></td>
          <td><div class="horses-sub" title="${escapeHtml(c.horses.join(" / "))}">${escapeHtml(c.horses.join(" · "))}</div></td>
          <td class="num">${(c.prob * 100).toFixed(2)}% <span style="color:var(--muted)">(1:${c.one_in.toFixed(0)})</span></td>
          <td class="num">${fmtMoney(c.public_dollars)}</td>
          <td class="num">${fmtMoney(c.pred_div10_diluted)}</td>
          <td class="num"><span class="ev-pill ${evClass}">${fmtPct(c.ev_line_pct, 1, true)}</span></td>
        </tr>
      `;
    }).join("");

    // Quartet reference table
    $("qtTbody").innerHTML = (data.quartet_ref || []).map((q) => `
      <tr>
        <td class="num">${q.rank}</td>
        <td><span class="combo-pill">${escapeHtml(q.combo_str)}</span></td>
        <td class="num">${(q.prob * 100).toFixed(3)}%</td>
        <td class="num">${Number(q.one_in).toLocaleString()}</td>
        <td class="num">${fmtMoney(q.fair_div10)}</td>
        <td class="num">${q.qt_f4_ratio.toFixed(1)}×</td>
      </tr>
    `).join("");

    renderDilutionChart(data);
  }

  function renderDilutionChart(data) {
    if (typeof Chart === "undefined") return;
    const sweep = data.sweep || [];
    const labels = sweep.map((d) => `$${d.stake_per_line >= 1000 ? d.stake_per_line / 1000 + "k" : d.stake_per_line}`);
    const isProfit = state.chartMode === "profit";
    const values = sweep.map((d) => (isProfit ? d.ev_dollars : Number((d.roi * 100).toFixed(2))));
    const zeroLine = sweep.map(() => 0);

    const curS = data.summary.stake_per_line;
    const optS = data.summary.optimal.s_star;

    const pointColors = sweep.map((d) => {
      if (optS > 0 && Math.abs(Math.log(d.stake_per_line / optS)) < 0.35) return "#9a7222";
      if (Math.abs(Math.log(d.stake_per_line / curS)) < 0.25) return "#1e3a5f";
      return d.ev_dollars >= 0 ? "#0e5a36" : "#a62b2b";
    });
    const pointRadii = sweep.map((d) => {
      if (optS > 0 && Math.abs(Math.log(d.stake_per_line / optS)) < 0.35) return 6.5;
      if (Math.abs(Math.log(d.stake_per_line / curS)) < 0.25) return 6;
      return 3.5;
    });

    const ctx = $("dilutionChart").getContext("2d");
    if (state.chart) state.chart.destroy();

    state.chart = new Chart(ctx, {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: isProfit ? "預期淨利潤 (HK$)" : "預期 ROI (%)",
            data: values,
            borderColor: "#0e5a36",
            backgroundColor: "rgba(14, 90, 54, 0.08)",
            borderWidth: 2.2,
            fill: true,
            tension: 0.25,
            pointBackgroundColor: pointColors,
            pointBorderColor: "#ffffff",
            pointBorderWidth: 1.5,
            pointRadius: pointRadii,
            pointHoverRadius: 7,
          },
          {
            label: "損益平衡線 (0)",
            data: zeroLine,
            borderColor: "rgba(98, 104, 115, 0.55)",
            borderDash: [5, 5],
            borderWidth: 1.2,
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "top",
            align: "end",
            labels: { boxWidth: 12, font: { size: 11 } },
          },
          tooltip: {
            callbacks: {
              title: (items) => {
                const idx = items[0].dataIndex;
                const d = sweep[idx];
                return `每注 $${d.stake_per_line.toLocaleString()} · 總額 ${fmtMoney(d.total_bet)}${d.flexi_valid ? "" : " (未符 Flexi)"}`;
              },
              label: (item) => {
                if (item.datasetIndex === 1) return null;
                const d = sweep[item.dataIndex];
                return `預期淨利：${fmtMoney(d.ev_dollars, true)} · ROI：${fmtPct(d.roi, 2, true)}`;
              },
            },
          },
        },
        scales: {
          x: {
            title: { display: true, text: "每注注碼 s (HK$)", font: { size: 11 } },
            grid: { display: false },
          },
          y: {
            title: { display: true, text: isProfit ? "單場預期淨利 (HK$)" : "預期 ROI (%)", font: { size: 11 } },
            grid: { color: "rgba(226, 223, 215, 0.7)" },
            ticks: {
              callback: (v) => (isProfit ? `$${Number(v).toLocaleString()}` : `${v}%`),
            },
          },
        },
      },
    });
  }

  // -------------------- TICKET COPY & PAPER TRADES --------------------
  function copyCombos() {
    if (!state.analysis || !state.analysis.combos?.length) {
      toast("沒有可複製的注項");
      return;
    }
    const s = state.analysis.summary;
    const header = `${state.raceMeta.label} | Top-${s.K} 四連環 × $${s.stake_per_line} (共 ${fmtMoney(s.total_bet)}) | 預期 ROI ${fmtPct(s.roi, 1, true)}`;
    const lines = state.analysis.combos.map((c) => `${c.combo_str}`);
    const text = [header, ...lines].join("\n");
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => toast(`已複製 ${lines.length} 組注項`)).catch(() => fallbackCopy(text));
    } else {
      fallbackCopy(text);
    }
  }

  function fallbackCopy(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
    toast("已複製注項清單");
  }

  async function recordPaperTrade() {
    if (!state.analysis || !state.analysis.ok) {
      toast("請先計算有效分析結果");
      return;
    }
    const s = state.analysis.summary;
    const payload = {
      racedate: state.meeting.racedate,
      venue: state.meeting.venue,
      race_no: state.meeting.race_no,
      label: state.raceMeta.label,
      source: state.sourceMode === "preset" ? "replay" : (state.oddsOrigin === "sample" ? "live_sample" : "live"),
      jackpot_dollars: s.jackpot_dollars,
      turnover_dollars: s.turnover_dollars,
      crowd: s.crowd,
      stake_per_line: s.stake_per_line,
      hit_prob: s.hit_prob,
      pred_roi: s.roi,
      pred_ev_dollars: s.ev_dollars,
      combos: state.analysis.combos.map((c) => c.combo_str),
    };
    try {
      const resp = await fetch("/api/trades", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!data.ok) {
        toast(data.error || "記錄失敗");
        return;
      }
      updateLedgerBadge(data.summary.total_trades);
      toast(`已記錄模擬注單：${s.K} × $${s.stake_per_line}`);
    } catch (err) {
      toast(`記錄錯誤：${err.message}`);
    }
  }

  function updateLedgerBadge(count) {
    $("ledgerBadge").textContent = String(count || 0);
  }

  async function loadTrades() {
    try {
      const resp = await fetch("/api/trades");
      const data = await resp.json();
      if (!data.ok) return;
      renderLedger(data.trades || [], data.summary || {});
    } catch (err) {
      console.error("loadTrades err:", err);
    }
  }

  async function settleAllTrades() {
    $("settleAllBtn").disabled = true;
    $("settleAllBtn").textContent = "核對中…";
    try {
      const resp = await fetch("/api/trades/settle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await resp.json();
      renderLedger(data.trades || [], data.summary || {});
      if (data.settled_now > 0) {
        toast(`成功結算 ${data.settled_now} 筆注單！`);
      } else {
        toast("暫無新賽果可結算（待賽事完成後再試）");
      }
    } catch (err) {
      toast(`結算失敗：${err.message}`);
    } finally {
      $("settleAllBtn").disabled = false;
      $("settleAllBtn").textContent = "一鍵核對賽果";
    }
  }

  function renderLedger(trades, sum) {
    updateLedgerBadge(sum.total_trades);
    $("lgCount").textContent = `${sum.settled_count || 0} / ${sum.total_trades || 0}`;
    $("lgPending").textContent = `待結算：${sum.pending_count || 0}`;
    $("lgHits").textContent = `${sum.hits || 0} / ${(sum.exp_hits || 0).toFixed(2)}`;
    $("lgStaked").textContent = fmtMoney(sum.total_staked || 0);
    $("lgPayout").textContent = `總派彩：${fmtMoney(sum.total_payout || 0)}`;

    const pnlEl = $("lgPnl");
    pnlEl.textContent = fmtMoney(sum.realized_pnl || 0, true);
    pnlEl.className = "kpi-value num " + ((sum.realized_pnl || 0) > 0 ? "pos" : (sum.realized_pnl || 0) < 0 ? "neg" : "");
    $("lgRoi").textContent = `ROI：${fmtPct(sum.realized_roi || 0, 1, true)}`;

    const ppEl = $("lgPredPnl");
    ppEl.textContent = fmtMoney(sum.pred_pnl || 0, true);
    ppEl.className = "kpi-value num " + ((sum.pred_pnl || 0) > 0 ? "pos" : (sum.pred_pnl || 0) < 0 ? "neg" : "");
    $("lgPredRoi").textContent = `預測 ROI：${fmtPct(sum.pred_roi || 0, 1, true)}`;

    const tbody = $("ledgerTbody");
    if (!trades.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">暫無模擬注單紀錄。於「監控計算台」按下「記錄模擬注單」即可開始追蹤。</td></tr>`;
      return;
    }

    tbody.innerHTML = trades.map((t) => {
      const statusHtml = t.status === "settled"
        ? (t.hit ? `<span class="status-pill hit">已命中</span>` : `<span class="status-pill miss">未中</span>`)
        : `<span class="status-pill pending">待賽果</span>`;
      const srcTag = t.source === "replay" ? "重播" : t.source === "live_sample" ? "模擬賠率" : "即時";
      let resHtml = "—";
      if (t.status === "settled" && t.result) {
        const w = (t.result.f4_winners || [])[0];
        if (t.result.f4_refund) resHtml = "退款";
        else if (w) resHtml = `<span class="combo-pill">${escapeHtml(w.combo)}</span><div class="horse-meta">$${Number(w.div).toLocaleString()}</div>`;
      }
      const pnlHtml = t.status === "settled"
        ? `<div>${fmtMoney(t.official_payout)}</div><div class="${t.pnl >= 0 ? "pos" : "neg"}" style="font-weight:600;color:${t.pnl >= 0 ? "var(--turf)" : "var(--crimson)"}">${fmtMoney(t.pnl, true)}</div>`
        : "—";
      return `
        <tr>
          <td>
            <div class="horse-name">${escapeHtml(t.label || `${t.racedate} ${t.venue} R${t.race_no}`)}</div>
            <div class="horse-meta">${escapeHtml(srcTag)} · ${escapeHtml((t.created_at || "").slice(0, 16).replace("T", " "))}</div>
          </td>
          <td>${statusHtml}</td>
          <td class="num">J$${(t.jackpot_dollars / 1e6).toFixed(1)}M / T$${(t.turnover_dollars / 1e6).toFixed(1)}M</td>
          <td class="num">${t.K} × $${t.stake_per_line}<div class="horse-meta">${fmtMoney(t.total_bet)}</div></td>
          <td class="num">${(t.hit_prob * 100).toFixed(1)}% · ${fmtPct(t.pred_roi, 1, true)}</td>
          <td>${resHtml}</td>
          <td class="num">${pnlHtml}</td>
          <td class="center"><button type="button" class="del-btn" data-id="${escapeHtml(t.id)}">刪除</button></td>
        </tr>
      `;
    }).join("");

    tbody.querySelectorAll(".del-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.id;
        await fetch(`/api/trades/${encodeURIComponent(id)}`, { method: "DELETE" });
        loadTrades();
        toast("已刪除該筆紀錄");
      });
    });
  }

  // -------------------- UI BINDINGS --------------------
  function syncChipActive(targetId, val) {
    document.querySelectorAll(`.chip-row[data-target="${targetId}"] .chip`).forEach((c) => {
      c.classList.toggle("active", Math.abs(parseFloat(c.dataset.val) - Number(val)) < 1e-6);
    });
  }

  function bindEvents() {
    $("tabMonitorBtn").addEventListener("click", () => switchView("monitor"));
    $("tabLedgerBtn").addEventListener("click", () => switchView("ledger"));

    $("srcLiveBtn").addEventListener("click", () => {
      $("srcLiveBtn").classList.add("active");
      $("srcPresetBtn").classList.remove("active");
      $("liveControls").classList.remove("hidden");
      $("presetControls").classList.add("hidden");
      loadLiveRacecard(state.meeting.racedate || null, state.meeting.venue || null, state.meeting.race_no || 1, false);
    });

    $("srcPresetBtn").addEventListener("click", async () => {
      $("srcPresetBtn").classList.add("active");
      $("srcLiveBtn").classList.remove("active");
      $("presetControls").classList.remove("hidden");
      $("liveControls").classList.add("hidden");
      if (!state.presets.length) await loadPresets();
      const sel = $("presetSelect");
      if (sel.value) loadPresetById(sel.value);
    });

    $("refreshLiveBtn").addEventListener("click", () => {
      loadLiveRacecard(state.meeting.racedate || null, state.meeting.venue || null, state.meeting.race_no || 1, true);
    });

    $("presetSelect").addEventListener("change", (e) => loadPresetById(e.target.value));
    $("toggleSpoilerBtn").addEventListener("click", () => {
      state.spoilerVisible = !state.spoilerVisible;
      updateSpoiler();
    });

    $("toggleNewsBtn").addEventListener("click", () => {
      const hidden = $("newsDrawer").classList.toggle("hidden");
      $("toggleNewsBtn").textContent = hidden ? "展開公告" : "收起公告";
    });
    $("refreshNewsBtn").addEventListener("click", () => loadNews(true));

    // Chips
    document.querySelectorAll(".chip-row .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const targetId = chip.parentElement.dataset.target;
        const val = chip.dataset.val;
        $(targetId).value = val;
        syncChipActive(targetId, val);
        scheduleAnalyze(60);
      });
    });

    ["inputJ", "inputT", "inputStake", "inputBankroll"].forEach((id) => {
      $(id).addEventListener("input", () => {
        syncChipActive(id, $(id).value);
        scheduleAnalyze(180);
      });
    });

    $("inputCrowd").addEventListener("input", () => {
      $("crowdVal").textContent = `${parseFloat($("inputCrowd").value).toFixed(2)}×`;
      scheduleAnalyze(150);
    });

    $("autoPoolBtn").addEventListener("click", () => {
      const j = parseFloat($("inputJ").value) || 0;
      const t = (2.8 + 1.1 * j).toFixed(1);
      $("inputT").value = t;
      syncChipActive("inputT", t);
      scheduleAnalyze(40);
      toast(`已按經驗公式填入 T = $${t}M`);
    });

    $("togglePasteBtn").addEventListener("click", () => $("pastePanel").classList.toggle("hidden"));
    $("cancelPasteBtn").addEventListener("click", () => $("pastePanel").classList.add("hidden"));
    $("applyPasteBtn").addEventListener("click", parseAndApplyPastedOdds);
    $("sampleOddsBtn").addEventListener("click", applySampleOdds);

    $("comboSort").addEventListener("change", () => scheduleAnalyze(0));
    $("copyCombosBtn").addEventListener("click", copyCombos);
    $("recordTradeBtn").addEventListener("click", recordPaperTrade);
    $("settleAllBtn").addEventListener("click", settleAllTrades);

    $("chartProfitBtn").addEventListener("click", () => {
      state.chartMode = "profit";
      $("chartProfitBtn").classList.add("active");
      $("chartRoiBtn").classList.remove("active");
      if (state.analysis) renderDilutionChart(state.analysis);
    });
    $("chartRoiBtn").addEventListener("click", () => {
      state.chartMode = "roi";
      $("chartRoiBtn").classList.add("active");
      $("chartProfitBtn").classList.remove("active");
      if (state.analysis) renderDilutionChart(state.analysis);
    });

    let resizeTimer;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.chart) state.chart.resize();
      }, 140);
    });
  }

  async function init() {
    bindEvents();
    await Promise.all([loadLiveRacecard(), loadPresets(), loadNews(), loadTrades()]);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
