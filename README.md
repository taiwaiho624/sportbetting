# sportbetting

香港賽馬會（HKJC）量化研究與策略回測專案。

## 已完成研究

- **[三T（Triple Trio）勝率推算、歷史派彩與稀釋效應實證研究](reports/triple_trio_study.md)**
  - 數據範圍：2024/25 全季（88 個賽日）、2025/26 全季（88 個賽日）及 2026/27 至今（30 個賽日），共 **206 個本地賽日、618 場三T分關賽事、7,653 匹有效出賽馬**。
  - 內容：HKJC 三T官方規例核驗（25% 抽水、85% 正獎 / 15% 安慰獎、1/50 安慰獎上限、$2 靈活玩細分與不足 $10 正注回撥儲備）、Harville vs Discounted Harville（Lo–Bacon-Shone）校準、公眾單T與三T擠迫系數分析、Top-K 最佳組合 vs 複式/膽拖對比、精確 Poisson 自稀釋公式、15,000 次單季蒙地卡羅風險模擬。
- **[孖T（Double Trio）及四連環／四重彩合併彩池量化研究](reports/dt_f4_study.md)**
  - 數據範圍：同 206 個本地賽日全量賽事，共 **2,014 場賽事（2,007 場含完整賠率）、24,969 筆出賽馬紀錄、944 個孖T彩池**。
  - 內容：4 匹馬 Discounted Harville 校準、孖T擠迫度與滾存率、四連環/四重彩共池驗證與多寶掃描、及 2,000 場全樣本獨贏 10%／連贏 12% 回扣複檢。

## 專案結構

```text
├── data/
│   ├── hkjc_tt_meetings.json      # 206 個本地賽日三T派彩與滾存資料
│   ├── hkjc_tt_races.csv          # 618 場三T分關賽事基本資料與單T派彩
│   ├── hkjc_tt_runners.csv        # 7,699 筆三T分關馬匹名次與最終獨贏賠率
│   ├── hkjc_dt_pools.json         # 944 個本地孖T彩池紀錄（含滾存安慰獎）
│   ├── hkjc_all_races.csv         # 2,014 場本地賽事全彩池派彩與元數據
│   └── hkjc_all_runners.csv       # 24,969 筆全場馬匹名次與最終獨贏賠率
├── scripts/
│   ├── scrape_hkjc_tt.py          # 從 racing.hkjc.com 擷取三T賽果與賠率
│   ├── scrape_hkjc_dt_f4.py       # 斷點續傳擷取全量孖T、四連環、四重彩與賠率
│   ├── analyze_triple_trio.py     # 三T建模、回測、自稀釋模擬與繪圖
│   ├── analyze_single_trio.py     # 單場「單T」（23% 抽水）EV 統計顯著性檢定
│   ├── analyze_dt_f4.py           # 孖T、四連環／四重彩與全樣本回扣分析繪圖
│   └── build_webapp_data.py       # 打包研究結果與模擬 bucket 為 docs/data.js
├── docs/                          # GitHub Pages 互動式靜態網頁應用程式
│   ├── index.html                 # 7 分頁研究儀表板與自稀釋計算機
│   ├── styles.css                 # 版面與視覺系統
│   ├── app.js                     # Chart.js 圖表、表格篩選排序與 Rule 3.7(b) Poisson 計算
│   ├── data.js                    # 打包後的前端數據
│   ├── .nojekyll                  # 略過 GitHub Pages Jekyll 建置
│   └── vendor/chart.umd.min.js    # 本地化 Chart.js v4.4.7
├── monitor_f4/                    # 四連環／四重彩即時 EV 監控 App（本機 Python 後端）
│   ├── engine.py                  # Discounted Harville 定價、HKJC 排位/RSS/賽果擷取與紙上結算
│   ├── server.py                  # 標準庫 ThreadingHTTPServer API 與靜態檔案伺服器
│   └── static/                    # 監控台前端 UI（含本地 Chart.js）
└── reports/
    ├── triple_trio_study.md       # 三T完整研究報告（含單T EV 附錄）
    ├── results_summary.json       # 三T所有量化指標摘要
    ├── single_trio_ev_summary.json # 單T EV 檢定結果摘要
    ├── dt_f4_study.md             # 孖T與四連環／四重彩研究報告
    ├── dt_f4_summary.json         # 孖T與四連環／四重彩指標摘要
    └── figures/                   # 9 張研究圖表（fig1–fig9）
```

## 重現方式

```bash
uv venv .venv
uv pip install --python .venv/bin/python numpy scipy pandas beautifulsoup4 lxml requests matplotlib pypdf
.venv/bin/python scripts/scrape_hkjc_tt.py
.venv/bin/python scripts/analyze_triple_trio.py
.venv/bin/python scripts/analyze_single_trio.py
.venv/bin/python scripts/build_webapp_data.py
```

## 四連環／四重彩即時 EV 監控 App（[`monitor_f4/`](monitor_f4/)）

```bash
.venv/bin/python monitor_f4/server.py --port 8787
# 啟動後於本機瀏覽器開啟 http://127.0.0.1:8787
```

功能：自動讀取 HKJC 下一賽日排位表（`racing.hkjc.com`）、掃描 HKJC Racing News RSS 多寶公告、內置近 24 場真實歷史賽例一鍵重播、支援批次貼上即時獨贏賠率、計算無約束 Top-K 四連環與四重彩 Top-10 參考、精確 Rule 3.7(b) Poisson 自稀釋曲線、唯一利潤極大化注碼 `s*`、精確多結果 `¼-Kelly`、`T < 4J` 溢出警報、Flexi 最低注額檢查，以及紙上模擬注單紀錄與 `resultsall` 一鍵自動結算（僅供監測與模擬，不會自動下注）。

## 互動網頁應用程式

互動式研究儀表板存放於 [`docs/`](docs/)（無需後端伺服器，已部署於 GitHub Pages：<https://taiwaiho624.github.io/sportbetting/>），涵蓋 7 個分頁：總覽、206 賽日派彩紀錄、模型校準與擠迫效應、即時 Rule 3.7(b) Poisson 自稀釋計算機、策略回測與蒙地卡羅風險、單T EV 檢定，以及孖T與四連環／四重彩全量分析。

> 免責聲明：本專案僅供統計建模、組合數學與市場微結構研究參考。
