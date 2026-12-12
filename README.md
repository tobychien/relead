# ReLead 名單回溫代理

**An AI agent that helps tutoring-center sales advisors decide which lost leads to call back, why now, and what to say.**

補教與線上語言學習業靠電話顧問成交，大部分留資名單第一輪不會成交，變成「流失名單」。ReLead 每週自動跑一輪：

1. **讀紀錄**：從 CRM 或試算表匯出的 CSV 讀取名單、試聽紀錄、開信與回訪官網。
2. **萃取原因**：把顧問隨手打的中文備註（「覺得太貴」「年底很忙」「空號」）轉成 7 類拒絕原因。
3. **排序**：回購機率模型算分，空號與明確拒絕標為建議不打。
4. **派發＋話術**：每筆名單附上「為什麼現在打」與建議開場白。
5. **回饋**：顧問回報撥打結果，下週重新訓練。

![顧問工作台原型](docs/screenshot.jpg)

> ⚠️ 本 repo 的資料**全部由程式產生**，不含任何真實客戶資料。模擬結果只用來驗證流程可行，不代表真實成效。

## 快速開始

```bash
pip install -r requirements.txt
python src/simulate.py   # 產生 4.7 萬筆模擬名單、訓練與驗證，CPU 約 10 秒
python src/build.py      # 產生 out/index.html
python src/agent.py --demo   # 代理每週一輪的 12 週示範（約 1–3 分鐘，視電腦而定）
```

用瀏覽器打開 `out/index.html`，有三個分頁：今日撥打清單／運作流程／驗證結果。

## 模擬驗證結果

12 個月模擬名單，前 9 個月訓練、後 3 個月測試（時間切分，不偷看未來）。

| 指標 | 結果 |
|---|---|
| 排序 AUC | 0.82 |
| 分數前 20% 名單涵蓋的成交 | 61% |
| 每月只撥得完 30% 時的成交（3 個月合計）：現行做法（階段固定比例、舊到新） | 155 筆 |
| 同上：較強的規則（階段優先、新到舊、先排除空號與明確拒絕） | 326 筆 |
| 同上：ReLead 排序 | **367 筆**（比較強的規則 +13%） |

穩健性：測試月份 30% 的備註換成訓練沒看過的寫法（整體萃取準確率 91%，是七成舊寫法＋三成新寫法混合後的結果，錯誤會一路影響排序），ReLead 仍比較強的規則多 9.5%（328 → 359 筆，AUC 0.815）。

模擬的成交規則是自己設定的（例如越舊的名單越冷），對「舊到新」的現行做法特別不利，所以請以「較強的規則」和下方公開真實資料為準。

### 備註萃取（手寫測試集）

```bash
python src/eval_notes.py   # → out/notes_eval.json
```

兩份自行撰寫的模擬備註（訓練時沒看過的寫法）：`eval/notes_testset.csv` 140 句用來找問題；`eval/notes_holdout.csv` 70 句在規則護欄定案後才寫，用來確認沒有過度貼合。

| 測試集 | 只有模型 | 模型＋規則護欄 | 漏擋（拒絕／錯號被判可撥） |
|---|---|---|---|
| 140 句 | 73%（95% 區間 66–80%） | 78% | 30% → 20% |
| 70 句保留集 | 61%（50–73%） | 61%（護欄沒有幫助） | 30% → 30% |

結論：字元 n-gram 輕量分類器讀懂中文口語的能力不夠；關鍵詞護欄只貼合了撰寫者自己的用語，在保留集上沒有幫助。工作台會同時顯示原始備註讓顧問確認，正式版的備註萃取要換本地小型語言模型，並用同樣兩份測試集比較。

![累積涵蓋成交曲線（模擬資料）](out/lift.png)

## 公開真實資料驗證

模擬資料一定偏樂觀，所以另外用 [UCI Bank Marketing](https://doi.org/10.24432/C5K306)（葡萄牙銀行電話行銷，41,188 通，CC BY 4.0）檢驗：同樣是顧問打電話、對方買不買，且有「上次聯繫結果」。拿掉通話秒數（打完才知道），依時間前 75% 訓練、後 25% 測試。測試期跨 17 個月，**每個月各自只打得完當月名單的 30%**，逐月比較再加總（階段規則同組內隨機，取 5 個亂數種子平均）。

```bash
python src/validate_public.py   # 自動下載資料到 data/（不進版控）
```

| 情境 | 階段規則（依上次結果） | ReLead 排序 | 階段＋分數 |
|---|---|---|---|
| 全部名單（AUC 0.69） | 1,033 | **1,077（+4%）** | 1,035 |
| 拿掉當月經濟指標 | 1,033 | 1,050（+2%） | 1,053（+2%） |
| 只看之前聯繫過的人（用全部名單訓練） | 552 | 557（+1%） | **568（+3%）** |

結論：真實資料上，單靠排序的增益約 4%，比模擬小很多。穩健度：17 個測試月中 ReLead 有 7 個月成交數高於或等於規則；以月份重抽 1,000 次，提升幅度 95% 區間約 −4%～+14%，仍包含 0，所以 4% 還不能排除是運氣，要靠 A/B 試行確認。對回撥族群，上次結果本身已是強訊號，所以 ReLead 預設採「保留階段順序、同階段內用分數排序」。

> 2026-12-12 修正：舊版把 17 個月的測試名單合在一起挑前 30%，模型會偏向成交率高的月份（等於把撥打量挪到好月份，現實做不到），高估成 +16%。現已改為逐月固定撥打量。

> Data: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0)

## 代理每週自動執行（Agentic）

`src/agent.py` 把整條流程包成每週跑一輪的代理：讀紀錄 → 萃取原因 → 排序 → 標出建議不打（空號、明確拒絕） → 平均分給各顧問，附理由與開場白 → 收回撥結果併入歷史重新訓練，每輪寫出派發表與執行紀錄。

```bash
python src/simulate.py            # 先跑一次：在 data/ 產生模擬名單與備註萃取器
python src/agent.py --demo        # 模擬資料連跑 12 週 → out/agent_demo.json
```

正式執行（檔案格式見 `examples/`，全部是模擬資料）：

```bash
mkdir -p data && cp examples/history.csv data/history.csv   # 第一次：歷史名單＋converted
# Windows 命令提示字元：mkdir data & copy examples\history.csv data\history.csv
python src/agent.py --run --leads examples/leads.csv --feedback examples/feedback.csv --advisors 王,李,陳
# → runs/<時間>/dispatch.csv（顧問、分數、理由、開場白）與 run_log.json
```

- `feedback.csv` 的 `result` 只接受：成交／預約試聽／再考慮／拒絕／未接；只有「成交」記為 1。
- 回饋依 `lead_id` 去重後併入 `data/history.csv`，同一份回饋重跑不會重複計入。
- 每週排程：`run_weekly.bat`（讀 `data\inbox\leads.csv`；`data\inbox\feedback.csv` 有就併入、沒有就跳過；缺名單時只記錄不執行；輸出記到 `runs\agent.log`），註冊指令寫在檔案開頭：
  `schtasks /Create /SC WEEKLY /D MON /ST 08:00 /TN "ReLead weekly" /TR "C:\relead\run_weekly.bat"`

示範結果（模擬資料，每週只拿得到有撥打名單的結果當回饋，撥打量相同）：

| 情境 | 不重訓的固定模型 | 代理每週重訓 | 排序 AUC（前 4 週 → 後 4 週） |
|---|---|---|---|
| 冷啟動：只有 500 筆歷史（5 組抽樣平均） | 297 筆 | **325 筆（+9.4%，範圍 +4.5%～+12.8%，5 組全勝）** | 代理 0.70 → 0.76；固定模型 0.70 → 0.69 |
| 已有 9 個月歷史 | 372 筆 | 372 筆（持平） | 0.81 → 0.82 |

剛導入、歷史資料少的業者，靠每週回饋讓排序 AUC 從 0.70 升到 0.76；歷史資料夠多時，重訓主要是讓模型跟得上變化。

## 技術

| 項目 | 使用 |
|---|---|
| 回購排序 | scikit-learn `HistGradientBoostingClassifier` |
| 備註萃取（目前） | TF-IDF 字元 n-gram ＋ 邏輯迴歸，作為輕量基準 |
| 備註萃取（規劃） | 本地小型語言模型（候選：Google Gemma 3 4B、國科會 TAIDE），4-bit 量化在 CPU 執行 |
| 介面 | 單一 HTML 檔，無外部相依 |

設計原則：**全部在公司內部電腦執行，客戶個資不送到雲端**；不需要 GPU。

## 檔案

```
src/simulate.py    模擬資料產生、模型訓練與驗證 → out/metrics.json、leads_sample.json、lift.png
src/build.py       把結果塞進 template.html → out/index.html
src/template.html  顧問工作台介面
src/validate_public.py  用公開真實資料驗證 → out/public_validation.json
src/eval_notes.py  備註萃取評估（兩份手寫測試集） → out/notes_eval.json
eval/              備註測試集（自行撰寫的模擬備註）
src/agent.py       每週代理（示範／正式執行） → out/agent_demo.json、runs/
src/core.py        共用設定：欄位、拒絕原因、優先理由與開場白
examples/          正式執行的 CSV 範例（模擬資料）
run_weekly.bat     每週排程用批次檔
out/               產出結果（已附上一份，可直接打開）
docs/              截圖
```

## 路線圖

- [x] v1：原型與模擬驗證
- [x] 公開真實資料驗證（UCI Bank Marketing）
- [x] 每週代理 agent.py（排程執行、回饋重訓）
- [x] 中文備註測試集（140＋70 句）
- [ ] v2：換上本地語言模型做備註萃取
- [ ] v3：找合作業者，兩組顧問 A/B 試行 4 週
- [ ] 擴充：LINE／EDM 自動觸達；其他靠電話成交的行業

## 授權

MIT License
