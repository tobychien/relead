# ReLead 名單回溫代理

**An AI agent that helps tutoring-center sales advisors decide which lost leads to call back, why now, and what to say.**

補教與線上語言學習業靠電話顧問成交，大部分留資名單第一輪不會成交，變成「流失名單」。ReLead 每週自動跑一輪：

1. **讀紀錄**：從 CRM 或試算表匯出的 CSV 讀取名單、試聽紀錄、開信與回訪官網。
2. **萃取原因**：把顧問隨手打的中文備註（「覺得太貴」「年底很忙」「空號」）轉成 7 類拒絕原因。
3. **排序**：回購機率模型算分，空號與明確拒絕自動排除。
4. **派發＋話術**：每筆名單附上「為什麼現在打」與建議開場白。
5. **回饋**：顧問回報撥打結果，下週重新訓練。

![顧問工作台原型](docs/screenshot.jpg)

> ⚠️ 本 repo 的資料**全部由程式產生**，不含任何真實客戶資料。模擬結果只用來驗證流程可行，不代表真實成效。

## 快速開始

```bash
pip install -r requirements.txt
python src/simulate.py   # 產生 4.7 萬筆模擬名單、訓練與驗證，CPU 約 10 秒
python src/build.py      # 產生 out/index.html
```

用瀏覽器打開 `out/index.html`，有三個分頁：今日撥打清單／運作流程／驗證結果。

## 模擬驗證結果

12 個月模擬名單，前 9 個月訓練、後 3 個月測試（時間切分，不偷看未來）。

| 指標 | 結果 |
|---|---|
| 排序 AUC | 0.82 |
| 分數前 20% 名單涵蓋的成交 | 61% |
| 每月只撥得完 30% 時的成交（3 個月合計） | 階段比例規則 155 筆 → ReLead 367 筆 |
| 備註萃取：訓練看過的寫法 | 100% |
| 備註萃取：沒看過的新寫法（28 句） | 71% |

新寫法掉到 71%，所以正式版的備註萃取會改用本地小型語言模型。

![累積涵蓋成交曲線（模擬資料）](out/lift.png)

## 公開真實資料驗證

模擬資料一定偏樂觀，所以另外用 [UCI Bank Marketing](https://doi.org/10.24432/C5K306)（葡萄牙銀行電話行銷，41,188 通，CC BY 4.0）檢驗：同樣是顧問打電話、對方買不買，且有「上次聯繫結果」。拿掉通話秒數（打完才知道），依時間前 75% 訓練、後 25% 測試，撥打量固定 30%。

```bash
python src/validate_public.py   # 自動下載資料到 data/（不進版控）
```

| 情境 | 階段規則（依上次結果） | ReLead 排序 | 階段＋分數 |
|---|---|---|---|
| 全部名單（AUC 0.69） | 1,153 | **1,342（+16%）** | 1,230 |
| 拿掉時機訊號（當月經濟指標） | 1,157 | 1,106（−4%） | 1,108 |
| 只看之前聯繫過的人 | 827 | 791（−4%） | 830（+0.4%） |

結論：增益主要來自「什麼時候打」；對回撥族群，上次結果本身已是強訊號。所以 ReLead 把時機訊號列為必要欄位，並預設採「保留階段順序、同階段內用分數排序」。

> Data: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0)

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
out/               產出結果（已附上一份，可直接打開）
docs/              截圖
```

## 路線圖

- [x] v1：原型與模擬驗證
- [x] 公開真實資料驗證（UCI Bank Marketing）
- [ ] v2：自建中文備註測試集，換上本地語言模型做備註萃取
- [ ] v3：找合作業者，兩組顧問 A/B 試行 4 週
- [ ] 擴充：LINE／EDM 自動觸達；其他靠電話成交的行業

## 授權

MIT License
