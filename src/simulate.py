"""
ReLead 名單回溫代理 — 模擬資料技術驗證
---------------------------------------------
全部資料都是程式產生的模擬名單，沒有任何真實客戶資料。
目的：在拿到公司去識別資料前，先驗證整條流程（備註萃取 → 回購機率排序 → 同樣撥打量下多救回幾筆）跑得通。

輸出（同資料夾 out/）：
  metrics.json      各項驗證數字
  leads_sample.json 原型網頁用的 300 筆模擬名單（含分數與理由）
  lift.png          前 X% 名單涵蓋多少成交（模型 vs 現行規則）
執行：python src/simulate.py   （CPU，約 10 秒）
"""
import json, os, random, sys
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

SEED = 2027
rng = np.random.default_rng(SEED)
random.seed(SEED)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
from core import reasons_for, opener_for
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 產生模擬名單（12 個月，每月約 4,000 筆流失名單） ----------
MONTHS = 12
PER_MONTH = 4000
STAGES = ["名單未有效", "有效未試聽", "試聽未成交"]
STAGE_P = [0.30, 0.38, 0.32]
SOURCES = ["社群", "廣告", "學員推薦", "官網自然"]
SOURCE_P = [0.30, 0.35, 0.15, 0.20]
GOALS = ["職場升遷", "出國", "考試", "興趣"]
REASONS = ["價格考量", "時間太忙", "已在別處學", "不需要", "空號錯號", "還在考慮", "多次未接"]

# 每種原因的備註寫法（模擬顧問隨手打的紀錄，含口語、錯字、縮寫）
NOTE_TPL = {
    "價格考量": ["覺得太貴 想等優惠", "預算不夠 問有沒有分期", "說價格比別家高", "嫌貴，有活動再通知", "$太高 先不要"],
    "時間太忙": ["最近加班很忙 過陣子再說", "工作忙沒時間上課", "小孩剛出生沒空", "年底很忙 明年再聯絡", "忙 下個月再打"],
    "已在別處學": ["已經在上別家的課", "報了實體補習班", "公司有提供英文課", "在用其他app學", "朋友介紹別家 已報名"],
    "不需要": ["說不需要了", "沒興趣 請不要再打", "不需要 已婉拒", "不用了謝謝", "表示目前沒需求"],
    "空號錯號": ["空號", "電話錯誤 非本人", "號碼停用", "打過去是別人", "空號 email也退信"],
    "還在考慮": ["要跟家人討論", "考慮中 下週回覆", "想再比較看看", "還在想 先寄資料", "猶豫要不要報 問了很多問題"],
    "多次未接": ["未接", "打三次都沒接", "未接 留言", "響很久沒人接", "轉語音信箱"],
}

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

rows = []
lead_id = 0
for m in range(1, MONTHS + 1):
    n = int(PER_MONTH * rng.uniform(0.9, 1.1))
    promo = 1 if m in (6, 11, 12) else 0          # 大檔期（年中、雙十一、年底）
    for _ in range(n):
        lead_id += 1
        stage = rng.choice(STAGES, p=STAGE_P)
        source = rng.choice(SOURCES, p=SOURCE_P)
        goal = rng.choice(GOALS, p=[0.40, 0.25, 0.20, 0.15])
        age = int(np.clip(rng.normal(29, 6), 18, 55))
        prior_calls = int(np.clip(rng.poisson(2.2), 0, 9))
        days_since = int(rng.integers(90, 300))      # 名單進來多久（流失後至少 3 個月才回撥）
        edm_open = int(rng.random() < (0.35 if stage == "試聽未成交" else 0.22))
        site_visit = int(rng.random() < (0.18 + 0.12 * edm_open))
        reason_p = {
            "名單未有效": [0.08, 0.10, 0.07, 0.10, 0.20, 0.05, 0.40],
            "有效未試聽": [0.16, 0.22, 0.12, 0.14, 0.04, 0.17, 0.15],
            "試聽未成交": [0.30, 0.20, 0.12, 0.10, 0.02, 0.20, 0.06],
        }[stage]
        reason = rng.choice(REASONS, p=reason_p)
        note = random.choice(NOTE_TPL[reason])
        # 部分備註附加雜訊字
        if rng.random() < 0.3:
            note += random.choice([" 2nd call", " /A", " ...", " 再追", " ok"])

        # ---- 真實（隱藏）成交機率：模型看不到這條公式 ----
        z = -4.6
        z += {"名單未有效": -0.6, "有效未試聽": 0.2, "試聽未成交": 0.9}[stage]
        z += {"社群": 0.0, "廣告": -0.25, "學員推薦": 0.55, "官網自然": 0.2}[source]
        z += {"職場升遷": 0.25, "出國": 0.3, "考試": 0.1, "興趣": -0.2}[goal]
        z += {"價格考量": 0.55, "時間太忙": 0.35, "已在別處學": -0.9, "不需要": -1.3,
              "空號錯號": -2.5, "還在考慮": 0.8, "多次未接": -0.4}[reason]
        z += 0.9 * edm_open + 0.7 * site_visit
        z += -0.004 * (days_since - 90)              # 越久越冷
        z += -0.12 * max(prior_calls - 3, 0)           # 打太多次會反感
        z += 0.45 * promo
        z += 0.6 * promo * (reason == "價格考量")      # 價格型在檔期特別有反應
        z += 0.5 * (reason == "時間太忙") * (days_since > 180)  # 忙碌型過一陣子再打較好
        z += rng.normal(0, 0.35)
        p = sigmoid(z)
        y = int(rng.random() < p)
        rows.append(dict(lead_id=f"L{lead_id:06d}", month=m, stage=stage, source=source, goal=goal,
                         age=age, prior_calls=prior_calls, days_since=days_since, edm_open=edm_open,
                         site_visit=site_visit, promo=promo, reason=reason, note=note, converted=y))

df = pd.DataFrame(rows)

# ---------- 2. 備註萃取：輕量文字分類（CPU、模型 < 1MB） ----------
# 正式版用本地小型語言模型做結構化萃取；這裡用字元 n-gram 分類器當輕量基準。
# 為了不高估，測試集用「訓練時沒看過的寫法」：每類另寫 4 種新說法。
UNSEEN = {
    "價格考量": ["學費負擔有點重", "等有折扣再說", "比較後覺得CP值不高", "要存錢 之後再看"],
    "時間太忙": ["換工作中 先緩緩", "最近出差多", "期末考很忙", "輪班 時間不固定"],
    "已在別處學": ["上了線上家教", "買了別的課程", "公司內訓有英文", "已經找到老師"],
    "不需要": ["英文夠用了", "請勿再聯繫", "不考慮", "家人說不用"],
    "空號錯號": ["號碼有誤", "此號碼未啟用", "接通是公司總機 查無此人", "電話少一碼"],
    "還在考慮": ["先看看課表", "週末跟老婆商量", "想先試聽別家再決定", "說會再想想"],
    "多次未接": ["沒人接聽", "連續未接 傳簡訊", "直接掛斷", "無人回應"],
}
unseen = [(n, k) for k, v in UNSEEN.items() for n in v]
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2)
note_train = df["month"] <= 9                     # 只用訓練月份的備註訓練萃取器
Xn_train = vec.fit_transform(df.loc[note_train, "note"])
clf_note = LogisticRegression(max_iter=2000)
clf_note.fit(Xn_train, df.loc[note_train, "reason"])
seen_acc = accuracy_score(df.loc[note_train, "reason"], clf_note.predict(Xn_train))
r_pred = clf_note.predict(vec.transform([n for n, _ in unseen]))
note_acc = accuracy_score([k for _, k in unseen], r_pred)
note_f1 = f1_score([k for _, k in unseen], r_pred, average="macro")
df["reason_ai"] = clf_note.predict(vec.transform(df["note"]))

# ---------- 3. 回購機率模型：前 9 個月訓練，後 3 個月測試（時間切分，避免偷看未來） ----------
FEATS = ["stage", "source", "goal", "age", "prior_calls", "days_since", "edm_open", "site_visit", "promo", "reason_ai"]
X = pd.get_dummies(df[FEATS], columns=["stage", "source", "goal", "reason_ai"], dtype=int)
train = df["month"] <= 9
test = ~train
model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED)
model.fit(X[train], df.loc[train, "converted"])
df.loc[test, "score"] = model.predict_proba(X[test])[:, 1]
auc = roc_auc_score(df.loc[test, "converted"], df.loc[test, "score"])

# ---------- 4. 同樣撥打量比較：模型排序 vs 現行規則 ----------
# 對照組「階段比例規則」：依階段固定比例派發（示意 12%／38%／50%），各類內依派單日由舊到新。
# 顧問的主要時間在新名單，流失名單只能用剩下的時間撥；假設每月只撥得完池子的 30%。
CAP_RATIO = 0.30
CAP = int(PER_MONTH * CAP_RATIO)
QUOTA = {"名單未有效": 30, "有效未試聽": 95, "試聽未成交": 125}   # 示意比例（總和 250）
res = []
for m in (10, 11, 12):
    pool = df[df["month"] == m].copy()
    k = int(len(pool) * CAP_RATIO)
    picked_rule = []
    for st, q in QUOTA.items():
        sub = pool[pool["stage"] == st].sort_values("days_since", ascending=False)
        picked_rule.append(sub.head(int(k * q / 250)))
    rule = pd.concat(picked_rule)
    k = len(rule)                          # 讓模型用「一樣多」的撥打量
    ai = pool.sort_values("score", ascending=False).head(k)
    # 較強的對照：階段優先（試聽未成交 > 有效未試聽 > 名單未有效）、同階段新到舊、先排除空號與明確拒絕
    stage_rank = pool["stage"].map({"試聽未成交": 0, "有效未試聽": 1, "名單未有效": 2})
    fair = pool[~pool["reason_ai"].isin(["空號錯號", "不需要"])].assign(_r=stage_rank) \
        .sort_values(["_r", "days_since"]).head(k)
    res.append(dict(month=m, pool=len(pool), calls=k,
                    conv_rule=int(rule["converted"].sum()), conv_rule_strong=int(fair["converted"].sum()),
                    conv_ai=int(ai["converted"].sum()), conv_all=int(pool["converted"].sum())))
res = pd.DataFrame(res)
uplift = res["conv_ai"].sum() / res["conv_rule"].sum() - 1
uplift_strong = res["conv_ai"].sum() / res["conv_rule_strong"].sum() - 1

# 穩健性：測試月份 30% 的備註換成訓練沒看過的寫法，讓萃取錯誤一路影響到排序
rob = df[test].copy()
rr = np.random.default_rng(SEED + 1)
swap = rr.random(len(rob)) < 0.30
rob.loc[swap, "note"] = [random.Random(i).choice(UNSEEN[r]) for i, r in zip(rob.index[swap], rob.loc[swap, "reason"])]
rob["reason_ai"] = clf_note.predict(vec.transform(rob["note"]))
Xr = pd.get_dummies(rob[FEATS], columns=["stage", "source", "goal", "reason_ai"], dtype=int).reindex(columns=X.columns, fill_value=0)
rob["score"] = model.predict_proba(Xr)[:, 1]
rob_ai = rob_strong = 0
for m in (10, 11, 12):
    pool = rob[rob["month"] == m]
    k = int(res.loc[res["month"] == m, "calls"].iloc[0])
    rob_ai += int(pool.sort_values("score", ascending=False).head(k)["converted"].sum())
    rank = pool["stage"].map({"試聽未成交": 0, "有效未試聽": 1, "名單未有效": 2})
    rob_strong += int(pool[~pool["reason_ai"].isin(["空號錯號", "不需要"])].assign(_r=rank)
                      .sort_values(["_r", "days_since"]).head(k)["converted"].sum())
robust = dict(swapped_share=0.30, reason_acc=round(float((rob["reason_ai"] == rob["reason"]).mean()), 3),
              auc=round(float(roc_auc_score(rob["converted"], rob["score"])), 3),
              conv_rule_strong=rob_strong, conv_ai=rob_ai, uplift_vs_strong_rule=round(rob_ai / rob_strong - 1, 3))

# 少打多少電話就能達到現行規則的成交數
needed = []
for m in (10, 11, 12):
    pool = df[df["month"] == m].sort_values("score", ascending=False)
    target = int(res.loc[res["month"] == m, "conv_rule"].iloc[0])
    cum = pool["converted"].cumsum().values
    needed.append(int(np.argmax(cum >= target)) + 1)
calls_saved = 1 - sum(needed) / res["calls"].sum()

# 前 X% 名單涵蓋的成交比例（lift 曲線）
t = df[test].sort_values("score", ascending=False).reset_index(drop=True)
total = t["converted"].sum()
curve = [(round(q, 2), float(t.head(int(len(t) * q))["converted"].sum() / total)) for q in np.linspace(0.05, 1, 20)]
top20 = float(t.head(int(len(t) * 0.2))["converted"].sum() / total)

# 不打「空號／明確拒絕」也能省下的無效撥打
waste = df[test & df["reason_ai"].isin(["空號錯號", "不需要"])]

metrics = dict(
    note_extraction=dict(seen_phrasing_acc=round(seen_acc, 3), unseen_phrasing_acc=round(note_acc, 3), unseen_macro_f1=round(note_f1, 3), unseen_n=len(unseen), classes=REASONS, model="TF-IDF 字元 n-gram + 邏輯迴歸（輕量基準）"),
    scoring=dict(auc=round(auc, 3), top20_capture=round(top20, 3), train_months="1-9", test_months="10-12", base_rate=round(float(df["converted"].mean()), 4)),
    same_calls=dict(per_month=res.to_dict(orient="records"), uplift=round(float(uplift), 3), uplift_vs_strong_rule=round(float(uplift_strong), 3), calls_saved_for_same_conversions=round(float(calls_saved), 3)),
    waste_calls_test=int(len(waste)),
    robustness_unseen_notes=robust,
    data=dict(rows=len(df), months=MONTHS, cap_per_month=CAP, note="全部為模擬資料"),
)
with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

# ---------- 5. 原型用樣本：12 月 300 筆，附理由與建議 ----------
# reasons_for、opener_for 在 src/core.py（agent.py 共用）

s = df[df["month"] == 12].sample(300, random_state=SEED).sort_values("score", ascending=False)
sample = []
for _, r in s.iterrows():
    sample.append(dict(id=r["lead_id"], stage=r["stage"], source=r["source"], goal=r["goal"], age=int(r["age"]),
                       prior_calls=int(r["prior_calls"]), days_since=int(r["days_since"]), note=r["note"],
                       reason_ai=r["reason_ai"], score=round(float(r["score"]), 4), why=reasons_for(r),
                       opener=opener_for(r), converted=int(r["converted"])))
with open(os.path.join(OUT, "leads_sample.json"), "w", encoding="utf-8") as f:
    json.dump(sample, f, ensure_ascii=False)

# ---------- 6. 圖 ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _f in ("C:/Windows/Fonts/msjh.ttc", "/System/Library/Fonts/PingFang.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):   # Windows／macOS／Linux 擇一
    if os.path.exists(_f):
        font_manager.fontManager.addfont(_f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=_f).get_name()
        break
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
xs = [0] + [c[0] * 100 for c in curve]
ys = [0] + [c[1] * 100 for c in curve]
ax.plot(xs, ys, color="#1f5fbf", lw=2.2, label="ReLead 排序")
ax.plot([0, 100], [0, 100], color="#9aa3ad", lw=1.2, ls="--", label="隨機撥打")
ax.scatter([20], [top20 * 100], color="#1f5fbf", zorder=3)
ax.annotate(f"前 20% 名單\n涵蓋 {top20*100:.0f}% 成交", (20, top20 * 100), xytext=(32, top20 * 100 - 22),
            fontsize=9, arrowprops=dict(arrowstyle="-", color="#555"))
ax.set_xlabel("依分數由高到低撥打的名單比例（%）", fontsize=9)
ax.set_ylabel("累積涵蓋的成交（%）", fontsize=9)
ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.tick_params(labelsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.set_title("模擬資料驗證：測試月份 10–12 月", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lift.png"))

# ---------- 7. 給 agent.py 用：模擬名單與備註萃取器（data/ 不進版控） ----------
os.makedirs(DATA, exist_ok=True)
df.drop(columns=["score"]).to_csv(os.path.join(DATA, "sim_leads.csv"), index=False, encoding="utf-8-sig")
joblib.dump(dict(vec=vec, clf=clf_note), os.path.join(DATA, "note_model.joblib"))

sys.stdout.reconfigure(encoding="utf-8")
print(json.dumps(metrics, ensure_ascii=False, indent=2))
