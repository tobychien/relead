"""
用公開的真實電話行銷資料驗證 ReLead 的排序方法
------------------------------------------------
資料：UCI Bank Marketing（bank-additional-full.csv，41,188 通電話，2008/05–2010/11）
  Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5K306 ，授權 CC BY 4.0。
  這份資料不是補教業，但同樣是「顧問打電話、對方要不要買」，而且有「之前聯繫過的結果」，
  可以對應 ReLead 的回撥情境。資料不放進 repo，執行時自動下載。

做法：
  - 拿掉 duration（通話秒數，要打完才知道，放進去會作弊）。
  - 依時間順序，前 75% 訓練、後 25% 測試（測試期跨 17 個月）。
  - 每個月各自只打得完當月名單的 30%（撥打量不能跨月挪用），逐月比較再加總。
    （12/12 修正：舊版把 17 個月合在一起挑前 30%，模型會偏向成交率高的月份，高估成 +16%。）
  - 對照組「階段規則」：依上次結果（成功 > 失敗 > 沒聯繫過）排序，同組內隨機（取 5 個亂數種子平均），
    對應補教業「依階段固定順序派發」的做法。
  - 情境 A：全部名單；情境 B：只看之前聯繫過的人（回撥）。
輸出：out/public_validation.json
執行：python src/validate_public.py
"""
import io, json, os, sys, urllib.request, zipfile
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SEED = 2027
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "bank-additional-full.csv")
OUT = os.path.join(ROOT, "out")
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"

def load():
    if not os.path.exists(DATA):
        os.makedirs(os.path.dirname(DATA), exist_ok=True)
        raw = urllib.request.urlopen(URL, timeout=60).read()
        inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(io.BytesIO(raw)).read("bank-additional.zip")))
        open(DATA, "wb").write(inner.read("bank-additional/bank-additional-full.csv"))
    return pd.read_csv(DATA, sep=";")

df = load()
df["y"] = (df["y"] == "yes").astype(int)
df = df.drop(columns=["duration"])                    # 避免資料洩漏
df["_period"] = (df["month"] != df["month"].shift()).cumsum()   # 依通話先後切出月份（原始檔無年份）
cut = int(len(df) * 0.75)                              # 原始檔依時間排序
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
rng = np.random.default_rng(SEED)

RULE_SEEDS = range(5)

def evaluate(mask, drop_macro=False, cap=0.30, train_on_all=False):
    """mask 決定測試對象；train_on_all=True 時用全部前期名單訓練（資料量較多）。"""
    feats = [c for c in df.columns if c not in ("y", "_period") and not (drop_macro and c in MACRO)]
    X = pd.get_dummies(df[feats], dtype=int)
    tr = (df.index < cut) & (True if train_on_all else mask)
    te = (df.index >= cut) & mask
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED)
    model.fit(X[tr], df.loc[tr, "y"])
    t = df[te].copy()
    t["score"] = model.predict_proba(X[te])[:, 1]
    t["_r"] = t["poutcome"].map({"success": 0, "failure": 1, "nonexistent": 2})
    calls = ai = hyb = 0
    rule_runs = []
    pm_ai, pm_rule = {}, {}
    for sd in RULE_SEEDS:
        t["_u"] = np.random.default_rng(sd).random(len(t))
        rule = 0
        for _, g in t.groupby("_period"):              # 每個月各自只打 30%
            k = int(len(g) * cap)
            rv = int(g.sort_values(["_r", "_u"]).head(k)["y"].sum())
            rule += rv
            pm_rule.setdefault(_, []).append(rv)
            if sd == 0:
                calls += k
                av = int(g.nlargest(k, "score")["y"].sum())
                ai += av
                pm_ai[_] = av
                # 規則＋AI：保留階段優先順序，同一階段內改用分數排序
                hyb += int(g.sort_values(["_r", "score"], ascending=[True, False]).head(k)["y"].sum())
        rule_runs.append(rule)
    rule = round(float(np.mean(rule_runs)))
    # 逐月勝場與 bootstrap（以月份為單位重抽 1,000 次）
    ms = sorted(pm_ai)
    a = np.array([pm_ai[m] for m in ms], float); r = np.array([np.mean(pm_rule[m]) for m in ms])
    wins = int((a >= r).sum())
    bs = np.random.default_rng(SEED)
    ups = []
    for _ in range(1000):
        i = bs.integers(0, len(ms), len(ms))
        ups.append(a[i].sum() / r[i].sum() - 1)
    lo, hi = np.percentile(ups, [2.5, 97.5])
    total = int(t["y"].sum())
    top20 = float(t.sort_values("score", ascending=False).head(int(len(t) * 0.2))["y"].sum() / total)
    return dict(n_train=int(tr.sum()), n_test=int(te.sum()), months=int(t["_period"].nunique()),
                base_rate_train=round(float(df.loc[tr, "y"].mean()), 4), base_rate_test=round(float(t["y"].mean()), 4),
                auc=round(float(roc_auc_score(t["y"], t["score"])), 3), top20_capture=round(top20, 3),
                calls=calls, conv_rule=rule, conv_ai=ai, conv_rule_plus_ai=hyb, conv_total=total,
                uplift_ai=round(ai / rule - 1, 3), uplift_rule_plus_ai=round(hyb / rule - 1, 3),
                months_ai_ge_rule=wins, uplift_ci95=[round(float(lo), 3), round(float(hi), 3)])

res = {
    "dataset": "UCI Bank Marketing (bank-additional-full), CC BY 4.0, doi:10.24432/C5K306",
    "method": "per-month capacity 30%; rule baseline averaged over 5 random tie-break seeds",
    "all_leads": evaluate(pd.Series(True, index=df.index)),
    "all_leads_no_macro": evaluate(pd.Series(True, index=df.index), drop_macro=True),
    "recontact_only": evaluate(df["previous"] > 0),
    "recontact_trained_on_all": evaluate(df["previous"] > 0, train_on_all=True),
}
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, "public_validation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
sys.stdout.reconfigure(encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
