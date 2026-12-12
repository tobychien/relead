"""
備註萃取評估：用兩份手寫測試集檢驗備註萃取器，比較「只有模型」與「模型＋規則護欄」。
-------------------------------------------------------------------------------
eval/notes_testset.csv  140 句（7 類各 20 句），訓練時沒看過的寫法；用來發現問題
eval/notes_holdout.csv   70 句（7 類各 10 句），規則護欄定案後才撰寫，用來確認沒有過度貼合
兩份都是自行撰寫的模擬顧問備註，不含真實客戶資料。

除了準確率，也看兩個跟風險有關的比例：
  漏擋：明確拒絕或錯號的名單，被判成可以撥打（會打擾已拒絕的人）
  誤擋：可以撥打的名單，被判成建議不打（少打一通）
萃取器：data/note_model.joblib（先執行 python src/simulate.py 產生）
輸出：out/notes_eval.json
執行：python src/eval_notes.py
"""
import json, os, sys
from collections import Counter
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from core import SKIP, guard

model = os.path.join(ROOT, "data", "note_model.joblib")
if not os.path.exists(model):
    sys.exit("找不到 data/note_model.joblib，請先執行 python src/simulate.py")
m = joblib.load(model)


def evaluate(t, pred):
    ok = pred == t["reason"].values
    rng = np.random.default_rng(2027)                   # bootstrap 95% 信賴區間
    boot = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(5000)]
    truth_skip = t["reason"].isin(SKIP).values
    pred_skip = np.isin(pred, list(SKIP))
    return dict(
        accuracy=round(float(ok.mean()), 3),
        ci95=[round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
        macro_f1=round(float(f1_score(t["reason"], pred, average="macro")), 3),
        missed_skip=round(float((truth_skip & ~pred_skip).sum() / truth_skip.sum()), 3),
        wrongly_skipped=round(float((~truth_skip & pred_skip).sum() / (~truth_skip).sum()), 3),
        recall_by_class={r: round(float(ok[t["reason"].values == r].mean()), 2) for r in t["reason"].unique()},
        top_errors=Counter(f"{a}→{b}" for a, b, k in zip(t["reason"], pred, ok) if not k).most_common(4),
    )


res = dict(model_size_kb=round(os.path.getsize(model) / 1024, 1),
           note="字元 n-gram 輕量分類器的基準；v2 換本地語言模型後用同樣兩份測試集比較")
for name in ("notes_testset", "notes_holdout"):
    t = pd.read_csv(os.path.join(ROOT, "eval", name + ".csv"))
    raw = m["clf"].predict(m["vec"].transform(t["note"]))
    guarded = np.array([guard(n, p) for n, p in zip(t["note"], raw)])
    res[name] = dict(n=len(t), model_only=evaluate(t, raw), with_guard=evaluate(t, guarded))
json.dump(res, open(os.path.join(ROOT, "out", "notes_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
sys.stdout.reconfigure(encoding="utf-8")
for name in ("notes_testset", "notes_holdout"):
    for k in ("model_only", "with_guard"):
        r = res[name][k]
        print(f"{name:14s} {k:10s} 準確率 {r['accuracy']:.0%}（{r['ci95'][0]:.0%}–{r['ci95'][1]:.0%}） "
              f"漏擋 {r['missed_skip']:.0%} 誤擋 {r['wrongly_skipped']:.0%}")
