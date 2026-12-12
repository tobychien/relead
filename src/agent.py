"""
ReLead 每週代理：讀紀錄 → 萃取原因 → 排序 → 派發＋話術 → 收回饋重訓
-----------------------------------------------------------------------
先執行一次 python src/simulate.py（會在 data/ 產生模擬名單與備註萃取器）。

1. 示範（模擬資料，任何人都能重跑，約 1–3 分鐘，視電腦而定）：
     python src/agent.py --demo
   把 10–12 月切成 12 週，代理每週跑一輪：派出本週名單 → 只拿得到「有打的名單」的結果
   → 併入歷史重新訓練 → 下週再派。比較「每週重訓」與「不重訓的固定模型」：
   情境一已有 9 個月歷史；情境二冷啟動只有 500 筆歷史，換 5 組抽樣報平均與範圍。
   只寫 out/agent_demo.json；每週派發表寫到 runs/demo_*（不進版控）。

2. 正式（公司內部電腦，每週排程執行一輪）：
     python src/agent.py --run --leads 本週名單.csv [--feedback 上週結果.csv] [--advisors 王,李,陳]
   檔案格式見 examples/（模擬資料）：
     history.csv  歷史名單＋converted（0/1）；第一次執行時放到 data/history.csv
     leads.csv    本週要派的名單：lead_id, stage, source, goal, age, prior_calls, days_since,
                  edm_open, site_visit, promo, note
     feedback.csv 上週撥打結果：同上欄位＋result（成交／預約試聽／再考慮／拒絕／未接）
   回饋依 lead_id 去重後併入 data/history.csv，只有 result＝成交 記為 converted＝1。
   輸出 runs/<時間>/dispatch.csv（顧問、分數、理由、開場白）與 run_log.json。
   排程：見 run_weekly.bat（Windows 工作排程器每週一 08:00 執行）。

全部在本機 CPU 執行，不呼叫外部 API。
"""
import argparse, json, os, sys
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SEED = 2027
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, RUNS, DATA = (os.path.join(ROOT, d) for d in ("out", "runs", "data"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from core import FEATS, CATS, LEAD_COLS, SKIP, guard, reasons_for, opener_for

CAP_RATIO = 0.30                       # 顧問每週只撥得完池子的 30%
RESULTS = {"成交": 1, "預約試聽": 0, "再考慮": 0, "拒絕": 0, "未接": 0}


def design(df, columns=None):
    X = pd.get_dummies(df[FEATS], columns=CATS, dtype=int)
    return X.reindex(columns=columns, fill_value=0) if columns is not None else X


def train(history):
    X = design(history)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED)
    m.fit(X, history["converted"])
    return m, list(X.columns)


def score(model, cols, pool):
    return model.predict_proba(design(pool, cols))[:, 1]


def dispatch(pool, k, advisors):
    """建議不打（空號／明確拒絕）先拿掉 → 取分數前 k 筆 → 平均分給各顧問，附理由與開場白。"""
    ok = pool[~pool["reason_ai"].isin(SKIP)].sort_values("score", ascending=False).head(k).copy()
    ok["advisor"] = [advisors[i % len(advisors)] for i in range(len(ok))]
    ok["why"] = ["、".join(reasons_for(r)) for _, r in ok.iterrows()]
    ok["opener"] = [opener_for(r) for _, r in ok.iterrows()]
    return ok


def rule_pick(pool, k):
    """撥打量對照：階段固定比例（12%／38%／50%），只用來決定每週撥打通數。"""
    quota = {"名單未有效": 30, "有效未試聽": 95, "試聽未成交": 125}
    return pd.concat([pool[pool["stage"] == st].sort_values("days_since", ascending=False).head(int(k * q / 250))
                      for st, q in quota.items()])


def load_note_model():
    p = os.path.join(DATA, "note_model.joblib")
    if not os.path.exists(p):
        sys.exit("找不到 data/note_model.joblib，請先執行 python src/simulate.py（或放入公司標註過的萃取器）")
    m = joblib.load(p)

    def extract(notes):
        notes = pd.Series(notes).fillna("").astype(str)
        pred = m["clf"].predict(m["vec"].transform(notes))
        return [guard(n, p) for n, p in zip(notes, pred)]      # 規則護欄：明確拒絕／錯號一律建議不打
    return extract


def simulate_weeks(hist, live, label, advisors):
    static_model, static_cols = train(hist)
    model, cols = static_model, static_cols
    log = []
    for w in range(1, 13):
        pool = live[live["week"] == w].copy()
        k = len(rule_pick(pool, int(len(pool) * CAP_RATIO)))
        pool["score"] = score(model, cols, pool)
        sent = dispatch(pool, k, advisors)
        static_scores = score(static_model, static_cols, pool)
        sent_static = dispatch(pool.assign(score=static_scores), k, advisors)
        if label:
            d = os.path.join(RUNS, "demo_" + label)
            os.makedirs(d, exist_ok=True)
            sent[["lead_id", "advisor", "stage", "reason_ai", "score", "why", "opener"]].to_csv(
                os.path.join(d, f"week{w:02d}_dispatch.csv"), index=False, encoding="utf-8-sig")
        # 回饋：只拿得到「有打」的名單結果；併入歷史後重訓，下週生效
        hist = pd.concat([hist, sent[hist.columns]], ignore_index=True)
        model, cols = train(hist)
        log.append(dict(week=w, pool=len(pool), calls=int(k), skipped=int(pool["reason_ai"].isin(SKIP).sum()),
                        conv_static=int(sent_static["converted"].sum()), conv_agent=int(sent["converted"].sum()),
                        auc_agent=round(float(roc_auc_score(pool["converted"], pool["score"])), 3),
                        auc_static=round(float(roc_auc_score(pool["converted"], static_scores)), 3),
                        history_rows=int(len(hist))))
    t = pd.DataFrame(log)
    return dict(conv_static=int(t["conv_static"].sum()), conv_agent=int(t["conv_agent"].sum()),
                uplift_vs_static=round(float(t["conv_agent"].sum() / t["conv_static"].sum() - 1), 3),
                auc_agent_first4=round(float(t.head(4)["auc_agent"].mean()), 3),
                auc_agent_last4=round(float(t.tail(4)["auc_agent"].mean()), 3),
                auc_static_first4=round(float(t.head(4)["auc_static"].mean()), 3),
                auc_static_last4=round(float(t.tail(4)["auc_static"].mean()), 3)), log


def demo():
    p = os.path.join(DATA, "sim_leads.csv")
    if not os.path.exists(p):
        sys.exit("找不到 data/sim_leads.csv，請先執行 python src/simulate.py")
    df = pd.read_csv(p)[LEAD_COLS + ["month", "reason_ai", "converted"]]
    rng = np.random.default_rng(SEED)
    live = df[df["month"] >= 10].copy()
    live["week"] = (live["month"] - 10) * 4 + rng.integers(0, 4, len(live)) + 1   # 每月切 4 週
    hist9 = df[df["month"] <= 9].drop(columns=["month"])
    live = live.drop(columns=["month"])
    advisors = ["顧問A", "顧問B", "顧問C", "顧問D", "顧問E"]
    warm, warm_log = simulate_weeks(hist9, live, "warm", advisors)
    print("已有 9 個月歷史：", warm)
    colds = []
    for i, seed in enumerate((2027, 1, 2, 3, 4)):
        c, _ = simulate_weeks(hist9.sample(500, random_state=seed), live, "cold" if i == 0 else None, advisors)
        c["sample_seed"] = seed
        colds.append(c)
        print(f"冷啟動 500 筆（抽樣 {seed}）：", c)
    ct = pd.DataFrame(colds)
    cold = dict(
        history_start_rows=500, samples=len(ct),
        conv_agent_mean=round(float(ct["conv_agent"].mean()), 1), conv_static_mean=round(float(ct["conv_static"].mean()), 1),
        uplift_mean=round(float(ct["conv_agent"].sum() / ct["conv_static"].sum() - 1), 3),
        uplift_min=float(ct["uplift_vs_static"].min()), uplift_max=float(ct["uplift_vs_static"].max()),
        agent_wins=int((ct["conv_agent"] > ct["conv_static"]).sum()),
        auc_agent_first4=round(float(ct["auc_agent_first4"].mean()), 3), auc_agent_last4=round(float(ct["auc_agent_last4"].mean()), 3),
        auc_static_first4=round(float(ct["auc_static_first4"].mean()), 3), auc_static_last4=round(float(ct["auc_static_last4"].mean()), 3),
    )
    print("冷啟動 5 組平均：", cold)
    out = dict(note="全部為模擬資料；回饋只用有撥打的名單（真實情況拿不到沒打的人的結果）；每週撥打量固定為池子 30%",
               warm_9_months=dict(summary=warm, weeks=warm_log),
               cold_start_500=dict(summary=cold, samples=colds))
    json.dump(out, open(os.path.join(OUT, "agent_demo.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def run(leads_csv, feedback_csv, advisors):
    extract = load_note_model()
    hist_path = os.path.join(DATA, "history.csv")
    if not os.path.exists(hist_path):
        sys.exit("找不到 data/history.csv（歷史名單＋converted），格式見 examples/history.csv")
    hist = pd.read_csv(hist_path)
    miss = [c for c in LEAD_COLS + ["converted"] if c not in hist.columns]
    if miss:
        sys.exit(f"data/history.csv 少了欄位：{miss}")
    hist = hist[LEAD_COLS + ["converted"]].copy()
    hist["reason_ai"] = extract(hist["note"])
    n_fb = 0
    if feedback_csv:
        fb = pd.read_csv(feedback_csv)
        bad = sorted(set(fb["result"].dropna()) - set(RESULTS))
        if bad:
            sys.exit(f"feedback 的 result 有無法辨識的值：{bad}（只接受 {list(RESULTS)}）")
        fb = fb.dropna(subset=["result"]).drop_duplicates("lead_id", keep="last")
        fb["converted"] = fb["result"].map(RESULTS)
        fb["reason_ai"] = extract(fb["note"])
        hist = hist[~hist["lead_id"].isin(fb["lead_id"])]           # 同一筆名單以最新結果為準，重跑不會重複
        hist = pd.concat([hist, fb[hist.columns]], ignore_index=True)
        n_fb = len(fb)
    hist.drop(columns=["reason_ai"]).to_csv(hist_path, index=False, encoding="utf-8-sig")
    model, cols = train(hist)
    pool = pd.read_csv(leads_csv)
    pool["reason_ai"] = extract(pool["note"])
    pool["score"] = score(model, cols, pool)
    sent = dispatch(pool, int(len(pool) * CAP_RATIO), advisors)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    d = os.path.join(RUNS, stamp)
    os.makedirs(d, exist_ok=True)
    sent[["advisor", "lead_id", "stage", "reason_ai", "score", "why", "opener", "note"]].to_csv(
        os.path.join(d, "dispatch.csv"), index=False, encoding="utf-8-sig")
    log = dict(time=stamp, pool=len(pool), dispatched=len(sent), skipped=int(pool["reason_ai"].isin(SKIP).sum()),
               feedback_rows=n_fb, history_rows=len(hist), advisors=advisors)
    json.dump(log, open(os.path.join(d, "run_log.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("派發完成：", d, log)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="ReLead 每週代理")
    ap.add_argument("--demo", action="store_true", help="用模擬資料示範 12 週自動執行")
    ap.add_argument("--run", action="store_true", help="正式執行一輪")
    ap.add_argument("--leads")
    ap.add_argument("--feedback")
    ap.add_argument("--advisors", default="顧問A,顧問B,顧問C,顧問D,顧問E", help="顧問名單，逗號分隔")
    a = ap.parse_args()
    if a.demo:
        demo()
    elif a.run and a.leads:
        run(a.leads, a.feedback, [x.strip() for x in a.advisors.split(",") if x.strip()])
    else:
        ap.print_help()
