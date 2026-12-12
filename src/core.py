"""ReLead 共用設定：欄位、拒絕原因、優先理由與建議開場白（simulate.py 與 agent.py 共用）。"""

FEATS = ["stage", "source", "goal", "age", "prior_calls", "days_since", "edm_open", "site_visit", "promo", "reason_ai"]
CATS = ["stage", "source", "goal", "reason_ai"]
LEAD_COLS = ["lead_id", "stage", "source", "goal", "age", "prior_calls", "days_since", "edm_open", "site_visit", "promo", "note"]
SKIP = {"空號錯號", "不需要"}           # 建議不打：資料錯誤或明確拒絕（個資法第 20 條：拒絕行銷應停止）

# 規則護欄：備註出現明確的錯號或拒絕字眼時，不管模型怎麼判，一律改判並標為建議不打。
# 寧可少打一通，也不要打給已經拒絕或號碼錯誤的人。
WRONG_WORDS = ("空號", "停話", "停用", "打錯", "查無", "不是本人", "非本人", "換號", "過戶", "號碼有誤",
               "號碼錯", "錯號", "無此用戶", "無此號", "傳真")
REFUSE_WORDS = ("不要再", "勿再", "請勿", "刪除", "移除", "沒興趣", "沒有興趣", "拒絕", "檢舉", "騷擾",
                "不需要", "完全不考慮", "不想被推銷")


def guard(note, pred):
    note = str(note)
    if any(w in note for w in WRONG_WORDS):
        return "空號錯號"
    if any(w in note for w in REFUSE_WORDS):
        return "不需要"
    return pred

OPENERS = {
    "時間太忙": "上次您說工作比較忙，想問最近節奏有沒有比較穩？我們現在有 25 分鐘的短課。",
    "已在別處學": "想關心一下您目前的學習狀況，如果有卡關的地方，我們可以免費幫您做一次程度檢測。",
    "還在考慮": "上次您說想再比較，我整理了一份差異表，想花兩分鐘跟您說重點。",
    "多次未接": "傳一則簡訊先打招呼，附上預約連結，讓對方挑方便的時間。",
    "不需要": "（建議不撥打，可改放季度 EDM 名單）",
    "空號錯號": "（建議不撥打，標記資料錯誤）",
}


def opener_for(r):
    if r["reason_ai"] == "價格考量":
        return ("上次您提到價格，這個月剛好有優惠方案，想幫您算一下怎麼最划算。" if r["promo"]
                else "上次您提到價格，想幫您算一下有沒有更適合的堂數方案。")
    return OPENERS[r["reason_ai"]]


def reasons_for(r):
    tags = []
    if r["stage"] == "試聽未成交": tags.append("上過試聽課")
    if r["edm_open"]: tags.append("近 30 天有開信")
    if r["site_visit"]: tags.append("近 30 天回訪官網")
    if r["source"] == "學員推薦": tags.append("學員推薦來的")
    if r["reason_ai"] == "價格考量" and r["promo"]: tags.append("在意價格＋本月有檔期")
    if r["reason_ai"] == "還在考慮": tags.append("上次說還在考慮")
    if r["reason_ai"] == "時間太忙" and r["days_since"] > 180: tags.append("上次說忙，已過半年")
    if r["reason_ai"] in SKIP: tags.append("建議不打：" + r["reason_ai"])
    if r["prior_calls"] >= 5: tags.append(f"已打過 {r['prior_calls']} 次")
    return tags[:4]
