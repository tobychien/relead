"""把模擬結果與公開資料驗證結果塞進 template.html，產生 out/index.html（可直接雙擊開啟）。"""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(os.path.dirname(here), "out")
tpl = open(os.path.join(here, "template.html"), encoding="utf-8").read()
data = open(os.path.join(out, "leads_sample.json"), encoding="utf-8").read()
metrics = open(os.path.join(out, "metrics.json"), encoding="utf-8").read()
public = open(os.path.join(out, "public_validation.json"), encoding="utf-8").read()
agent = open(os.path.join(out, "agent_demo.json"), encoding="utf-8").read()
html = tpl.replace("__DATA__", data).replace("__METRICS__", metrics).replace("__PUBLIC__", public).replace("__AGENT__", agent)
open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(html)
print("ok", len(html))
