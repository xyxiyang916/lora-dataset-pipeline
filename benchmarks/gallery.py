"""Render a local HTML scorecard using existing detector previews. No network calls."""
import argparse
import base64
from html import escape
import json
from pathlib import Path

from score import score


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LoRA Dataset Pipeline · Public evaluation</title>
<style>
*{box-sizing:border-box}body{background:#f5f5f0;color:#162d32;font:16px/1.6 system-ui,sans-serif;margin:0}
main{max-width:1080px;margin:auto;padding:4vw}h1{font:700 clamp(28px,5vw,48px)/1.2 system-ui;margin:16px 0}
h2{margin:0 0 9px;font-size:20px}small{letter-spacing:2px;font-weight:700;color:#246555}
header{border-top:6px solid #246555;padding-top:20px}
section{display:flex;gap:12px;flex-wrap:wrap;margin:24px 0}
section div{padding:14px 20px;border:1px solid #cedbd7;border-radius:10px;flex:1;min-width:140px}
strong{display:block;font-size:27px;font-variant-numeric:tabular-nums}
article{display:grid;grid-template-columns:minmax(0,36%) 1fr;gap:26px;background:white;padding:20px;
border:1px solid #dbe3dc;border-radius:14px;margin:16px 0;break-inside:avoid}
img{width:100%;border-radius:6px;align-self:center}
p{margin:6px 0 12px}b{color:#246555}b.warn{color:#b1492d}
footer{font-size:14px;margin:30px 0}a{color:#246555}details{margin:12px 0}summary{cursor:pointer}
code{font-size:13px}button{font:inherit;cursor:pointer;border:1px solid #246555;border-radius:22px;
padding:6px 18px;color:#246555;background:transparent}button[aria-pressed=true]{background:#246555;color:white}
article[hidden]{display:none}@media(max-width:680px){article{grid-template-columns:1fr}section div{padding:8px}}
</style><main><header><small>LoRA DATASET PIPELINE　 /　 PUBLIC EVALUATION</small>
<h1>从目标描述到训练样本</h1>"""
END = """<footer>仅用于小样本诊断。框与描述均为模型输出，需人工复核。照片经缩放、拼接、局部模糊及绘框。
<a href="https://scikit-image.org/docs/stable/api/skimage.data.html">scikit-image</a>
· Rachel Michetti / coffee、Stefan van der Walt / Chelsea (CC0)
· NASA / astronaut、SpaceX / rocket (public domain)
· <a href="https://commons.wikimedia.org/wiki/File:Red_Apple.jpg">Red Apple, Abhijit Tembhekar</a>
(<a href="https://creativecommons.org/licenses/by/2.0/">CC BY 2.0</a>).
</footer></main><script>
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
document.querySelectorAll('button').forEach(btn=>btn.setAttribute('aria-pressed',btn===b));
document.querySelectorAll('article').forEach(a=>a.hidden=b.value!=='all'&&!a.classList.contains(b.value))})
</script></html>"""


def render(work):
    report = score(work)
    t = report["totals"]
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    page = [PAGE, f'<p>{t["quality_cases"]} 个场景 · {t["quality_rejected"]} 张整图被筛出 · {t["queries"]} 组图像与目标组合 · IoU ≥ 0.50</p></header><section>']
    for label, value in (("定位精确率", f'{t["precision"]:.1%}' if t["precision"] is not None else "—"),
                         ("定位召回率", f'{t["recall"]:.1%}'), ("符合参考框的图文对", f'{t["matched_caption_pairs"]} / {t["captions"]}'),
                         ("首次运行", f'{t["cold_seconds"]:.1f} s')):
        page.append(f'<div>{label}<strong>{value}</strong></div>')
    page.append('</section><p>红色为预测框，绿色整图边框表示模型判断目标不存在。定位和清晰度分开统计。图文对仅核对定位和文件完整性，未给英文描述的语义打分。</p>')
    for key, label in (("all","全部"),("error","定位错误"),("reject","有清晰度拒绝"),("caption","有标注")):
        page.append(f'<button value="{key}" aria-pressed="{str(key=="all").lower()}">{label}</button> ')
    for row in report["results"]:
        scene = row["scene"]
        preds = row["predictions"]
        good = sum(box["matched_reference"] is not None for box in preds)
        bad = good != len(preds) or good != len(row["reference"]) or row["status"] == "missing"
        flags = "error" if bad else "correct"
        flags += " reject" if any(b["status"] == "reject" for b in preds) else ""
        flags += " caption" if any(b.get("caption") for b in preds) else ""
        page.append(f'<article class="{flags}">')
        folder = work / scene / "process/detect" / row["name"] / "photos"
        preview = next((p for p in folder.glob("*") if p.suffix.lower() in {".png",".jpg"}), None)
        if preview:
            mime = "png" if preview.suffix.lower()==".png" else "jpeg"
            src = base64.b64encode(preview.read_bytes()).decode("ascii")
            page.append(f'<img alt="{escape(scene)}" src="data:image/{mime};base64,{src}">')
        else:
            page.append("<div>无检测结果</div>")
        page.append(f'<div><small>{escape(scene.upper())}</small><h2>{escape(row["name"])}</h2>')
        page.append(f'<p>{escape(cases["targets"][row["target"]])}</p>')
        page.append(f'<b class="{"warn" if bad else ""}">参考 {len(row["reference"])} · 预测 {len(preds)} · 匹配 {good}</b>')
        for n, box in enumerate(preds, 1):
            status = {"reject":"筛出", "pass":"通过", "uncertain":"不确定，放行"}[box["status"]]
            page.append(f'<p>#{n}　IoU {box["best_iou"]:.3f}　清晰度 {status}</p>')
            if box.get("caption"):
                page.append(f'<p lang="en">{escape(box["caption"])}</p>')
        page.append(f'<details><summary>像素坐标</summary><code>参考 {row["reference"]}<br>预测 {[p["bbox_px"] for p in preds]}</code></details></div></article>')
    return "".join(page)+END


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    (args.work / "index.html").write_text(render(args.work))
