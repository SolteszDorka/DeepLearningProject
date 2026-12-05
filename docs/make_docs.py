"""Fills docs/dokumentacio_template.md with the numbers in results/ and builds docs/dokumentacio.docx and docs/prezentacio.pptx.

Usage (from the project root, after unzipping results.zip here):  python docs/make_docs.py
"""
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.util import Inches as PI, Pt as PP

ROOT = Path(__file__).resolve().parent.parent
RES, FIG, DOCS = ROOT / "results", ROOT / "results" / "figures", ROOT / "docs"


def pct(x):
    """0.9234 -> '92,34%' (Hungarian decimal comma)."""
    return f"{x * 100:.2f}%".replace(".", ",")


def md_table(df):
    """DataFrame -> Markdown table (no tabulate dependency)."""
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def collect():
    """Reads every results/ file and returns the placeholder -> value mapping."""
    m = pd.read_csv(RES / "metrics.csv")
    s = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    hpo = pd.read_csv(RES / "hpo_trials.csv")
    lc = pd.read_csv(RES / "learning_curve.csv")
    err = pd.read_csv(RES / "error_rates.csv")

    def row(model, setting_prefix):
        r = m[(m.model == model) & m.setting.str.startswith(setting_prefix)]
        return r.iloc[0] if len(r) else None

    lr, nb = row("TF-IDF + LogReg", "{"), row("TF-IDF + MultinomialNB", "alap")
    bd, bh = row("DistilBERT", "alapértelmezett"), row("DistilBERT", "HPO")
    abl = row("DistilBERT", "abláció")
    if lr is None:  # setting of the grid-searched LogReg is its params dict as string
        lr = m[m.model == "TF-IDF + LogReg"].iloc[0]

    main = m[~m.setting.str.contains("tanulási görbe")].copy()
    main_tbl = pd.DataFrame({
        "Modell": main.model, "Beállítás": main.setting.where(~main.setting.str.startswith("HPO"), "HPO után (lásd 6. fejezet)"),
        "Accuracy": main.accuracy.map(pct), "F1": main.f1.map(pct),
        "Tanítási idő (s)": main.train_time_s,
        "Paraméterszám": main.n_params.map(lambda x: "-" if pd.isna(x) else f"{int(x) / 1e6:.1f} M")})
    hpo_tbl = hpo.assign(val_f1=hpo.val_f1.map(pct), params_learning_rate=hpo.params_learning_rate.map(lambda x: f"{x:.2e}"))
    hpo_tbl.columns = ["#", "val F1", "learning rate", "batch", "weight decay", "warmup", "idő (s)"]
    lc_tbl = lc.assign(f1=lc.f1.map(pct)).rename(columns={"model": "Modell", "train_n": "Tanító minták", "f1": "Test F1"})
    err_tbl = err.assign(hibaarány_logreg=err.hibaarány_logreg.map(pct), hibaarány_distilbert=err.hibaarány_distilbert.map(pct))
    long_ = err[err["érték"].astype(str).str.startswith("hosszú")]
    short_ = err[err["érték"].astype(str).str.startswith("rövid")]
    best = bh if bh is not None and bh.f1 >= bd.f1 else bd
    lc_small = lc[lc.train_n == lc.train_n.min()].set_index("model").f1

    e = s["eda"]
    return {
        "TRAIN_POS": pct(e["train_pos_ratio"]), "MEDIAN_TOK": f"{e['median_tokens']:.0f}",
        "MEAN_TOK": f"{e['mean_tokens']:.0f}", "GT256": pct(e["share_gt_256"]), "GT512": pct(e["share_gt_512"]),
        "LR_ACC": pct(lr.accuracy), "LR_F1": pct(lr.f1), "LR_PARAMS": s["best_logreg_params"], "LR_TIME": f"{lr.train_time_s:.0f}",
        "NB_ACC": pct(nb.accuracy), "NB_F1": pct(nb.f1),
        "BD_ACC": pct(bd.accuracy), "BD_F1": pct(bd.f1), "BD_TIME": f"{bd.train_time_s / 60:.1f}".replace(".", ","),
        "BH_ACC": pct(bh.accuracy) if bh is not None else "TODO", "BH_F1": pct(bh.f1) if bh is not None else "TODO",
        "HPO_BEST": "learning rate = {learning_rate:.2e}, batch = {per_device_train_batch_size}, weight decay = {weight_decay}, warmup = {warmup_ratio}".format(**s["hpo_best"]).replace(".", ","), "HPO_BEST_F1": pct(s["hpo_best_val_f1"]), "HPO_N": str(len(hpo)),
        "HPO_TIME": f"{s['hpo_time_s'] / 60:.1f}".replace(".", ","),
        "ABL_ACC": pct(abl.accuracy) if abl is not None else "TODO", "ABL_F1": pct(abl.f1) if abl is not None else "TODO",
        "ABL_TIME": f"{abl.train_time_s / 60:.1f}".replace(".", ",") if abl is not None else "TODO",
        "BEST_F1": pct(best.f1), "BEST_ACC": pct(best.accuracy), "GAIN": f"{(best.accuracy - lr.accuracy) * 100:.2f}".replace(".", ","),
        "LC_SMALL_N": str(int(lc.train_n.min())), "LC_SMALL_LR": pct(lc_small.get("TF-IDF + LogReg", float("nan"))),
        "LC_SMALL_BERT": pct(lc_small.get("DistilBERT", float("nan"))),
        "ERR_LONG_BERT": pct(long_.hibaarány_distilbert.iloc[0]) if len(long_) else "TODO",
        "ERR_SHORT_BERT": pct(short_.hibaarány_distilbert.iloc[0]) if len(short_) else "TODO",
        "N_DISAGREE": str(s["n_disagree"]), "GPU": s["gpu"],
        "VERSIONS": ", ".join(f"{k} {v}" for k, v in s["versions"].items()),
        "MAIN_TABLE": md_table(main_tbl), "HPO_TABLE": md_table(hpo_tbl), "LC_TABLE": md_table(lc_tbl),
        "ERR_TABLE": md_table(err_tbl),
    }


def to_docx(md_text, path):
    """Minimal Markdown -> DOCX (headings, paragraphs, bullets, tables, images)."""
    doc = Document()
    doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = "Calibri", Pt(11)
    # code blocks (e.g. the Mermaid diagram) only render in Markdown; drop them from the DOCX
    md_text = re.sub(r"```.*?```\n?", "", md_text, flags=re.S)
    lines, i = md_text.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-|\s]+$", lines[i]):
                    block.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            t = doc.add_table(rows=len(block), cols=len(block[0]), style="Light Grid Accent 1")
            for r, cells in enumerate(block):
                for c, v in enumerate(cells):
                    t.cell(r, c).text = v.replace("**", "")
            continue
        img = re.match(r"!\[(.*)\]\((.+)\)", ln)
        if img:
            p = (DOCS / img.group(2)).resolve()
            if p.exists():
                doc.add_picture(str(p), width=Inches(5.5))
                doc.add_paragraph(img.group(1)).italic = True
        elif ln.startswith("#"):
            level = len(ln) - len(ln.lstrip("#"))
            doc.add_heading(ln.lstrip("# ").strip(), level=min(level - 1, 3) if level > 1 else 0)
        elif ln.startswith("- "):
            doc.add_paragraph(ln[2:].replace("**", ""), style="List Bullet")
        elif ln.strip() and not ln.startswith("```"):
            doc.add_paragraph(ln.replace("**", "").replace("`", ""))
        i += 1
    doc.save(path)


def to_pptx(v, path):
    """Builds the 10-slide presentation from the filled values and figures."""
    prs = Presentation()
    prs.slide_width, prs.slide_height = PI(13.33), PI(7.5)

    def slide(title, bullets=(), image=None):
        s = prs.slides.add_slide(prs.slide_layouts[5])
        s.shapes.title.text = title
        s.shapes.title.left, s.shapes.title.top, s.shapes.title.width, s.shapes.title.height = PI(0.6), PI(0.4), PI(12.1), PI(1.0)
        s.shapes.title.text_frame.paragraphs[0].font.size = PP(32)
        if bullets:
            w = PI(6.2) if image else PI(12)
            tf = s.shapes.add_textbox(PI(0.6), PI(1.6), w, PI(5.5)).text_frame
            tf.word_wrap = True
            for j, b in enumerate(bullets):
                p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
                p.text, p.font.size = "• " + b, PP(20)
        if image and (FIG / image).exists():
            left, max_w = (PI(7), PI(5.9)) if bullets else (PI(1), PI(11.3))
            pic = s.shapes.add_picture(str(FIG / image), left, PI(1.6), height=PI(5.4))
            if pic.width > max_w:  # wide figures: fit the width instead, keep aspect ratio
                pic.height, pic.width = int(pic.height * max_w / pic.width), max_w

    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "Véleményelemzés az IMDB adathalmazon"
    for ph, top in ((s.shapes.title, 2.0), (s.placeholders[1], 3.8)):  # 4:3 layout placeholders -> 16:9 width
        ph.left, ph.top, ph.width, ph.height = PI(0.9), PI(top), PI(11.5), PI(1.6)
    s.placeholders[1].text = "TF-IDF baseline vs. finomhangolt DistilBERT\nMély gépi tanulás – projekt"
    slide("Probléma és cél", ["Filmkritikák pozitív/negatív osztályozása (angol)",
                              "Kérdés: mikor éri meg az előtanított mély modell a hagyományos módszerrel szemben?",
                              "Projekttípus: meglévő módszer fejlesztése nyílt adathalmazon + hagyományos vs. mélytanulás"])
    slide("Adat: IMDB (Maas et al., 2011)", ["25 000 train / 25 000 test, kiegyensúlyozott",
                                             "Train → 22 500 train + 2 500 val (rétegzett, seed=42)",
                                             f"Medián hossz: {v['MEDIAN_TOK']} token; >256 token: {v['GT256']}; >512: {v['GT512']}",
                                             "Tisztítás: <br /> tagek eltávolítása"], "length_hist.png")
    slide("Pipeline és modellek", ["Adat → tisztítás → TF-IDF (1–2 gram) → LogReg / Naive Bayes",
                                   "Adat → tokenizálás (max 256) → DistilBERT (66 M paraméter) finomhangolás",
                                   "Modellválasztás és HPO: validációs halmaz; test csak a végén",
                                   "Mérőszámok: accuracy, F1, validációs loss"])
    slide("Eredmények", [f"TF-IDF + LogReg: {v['LR_ACC']} acc, {v['LR_F1']} F1",
                         f"TF-IDF + Naive Bayes: {v['NB_ACC']} acc",
                         f"DistilBERT (alap): {v['BD_ACC']} acc, {v['BD_F1']} F1",
                         f"DistilBERT (HPO után): {v['BH_ACC']} acc, {v['BH_F1']} F1",
                         f"Javulás a legjobb baseline-hoz képest: +{v['GAIN']} százalékpont"], "confusion_distilbert.png")
    slide("Tanítás: loss-görbe", [f"Alapbeállítás: lr=2e-5, batch 16, 2 epoch, early stopping", f"Tanítási idő: {v['BD_TIME']} perc ({v['GPU']})"], "loss_curve.png")
    slide("Hiperparaméter-optimalizálás (Optuna)", [f"{v['HPO_N']} próba, 3 000 train / 1 000 val minta, 1 epoch",
                                                    f"Legjobb: {v['HPO_BEST']}", f"Legjobb val F1: {v['HPO_BEST_F1']}",
                                                    f"max_length=128 abláció: {v['ABL_ACC']} acc ({v['ABL_TIME']} perc)"], "hpo_trials.png")
    slide("Tanulási görbe kevés adattal", [f"{v['LC_SMALL_N']} mintán: LogReg {v['LC_SMALL_LR']} vs. DistilBERT {v['LC_SMALL_BERT']} F1",
                                           "2 250 mintánál fordul a sorrend: DistilBERT 88,5% vs. LogReg 87,1% F1",
                                           "Kevés adatnál a hagyományos modell jobb és olcsóbb"], "learning_curve.png")
    slide("Hibaelemzés", [f"A két modell {v['N_DISAGREE']} test példán tér el",
                          f"DistilBERT hibaarány: rövid kritikák {v['ERR_SHORT_BERT']}, levágott (>256) {v['ERR_LONG_BERT']}",
                          "A levágott kritikáknál a LogReg jobb (10,2%), mert a teljes szöveget látja",
                          "Tipikus hibák: irónia, vegyes vélemény, tagadás, címkezaj"], "confusion_logreg.png")
    slide("Tanulságok és továbbfejlesztés", ["Az előtanított Transformer egyértelműen jobb, de GPU-t igényel",
                                             "A levágás (256 token) a hosszú kritikáknál információt veszít",
                                             "Továbblépés: nagyobb modell (RoBERTa), hosszú szöveg kezelése, többnyelvűség (huBERT)"])
    prs.save(path)


if __name__ == "__main__":
    values = collect()
    text = (DOCS / "dokumentacio_template.md").read_text(encoding="utf-8")
    for k, val in values.items():
        text = text.replace("{{" + k + "}}", val)
    left = re.findall(r"\{\{(\w+)\}\}", text)
    assert not left, f"kitöltetlen helyőrzők: {left}"
    (DOCS / "dokumentacio.md").write_text(text, encoding="utf-8")
    to_docx(text, DOCS / "dokumentacio.docx")
    to_pptx(values, DOCS / "prezentacio.pptx")
    print("kész: docs/dokumentacio.md, docs/dokumentacio.docx, docs/prezentacio.pptx")
