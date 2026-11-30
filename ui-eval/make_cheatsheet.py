#!/usr/bin/env python3
"""Build the A3 landscape diagnosis cheat sheet for study participants.

    uv run ui-eval/make_cheatsheet.py

Images come from the `val` split only: study cases are `holdout`, tutorial
cases are `pool` and precedent twins are `fit`, so nothing shown here appears in ui-eval. This is
checked against the active run before rendering. Needs Google Chrome.
"""

import base64
import subprocess
import tempfile
from pathlib import Path

import polars as pl

from colesion_ai.calibrate import load_env
from server import STUDY_CASE_DEFINITIONS, TUTORIAL_DEFINITIONS

UI_DIR = Path(__file__).resolve().parent
OUT = UI_DIR / "cheatsheet_diagnosen_A3.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# (key, dx, UI name, German name, image ids, features, extra, source page)
# Texts are condensed in our own words from Cerny/Karlin (eds.), PathoMaps, 2nd ed.,
# Springer 2023; the page is the printed book page.
MALIGNANT = [
    ("1", "mel", "Melanoma", "Malignes Melanom", ("ISIC_0032975", "ISIC_0034050"),
     ["In jedem Alter, im Mittel mit 50–60 Jahren",
      "Häufigster Typ: Nacken, Rumpf, Unterschenkel; wächst erst flach, dann tief",
      "Lentigo-maligna-Typ: sonnenexponierte Haut (Gesicht)"],
     "Warnzeichen: ABCDE-Regel (unten).", "S. 120"),
    ("3", "bcc", "Basal Cell Carcinoma", "Basalzellkarzinom (Basaliom)", ("ISIC_0033257", "ISIC_0025301"),
     ["Meist ab 55 Jahren, häufiger bei Männern", "Folge der aufsummierten UV-Belastung",
      "Zentrales Ulkus mit erhabenem Randwall"],
     "Zerstört lokal, metastasiert i. d. R. nicht.", "S. 121"),
    ("4", "akiec", "Actinic Keratosis", "Aktinische Keratose / Morbus Bowen",
     ("ISIC_0033705", "ISIC_0024654"),
     ["Meist ab 50 Jahren, aufsummierte UV-Belastung",
      "Gerötete Plaques mit verstärkter Verhornung",
      "Dermatoskopisch «Erdbeermuster»"],
     "Carcinoma in situ; M. Bowen ist seltener.", "S. 121"),
]
BENIGN = [
    ("2", "nv", "Melanocytic Nevus", "Melanozytärer Nävus", ("ISIC_0031690", "ISIC_0029149"),
     ["Gutartige Vermehrung von Melanozyten", "Angeboren oder erworben",
      "Dermaler Typ: weiche, oft hautfarbene Knötchen",
      "Blauer Nävus: blau-schwarze Papel"],
     "Melanom ausschliessen (ABCDE).", "S. 120"),
    ("5", "bkl", "Benign Keratosis", "Seborrhoische Keratose / Lentigo solaris",
     ("ISIC_0027218", "ISIC_0032826"),
     ["Seborrhoische Keratose («Alterswarze»): häufig; Risiko: Alter, UV",
      "Histologisch teils Hornzysten",
      "Lentigo solaris: UV-bedingt, sonnenexponierte Haut, im Alter dunkler"],
     "", "S. 120–121"),
    ("6", "df", "Dermatofibroma", "Dermatofibrom (benignes fibröses Histiozytom)",
     ("ISIC_0027488", "ISIC_0026473"),
     ["Häufiger gutartiger Tumor", "Meist an der Haut der Extremitäten", "Ursache unbekannt"],
     "", "S. 96"),
    ("7", "vasc", "Vascular Lesion", "Gefässläsion, z. B. pyogenes Granulom",
     ("ISIC_0032839", "ISIC_0032614"),
     ["Pyogenes Granulom: rot, polypös, rasch wachsend",
      "V. a. Kinder und junge Erwachsene",
      "Z. B. Finger, Gesicht; oft spontane Rückbildung"],
     "Die Klasse umfasst auch andere Gefässläsionen.", "S. 19"),
]

CSS = """
@page { size: A3 landscape; margin: 0; }
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { width: 420mm; height: 297mm; overflow: hidden; }
body { font-family: Helvetica, Arial, sans-serif; color: #16202a; padding: 7mm 8mm 5mm;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
header { height: 13mm; display: flex; justify-content: space-between; align-items: baseline; }
h1 { font-size: 22pt; }
header p { font-size: 11pt; color: #52606d; }
main { height: 267mm; display: grid; grid-template-columns: 1fr 1fr; column-gap: 6mm; }
.col { display: grid; grid-template-rows: 8mm repeat(4, 1fr); row-gap: 2mm; min-height: 0; }
.head { color: #fff; font-weight: bold; font-size: 13pt; padding: 0 4mm; display: flex;
        align-items: center; border-radius: 1.5mm; }
.mal { --c: #b3261e; } .ben { --c: #1b6e3c; }
.head { background: var(--c); }
.card { display: grid; grid-template-columns: 1fr 72mm 72mm; column-gap: 2mm; min-height: 0;
        border: .4mm solid #d5dbe1; border-left: 2mm solid var(--c); border-radius: 1.5mm;
        padding: 1.5mm 1.5mm 1.5mm 2.5mm; overflow: hidden; }
.txt { display: flex; flex-direction: column; min-width: 0; hyphens: auto; }
h2 { font-size: 12.5pt; line-height: 1.1; }
.key { display: inline-block; background: var(--c); color: #fff; border-radius: 1mm;
       padding: 0 1.8mm; margin-right: 1.5mm; }
.de { font-size: 8.5pt; color: #52606d; margin: .5mm 0 1mm; }
ul { font-size: 8.8pt; line-height: 1.18; padding-left: 3.2mm; }
li { margin-bottom: .4mm; }
.note { margin-top: auto; font-size: 8.5pt; line-height: 1.2; font-style: italic; color: var(--c); }
figure { position: relative; align-self: center; }
img { display: block; width: 72mm; height: 54mm; border-radius: 1mm; }
figcaption { position: absolute; right: 1mm; bottom: 1mm; font-size: 6pt; color: #fff;
             background: rgba(0,0,0,.45); padding: .2mm 1mm; border-radius: .6mm; }
.info { border: .4mm dashed #8793a0; border-radius: 1.5mm; padding: 3mm 5mm; font-size: 10.5pt;
        line-height: 1.3; display: grid; grid-template-columns: 1fr 1fr; column-gap: 7mm; }
.info h3 { font-size: 12pt; margin-bottom: 1.5mm; }
.info ul { font-size: 10pt; padding-left: 4mm; }
.src { display: block; font-size: 7pt; font-style: normal; font-weight: normal; color: #6b7783; }
h3 .src { display: inline; margin-left: 1.5mm; }
footer { font-size: 7.5pt; color: #6b7783; margin-top: 1.5mm; }
"""

INFO = """
<div class="info">
 <div><h3>ABCDE-Regel: Nävus oder Melanom? <span class="src">S. 121</span></h3><ul>
  <li><b>A</b>symmetrie</li>
  <li><b>B</b>egrenzung unregelmässig</li>
  <li><b>C</b>olorit (Farbe) uneinheitlich</li>
  <li><b>D</b>urchmesser über 5 mm</li>
  <li><b>E</b>volution: Veränderung über die Zeit</li>
 </ul></div>
 <div><h3>Hinweise zum Tool</h3><ul>
  <li>Zahl im farbigen Feld = Taste im Studien-Tool</li>
  <li><b>8</b> «Inconclusive / Biopsy» ist nur bei einer OOD-Warnung wählbar</li>
  <li>Die Bilder sind Beispiele; echte Läsionen sehen oft anders aus</li>
  <li>Nur für die Studie, nicht für klinische Entscheidungen</li>
 </ul></div>
</div>
"""


def used_in_ui_eval(cases: pl.DataFrame) -> set[str]:
    """IDs of all study/tutorial cases plus every twin the UI can show for them."""
    shown = {d["image_id"] for d in STUDY_CASE_DEFINITIONS}
    shown |= {d["preferred_image_id"] for d in TUTORIAL_DEFINITIONS}
    used = set(shown)
    # Tutorial cases can be swapped on another run, so all holdout cases count as used.
    used |= set(cases.filter(pl.col("split") == "holdout")["image_id"])
    rows = cases.filter((pl.col("split") == "holdout") | pl.col("image_id").is_in(list(shown)))
    for col in ("pred_twin_ids", "rival_twin_ids", "nearest_twin_ids"):
        used |= set(rows[col].explode().drop_nulls())
    return used


def main() -> None:
    env = load_env(UI_DIR / ".env")
    data = (UI_DIR / env.get("DATA_BUILD_DIR", "../data/build")).resolve()
    run = (UI_DIR / env["ML_RUN_DIR"]).resolve()
    items = pl.read_parquet(data / "tables" / "items.parquet")
    by_id = {r["image_id"]: r for r in items.iter_rows(named=True)}
    parquet = next(run.rglob("calibrated_cases.parquet"))
    used = used_in_ui_eval(pl.read_parquet(parquet))
    used_lesions = {by_id[i]["lesion_id"] for i in used if i in by_id}

    def figure(dx: str, image_id: str) -> str:
        row = by_id[image_id]
        assert row["dx"] == dx, f"{image_id}: label {row['dx']} != {dx}"
        assert row["split"] == "val", f"{image_id}: split {row['split']}"
        assert image_id not in used, f"{image_id} is used in ui-eval"
        assert row["lesion_id"] not in used_lesions, f"{image_id}: lesion used in ui-eval"
        b64 = base64.b64encode((data / row["image_path"]).read_bytes()).decode()
        return (f'<figure><img src="data:image/jpeg;base64,{b64}">'
                f"<figcaption>{image_id}</figcaption></figure>")

    def card(css: str, key, dx, name, german, ids, features, note, page) -> str:
        bullets = "".join(f"<li>{f}</li>" for f in features)
        return (f'<section class="card {css}"><div class="txt">'
                f'<h2><span class="key">{key}</span>{name}</h2><div class="de">{german}</div>'
                f'<ul>{bullets}</ul><div class="note">{note}<span class="src">{page}</span></div></div>'
                f"{''.join(figure(dx, i) for i in ids)}</section>")

    left = "".join(card("mal", *c) for c in MALIGNANT) + INFO
    right = "".join(card("ben", *c) for c in BENIGN)
    html = f"""<!doctype html><html lang="de"><meta charset="utf-8"><style>{CSS}</style>
<header><h1>Dermatoskopie Cheat Sheet: die 7 Diagnosen</h1>
<p>COLESION-AI Studie · je 2 typische Beispielbilder</p></header>
<main><div class="col mal"><div class="head">Maligne / prämaligne</div>{left}</div>
<div class="col ben"><div class="head">Benigne</div>{right}</div></main>
<footer>Texte: sinngemäss nach Cerny T, Karlin K (Hrsg.), PathoMaps, 2. Aufl., Springer 2023
(Seitenzahlen bei den Einträgen). Bilder (nicht aus dem Buch): HAM10000 / ISIC Archive (Tschandl et al. 2018), CC BY-NC 4.0. Keines der Bilder
wird in der Studie als Fall oder Vergleichsbild gezeigt.</footer></html>"""

    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "cheatsheet.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run(
            [CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
             f"--print-to-pdf={OUT}", page.as_uri()],
            check=True, capture_output=True, timeout=90,
        )
    print(f"{OUT} written; {len(used)} ui-eval image IDs excluded")


if __name__ == "__main__":
    main()
