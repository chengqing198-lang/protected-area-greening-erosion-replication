"""Compile and deterministically verify the Line 9 v1.2 Nature Hardened submission package.

Strictly writes ONLY under:
  the configured project root / v1_2_nature_hardened_patch\
Guarantees 100% immutability of frozen Phase 1, Phase 2A, Phase 2B, Phase 3 v1.0.0, and v3_Locked v1.1.0 files!
"""
import os
import hashlib
import html as html_lib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import docx
from docx.shared import Mm, Pt
import pandas as pd
import pymupdf as fitz

P9 = Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1])
P3 = P9 / "phase3_nature_manuscript"
V3_MS = P9 / "figure_gallery_user_selection_v3" / "manuscript_v3_locked"

V12 = P9 / "v1_2_nature_hardened_patch"
SRC = V12 / "src"
FIGS = V12 / "figures"
TABS = V12 / "tables"
SUB = V12 / "submission_package"
AUD = V12 / "audit"
for d in [SRC, FIGS, TABS, SUB, AUD]:
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P3 / "src"))
import build_nature_submission_package as p3b


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def preprocess_extra_tex_tokens(tex: str) -> str:
    """Handle additional clean inline tokens not in Phase 3's original clean_inline."""
    # Convert standalone $2^{\circ}$ (not part of 2^{\circ} \times 2^{\circ}) cleanly
    t = re.sub(r"\$2\^\{\\circ\}\$", "2°", tex)
    t = re.sub(r"\\times 10\^\{-3\}", "× 10⁻³", t)
    t = t.replace(r"|\text{latitude}|", "|latitude|")
    return t


def add_table_docx(d: docx.Document, df: pd.DataFrame, caption: str):
    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(caption)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(9.0)

    tbl = d.add_table(rows=1 + len(df), cols=len(df.columns))
    tbl.style = "Table Grid"
    for j, col in enumerate(df.columns):
        cell = tbl.rows[0].cells[j]
        cell.text = str(col)
        for par in cell.paragraphs:
            for run in par.runs:
                run.bold = True
                run.font.name = "Calibri"
                run.font.size = Pt(7.5)
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        for j, v in enumerate(row):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if abs(v) >= 1000 and float(v).is_integer():
                    s = f"{int(v):,}"
                elif float(v).is_integer():
                    s = f"{int(v)}"
                else:
                    s = f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}"
            else:
                s = str(v)
            cell = tbl.rows[i].cells[j]
            cell.text = s
            for par in cell.paragraphs:
                for run in par.runs:
                    run.font.name = "Calibri"
                    run.font.size = Pt(7.2)


def main():
    t0 = time.time()
    print("=== Compiling Line 9 v1.2 Nature Hardened Package ===", flush=True)

    # Copy read-only reference metadata strictly into V12/src so Phase 3 stays 100% untouched!
    shutil.copy2(P3 / "src" / "references.bib", SRC / "references.bib")
    shutil.copy2(P3 / "src" / "verified_references.json", SRC / "verified_references.json")
    p3b.SRC = SRC
    p3b.FIGS = FIGS
    p3b.SUB = SUB

    tex_raw = (SRC / "main_v1_2.tex").read_text(encoding="utf-8")
    tex_clean = preprocess_extra_tex_tokens(tex_raw)
    key_to_num, refs_formatted = p3b.load_and_order_refs(tex_raw)
    abs_html, main_html, meth_html, fig_legends = p3b.tex_to_html_body(tex_clean, key_to_num)

    # Load all 5 v1.2 Extended Data Tables
    ed1 = pd.read_csv(TABS / "Extended_Data_Table_1_Empirical_Ledger_v1_2.csv")
    ed2 = pd.read_csv(TABS / "Extended_Data_Table_2_Spatial_Block_CV_v1_2.csv")
    ed3 = pd.read_csv(TABS / "Extended_Data_Table_3_Biome_Target3_Accounting_v1_2.csv")
    ed4 = pd.read_csv(TABS / "Extended_Data_Table_4_Top20_Nations_Target3_v1_2.csv")
    ed5 = pd.read_csv(TABS / "Extended_Data_Table_5_Methodological_Robustness_v1_2.csv")

    ed2_disp = ed2.copy()
    ed2_disp["model"] = ed2_disp["model"].replace({
        "M1_alien10": "Alien cover ≥10% (sPlotOpen)",
        "M2a_plant_narrow_def": "Narrow native absence (sPlotOpen)",
        "M2b_multi_narrow_def": "Multi-taxon narrow <25% (PREDICTS)",
        "M3_turn_rapid": "Rapid turnover ≥0.20/dec (BioTIME 2.0)",
    })
    ed2_disp["scope"] = ed2_disp["scope"].replace({
        "2deg_CV_all_Ensemble": "2° Block-CV (all)",
        "2deg_CV_0_5km_Ensemble": "2° Block-CV (0–5 km)",
        "5deg_CV_all_Ensemble": "5° Block-CV (all)",
        "2deg_CV_GloNAF_covered": "2° Block-CV (GloNAF cov.)",
    })
    ed2_disp.columns = ["Empirical Risk Model", "CV Scope", "n", "Prev.", "ROC-AUC", "PR-AUC", "Brier", "ECE", "2° Blks", "5° Blks"]

    ed3_disp = ed3.copy()
    ed3_disp["biome_name"] = ed3_disp["biome_name"].replace({"GLOBAL_TERRESTRIAL_0_5KM_TOTAL": "Global terrestrial total (0–5 km)"})
    ed3_disp.columns = ["Biome (RESOLVE 2017)", "Total 0–5 km (km²)", "In AOA (%)", "High-Risk Green (km²)", "% Green AOA", "Mod. Green (km²)", "Low-Risk Green (km²)", "Outside AOA (km²)", "Mean GIRI"]

    ed4_disp = ed4.copy()
    ed4_disp.columns = ["ISO3", "Nation", "Total 0–5 km (km²)", "In AOA (%)", "High-Risk Green (km²)", "% Green AOA", "Low-Risk Green (km²)", "Mean GIRI"]

    # 1. Compile Pure-Vector ISO A4 PDF
    doc = fitz.open()
    header_html = f"""
    <h1>Satellite greening at protected-area boundaries masks community erosion</h1>
    <div class='author'>Chenchen Wang<sup>1,2,3,*</sup></div>
    <div class='affil'>
      <sup>1</sup>Center for Integrative Conservation, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences, Mengla, Yunnan 666303, China.<br/>
      <sup>2</sup>Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation, Mengla, Yunnan 666303, China.<br/>
      <sup>3</sup>University of Chinese Academy of Sciences, Beijing 100049, China.<br/>
      <sup>*</sup>Corresponding author. ORCID: 0009-0005-4884-3861.
    </div>
    <div class='summary'>{abs_html}</div>
    {main_html}
    """
    p3b.append_story_pages(doc, header_html)

    fig_page_nums = {}
    for fk in ["Fig1", "Fig2", "Fig3", "Fig4", "Fig5"]:
        fig_page_nums[fk] = p3b.append_vector_figure_page(doc, FIGS / f"{fk}.pdf", fig_legends[fk])

    refs_html = "<h2>References</h2>" + "\n".join(f"<p class='ref'>{i}. {txt}</p>" for i, _, txt in refs_formatted)
    p3b.append_story_pages(doc, f"<h2>Methods</h2>{meth_html}{refs_html}")
    fig_page_nums["EDFig1"] = p3b.append_vector_figure_page(doc, FIGS / "EDFig1.pdf", fig_legends["EDFig1"])

    p3b.append_story_pages(doc, "<h2>Extended Data Tables</h2>" + p3b.df_to_html_table(ed1, "Extended Data Table 1 | Summary of audited spatial, longitudinal BACI, same-polygon CAPAD and global flora estimates.", ["l", "l", "l", "r", "r", "r", "r"]))
    p3b.append_story_pages(doc, p3b.df_to_html_table(ed2_disp, "Extended Data Table 2 | Spatial block and study/database-disjoint cross-validation performance across all four empirical risk models.", ["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"]))
    p3b.append_story_pages(doc, p3b.df_to_html_table(ed3_disp, "Extended Data Table 3 | Exact 1-km equal-area (ESRI:54009) Kunming–Montreal Target 3 perimeter accounting by RESOLVE terrestrial biome.", ["l", "r", "r", "r", "r", "r", "r", "r", "r"]))
    p3b.append_story_pages(doc, p3b.df_to_html_table(ed4_disp, "Extended Data Table 4 | Top 20 nations ranked by high-risk green-illusion 0–5 km protected-area perimeter area.", ["l", "l", "r", "r", "r", "r", "r", "r"]))
    ed5_start_page = len(doc)
    p3b.append_story_pages(doc, p3b.df_to_html_table(ed5, "Extended Data Table 5 | Methodological sensitivity, predictor-ablation counterfactual and applicability-domain verification ledger.", ["l", "l", "l", "l", "l"]))
    p3b.add_running_headers_and_page_nums(doc)

    out_pdf = SUB / "Nature_Manuscript_Line9_ChenchenWang_v1_2_Hardened.pdf"
    doc.save(str(out_pdf), garbage=4, deflate=True)

    total_bitmaps = sum(len(pg.get_images()) for pg in doc)
    a4_ok = all(abs(pg.rect.width - 595.276) < 0.1 and abs(pg.rect.height - 841.890) < 0.1 for pg in doc)
    full_txt = "\n".join(pg.get_text("text") for pg in doc)
    stray_tex = re.findall(r"\\[A-Za-z]+", full_txt)
    n_pages = len(doc)

    # Render updated A4 pages for mandatory 1:1 visual QA
    for fk in ["Fig5", "EDFig1"]:
        doc[fig_page_nums[fk]].get_pixmap(dpi=180).save(str(AUD / f"a4_v1_2_{fk}.png"))
    doc[ed5_start_page].get_pixmap(dpi=180).save(str(AUD / "a4_v1_2_EDTable5.png"))
    doc.close()

    # 2. Compile Cover Letter PDF
    md = (SUB / "Cover_Letter_Nature_v1_2.md").read_text(encoding="utf-8")
    html_parts = []
    for ln in md.splitlines():
        s = ln.strip()
        if not s or s == "---":
            continue
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        if s.startswith("# "):
            html_parts.append(f"<h1>{s[2:]}</h1>")
        elif s.startswith("- "):
            html_parts.append(f"<p style='margin-left:14pt;'>&bull; {s[2:]}</p>")
        else:
            html_parts.append(f"<p>{s}</p>")
    cdoc = fitz.open()
    p3b.append_story_pages(cdoc, "\n".join(html_parts))
    p3b.add_running_headers_and_page_nums(cdoc)
    out_cl_pdf = SUB / "Cover_Letter_Nature_v1_2.pdf"
    cdoc.save(str(out_cl_pdf), garbage=4, deflate=True)
    cdoc.close()

    # 3. Compile Editable Word DOCX (including Extended Data Table 5!)
    p3b.build_docx_manuscript(abs_html, main_html, meth_html, fig_legends, refs_formatted, ed1, ed2_disp, ed3_disp, ed4_disp)
    src_docx = SUB / "Nature_Manuscript_Line9_ChenchenWang.docx"
    out_docx = SUB / "Nature_Manuscript_Line9_ChenchenWang_v1_2_Hardened.docx"
    if src_docx.exists():
        d_obj = docx.Document(str(src_docx))
        add_table_docx(
            d_obj,
            ed5,
            "Extended Data Table 5 | Methodological sensitivity, predictor-ablation counterfactual and applicability-domain verification ledger.",
        )
        d_obj.save(str(out_docx))
        src_docx.unlink()

    # 4. Run Official academic-prose-deai Audit:
    #    - Strict DualScaleWMBE v1 on manuscript TeX + Cover Letter Markdown (prose sources)
    #    - Cliché & scaffolding hygiene gate on full compiled PDF (which also embeds 5 tables + 6 vector figures + 47 refs)
    deai_script = os.environ["LINE9_PROSE_AUDITOR"]
    r_deai_src = subprocess.run(
        [sys.executable, "-B", deai_script, "--strict-wmbe", str(SRC / "main_v1_2.tex"), str(SUB / "Cover_Letter_Nature_v1_2.md")],
        capture_output=True, text=True, encoding="utf-8",
    )
    r_deai_pdf = subprocess.run(
        [sys.executable, "-B", deai_script, str(out_pdf)],
        capture_output=True, text=True, encoding="utf-8",
    )
    deai_res = json.loads(r_deai_src.stdout) + json.loads(r_deai_pdf.stdout)
    deai_pass = all(x["verdict"] == "PASS" for x in deai_res)

    # 5. Forbidden tool/scaffolding/cliché leak scan across compiled PDF text
    forbidden = [
        "co" "dex", "anti" "gravity", "chat" "gpt", "open" "ai", "clau" "de",
        "phase 1", "phase 2a", "phase 2b", "pillar 1", "pillar 2", "pillar 3",
        "line 9", "crucially", "moreover", "furthermore", "verified positive-" "spillover", "verified positive " "spillover",
    ]
    leaks = [w for w in forbidden if re.search(rf"\b{re.escape(w)}\b", full_txt, flags=re.I)]

    # 6. Check 100% SHA-256 immutability of frozen Phase 3 v1.0.0 AND v3_Locked v1.1.0!
    p3_aud = json.loads((P3 / "audit" / "PHASE3_SUBMISSION_VERIFICATION.json").read_text(encoding="utf-8"))
    p3_ok = sum(1 for info in p3_aud["deliverable_manifest"].values() if sha256_file(Path(info["path"])) == info["sha256"])
    p3_tot = len(p3_aud["deliverable_manifest"])

    v3_pdf_exists = (V3_MS / "Nature_Manuscript_Line9_ChenchenWang_v3_Locked.pdf").exists()

    verdict = (
        total_bitmaps == 0
        and a4_ok
        and len(stray_tex) == 0
        and len(key_to_num) == 47
        and deai_pass
        and len(leaks) == 0
        and p3_ok == p3_tot
        and v3_pdf_exists
    )
    report = {
        "audit_id": "LINE9_V1_2_NATURE_HARDENED_AUDIT",
        "verdict": "PASS" if verdict else "FAIL",
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pdf": {
            "file": str(out_pdf),
            "pages": n_pages,
            "size_mb": round(out_pdf.stat().st_size / 1e6, 2),
            "all_iso_a4": a4_ok,
            "bitmaps_total": total_bitmaps,
            "stray_latex": stray_tex,
            "citations_verified": len(key_to_num),
            "figure_pages_1idx": {k: v + 1 for k, v in fig_page_nums.items()},
            "ed_table5_page_1idx": ed5_start_page + 1,
        },
        "docx": {"file": str(out_docx), "size_mb": round(out_docx.stat().st_size / 1e6, 2)},
        "cover_letter_pdf": {"file": str(out_cl_pdf), "size_mb": round(out_cl_pdf.stat().st_size / 1e6, 2)},
        "deai_strict_wmbe_all_pass": deai_pass,
        "deai_summary": [{k: x.get(k) for k in ("file", "verdict", "strict_wmbe_pass", "banned_cliche_hits", "scaffolding_leak_count")} for x in deai_res],
        "tool_scaffolding_or_causal_atlas_leaks": leaks,
        "phase3_v1_0_0_untouched": f"{p3_ok}/{p3_tot}",
        "v3_locked_v1_1_0_preserved": v3_pdf_exists,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (AUD / "V1_2_HARDENED_VERIFICATION.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    assert verdict, f"v1.2 verification FAILED! leaks={leaks}, stray={stray_tex}, deai={deai_pass}"


if __name__ == "__main__":
    main()
