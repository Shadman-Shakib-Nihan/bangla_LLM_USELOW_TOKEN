"""Build Token-Constrained_BanglaRAG_v6_final.docx.

Merges the full v3 empirical depth (paper_draft/draft_v1.docx) with the
verified v5/revision experiments. All numbers are copied from frozen local
artifacts; the M1/RawTrunc description is code-faithful and includes the
250/275 identical-context note agreed with the author.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

TEXT_WIDTH_TWIPS = 9184  # 16.2 cm A4 text block in the v5 template

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "paper_draft" / "draft_v1.docx"
V5 = ROOT / "Token-Constrained_BanglaRAG_v5_final.docx"
V6 = ROOT / "Token-Constrained_BanglaRAG_v6_final.docx"
FIGURES = ROOT / "results" / "mdpi_revision" / "figures"
TABLES = ROOT / "results" / "mdpi_revision" / "tables"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def body_reset(doc: Document) -> None:
    body = doc.element.body
    sect = body.find(qn("w:sectPr"))
    for child in list(body):
        if child is sect:
            continue
        body.remove(child)


def P(doc: Document, index: int) -> str:
    return doc.paragraphs[index].text.strip()


def h1(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="Heading 1")


def h2(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="Heading 2")


def h3(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="Heading 3")


def para(doc: Document, text: str) -> None:
    if text:
        doc.add_paragraph(text, style="Normal")


def para_replace(doc: Document, text: str, *pairs: tuple[str, str]) -> None:
    for old, new in pairs:
        text = text.replace(old, new)
    para(doc, text)


def bullet(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="List Bullet")


def caption(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="Caption")


def add_figure(doc: Document, stem: str, cap: str, width_cm: float = 15.0) -> None:
    path = FIGURES / f"{stem}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    picture = doc.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.space_before = Pt(6)
    picture.paragraph_format.space_after = Pt(2)
    picture.paragraph_format.keep_with_next = True
    picture.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, cap)


def add_table_xml(doc: Document, src_tbl) -> None:
    new_tbl = copy.deepcopy(src_tbl._tbl)
    grid = new_tbl.find(qn("w:tblGrid"))
    cols = grid.findall(qn("w:gridCol")) if grid is not None else []
    widths = [int(col.get(qn("w:w"))) for col in cols if col.get(qn("w:w"))]
    total = sum(widths)
    if total and total != TEXT_WIDTH_TWIPS:
        scale = TEXT_WIDTH_TWIPS / total
        running = 0
        for index, col in enumerate(cols):
            if index == len(cols) - 1:
                width = TEXT_WIDTH_TWIPS - running
            else:
                width = int(round(int(col.get(qn("w:w"))) * scale))
                running += width
            col.set(qn("w:w"), str(width))
        for cell in new_tbl.findall(".//" + qn("w:tc")):
            tc_pr = cell.find(qn("w:tcPr"))
            if tc_pr is None:
                continue
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None or not tc_w.get(qn("w:w")):
                continue
            tc_w.set(qn("w:w"), str(int(round(int(tc_w.get(qn("w:w"))) * scale))))
    tbl_pr = new_tbl.find(qn("w:tblPr"))
    if tbl_pr is not None:
        tbl_w = tbl_pr.find(qn("w:tblW"))
        if tbl_w is None:
            tbl_w = OxmlElement("w:tblW")
            tbl_pr.append(tbl_w)
        tbl_w.set(qn("w:type"), "dxa")
        tbl_w.set(qn("w:w"), str(TEXT_WIDTH_TWIPS))
    sect = doc.element.body.find(qn("w:sectPr"))
    sect.addprevious(new_tbl)


def add_panel_label(doc: Document, label: str) -> None:
    p = doc.add_paragraph(label, style="Normal")
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    for run in p.runs:
        run.italic = True
        run.bold = True
        run.font.size = Pt(8.5)


def algorithm(doc: Document) -> None:
    caption(doc, "Algorithm 1. Fixed-budget context construction for M1, RawTrunc, and M2.")
    lines = [
        "Input: question q; ranked passages P1..P10 (M1, M2) or P1..P5 (RawTrunc); "
        "budget B in {256, 512, 1024}; tokenizer T; sentence encoder E5.",
        "Output: context C with |T(C)| <= B, or a truncated fallback when no unit fits.",
        "1: Prefix <- concatenate the arm's passages in retrieval rank order",
        "2: if arm is M1 or RawTrunc then",
        "3:   C <- UTF-8-safe truncation of Prefix to the first B tokens under T",
        "4: else if arm is M2 then",
        "5:   S <- split Prefix into sentences at danda, question marks, and newlines; preserve sentence text",
        "6:   score each s in S by cosine(E5_passage(s), E5_query(q))",
        "7:   order S by descending score, breaking ties by original order",
        "8:   add whole sentences greedily while |T(C)| <= B",
        "9:   if no sentence fits then truncate the top-scoring sentence to B tokens",
        "10:  if |T(C)| > B then drop lowest-scoring selected sentences until it fits",
        "11:  reorder retained sentences to original document order",
        "12: end if",
        "13: return C",
    ]
    for line in lines:
        p = doc.add_paragraph(line, style="Normal")
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(0.55)
        for run in p.runs:
            run.font.name = "Courier New"
            run.font.size = Pt(8.2)


def main() -> int:
    v3 = Document(V3)
    v5 = Document(V5)
    v4_hash = sha256(ROOT / "Token-Constrained_BanglaRAG_v4_final.docx")
    v5_hash = sha256(V5)

    shutil.copy2(V5, V6)
    doc = Document(V6)
    body_reset(doc)

    # ---------------- Front matter ----------------
    doc.add_paragraph(P(v5, 1), style="Title")
    doc.add_paragraph(P(v5, 2), style="Normal")
    doc.add_paragraph(P(v5, 3), style="Normal")
    h1(doc, "Abstract")
    para(doc, P(v5, 5))
    para(doc, P(v5, 6))

    # ---------------- 1. Introduction ----------------
    h1(doc, "1. Introduction")
    para(doc, P(v5, 8))
    para(doc, P(v5, 9))
    bullet(doc, "RQ1. How large is the tokenizer fertility gap between Bangla and English across the tokenizers used by candidate generators?")
    bullet(doc, "RQ2. At a fixed context budget, does extractive compression preserve strict answer accuracy relative to full top-k passage context and to budget-matched truncation, and at what token and cost savings?")
    bullet(doc, "RQ3. How well do compressed and full-context arms discriminate answerable from unanswerable items, where do failures concentrate, and how robust is the pattern across budgets, translated versus natural Bangla, and generator families?")
    bullet(doc, "RQ4. How reliable are frozen and independent LLM judges for correctness and abstention, and what does a human audit of hard cases add?")
    bullet(doc, "RQ5. What secondary benchmark-construction lessons emerge from building and auditing the Bangla RAG test set?")
    para(
        doc,
        "The main findings are: (i) the tokenizer gap is large and tokenizer-dependent; "
        "(ii) at 512 tokens, M1 reaches strict-accuracy parity with budget-matched truncation "
        "(80.8% versus 80.4%) while using about half the prompt tokens of full dense top-5 context; "
        "(iii) M1 degrades gracefully at tighter budgets, whereas M2 is more brittle; "
        "(iv) the M1 advantage over M2 on the test split does not replicate on the larger held-out "
        "retrieval evaluation (-0.29 pp [-2.66, 2.09]); (v) removal-based unanswerable labels are "
        "leakage-affected (23.3% [11.8, 40.9] false-clean), so abstention numbers must be read with "
        "that caveat; (vi) a second generator reaches comparable accuracy only at a much higher token "
        "cost; and (vii) judge agreement is high overall but does not settle the hard cases, which "
        "remain concentrated in alternate valid answers, partial answers, and abstention boundaries.",
    )

    # ---------------- 2. Related Work ----------------
    h1(doc, "2. Related Work")
    h2(doc, "2.1. Bangla and Multilingual QA and RAG")
    para(doc, P(v5, 18))
    para(doc, P(v5, 19))
    h2(doc, "2.2. Tokenizer Fertility and Token-Budget Efficiency")
    para(doc, P(v5, 21))
    h2(doc, "2.3. Context Compression for RAG")
    para(doc, P(v5, 23))
    h2(doc, "2.4. Unanswerable Questions and LLM-as-a-Judge")
    para(doc, P(v5, 25))

    # ---------------- 3. Data and Benchmark ----------------
    h1(doc, "3. Data and Benchmark")
    h2(doc, "3.1. Frozen Benchmark and Measurement Path")
    para(doc, P(v5, 28))
    add_figure(doc, "fig1_pipeline", P(v5, 30))
    h2(doc, "3.2. Composition, Splits, and Human Review")
    para(doc, P(v5, 32))
    caption(doc, "Table 1. Dataset and frozen split composition.")
    add_table_xml(doc, v5.tables[0])
    h2(doc, "3.3. Construction Fixes and Leakage Audit")
    para(doc, P(v5, 35))
    caption(doc, "Table 2. Construction and leakage audit of removal-based unanswerable items.")
    add_table_xml(doc, v3.tables[1])

    # ---------------- 4. Materials and Methods ----------------
    h1(doc, "4. Materials and Methods")
    h2(doc, "4.1. Retrieval and Generation Arms")
    para(doc, P(v5, 38))
    h2(doc, "4.2. M1 and RawTrunc: Token-Boundary Truncation")
    para(
        doc,
        "M1 concatenates the top-10 retrieved passages in retrieval rank order and tokenizes "
        "the concatenation with the generator tokenizer. If the total is at most the budget B, "
        "the text is returned unchanged; otherwise it is truncated to the first B tokens at the "
        "tokenizer boundary. M1 applies no sentence scoring and no reordering, so the cut can "
        "fall inside a sentence and can remove evidence that appears later in the ranking. "
        "RawTrunc_B512 is the budget-matched control: it concatenates only the top-5 passages "
        "and applies a strict UTF-8-safe truncation to 512 o200k_base tokens, again without "
        "regard to sentence boundaries. Because the top-5 list is a prefix of the top-10 list, "
        "the M1_B512 and RawTrunc_B512 contexts are byte-identical on 250 of 275 test items; "
        "on the remaining 25 they differ only by the UTF-8 step-back at the cut. The observed "
        "80.8% versus 80.4% difference is therefore a small, interval-crossing accuracy "
        "difference at the same nominal budget, not evidence that M1 preserves sentence-level "
        "evidence better than naive truncation. This distinction matters for interpreting the "
        "M1-versus-M2 comparison: M2 is the only arm that scores and selects whole sentences.",
    )
    h2(doc, "4.3. M2: Sentence-Level E5 Selection")
    para(doc, P(v5, 42))
    h2(doc, "4.4. Generators, Judges, and Audit Samples")
    para(doc, P(v5, 44))
    h2(doc, "4.5. Outcomes and Inference")
    para(doc, P(v5, 46))
    h2(doc, "4.6. Algorithmic Specifications")
    para(
        doc,
        "Algorithm 1 makes the three context arms reproducible from the frozen retrieval "
        "output. M1 and M2 operate on the same top-10 passages; RawTrunc uses the top-5 "
        "prefix. None of the arms uses the gold answer, question type, or judge labels.",
    )
    algorithm(doc)
    para(
        doc,
        "The substantive difference is the selection unit. M1 and RawTrunc are hard prefix "
        "cuts, with M1 retaining the deeper top-10 ranking and RawTrunc stopping at top-5; "
        "M2 is an E5-scored sentence selection with a truncation fallback. In all arms the "
        "generator sees retrieved text only: no compression summary, no answer hint, and no "
        "reordering beyond the restored document order in M2. If a selected sentence is "
        "truncated, the cut is UTF-8-safe; if no sentence fits, the highest-scoring sentence "
        "is truncated rather than dropping the entire context.",
    )
    h2(doc, "4.7. Cross-Model, Judge Reliability, and Human Audit")
    para(doc, P(v5, 67))
    para(doc, P(v5, 68))
    para(doc, P(v5, 69))
    h2(doc, "4.8. Statistical Analysis and Reproducibility")
    para(doc, P(v5, 71))
    para(doc, P(v5, 72))

    # ---------------- 5. Results ----------------
    h1(doc, "5. Results")
    h2(doc, "5.1. RQ1: Tokenizer Fertility")
    para(doc, P(v5, 75))
    add_figure(doc, "fig2_tokenizer_ratio", P(v5, 77))

    h2(doc, "5.2. RQ2: Fixed-Budget Compression, Accuracy, and Cost")
    para(doc, P(v3, 59))
    caption(doc, "Table 3. Retrieval metrics on MIRACL dev and TyDi validation.")
    add_table_xml(doc, v3.tables[2])
    para(
        doc,
        "Table 4 reports the main per-arm metrics and Figure 4 plots strict accuracy against "
        "mean prompt tokens; the 512-token point is the budget at which the compression "
        "comparison is made.",
    )
    para(doc, P(v3, 67))
    caption(doc, "Table 4. Main per-arm metrics, all_275 and human_reviewed side by side.")
    add_table_xml(doc, v3.tables[3])
    para(doc, P(v3, 72))
    para_replace(doc, P(v5, 79), ("Table 2 reports", "Table 5 reports"))
    caption(
        doc,
        "Table 5. Budget sweep for M1 and M2 on the 224 answerable test items, with the "
        "budget-matched RawTrunc_B512 reference. Strict and lenient accuracy use the frozen "
        "Gemini-3.5-flash-lite judge; intervals are 95% Wilson.",
    )
    add_panel_label(doc, "(a) M1 and M2 across budgets")
    add_table_xml(doc, v5.tables[1])
    add_panel_label(doc, "(b) Budget-matched RawTrunc_B512 reference")
    add_table_xml(doc, v5.tables[2])
    add_figure(doc, "fig3_budget_curve", P(v5, 82))
    add_figure(doc, "fig4_pareto_frontier", P(v5, 87))
    para_replace(
        doc,
        P(v3, 73),
        ("reported in Table 4 and Figure 8", "reported in Table 6"),
    )
    caption(doc, "Table 6. Paired comparisons with raw bootstrap p and Holm-adjusted p.")
    add_table_xml(doc, v3.tables[4])
    para(doc, P(v3, 78))
    para_replace(doc, P(v3, 79), ("Table 8", "Table 7"))
    caption(doc, "Table 7. Cost accounting with list prices and free-tier actual billing.")
    add_table_xml(doc, v3.tables[5])

    h2(doc, "5.3. RQ3: Discrimination, Failure Concentration, and Robustness")
    para_replace(doc, P(v3, 83), ("Figure 6 shows the full stacked outcome decomposition", "Figure 5 shows paired outcome flows"))
    add_figure(doc, "fig5_sankey_outcomes", P(v5, 95))
    para_replace(
        doc,
        P(v3, 89),
        ("Table 6 shows", "Table 8 shows"),
        ("audit in Table 9", "audit in Table 2"),
    )
    para_replace(doc, P(v3, 92), ("Table 7 gives", "Table 8 gives"))
    caption(
        doc,
        "Table 8. Hidden-gold-in-context answering and error concentration. Panel (a) "
        "counts removal-based items by whether the hidden gold remains in context; panel "
        "(b) gives exact failure-rule counts.",
    )
    add_panel_label(doc, "(a) Removal-based items by hidden gold in context")
    add_table_xml(doc, v3.tables[6])
    add_panel_label(doc, "(b) Error-analysis counts with exact rules")
    add_table_xml(doc, v3.tables[7])
    para_replace(doc, P(v5, 89), ("Table 4 splits", "Table 9 splits"))
    para_replace(doc, P(v5, 92), ("Table 5 compares", "Table 9 compares"))
    para(doc, P(v5, 96))
    caption(
        doc,
        "Table 9. Translated versus natural Bangla and cross-model comparison on the "
        "100-item revision subset.",
    )
    add_panel_label(doc, "(a) Translated versus natural Bangla (48 translated and 34 natural answerable items)")
    add_table_xml(doc, v5.tables[3])
    add_panel_label(doc, "(b) Gemini versus Qwen on the same 100-item subset (82 answerable items)")
    add_table_xml(doc, v5.tables[4])
    para(doc, P(v5, 98))
    add_figure(doc, "fig6_error_decomposition", P(v5, 100))
    para(doc, P(v5, 102))
    add_figure(doc, "fig7_abstention_panels", P(v5, 104))
    para(doc, P(v3, 86))

    h2(doc, "5.4. RQ4: Judge Reliability and Sensitivity")
    para(doc, P(v3, 96))
    caption(
        doc,
        "Table 10. Judge supported-label agreement and independent second-judge agreement. "
        "Panel (a) reports the frozen judge validation; panel (b) reports agreement between "
        "gpt-oss-120b and the frozen Gemini judge on the 200-item sample.",
    )
    add_panel_label(doc, "(a) Frozen judge supported-label agreement and unsupported sensitivity")
    add_table_xml(doc, v3.tables[8])
    add_panel_label(doc, "(b) Second-judge agreement on the 200-item sample")
    add_table_xml(doc, v5.tables[5])
    para(doc, P(v3, 101))
    para_replace(doc, P(v5, 106), ("Table 6 reports", "Table 10 reports"))
    para(doc, P(v5, 108))
    para(doc, P(v3, 102))
    add_figure(doc, "fig8_judge_reliability", P(v5, 110))
    para_replace(doc, P(v5, 112), ("Table 7 reports", "Table 11 reports"))
    para(doc, P(v5, 113))
    caption(doc, "Table 11. Human audit of 40 hard judge cases. Cells show agreement % [95% Wilson] / Cohen's kappa.")
    add_table_xml(doc, v5.tables[6])

    h2(doc, "5.5. RQ5: Benchmark-Construction Lessons")
    para(doc, P(v3, 104))
    para(doc, P(v3, 105))
    para(doc, P(v3, 106))
    para(doc, P(v3, 107))
    para(doc, P(v5, 116))

    # ---------------- 6. Discussion ----------------
    h1(doc, "6. Discussion")
    para(doc, P(v5, 118))
    para(doc, P(v5, 119))
    para(doc, P(v3, 110))
    para(doc, P(v3, 111))
    para(doc, P(v5, 120))
    para_replace(
        doc,
        P(v3, 112),
        (
            "The judge results are similarly double-edged. ",
            "A complementary judge limitation concerns the unsupported column. ",
        ),
    )

    # ---------------- 7. Limitations ----------------
    h1(doc, "7. Limitations")
    para(
        doc,
        "First, the generation and judging models come from a single model family at "
        "adjacent tiers, so the results may not transfer to other generators, judges, or "
        "prompt families. Second, the benchmark mixes translated and naturally occurring "
        "Bangla, and the revision's translated-versus-natural comparison rests on only 48 "
        "translated and 34 natural answerable items with a mixed pattern; tokenizer "
        "fertility, retrieval quality, and answer style may also differ across the subsets. "
        "Third, the test-split conclusions are sensitive to judge-correction assumptions: "
        "the frozen upper-false-positive scenario moves dense top-5 to 68.7% [64.3, 72.9], "
        "M1 to 68.2% [63.8, 72.4], M2 to 62.3% [57.5, 66.8], and C0 to 39.2% [34.0, 44.7]."
    )
    para(
        doc,
        "Fourth, the human audit is a hard-case set, not a balanced disagreement sample: "
        "only 9 of its 40 rows are true disagreements, so the human-judge comparisons on "
        "the disagreement subset rest on 9 rows and have wide intervals. Fifth, IAA is "
        "limited: the 50-row second-reader review yields 39/43 = 90.7% [77.9, 97.4] derived "
        "decision agreement after excluding 7 first-unreviewed rows, but a formal same-scale "
        "Cohen's kappa is undefined because the two reviews use different label vocabularies. "
        "Sixth, the removal-based unanswerable set is leakage-affected and the hand-written "
        "set is only 15 items, so abstention intervals are wide; the second-judge analysis "
        "also uses 200 rows, 100 per generator and 25 per arm, and its per-arm accuracy check "
        "is descriptive rather than a stable ranking. Seventh, costs are reported at list "
        "price while actual billing was $0.00 on the free tier, and token counts are the "
        "defensible cost proxy for deployment."
    )

    # ---------------- 8. Future Work ----------------
    h1(doc, "8. Future Work")
    for idx in (116, 117, 118, 119, 120, 121):
        bullet(doc, P(v3, idx))

    # ---------------- 9. Conclusion ----------------
    h1(doc, "9. Conclusion")
    para(
        doc,
        "Bangla RAG pays a tokenizer-dependent context tax: the same content required 1.21x "
        "to 5.13x as many tokens as English in the tokenizers tested. In a frozen 418-item "
        "benchmark, a 512-token extractive compressor preserved strict accuracy relative to "
        "budget-matched truncation and matched dense top-5 strict accuracy while using about "
        "half the prompt tokens of full dense top-5 context; it was cheaper at list price, "
        "although free-tier billing was zero. M1 was more stable than M2 across budgets, but "
        "the apparent M1 advantage over M2 on the test split did not replicate on a larger "
        "held-out retrieval evaluation, and a second generator reached comparable accuracy "
        "only at a substantially higher token cost. Abstention looked strong on 15 "
        "hand-written unanswerables but weaker on removal-based items, 23.3% of which leaked "
        "in the clean audit sample. The judge agreed with supported labels but detected only "
        "8.3% of pooled human-unsupported rows, leaving supported-column sensitivity too "
        "imprecise to bound below roughly 12%; a human audit of hard cases concentrated the "
        "remaining disagreements in alternate valid answers, partial answers, and abstention "
        "boundaries. The contribution is therefore a careful measurement of accuracy-at-budget "
        "parity, together with explicit limits on what the accuracy, abstention, and judge "
        "results can support in the current evidence set."
    )

    # ---------------- Back matter ----------------
    h1(doc, "Author Contributions")
    para(doc, P(v5, 127))
    h1(doc, "Funding")
    para(doc, P(v5, 129))
    h1(doc, "Data Availability Statement")
    para(doc, P(v5, 131))
    h1(doc, "Conflicts of Interest")
    para(doc, P(v5, 133))

    # ---------------- References ----------------
    h1(doc, "References")
    for idx in range(135, 157):
        text = P(v5, idx)
        if text:
            para(doc, text)

    # ---------------- Appendix A ----------------
    h1(doc, "Appendix A. Supplementary Analyses and Qualitative Error Examples")
    h2(doc, "A.1. Supplementary Benchmark and Robustness Figures")
    add_figure(doc, "figA1_dataset_funnel", P(v5, 162))
    add_figure(doc, "figA2_forest_plot", P(v5, 164))
    add_figure(doc, "figA3_dumbbell_replication", P(v5, 166))
    add_figure(doc, "figA4_subgroup_multiples", P(v5, 168))
    add_figure(doc, "figA5_radar_summary", P(v5, 170))
    para(doc, P(v5, 158))
    caption(doc, "Table A1. Qualitative example inventory and failure modes.")
    add_table_xml(doc, v5.tables[7])
    for idx in range(171, 215):
        p = v5.paragraphs[idx]
        text = p.text.strip()
        if not text:
            continue
        if p.style.name == "Heading 2":
            h2(doc, text)
        elif p.style.name == "Caption":
            # figure captions are re-added with the figures above
            continue
        else:
            para(doc, text)

    doc.core_properties.subject = "MDPI-style final manuscript v6"
    doc.core_properties.comments = ""
    doc.save(V6)

    assert sha256(ROOT / "Token-Constrained_BanglaRAG_v4_final.docx") == v4_hash
    assert sha256(V5) == v5_hash
    print("wrote", V6)
    print("v6 sha256", sha256(V6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
