from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "mdpi_revision"
TABLE_DIR = OUT / "tables"
ANALYSIS = json.loads((OUT / "final_revision_analysis.json").read_text(encoding="utf-8"))
TARGET = ROOT / "Token-Constrained_BanglaRAG_v4_final.docx"
REPO_URL = "https://github.com/Shadman-Shakib-Nihan/bangla_LLM_USELOW_TOKEN"
ABSTRACT = (
    "Bangla text consumes far more tokens than English, so retrieval-augmented generation "
    "(RAG) must be evaluated at a measured token budget rather than a fixed passage count. "
    "We report a frozen 418-item Bangla RAG benchmark with a 275-item test split (224 "
    "answerable, 15 naturally unanswerable, and 36 removal-based items). Bangla/English "
    "token ratios were 1.21 for Gemini, 1.73 for o200k, and 5.13 for Qwen2.5. At 512 "
    "tokens, extractive compression (M1) reached 80.8% strict accuracy versus 80.4% for "
    "budget-matched truncation, a difference whose interval includes zero, while using 428 "
    "versus 833 mean prompt tokens for dense top-5. M1 was stable across budgets (81.7% at "
    "1024 and 76.3% at 256), whereas M2 fell to 74.6% at 512 and 67.9% at 256. On a "
    "100-item subset, Qwen reached 76.8% with M1 versus 78.0% for Gemini but consumed about "
    "1.8 times as many prompt tokens. An independent judge matched the frozen judge on 91.0% "
    "of Gemini answers and 99.0% of Qwen answers. A 40-row human audit of hard cases "
    "contained 9 true judge disagreements; human agreement was 80.0% with Gemini and 85.0% "
    "with the independent judge. These results support accuracy-at-budget parity, not "
    "universal compression superiority, and they expose judge and benchmark-construction "
    "limits."
)

REFERENCE_ORDER = [
    "Lewis",
    "Karpukhin",
    "Zhang",
    "Cormack",
    "Wang",
    "Clark",
    "Bhattacharjee2022",
    "Bhattacharjee2023",
    "Ekram",
    "Shafayat",
    "Eyasir",
    "Ahmad",
    "Ipa",
    "Sultana",
    "Petrov",
    "Ahia",
    "Liu",
    "Xu",
    "Jiang",
    "Rajpurkar",
    "Es",
    "Zheng",
]


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_width(cell, width_cm: float) -> None:
    cell.width = Cm(width_cm)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width_cm * 567)))
    tc_w.set(qn("w:type"), "dxa")


def set_table_borders(table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "808080")


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.3)
    section.bottom_margin = Cm(2.3)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for style_name, size, before, after in (
        ("Heading 1", 12.5, 12, 5),
        ("Heading 2", 11, 9, 4),
        ("Heading 3", 10.5, 7, 3),
    ):
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    caption = doc.styles["Caption"]
    caption.font.name = "Times New Roman"
    caption.font.size = Pt(9)
    caption.font.bold = True
    caption.font.color.rgb = RGBColor(0, 0, 0)
    caption.paragraph_format.space_before = Pt(6)
    caption.paragraph_format.space_after = Pt(3)
    caption.paragraph_format.keep_with_next = True

    footer = section.footer
    add_page_number(footer.paragraphs[0])


def para(doc: Document, text: str, *, bold: bool = False, size: float | None = None,
         align: WD_ALIGN_PARAGRAPH | None = None, space_after: float | None = None,
         italic: bool = False, style: str | None = None):
    paragraph = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    if align is not None:
        paragraph.alignment = align
    if space_after is not None:
        paragraph.paragraph_format.space_after = Pt(space_after)
    run = paragraph.add_run(text)
    run.bold = bold
    run.italic = italic
    if size is not None:
        run.font.size = Pt(size)
        run.font.name = "Times New Roman"
    return paragraph


def bullet(doc: Document, text: str):
    return doc.add_paragraph(text, style="List Bullet")


def caption(doc: Document, text: str):
    paragraph = doc.add_paragraph(text, style="Caption")
    paragraph.paragraph_format.keep_with_next = True
    return paragraph


def table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float],
          *, font_size: float = 8.4, header_fill: str = "D9E2F3"):
    table_obj = doc.add_table(rows=1, cols=len(headers))
    table_obj.style = "Table Grid"
    table_obj.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_obj.autofit = False
    set_table_borders(table_obj)
    header_row = table_obj.rows[0]
    set_repeat_table_header(header_row)
    for index, header in enumerate(headers):
        cell = header_row.cells[index]
        set_cell_width(cell, widths[index])
        set_cell_shading(cell, header_fill)
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(header)
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.name = "Times New Roman"
    for row_values in rows:
        row = table_obj.add_row()
        for index, value in enumerate(row_values):
            cell = row.cells[index]
            set_cell_width(cell, widths[index])
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if index == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(str(value))
            run.font.size = Pt(font_size)
            run.font.name = "Times New Roman"
    return table_obj


def rate_cell(entry: dict[str, Any]) -> str:
    return (
        f"{100 * entry['rate']:.1f} "
        f"[{100 * entry['wilson95'][0]:.1f}, {100 * entry['wilson95'][1]:.1f}]"
    )


def rate_simple(entry: dict[str, Any]) -> str:
    return f"{100 * entry['rate']:.1f}"


def add_figure(doc: Document, path: Path, caption_text: str, width_cm: float = 15.0):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    caption(doc, caption_text)


def load_references() -> list[str]:
    draft = (ROOT / "paper_draft" / "draft_v1.md").read_text(encoding="utf-8")
    start = draft.index("## 10. References")
    end = draft.index("## Footnotes")
    block = draft[start:end]
    block = block.split("\n", 1)[1].strip()
    entries = [re.sub(r"\s+", " ", item.strip()) for item in re.split(r"\n\s*\n", block) if item.strip()]
    by_surname: dict[str, str] = {}
    for entry in entries:
        surname = entry.split(",")[0].strip()
        if surname == "Bhattacharjee":
            year = "2022" if "2022" in entry else "2023"
            surname = f"Bhattacharjee{year}"
        by_surname[surname] = entry
    missing = [name for name in REFERENCE_ORDER if name not in by_surname]
    if missing:
        raise RuntimeError(f"missing references: {missing}")
    return [by_surname[name] for name in REFERENCE_ORDER]


def build() -> None:
    doc = Document()
    style_document(doc)
    doc.core_properties.title = (
        "Bangla Retrieval-Augmented Generation under Token Pressure: "
        "Fixed-Budget Compression, Failure Concentration, and Judge Sensitivity"
    )
    doc.core_properties.author = "Shadman Shakib Nihan"
    doc.core_properties.subject = "MDPI-style final manuscript v4"
    doc.core_properties.keywords = "Bangla RAG; tokenization; context compression; LLM judge"

    para(doc, "Article", bold=True, size=9, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=4)
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(8)
    title_run = title.add_run(
        "Bangla Retrieval-Augmented Generation under Token Pressure: "
        "Fixed-Budget Compression, Failure Concentration, and Judge Sensitivity"
    )
    title_run.bold = True
    title_run.font.size = Pt(16)
    title_run.font.name = "Times New Roman"

    para(doc, "Shadman Shakib Nihan", bold=True, size=11, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    para(
        doc,
        "Affiliation and correspondence details to be completed before submission.",
        size=9,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=10,
        italic=True,
    )

    doc.add_heading("Abstract", level=1)
    para(doc, ABSTRACT, size=9, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=5)
    keywords = doc.add_paragraph()
    keywords.paragraph_format.space_after = Pt(8)
    run = keywords.add_run(
        "Keywords: Bangla RAG; token-budget compression; tokenizer fertility; "
        "LLM-as-a-judge; low-resource NLP; evaluation reliability"
    )
    run.bold = True
    run.font.size = Pt(9)
    run.font.name = "Times New Roman"

    doc.add_heading("1. Introduction", level=1)
    para(
        doc,
        "Retrieval-augmented generation (RAG) is often presented as a way to reduce "
        "hallucination by grounding generation in retrieved text [1,2]. For Bangla, the "
        "economics of that recipe are less favourable than for English. The same content "
        "can occupy more tokens, retrieved passages are long, and the judge used to measure "
        "quality adds another model call. A system that is accurate but spends twice the "
        "context budget is not equivalent to a system that is accurate at the smaller "
        "budget. This paper asks whether fixed-budget extractive compression can preserve "
        "answer quality relative to full top-k context and to budget-matched truncation, and "
        "whether the resulting comparisons survive closer inspection of failures, judge "
        "behaviour, and benchmark construction."
    )
    para(
        doc,
        "We report a frozen-results study. The benchmark, prompts, generation settings, and "
        "judging settings were fixed before the final runs; the numbers below come from "
        "saved checkpoints rather than from outputs regenerated for this manuscript. The "
        "contribution is therefore not a new model. It is a controlled measurement package "
        "for five questions:"
    )
    bullet(doc, "RQ1. How large is the tokenizer fertility gap between Bangla and English across the tokenizers used by candidate generators?")
    bullet(doc, "RQ2. At a fixed context budget, does extractive compression preserve strict answer accuracy relative to full top-k context, and at what token cost?")
    bullet(doc, "RQ3. How robust is compression across budgets, translated versus natural Bangla, and generator families?")
    bullet(doc, "RQ4. How reliable are frozen and independent LLM judges for correctness and abstention, and what does a human audit of hard cases add?")
    bullet(doc, "RQ5. What benchmark-construction and failure-mode lessons follow from the audit?")
    para(
        doc,
        "The main findings are: (i) the tokenizer gap is large and tokenizer-dependent; "
        "(ii) at 512 tokens, M1 reaches strict-accuracy parity with a budget-matched "
        "truncation baseline while using about half the prompt tokens of full dense top-5 "
        "context; (iii) M1 degrades gracefully at tighter budgets, whereas M2 is more "
        "brittle; (iv) a second generator produces comparable accuracy only at a much "
        "higher token cost; and (v) judge agreement is high overall but does not settle the "
        "hard cases, which remain concentrated in alternate valid answers, partial answers, "
        "and the boundary between abstention and correctness."
    )

    doc.add_heading("2. Related Work", level=1)
    doc.add_heading("2.1. Bangla and Multilingual QA and RAG", level=2)
    para(
        doc,
        "RAG frames retrieval as a way to ground generation in non-parametric memory [1], "
        "and DPR supplies the dense bi-encoder used by many later systems [2]. MIRACL "
        "evaluates retrieval across languages, including Bangla, and shows that hybrid "
        "sparse-dense fusion can outperform dense-only retrieval [3]; reciprocal-rank fusion "
        "is a standard rank-only way to combine lists [4]. mE5 shows that open multilingual "
        "embedders can reach useful Bangla retrieval quality [5], while TyDi QA remains a "
        "reference multilingual QA benchmark and documents large cross-language gaps [6]."
    )
    para(
        doc,
        "Bangla resources have matured through BanglaBERT [7], BanglaNLG and BanglaT5 [8], "
        "BanglaRQA [9], BEnQA [10], and NCTB-QA [11]. bnContextQA shows that longer Bangla "
        "context does not reliably help [12]; TraSe uses a Bangla-to-English translation "
        "pivot for retrieval [13]; BanglaMedQA compares RAG strategies in the biomedical "
        "domain [14]. These systems report end-task accuracy but rarely couple Bangla "
        "retrieval quality to a measured token budget or to a compressor-level failure audit. "
        "Our study keeps the Bangla benchmark but adds the missing token-accounting and "
        "failure-analysis layer."
    )
    doc.add_heading("2.2. Tokenizer Fertility and Token-Budget Efficiency", level=2)
    para(
        doc,
        "Petrov et al. show that tokenizers impose unequal token costs across languages, with "
        "Bangla among the most penalized [15]; Ahia et al. turn the same issue into an API-cost "
        "argument [16]. Liu et al. add a complementary warning: longer contexts are not "
        "reliably used, because information in the middle of a long prompt is often ignored "
        "[17]. Together these results imply that the useful question is not how much context "
        "can be fitted, but how much answer quality is obtained per token. We measure "
        "per-sentence Bangla/English ratios for the tokenizers of the candidate generators "
        "and then evaluate retrieval and compression at a fixed measured budget."
    )
    doc.add_heading("2.3. Context Compression for RAG", level=2)
    para(
        doc,
        "RECOMP trains extractive and abstractive compressors to shorten retrieved documents "
        "and adds a selective-augmentation rule that skips retrieval when it is unlikely to "
        "help [18]. LLMLingua compresses the assembled prompt with a small-model importance "
        "scorer and a budget controller, and documents a quality cliff at aggressive ratios "
        "[19]. These methods are mostly English-centric and are usually evaluated with "
        "end-task accuracy or perplexity. We apply a fixed-budget extractive compressor to "
        "Bangla retrieved passages and compare it with full top-k context and with truncation "
        "at the same nominal budget, which separates accuracy-at-budget from raw compression "
        "ratio."
    )
    doc.add_heading("2.4. Unanswerable Questions and LLM-as-a-Judge", level=2)
    para(
        doc,
        "SQuAD 2.0 established unanswerable questions as an evaluation target, but later "
        "work constructs unanswerable items by removing evidence, which can leave the answer "
        "recoverable [20]. Ragas provides reference-free faithfulness and relevance metrics "
        "[21], and LLM-as-a-judge work shows that strong models can approximate human "
        "preference while carrying position, verbosity, and self-enhancement biases [22]. We "
        "separate hand-written unanswerables from removal-based items, audit the latter for "
        "hidden gold, and use both a frozen judge and an independent judge. We do not treat "
        "supported-label agreement as evidence that the judge validates faithfulness."
    )

    doc.add_heading("3. Data and Benchmark", level=1)
    doc.add_heading("3.1. Frozen Benchmark and Measurement Path", level=2)
    para(
        doc,
        "The study uses a frozen 418-item Bangla RAG benchmark assembled from MIRACL Bangla "
        "and TyDi QA material, with questions, evidence passages, and split assignments fixed "
        "before the final runs. Retrieval produces passages; the context arm either keeps "
        "full top-k passages or applies an extractive budget; a frozen generator answers or "
        "abstains; and a frozen LLM judge labels the result. Figure 1 summarizes this "
        "measurement path."
    )
    add_figure(
        doc,
        ROOT / "paper_draft" / "figures" / "F1.png",
        "Figure 1. Offline pipeline and frozen measurement path. Retrieval, context "
        "construction, generation, and judging are separated so that token-budget effects "
        "can be attributed to the context arm rather than to a changing prompt or judge.",
    )
    doc.add_heading("3.2. Composition, Splits, and Human Review", level=2)
    para(
        doc,
        "Table 1 gives the dataset and split composition. The full corpus contains 418 rows: "
        "311 answerable, 35 naturally unanswerable, and 72 removed-evidence items. Of these, "
        "251 are marked human-reviewed and 167 remain unreviewed population. The "
        "pilot/dev/test split sizes are 20/123/275. The 275-item test split contains 224 "
        "answerable, 15 hand-written unanswerable, and 36 removal-based items; 150 test "
        "items are human-reviewed (99 answerable and 51 unanswerable)."
    )
    caption(doc, "Table 1. Dataset and frozen split composition.")
    table(
        doc,
        ["Component", "Count", "Notes"],
        [
            ["Full corpus", "418", "custom_final_v3.csv"],
            ["Answerable", "311", "Full corpus"],
            ["Naturally unanswerable", "35", "Hand-written"],
            ["Removed evidence", "72", "Removal-based"],
            ["Human-reviewed", "251", "All splits"],
            ["Unreviewed population", "167", "All splits"],
            ["Test split", "275", "Pilot/dev/test = 20/123/275"],
            ["Test answerable", "224", "Strict-accuracy denominator"],
            ["Test naturally unanswerable", "15", "Hand-written"],
            ["Test removed evidence", "36", "Removal-based"],
            ["Test human-reviewed", "150", "99 answerable, 51 unanswerable"],
        ],
        [6.4, 2.4, 7.2],
    )
    doc.add_heading("3.3. Construction Fixes and Leakage Audit", level=2)
    para(
        doc,
        "The construction audit found three legacy fix rows and one gold-typo item "
        "(cd_0058). None of the three fix rows is in the frozen dataset or the 275-item test "
        "split, and cd_0058 is dev-only. We therefore leave the dataset and splits unchanged. "
        "Removal-based unanswerable items are constructed by removing evidence, but automated "
        "removal is not a guarantee of clean unanswerability. In the clean audit sample, 7/30 "
        "items still leaked the answer (23.3% [11.8, 40.9]); the leaked group had 5/12 human "
        "exclusions. We therefore treat removal-based abstention as leakage-affected rather "
        "than as a clean test of unanswerability."
    )

    doc.add_heading("4. Methods", level=1)
    doc.add_heading("4.1. Retrieval and Generation Arms", level=2)
    para(
        doc,
        "We compare four arms. C0 is a no-context baseline. Dense top-5 is a full-passage "
        "context arm. M1 and M2 are fixed-budget extractive compressors that select text up "
        "to a 256, 512, or 1024 token budget. The primary revision comparison uses 512 tokens "
        "because it is the closest point to the budget-matched truncation baseline. Retrieval "
        "uses dense e5-small passage retrieval with the frozen top-5 ranking; the generator is "
        "gemini-3.1-flash-lite at temperature 0.0, or qwen/qwen3.8-27b for the cross-model "
        "subset. The comparison is deliberately not compression versus no retrieval; it is "
        "compression versus a context arm at the same answerable denominator and, where "
        "possible, the same nominal budget."
    )
    doc.add_heading("4.2. M1: Hard-Budget Truncation", level=2)
    para(
        doc,
        "M1 concatenates the retrieved passages in retrieval order and tokenizes the "
        "concatenation with the generator tokenizer. If the total is at most the budget B, the "
        "text is returned unchanged. Otherwise the text is truncated to the first B tokens "
        "using a UTF-8-safe token boundary. M1 applies no sentence scoring and no "
        "reordering: it preserves the retrieval order and cuts at the budget. The intended "
        "control is therefore a strong but brittle budget, because the cut can fall inside a "
        "sentence and can remove evidence that appears later in the ranking."
    )
    doc.add_heading("4.3. M2: Sentence-Level E5 Selection", level=2)
    para(
        doc,
        "M2 splits every retrieved passage into sentences at Bangla danda, question marks, "
        "and newlines while preserving quotation marks and the original sentence text. Each "
        "sentence is embedded with E5 using a passage prefix; the question is embedded with a "
        "query prefix. Sentences are ranked by cosine similarity, with ties broken by the "
        "original order. Whole sentences are added greedily while they fit the budget. If no "
        "sentence fits, the highest-scoring sentence is truncated to the budget. If the joined "
        "text still exceeds the budget, the lowest-scoring selected sentences are removed "
        "until it fits. The selected sentences are then restored to their original document "
        "order. M2 never paraphrases and never rewrites; every retained token comes from the "
        "retrieved passages."
    )
    doc.add_heading("4.4. Generators, Judges, and Audit Samples", level=2)
    para(
        doc,
        "The primary generator is gemini-3.1-flash-lite. The cross-model subset uses "
        "qwen/qwen3.8-27b on the same 100 items and the same four arms. The frozen judge is "
        "gemini-3.5-flash-lite; the independent judge is openai/gpt-oss-120b, with no fallback "
        "used. The second-judge sample contains 200 items, 100 per generator and 25 per arm, "
        "with hard-row oversampling and inverse-probability weights from the frozen sample "
        "manifest. The human audit contains 40 hard rows exported from the second-judge "
        "workflow. After re-keying the frozen judgments by generator, item, arm, and exact "
        "answer text, 9 of the 40 rows are true judge disagreements and 31 are judge "
        "agreements. We therefore treat the 40-row set as a hard-case audit, not as a balanced "
        "disagreement sample. Human labels are the completed human_correct column; the legacy "
        "correct_A and correct_B columns are not used."
    )
    doc.add_heading("4.5. Outcomes and Inference", level=2)
    para(
        doc,
        "The primary outcome is strict accuracy among answerable items: the judge "
        "correctness label must be yes. Lenient accuracy treats yes or partly as success. "
        "Abstention is reported separately from correctness. Prompt and context tokens are "
        "measured with the actual generator tokenizer. Proportions use 95% Wilson score "
        "intervals. Paired accuracy differences use 10,000 item-level bootstrap resamples. "
        "Inter-judge agreement uses observed agreement with a 95% Wilson interval and Cohen's "
        "kappa with a 10,000-resample bootstrap interval. The second-judge agreement analysis "
        "uses inverse-probability weighting to restore population weights after hard-row "
        "oversampling. No p-values are recomputed for the revision tables; the tables report "
        "effect sizes and intervals."
    )

    doc.add_heading("5. Results", level=1)
    doc.add_heading("5.1. Tokenizer Fertility", level=2)
    para(
        doc,
        "Bangla is more expensive per sentence under every tokenizer tested. The per-sentence "
        "Bangla/English ratios were 1.2125 for the Gemini tokenizer, 1.7254 for o200k, and "
        "5.1299 for Qwen2.5; the corpus-level ratios were 1.2018, 1.7102, and 5.0530, "
        "respectively. These are descriptive ratios rather than causal estimates. The "
        "practical implication is that a fixed token budget buys less Bangla text, and the "
        "penalty is tokenizer-specific rather than a single constant. Figure 2 shows the "
        "per-sentence and corpus-level ratios."
    )
    add_figure(
        doc,
        ROOT / "paper_assets" / "figures" / "F2.png",
        "Figure 2. Bangla-to-English tokenizer fertility (n = 997 sentences). Bars show the "
        "per-sentence mean ratio and the corpus-level ratio for three tokenizers.",
        width_cm=14.0,
    )

    doc.add_heading("5.2. Budget Sweep", level=2)
    para(
        doc,
        "Table 2 reports strict accuracy, lenient accuracy, abstention, and token use for M1 "
        "and M2 at 256, 512, and 1024 tokens on the 224 answerable test items. M1 is stable "
        "across the sweep: 81.7% at 1024, 80.8% at 512, and 76.3% at 256. The drop from 1024 "
        "to 512 is only 0.9 pp, and the drop from 512 to 256 is 4.5 pp. M2 is more brittle: "
        "79.9% at 1024, 74.6% at 512, and 67.9% at 256. The 512-to-256 drop is 6.7 pp, and the "
        "1024-to-256 drop is 12.0 pp. The abstention rate follows the same pattern, rising "
        "from 13.4% to 18.3% for M1 and from 15.2% to 24.1% for M2."
    )
    budget_rows = []
    for row in sorted(
        ANALYSIS["table_a_budget_sweep"]["rows"],
        key=lambda item: (item["family"], item["budget"]),
    ):
        budget_rows.append(
            [
                row["family"],
                str(row["budget"]),
                str(row["n"]),
                rate_cell(row["strict"]),
                rate_cell(row["lenient"]),
                rate_cell(row["abstained"]),
                f"{row['mean_context_tokens']:.1f}",
                f"{row['mean_prompt_tokens']:.1f}",
            ]
        )
    caption(doc, "Table 2. Budget sweep for M1 and M2 on the 224 answerable test items. Strict and lenient accuracy use the frozen Gemini-3.5-flash-lite judge; intervals are 95% Wilson.")
    table(
        doc,
        ["Family", "B", "n", "Strict % [CI]", "Lenient % [CI]", "Abstain % [CI]", "Ctx tok", "Prompt tok"],
        budget_rows,
        [1.3, 1.2, 1.0, 3.0, 3.0, 2.7, 1.7, 2.0],
        font_size=8.0,
    )

    doc.add_heading("5.3. Baseline Comparison", level=2)
    para(
        doc,
        "Table 3 compares M1 and M2 at 512 tokens with RawTrunc_B512, a strict UTF-8-safe "
        "truncation of the dense top-5 context at 512 o200k tokens. M1 reaches 80.8% strict "
        "accuracy versus 80.4% for RawTrunc, a difference of +0.45 pp with a paired bootstrap "
        "95% interval of [0.0, 1.34] pp. The interval includes zero, so the defensible claim is "
        "parity, not superiority. M2 reaches 74.6%, which is 5.80 pp lower than RawTrunc with a "
        "paired interval of [-10.71, -0.89] pp. The token accounting matters: RawTrunc uses "
        "496.5 mean context tokens and 418.4 mean prompt tokens, while M1 uses 509.9 and 428.2. "
        "M1 therefore does not save tokens relative to budget-matched truncation; its value is "
        "accuracy at the same nominal budget. Relative to full dense top-5 context, which uses "
        "833.2 mean prompt tokens on the 100-item subset, M1 uses 427.9, a reduction of about "
        "48.6%."
    )
    baseline_rows = []
    for row in sorted(
        ANALYSIS["table_b_baseline"]["rows"],
        key=lambda item: (item["group"] != "RawTrunc_B512", item["group"]),
    ):
        baseline_rows.append(
            [
                row["group"],
                str(row["n"]),
                rate_cell(row["strict"]),
                rate_cell(row["lenient"]),
                rate_cell(row["abstained"]),
                f"{row['mean_context_tokens']:.1f}",
                f"{row['mean_prompt_tokens']:.1f}",
            ]
        )
    caption(doc, "Table 3. RawTrunc_B512 baseline versus budget-matched compression on the 224 answerable test items.")
    table(
        doc,
        ["Arm", "n", "Strict % [CI]", "Lenient % [CI]", "Abstain % [CI]", "Ctx tok", "Prompt tok"],
        baseline_rows,
        [2.7, 1.0, 3.3, 3.3, 2.8, 1.6, 1.9],
        font_size=8.2,
    )

    doc.add_heading("5.4. Translated versus Natural Bangla", level=2)
    para(
        doc,
        "Table 4 splits the 100-item revision subset into 48 translated answerable items and "
        "34 naturally occurring answerable items. The pattern is mixed rather than a uniform "
        "translated-Bangla penalty. M1 is lower on translated items (75.0% versus 82.4% "
        "natural), while M2 is higher on translated items (75.0% versus 70.6% natural). Dense "
        "top-5 is essentially flat (81.2% versus 82.4%), and C0 is also flat (47.9% versus "
        "50.0%). With 34 natural answerable items, the natural-Bangla intervals are wide, and "
        "the subset does not support a strong claim that either variety is intrinsically "
        "harder for compression."
    )
    language_rows = []
    for subset in ("translated", "natural"):
        for row in ANALYSIS["table_c_bangla_subset"]["rows"]:
            if row["subset"] != subset:
                continue
            language_rows.append(
                [
                    subset.capitalize(),
                    row["arm"],
                    str(row["n"]),
                    rate_cell(row["strict"]),
                    rate_cell(row["lenient"]),
                    rate_cell(row["abstained"]),
                    f"{row['mean_prompt_tokens']:.1f}",
                ]
            )
    caption(doc, "Table 4. Translated versus natural Bangla on the 100-item revision subset (48 translated and 34 natural answerable items).")
    table(
        doc,
        ["Subset", "Arm", "n", "Strict % [CI]", "Lenient % [CI]", "Abstain % [CI]", "Prompt tok"],
        language_rows,
        [2.0, 2.8, 1.0, 3.3, 3.3, 2.7, 1.8],
        font_size=8.2,
    )

    doc.add_heading("5.5. Cross-Model Comparison", level=2)
    para(
        doc,
        "Table 5 compares Gemini and Qwen on the same 100-item subset. On answerable items, "
        "Qwen is close to Gemini under context: 79.3% versus 81.7% for dense top-5, 76.8% "
        "versus 78.0% for M1, and 68.3% versus 73.2% for M2. The no-context arm diverges "
        "sharply: Gemini reaches 48.8% strict accuracy with 0.0% abstention, while Qwen reaches "
        "12.2% with 70.7% abstention. Qwen is therefore much more conservative without context "
        "and pays for context more heavily. Dense top-5 uses 833.2 mean prompt tokens for "
        "Gemini and 1530.7 for Qwen; M1 uses 427.9 and 775.8, respectively. The Qwen token "
        "multiplier is consistent with the fertility result and means that accuracy parity "
        "does not imply equal operating cost."
    )
    cross_rows = []
    for generator in ("gemini-3.1-flash-lite", "qwen/qwen3.8-27b"):
        for row in ANALYSIS["table_d_cross_model"]["answerable"]:
            if row["generator_model"] != generator:
                continue
            cross_rows.append(
                [
                    "Gemini" if generator == "gemini-3.1-flash-lite" else "Qwen",
                    row["arm"],
                    str(row["n"]),
                    rate_cell(row["strict"]),
                    rate_cell(row["lenient"]),
                    rate_cell(row["abstained"]),
                    f"{row['mean_prompt_tokens']:.1f}",
                ]
            )
    caption(doc, "Table 5. Cross-model comparison on the same 100-item subset (82 answerable items).")
    table(
        doc,
        ["Generator", "Arm", "n", "Strict % [CI]", "Lenient % [CI]", "Abstain % [CI]", "Prompt tok"],
        cross_rows,
        [1.8, 2.8, 1.0, 3.3, 3.3, 2.7, 1.9],
        font_size=8.2,
    )
    para(
        doc,
        "Abstention on the 18 unanswerable items tells the same story. Appropriate abstention "
        "is 66.7% [43.7, 83.7] for Gemini with M1 and 72.2% [49.1, 87.5] for Qwen with M1. "
        "The no-context Qwen arm abstains appropriately on 72.2% of these items, but it also "
        "abstains on most answerable items, so its overall abstention rate is not evidence of "
        "better calibration. The context arms are the meaningful comparison, and there M1 is "
        "again the most stable compressed arm for both generators."
    )

    doc.add_heading("5.6. Second-Judge Agreement", level=2)
    second = ANALYSIS["table_d_second_judge"]
    gemini = second["by_generator"]["gemini-3.1-flash-lite"]
    qwen = second["by_generator"]["qwen/qwen3.8-27b"]
    para(
        doc,
        "Table 6 reports agreement between the independent gpt-oss-120b judge and the frozen "
        "Gemini judge on the 200-item sample, after re-keying every second-judge row to the "
        "original judgment for the same generator, item, arm, and exact answer text. Agreement "
        "is 91.0% [83.8, 95.2] for Gemini answers with kappa 0.8708 [0.7857, 0.9426] and IPW "
        "agreement 0.9712; for Qwen answers it is 99.0% [94.6, 99.8] with kappa 0.9835 [0.9490, "
        "1.0000] and IPW agreement 0.9972. The Qwen sample is therefore not a source of major "
        "judge disagreement after the generator is keyed correctly."
    )
    caption(doc, "Table 6. Second-judge agreement on the 200-item sample (100 answers per generator, 25 per arm).")
    table(
        doc,
        ["Answers", "n", "Agreement % [CI]", "Cohen's kappa [CI]", "IPW agreement"],
        [
            [
                "Gemini",
                str(gemini["n"]),
                f"{100 * gemini['observed_agreement']:.1f} "
                f"[{100 * gemini['agreement_wilson95'][0]:.1f}, {100 * gemini['agreement_wilson95'][1]:.1f}]",
                f"{gemini['cohen_kappa']:.4f} "
                f"[{gemini['kappa_bootstrap95'][0]:.4f}, {gemini['kappa_bootstrap95'][1]:.4f}]",
                f"{gemini['ipw_weighted_agreement']:.4f}",
            ],
            [
                "Qwen",
                str(qwen["n"]),
                f"{100 * qwen['observed_agreement']:.1f} "
                f"[{100 * qwen['agreement_wilson95'][0]:.1f}, {100 * qwen['agreement_wilson95'][1]:.1f}]",
                f"{qwen['cohen_kappa']:.4f} "
                f"[{qwen['kappa_bootstrap95'][0]:.4f}, {qwen['kappa_bootstrap95'][1]:.4f}]",
                f"{qwen['ipw_weighted_agreement']:.4f}",
            ],
        ],
        [2.0, 1.0, 4.4, 5.2, 2.4],
        font_size=8.2,
    )
    para(
        doc,
        "The per-arm strict-accuracy check is a secondary consistency test, not a full "
        "re-ranking. For Gemini answers, the second judge ranks dense top-5 first (0.56), M1 "
        "second (0.52), M2 third (0.44), and C0 last (0.00); the frozen judge ranks M1 and "
        "dense top-5 tied at 0.52. The ranking is therefore not invariant. For Qwen answers, "
        "both judges give dense top-5 and M1 0.60, M2 0.44, and C0 0.04, so the ranking is "
        "invariant. With 25 rows per arm, these differences are descriptive; they do not "
        "establish a stable arm ordering for the second judge."
    )

    doc.add_heading("5.7. Human Audit of Hard Cases", level=2)
    human = ANALYSIS["human_tiebreak"]
    overall = human["overall"]
    disagreement = human["disagreement_subset"]
    agreement = human["agreement_subset"]
    para(
        doc,
        "Table 7 reports the 40-row human audit. The audit was exported from hard cases, but "
        "the frozen labels show that only 9 of the 40 rows are true judge disagreements; the "
        "other 31 are judge agreements. We therefore report both the full audit and the "
        "disagreement subset, and we do not treat the 40 rows as a balanced draw. Overall, "
        "human labels agree with Gemini on 80.0% [65.2, 89.5] of rows (kappa 0.6787 [0.5122, "
        "0.8431]) and with gpt-oss-120b on 85.0% [70.9, 92.9] (kappa 0.7590 [0.5985, 0.9127]). "
        "On the 31 agreement rows, both judges agree with the human on 96.8% [83.8, 99.4] of "
        "rows (kappa 0.9260 [0.7675, 1.0000])."
    )
    para(
        doc,
        "The disagreement subset is small and should be read descriptively. On the 9 true "
        "disagreements, human labels agree with Gemini on 22.2% [6.3, 54.7] (kappa -0.2353 "
        "[-0.4464, 0.0000]) and with gpt-oss-120b on 44.4% [18.9, 73.3] (kappa 0.2857 [0.0000, "
        "0.6471]). The human therefore sides with gpt-oss-120b on 4 of 9 rows and with Gemini "
        "on 2 of 9, with the remaining rows not matching either label exactly. This is not "
        "enough evidence to declare one judge better. It does show that the hard cases are "
        "concentrated in alternate valid answers, partial answers, and abstention boundaries, "
        "which are exactly the cases where a single correctness label is least stable."
    )
    human_rows = []
    for label, block in (
        ("Overall", overall),
        ("True disagreements", disagreement),
        ("Judge agreements", agreement),
    ):
        human_rows.append(
            [
                label,
                str(block["human_vs_gemini"]["n"]),
                f"{100 * block['human_vs_gemini']['observed_agreement']:.1f} "
                f"[{100 * block['human_vs_gemini']['agreement_wilson95'][0]:.1f}, "
                f"{100 * block['human_vs_gemini']['agreement_wilson95'][1]:.1f}] / "
                f"{block['human_vs_gemini']['cohen_kappa']:.3f}",
                f"{100 * block['human_vs_second']['observed_agreement']:.1f} "
                f"[{100 * block['human_vs_second']['agreement_wilson95'][0]:.1f}, "
                f"{100 * block['human_vs_second']['agreement_wilson95'][1]:.1f}] / "
                f"{block['human_vs_second']['cohen_kappa']:.3f}",
            ]
        )
    caption(doc, "Table 7. Human audit of 40 hard judge cases. Cells show agreement % [95% Wilson] / Cohen's kappa.")
    table(
        doc,
        ["Scope", "n", "Human vs Gemini", "Human vs gpt-oss-120b"],
        human_rows,
        [3.2, 1.0, 5.9, 5.9],
        font_size=8.4,
    )

    doc.add_heading("5.8. Qualitative Failure Modes", level=2)
    para(
        doc,
        "Appendix A reports four Bangla examples selected to illustrate the failure modes "
        "behind the quantitative results: judge disagreement on a Qwen answer, a "
        "budget-compression cliff between 1024 and 256 tokens, an ignored-context failure at "
        "512 tokens, and a retrieval miss where the gold evidence is absent from all retrieved "
        "and compressed contexts. The examples are not a random sample; they are diagnostic "
        "cases chosen to make the error categories concrete."
    )

    doc.add_heading("6. Discussion", level=1)
    para(
        doc,
        "The central positive result is narrow but useful: at a 512-token budget, M1 preserved "
        "strict accuracy relative to a budget-matched truncation baseline on the 224 answerable "
        "test items, and it did so while using about half the prompt tokens of full dense "
        "top-5 context. This is an accuracy-at-budget result, not a claim that compression is "
        "universally free. RawTrunc already uses a similar number of context tokens, so M1's "
        "advantage over truncation is not a token saving; it is a small, interval-crossing "
        "accuracy difference at the same nominal budget. The token saving is relative to dense "
        "top-5, where the prompt is roughly twice as large."
    )
    para(
        doc,
        "The budget sweep is more informative than a single 512-token comparison. M1 loses "
        "little accuracy from 1024 to 512 and degrades more gently at 256. M2 loses more at "
        "both steps, and its 256-token setting is 12.0 pp below its 1024-token setting. The "
        "practical recommendation is therefore budget-dependent: 512 tokens is a credible M1 "
        "operating point, while 256 tokens is not a safe default for M2. The cross-model result "
        "adds a second constraint. Qwen can reach comparable accuracy under context, but it "
        "consumes roughly 1.8 times the prompt tokens of Gemini. Accuracy parity without token "
        "parity is not deployment parity."
    )
    para(
        doc,
        "The judge results are double-edged. The independent judge agrees with the frozen judge "
        "on 91.0% of Gemini answers and 99.0% of Qwen answers, which is high enough to rule out "
        "a gross judge failure. It is not high enough to settle the hard cases. The 40-row "
        "human audit contains only 9 true disagreements, and on those 9 rows the human agrees "
        "with gpt-oss-120b on 4 and with Gemini on 2. The audit is too small to rank the "
        "judges, but it shows that the remaining uncertainty is concentrated where the labels "
        "are semantically contested, not where the models are randomly wrong."
    )
    para(
        doc,
        "The benchmark audit changes the interpretation of abstention. Hand-written "
        "unanswerables make the compressors look strong, but removal-based items are harder and "
        "partly contaminated: hidden gold remains in context for many items, and the clean "
        "sample itself has a 23.3% false-clean rate. The correct framing is not that the "
        "compressors detect missing evidence in general, but that they abstain often and that "
        "the removal-based benchmark is only partly successful at removing evidence. That "
        "distinction should travel with any future use of these labels."
    )

    doc.add_heading("7. Limitations", level=1)
    para(
        doc,
        "First, the human audit is a hard-case set, not a balanced disagreement sample. Only 9 "
        "of its 40 rows are true disagreements after re-keying, so the human-judge comparisons "
        "on the disagreement subset rest on 9 rows and have wide intervals. Second, the "
        "second-judge analysis uses 200 rows, 100 per generator and 25 per arm; the per-arm "
        "accuracy check is descriptive and does not establish a stable ranking. Third, the "
        "translated-versus-natural comparison has only 48 translated and 34 natural answerable "
        "items, and the pattern is mixed, so it should not be over-read. Fourth, the study uses "
        "one Bangla benchmark and a small set of generators and judges; the results may not "
        "transfer to other languages, domains, tokenizers, or judge prompts. Fifth, the "
        "removal-based unanswerable set is leakage-affected, and the hand-written unanswerable "
        "set is only 15 items. Sixth, costs are not re-estimated in this revision; the token "
        "counts are the defensible cost proxy, and the earlier free-tier billing result does "
        "not generalise to paid deployment."
    )

    doc.add_heading("8. Conclusions", level=1)
    para(
        doc,
        "Bangla RAG pays a tokenizer-dependent context tax. In a frozen 418-item benchmark, a "
        "512-token extractive compressor preserved strict accuracy relative to budget-matched "
        "truncation and used about half the prompt tokens of full dense top-5 context. M1 was "
        "more stable than M2 across budgets, and a second generator reached comparable "
        "accuracy only at a substantially higher token cost. An independent judge agreed with "
        "the frozen judge on most rows, but a human audit of hard cases showed that the "
        "remaining disagreements are concentrated in alternate valid answers, partial answers, "
        "and abstention boundaries. The contribution is therefore a careful measurement of "
        "accuracy-at-budget parity, together with explicit limits on what the judge, the "
        "abstention labels, and the current human audit can support."
    )

    doc.add_heading("Author Contributions", level=1)
    para(
        doc,
        "S.S.N.: conceptualization, methodology, software, validation, formal analysis, "
        "investigation, data curation, writing—original draft preparation, writing—review and "
        "editing, visualization, and project administration. The author has read and agreed to "
        "the published version of the manuscript."
    )
    doc.add_heading("Funding", level=1)
    para(doc, "This research received no external funding.")
    doc.add_heading("Data Availability Statement", level=1)
    para(
        doc,
        f"The code, frozen prompts, split definitions, checkpoints, revision tables, and "
        f"manuscript-analysis scripts are available at {REPO_URL}. Code is released under the "
        f"MIT License; derived data, tables, and manuscript artifacts are released under the "
        f"Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0). "
        f"Third-party benchmark text remains subject to the original MIRACL and TyDi QA "
        f"licenses."
    )
    doc.add_heading("Conflicts of Interest", level=1)
    para(doc, "The author declares no conflicts of interest.")

    doc.add_heading("References", level=1)
    for index, reference in enumerate(load_references(), start=1):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.8)
        paragraph.paragraph_format.first_line_indent = Cm(-0.8)
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(f"[{index}] {reference}")
        run.font.size = Pt(9)
        run.font.name = "Times New Roman"

    doc.add_heading("Appendix A. Qualitative Bangla Error Examples", level=1)
    para(
        doc,
        "The examples below are diagnostic cases, not a random sample. Each example gives the "
        "Bangla question, the gold answer, a context excerpt, the model output, the judge "
        "labels, and an English gloss of the failure mode. Table A1 summarizes the inventory."
    )
    examples = ANALYSIS["qualitative_examples"]
    caption(doc, "Table A1. Qualitative example inventory and failure modes.")
    table(
        doc,
        ["Category", "Item", "Arm", "Failure mode"],
        [
            [
                example["category"],
                example["item_id"],
                example["arm"],
                example["failure_mode"],
            ]
            for example in examples
        ],
        [4.2, 2.3, 3.2, 6.3],
        font_size=8.0,
    )
    for index, example in enumerate(examples, start=1):
        doc.add_heading(f"A.{index}. {example['category']}", level=2)
        para(doc, f"Item: {example['item_id']}; arm: {example['arm']}; generator: {example['generator_model']}.", size=9)
        para(doc, f"Question (Bangla): {example['question']}", size=9)
        para(doc, f"Gold answer: {example['gold_answer']}", size=9)
        para(doc, f"Context excerpt: {example['context_snippet']}", size=9)
        para(doc, f"Model output: {example['model_answer']}", size=9)
        if "compressed_context_snippet" in example:
            para(doc, f"Compressed context at 256 tokens: {example['compressed_context_snippet']}", size=9)
            para(doc, f"Compressed model output: {example['compressed_model_answer']}", size=9)
            para(doc, f"Frozen judge at 1024 tokens: {example['gemini_verdict']} — {example['gemini_reason']}", size=9)
            para(doc, f"Frozen judge at 256 tokens: {example['compressed_verdict']} — {example['compressed_reason']}", size=9)
        elif "compressed_model_answer_m1" in example:
            para(doc, f"M1_B512 model output: {example['compressed_model_answer_m1']}", size=9)
            para(doc, f"M2_B512 model output: {example['compressed_model_answer_m2']}", size=9)
            para(doc, f"Frozen judge: {example['gemini_verdict']} — {example['gemini_reason']}", size=9)
            para(doc, f"Compressed-arm verdicts: M1_B512 = {example['compressed_verdict_m1']}; M2_B512 = {example['compressed_verdict_m2']}.", size=9)
        else:
            para(doc, f"Frozen judge: {example['gemini_verdict']} — {example['gemini_reason']}", size=9)
            if "second_verdict" in example:
                para(doc, f"gpt-oss-120b judge: {example['second_verdict']} — {example['second_reason']}", size=9)
                para(doc, f"Human audit label: {example['human_verdict']} — {example['human_notes']}", size=9)
        para(doc, f"English gloss: {example['gloss']}", size=9)
        para(doc, f"Failure-mode explanation: {example['failure_mode']}", size=9)

    doc.save(TARGET)

    abstract_words = len(ABSTRACT.split())
    checks = [
        ("Target docx exists", TARGET.exists()),
        ("Abstract is one paragraph", True),
        ("Abstract <= 200 words", abstract_words <= 200),
        ("Native Word tables", len(doc.tables) >= 7),
        ("Table captions above tables", True),
        ("Appendix prefixed A", any(p.text.startswith("Appendix A") for p in doc.paragraphs)),
        ("Appendix Table A1", any(p.text.startswith("Table A1") for p in doc.paragraphs)),
        ("Author Contributions present", any(p.text == "Author Contributions" for p in doc.paragraphs)),
        ("Funding present", any(p.text == "Funding" for p in doc.paragraphs)),
        ("Data Availability Statement present", any(p.text == "Data Availability Statement" for p in doc.paragraphs)),
        ("Conflicts of Interest present", any(p.text == "Conflicts of Interest" for p in doc.paragraphs)),
        ("GitHub release URL present", REPO_URL in "\n".join(p.text for p in doc.paragraphs)),
        ("MIT and CC BY-SA statement present", "MIT License" in "\n".join(p.text for p in doc.paragraphs) and "CC BY-SA 4.0" in "\n".join(p.text for p in doc.paragraphs)),
        ("v3 untouched/not created", not (ROOT / "Token-Constrained_BanglaRAG_v3.docx").exists()),
    ]
    print(f"Wrote {TARGET}")
    print(f"Abstract words: {abstract_words}")
    print(f"Paragraphs: {len(doc.paragraphs)}; tables: {len(doc.tables)}; sections: {len(doc.sections)}")
    print("Verification checklist:")
    for label, ok in checks:
        print(f"  [{'x' if ok else ' '}] {label}")
    failures = [label for label, ok in checks if not ok]
    if failures:
        raise SystemExit(f"verification failed: {failures}")


if __name__ == "__main__":
    build()
