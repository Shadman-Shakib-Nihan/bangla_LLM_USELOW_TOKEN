from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "Token-Constrained_BanglaRAG_v4_final.docx"
V5 = ROOT / "Token-Constrained_BanglaRAG_v5_final.docx"
FIGURES = ROOT / "results" / "mdpi_revision" / "figures"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_paragraph(doc: Document, prefix: str, *, style: str | None = None):
    for paragraph in doc.paragraphs:
        if not paragraph.text.startswith(prefix):
            continue
        if style is not None and paragraph.style.name != style:
            continue
        return paragraph
    raise LookupError(f"paragraph not found: {prefix!r}")


def set_paragraph_text(paragraph, text: str) -> None:
    for run in list(paragraph.runs):
        run._element.getparent().remove(run._element)
    paragraph.add_run(text)


def append_sentence(paragraph, sentence: str) -> None:
    if paragraph.text.strip():
        paragraph.add_run(" ")
    paragraph.add_run(sentence.strip())


def add_code_line(anchor, text: str):
    paragraph = anchor.insert_paragraph_before(text)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.left_indent = Cm(0.55)
    for run in paragraph.runs:
        run.font.name = "Courier New"
        run.font.size = Pt(8.2)
    return paragraph


def insert_blocks_before(anchor, blocks: list[tuple[str, str | None]]) -> None:
    for text, style in blocks:
        anchor.insert_paragraph_before(text, style=style)


def insert_figure_before(
    anchor, stem: str, caption_text: str, *, width_cm: float = 15.0
):
    path = FIGURES / f"{stem}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    picture = anchor.insert_paragraph_before()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.space_before = Pt(6)
    picture.paragraph_format.space_after = Pt(2)
    picture.paragraph_format.keep_with_next = True
    picture.add_run().add_picture(str(path), width=Cm(width_cm))
    caption = anchor.insert_paragraph_before(caption_text, style="Caption")
    caption.paragraph_format.keep_with_next = False
    return picture, caption


def replace_picture(paragraph, stem: str, *, width_cm: float = 15.0) -> None:
    path = FIGURES / f"{stem}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.add_run().add_picture(str(path), width=Cm(width_cm))


def prune_unused_images(doc: Document) -> None:
    used = set(re.findall(r'r:(?:embed|link)="([^"]+)"', doc.element.xml))
    for rel_id, relationship in list(doc.part.rels.items()):
        if relationship.reltype == RT.IMAGE and rel_id not in used:
            doc.part.drop_rel(rel_id)


def main() -> int:
    for stem in (
        "fig1_pipeline",
        "fig2_tokenizer_ratio",
        "fig3_budget_curve",
        "fig4_pareto_frontier",
        "fig5_sankey_outcomes",
        "fig6_error_decomposition",
        "fig7_abstention_panels",
        "fig8_judge_reliability",
        "figA1_dataset_funnel",
        "figA2_forest_plot",
        "figA3_dumbbell_replication",
        "figA4_subgroup_multiples",
        "figA5_radar_summary",
    ):
        if not (FIGURES / f"{stem}.png").exists():
            raise FileNotFoundError(FIGURES / f"{stem}.png")

    v4_hash_before = sha256(V4)
    shutil.copy2(V4, V5)
    doc = Document(V5)

    set_paragraph_text(
        find_paragraph(doc, "4. Methods", style="Heading 1"),
        "4. Materials and Methods",
    )

    picture_paragraphs = [
        paragraph
        for paragraph in doc.paragraphs
        if paragraph._p.findall(".//" + qn("w:drawing"))
    ]
    if len(picture_paragraphs) != 2:
        raise RuntimeError(f"expected 2 existing figures, found {len(picture_paragraphs)}")
    replace_picture(picture_paragraphs[0], "fig1_pipeline", width_cm=15.0)
    replace_picture(picture_paragraphs[1], "fig2_tokenizer_ratio", width_cm=15.0)

    set_paragraph_text(
        find_paragraph(doc, "Figure 1.", style="Caption"),
        "Figure 1. Offline pipeline and frozen measurement path. The 418-item corpus "
        "yields a 275-item test split (224 answerable, 15 natural unanswerable, and 36 "
        "removal unanswerable); 2,368 generation–judgment records feed the main "
        "comparisons. The 200-item second-judge sample and the 40-row human audit are "
        "diagnostic subsamples. Counts are exact; no interval is applicable.",
    )
    set_paragraph_text(
        find_paragraph(doc, "Figure 2.", style="Caption"),
        "Figure 2. Bangla-to-English tokenizer fertility on 997 aligned FLORES-200 "
        "sentences. Bars show per-sentence mean ratios with 95% bootstrap intervals; "
        "diamonds show corpus-level ratios. Gemini = 1.21 (corpus 1.20), o200k_base = "
        "1.73 (1.71), and Qwen2.5 = 5.13 (5.05). Intervals use 10,000 sentence-level "
        "bootstrap resamples.",
    )

    results_heading = find_paragraph(doc, "5. Results", style="Heading 1")
    insert_blocks_before(
        results_heading,
        [
            ("4.6. Algorithmic Specifications", "Heading 2"),
            (
                "Algorithm 1 makes the two compressors reproducible from the frozen "
                "retrieval output. Both operate on the same top-5 passages and the "
                "generator tokenizer; neither uses the gold answer, question type, or "
                "judge labels.",
                "Normal",
            ),
            (
                "Algorithm 1. Fixed-budget context construction for M1 and M2.",
                "Caption",
            ),
        ],
    )
    for line in (
        "Input: question q; ranked passages P1..P5; budget B in {256, 512, 1024}; tokenizer T; sentence encoder E5.",
        "Output: context C with |T(C)| <= B, or a truncated fallback when no unit fits.",
        "1: Prefix <- concatenate P1..P5 in retrieval order",
        "2: if arm is M1 then",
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
    ):
        add_code_line(results_heading, line)
    insert_blocks_before(
        results_heading,
        [
            (
                "The only substantive difference is the selection unit. M1 is a hard "
                "prefix cut; M2 is an E5-scored sentence selection with a truncation "
                "fallback. In both arms the generator sees retrieved text only: no "
                "compression summary, no answer hint, and no reordering beyond the "
                "restored document order in M2. If a selected sentence is truncated, "
                "the cut is UTF-8-safe; if no sentence fits, the highest-scoring "
                "sentence is truncated rather than dropping the entire context.",
                "Normal",
            ),
            ("4.7. Cross-Model, Judge Reliability, and Human Audit", "Heading 2"),
            (
                "The cross-model subset is a frozen 100-item subset of the test split "
                "(82 answerable and 18 unanswerable items). The same items, retrieved "
                "passages, and arms are used for gemini-3.1-flash-lite and "
                "qwen/qwen3.8-27b; only the generator changes. Comparisons are paired "
                "at the item level, and token counts use each generator tokenizer. The "
                "subset is a fixed replication set for direction and failure-mode "
                "consistency, not a random re-sample for model ranking.",
                "Normal",
            ),
            (
                "The independent judge is openai/gpt-oss-120b with no fallback. We "
                "sample 200 answers (100 per generator, 25 per arm) with deliberate "
                "oversampling of hard rows and use the frozen manifest to compute "
                "inverse-probability weights. Each second-judge row is keyed to the "
                "original Gemini-3.5-flash-lite judgment by generator, item, arm, and "
                "exact answer text; this prevents the cross-generator joining error "
                "that affected an earlier export. The 40-row human audit is a hard-case "
                "audit; after re-keying, it contains 9 true judge disagreements and 31 "
                "judge agreements. Human labels come from the completed human_correct "
                "column, and the legacy correct_A and correct_B columns are ignored.",
                "Normal",
            ),
            (
                "Agreement is observed agreement between categorical labels; Cohen's "
                "kappa adjusts for chance agreement. Wilson intervals are used for "
                "proportions, and kappa intervals use 10,000 bootstrap resamples over "
                "paired rows. IPW agreement restores population weights after hard-row "
                "oversampling. The human audit is reported descriptively, particularly "
                "on the 9-row disagreement subset.",
                "Normal",
            ),
            ("4.8. Statistical Analysis and Reproducibility", "Heading 2"),
            (
                "All accuracy estimates are proportions among the stated denominator. "
                "Strict accuracy requires a judge label of yes; lenient accuracy "
                "requires yes or partly; abstention is treated as a separate outcome. "
                "Differences in strict accuracy are paired at the item level and "
                "reported with 95% bootstrap intervals from 10,000 resamples; no new "
                "p-values are added for the revision. Tokenizer fertility ratios use "
                "per-sentence bootstraps over 997 aligned FLORES-200 sentences and also "
                "report corpus-level ratios.",
                "Normal",
            ),
            (
                "The analysis is deterministic given the frozen artifacts: benchmark "
                "split, prompts, retrieval rankings, generations, judge labels, sample "
                "manifests, and the analysis seed 20261110. The pipeline reads saved "
                "checkpoints rather than re-querying external models. The analysis used "
                "Python 3.12.13, python-docx 1.2.0, matplotlib 3.11.2, NumPy 2.5.4, "
                "pandas 3.1.1, and Pillow 13.0.0. All figure panels are generated from "
                "the same tables and checkpoints used in the manuscript, exported as "
                "vector PDF and 300 dpi PNG, and counts in captions are exact unless an "
                "interval is explicitly reported.",
                "Normal",
            ),
        ],
    )

    append_sentence(
        find_paragraph(doc, "Table 2 reports strict accuracy", style="Normal"),
        "Figure 3 shows the same budget sweep and the 512-token baseline reference.",
    )
    append_sentence(
        find_paragraph(doc, "Table 3 compares M1 and M2", style="Normal"),
        "Figure 4 plots the token–accuracy frontier for the same arms.",
    )
    append_sentence(
        find_paragraph(doc, "Table 5 compares Gemini and Qwen", style="Normal"),
        "Figure 5 summarizes paired outcome flows, and Figure 7 reports answerable-item "
        "abstention and appropriate abstention side by side.",
    )
    append_sentence(
        find_paragraph(doc, "Table 6 reports agreement", style="Normal"),
        "Figure 8 summarizes agreement, kappa, and the label confusion matrix.",
    )

    before_baseline = find_paragraph(doc, "5.3. Baseline Comparison", style="Heading 2")
    insert_figure_before(
        before_baseline,
        "fig3_budget_curve",
        "Figure 3. Strict accuracy across the 256-, 512-, and 1024-token budgets for M1 "
        "and M2 (n = 224 answerable test items). Points show strict accuracy with 95% "
        "Wilson intervals; the budget-matched RawTrunc_B512 reference (80.4%) is shown "
        "at 512 tokens. M1 is stable from 1024 to 512 tokens, whereas M2 declines more "
        "sharply.",
        width_cm=15.0,
    )

    before_subset = find_paragraph(
        doc, "5.4. Translated versus Natural Bangla", style="Heading 2"
    )
    insert_figure_before(
        before_subset,
        "fig4_pareto_frontier",
        "Figure 4. Token–accuracy frontier for M1, M2, and the RawTrunc_B512 baseline "
        "(n = 224 answerable test items). Error bars show 95% Wilson intervals for "
        "strict accuracy and 95% bootstrap intervals for mean prompt tokens. The dashed "
        "line connects non-dominated points.",
        width_cm=15.0,
    )

    before_abstention_text = find_paragraph(
        doc, "Abstention on the 18 unanswerable items", style="Normal"
    )
    insert_figure_before(
        before_abstention_text,
        "fig5_sankey_outcomes",
        "Figure 5. Paired outcome flows for C0, dense top-5, M1_B512, and M2_B512 on "
        "the 100-item Gemini subset (82 answerable and 18 unanswerable items per arm; "
        "400 paired answers). Counts are exact; ribbons summarize frozen-judge labels.",
        width_cm=15.0,
    )

    before_second_judge = find_paragraph(
        doc, "5.6. Second-Judge Agreement", style="Heading 2"
    )
    insert_blocks_before(
        before_second_judge,
        [
            ("5.6. Error Decomposition", "Heading 2"),
            (
                "On the 82 answerable items, M1_B512 records 14 abstentions, 3 partial "
                "labels, and 1 incorrect label; M2_B512 records 17 abstentions, 2 "
                "partial labels, and 3 incorrect labels, compared with 11 abstentions "
                "for dense top-5 and 0 abstentions for C0. Compression therefore "
                "removes most incorrect answers relative to the no-context arm but "
                "converts part of that gain into abstention (Figure 6).",
                "Normal",
            ),
        ],
    )
    insert_figure_before(
        before_second_judge,
        "fig6_error_decomposition",
        "Figure 6. Decomposition of non-strict outcomes on the 82 answerable items in "
        "the 100-item Gemini subset. Bars show the share of items labelled partly, no, "
        "or abstained, with 95% Wilson intervals. Compression reduces incorrect answers "
        "relative to C0 but increases abstentions.",
        width_cm=15.0,
    )
    insert_blocks_before(
        before_second_judge,
        [
            ("5.7. Abstention Behavior", "Heading 2"),
            (
                "On the 82 answerable items, abstention rises from 13.4% for dense top-5 "
                "to 17.1% for M1_B512 and 20.7% for M2_B512 under Gemini; under Qwen it "
                "rises from 17.1% to 19.5% and 26.8%. On the 18 unanswerable items, "
                "appropriate abstention is 66.7% for Gemini with M1 and 72.2% for Qwen "
                "with M1 (Figure 7).",
                "Normal",
            ),
        ],
    )
    insert_figure_before(
        before_second_judge,
        "fig7_abstention_panels",
        "Figure 7. Abstention behavior on the 100-item cross-model subset. (a) "
        "Abstention on 82 answerable items. (b) Appropriate abstention on 18 "
        "unanswerable items. Bars show 95% Wilson intervals; filled bars denote "
        "Gemini-3.1-Flash-Lite and open hatched bars denote Qwen3.8-27B.",
        width_cm=15.0,
    )

    set_paragraph_text(
        find_paragraph(doc, "5.6. Second-Judge Agreement", style="Heading 2"),
        "5.8. Second-Judge Agreement",
    )
    before_human_audit = find_paragraph(
        doc, "5.7. Human Audit of Hard Cases", style="Heading 2"
    )
    insert_figure_before(
        before_human_audit,
        "fig8_judge_reliability",
        "Figure 8. Judge reliability and human audit. (a) Observed agreement and "
        "IPW-adjusted agreement between the independent gpt-oss-120b judge and the "
        "frozen Gemini judge on 200 answers. (b) Cohen's kappa with 95% bootstrap "
        "intervals. (c) Human agreement with each judge overall, on the 9 true "
        "disagreements, and on the 31 judge agreements. (d) Confusion matrix of frozen "
        "and second-judge labels (n = 200).",
        width_cm=15.0,
    )
    set_paragraph_text(
        find_paragraph(doc, "5.7. Human Audit of Hard Cases", style="Heading 2"),
        "5.9. Human Audit of Hard Cases",
    )
    set_paragraph_text(
        find_paragraph(doc, "5.8. Qualitative Failure Modes", style="Heading 2"),
        "5.10. Qualitative Failure Modes",
    )

    append_sentence(
        find_paragraph(doc, "The code, frozen prompts", style="Normal"),
        "Figure-generation code and the frozen figure manifest are included in the same "
        "repository.",
    )

    set_paragraph_text(
        find_paragraph(
            doc, "Appendix A. Qualitative Bangla Error Examples", style="Heading 1"
        ),
        "Appendix A. Supplementary Analyses and Qualitative Error Examples",
    )
    appendix_intro = find_paragraph(doc, "The examples below are diagnostic cases", style="Normal")
    append_sentence(
        appendix_intro,
        "Figures A1–A5 provide the benchmark funnel, paired effect sizes, cross-model "
        "replication, natural-versus-translated ratios, and a multimetric arm summary.",
    )

    old_a1 = find_paragraph(
        doc, "A.1. Judge disagreement on a Qwen answer", style="Heading 2"
    )
    insert_blocks_before(
        old_a1,
        [
            ("A.1. Supplementary Benchmark and Robustness Figures", "Heading 2"),
        ],
    )
    insert_figure_before(
        old_a1,
        "figA1_dataset_funnel",
        "Figure A1. Benchmark composition. (a) Human-reviewed versus unreviewed rows in "
        "the 418-item corpus. (b) Composition of the 275-item test split. Counts are an "
        "exact census from Table 1; no interval is applicable.",
        width_cm=15.0,
    )
    insert_figure_before(
        old_a1,
        "figA2_forest_plot",
        "Figure A2. Paired strict-accuracy differences for M1 and M2 against "
        "budget-matched controls (224 answerable test items for RawTrunc comparisons; "
        "82 answerable items for dense top-5 comparisons). Horizontal bars show 95% "
        "item-level paired bootstrap intervals (10,000 resamples).",
        width_cm=15.0,
    )
    insert_figure_before(
        old_a1,
        "figA3_dumbbell_replication",
        "Figure A3. Cross-model replication of strict accuracy on the 82 answerable "
        "items in the 100-item subset. Filled markers show Gemini-3.1-Flash-Lite; open "
        "markers show Qwen3.8-27B. Error bars show 95% Wilson intervals.",
        width_cm=15.0,
    )
    insert_figure_before(
        old_a1,
        "figA4_subgroup_multiples",
        "Figure A4. Natural-to-translated strict-accuracy ratios on the 100-item subset "
        "(48 translated and 34 natural answerable items). Ratios above 1.0 indicate "
        "higher accuracy on natural Bangla; error bars show 95% bootstrap intervals "
        "(10,000 resamples).",
        width_cm=15.0,
    )
    insert_figure_before(
        old_a1,
        "figA5_radar_summary",
        "Figure A5. Multimetric summary for the four arms on the 82 answerable items in "
        "the Gemini subset. Axes show strict accuracy, lenient accuracy, "
        "non-abstention, and prompt-token efficiency (1 − mean prompt tokens / maximum "
        "mean prompt tokens); radial bars show 95% item-level bootstrap intervals.",
        width_cm=11.5,
    )
    set_paragraph_text(old_a1, "A.2. Judge disagreement on a Qwen answer")
    set_paragraph_text(
        find_paragraph(doc, "A.2. Budget-compression cliff", style="Heading 2"),
        "A.3. Budget-compression cliff",
    )
    set_paragraph_text(
        find_paragraph(doc, "A.3. Ignored-context failure at 512 tokens", style="Heading 2"),
        "A.4. Ignored-context failure at 512 tokens",
    )
    set_paragraph_text(
        find_paragraph(doc, "A.4. Retrieval miss", style="Heading 2"),
        "A.5. Retrieval miss",
    )

    prune_unused_images(doc)
    doc.save(V5)

    if sha256(V4) != v4_hash_before:
        raise RuntimeError("v4 changed during v5 assembly")

    check = Document(V5)
    shapes = len(check.inline_shapes)
    tables = len(check.tables)
    paragraphs = len(check.paragraphs)
    figure_captions = [
        paragraph.text for paragraph in check.paragraphs
        if paragraph.style.name == "Caption" and paragraph.text.startswith("Figure")
    ]
    print(f"Wrote {V5}")
    print(f"v4 sha256 unchanged: {v4_hash_before}")
    print(f"paragraphs={paragraphs} tables={tables} inline_shapes={shapes}")
    print(f"figure captions={len(figure_captions)}")
    for caption in figure_captions:
        print("  " + caption[:110])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
