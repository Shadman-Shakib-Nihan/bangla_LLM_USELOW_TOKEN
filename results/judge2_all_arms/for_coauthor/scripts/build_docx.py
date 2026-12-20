"""Builds Revision_Report_for_Coauthors.docx from for_coauthor/data/derived.json, the figures folder and saved result files.
Run derive.py and charts.py first. No API calls."""
import csv, json
from pathlib import Path
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FC = Path(__file__).resolve().parents[1]; J = FC.parent; ROOT = J.parents[1]
D = json.load(open(FC / "data/derived.json")); FIG = FC / "figures"
for _k, _v in D["agreement_census"].items():
    for _x in ([_v] if "agree" in _v else _v.values()): _x["pct"] = 100 * _x["agree"] / _x["n"]  # one rounding only
ARMS = {(r["arm"], r["judge"], r["metric"]): r for r in D["arms"]}
PB = {(r["subset"], r["by"], r["bin"], r["split"]): r for r in csv.DictReader(open(ROOT / "results/position_test/phase_b/recall_by_bin.csv"))}
D5 = json.load(open(ROOT / "results/position_test/phase_b/dense_top5_offsets.json"))
MF = D["manuscript_families"]; AC = D["agreement_census"]; T9 = D["table9"]; HR = D["heldout_recall"]; L5 = D["heldout_500plus"]; PD = D["permutation_design"]
CON = list(csv.DictReader(open(J / "phase_d_contrasts.csv")))
def con(c, j="frozen", fam=None):
    r = next(v for v in CON if v["contrast"] == c and v["judge"] == j and v["family"] == (fam or ("C0_family_strict" if c.endswith("- C0") else "family1_strict")))
    return f'{float(r["delta_pp"]):+.1f} [{float(r["lo_pp"]):+.1f}, {float(r["hi_pp"]):+.1f}]'
def pct(k, n, d=1): return f"{100*k/n:.{d}f}%"
def pv(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
ANAME = {"C0": "C0 (no context)", "dense_top5_C1": "Dense top-5", "RawTrunc_B512": "RawTrunc", "M1_B512": "M1 truncation", "M2_B512": "M2 sentence selection", "M3_BGERerank_B512": "M3 rerank", "M4_LLMLingua2_B512": "M4 LLMLingua-2"}
ORDER = list(ANAME)
REP = D["repeat_199"]; COST = D["cost"]; RT = D["rawtrunc"]

doc = Document()
sec = doc.sections[0]; sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for s in doc.sections: s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2.0)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5); st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(5); st.paragraph_format.line_spacing = 1.12
for lvl, size in ((1, 15), (2, 12)):
    h = doc.styles[f"Heading {lvl}"]; h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = RGBColor(0x19, 0x19, 0x19)
    h.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10); h.paragraph_format.space_after = Pt(5); h.paragraph_format.keep_with_next = True
    rpr = h.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), "Calibri")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]

def H(t, l=1): doc.add_heading(t, level=l)
def P(*parts, size=None, italic=False, color=None, align=None, after=None, keep=False):
    p = doc.add_paragraph()
    for part in parts:
        bold = isinstance(part, tuple); r = p.add_run(part[0] if bold else part); r.bold = bold; r.italic = italic
        if size: r.font.size = Pt(size)
        if color: r.font.color.rgb = RGBColor.from_string(color)
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    if keep: p.paragraph_format.keep_with_next = True
    return p
def B(*parts, level=0):
    p = P(*parts); p.style = doc.styles["List Bullet"]; p.paragraph_format.space_after = Pt(2); return p
_NUM = [0]
def N(*parts, restart=False):
    if restart: _NUM[0] = 0
    _NUM[0] += 1; p = P(f"{_NUM[0]}.  ", *parts); p.paragraph_format.left_indent = Cm(0.6); p.paragraph_format.first_line_indent = Cm(-0.6); p.paragraph_format.space_after = Pt(3); return p
def SRC(t): return P("Source: " + t, size=8, color="666666", after=8)
def CAP(t, above=True): return P((t,), size=9.5, keep=above, after=3)
def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcol); tcPr.append(sh)
def T(rows, widths, header=True, size=8.5, caption=None, source=None, split=False):
    if caption: CAP(caption)
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for i, row in enumerate(rows):
        tr = t.rows[i]._tr; trPr = tr.get_or_add_trPr(); (None if split else trPr.append(OxmlElement("w:cantSplit")))
        if header and i == 0: th = OxmlElement("w:tblHeader"); trPr.append(th)
        for j, val in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths[j]); c.text = ""
            par = c.paragraphs[0]; par.paragraph_format.space_after = Pt(0); par.paragraph_format.line_spacing = 1.0
            bold = (header and i == 0) or (isinstance(val, tuple))
            r = par.add_run(str(val[0] if isinstance(val, tuple) else val)); r.font.size = Pt(size); r.bold = bold
            if header and i == 0: shade(c, "E8E8E8")
    for j, w in enumerate(widths):
        for c in t.columns[j].cells: c.width = Cm(w)
    if source: SRC(source)
    else: P("", after=4)
    return t
def FIGURE(name, caption, width=16.2, source=None):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width))
    c = P((caption.split(".")[0] + ".",), caption[len(caption.split(".")[0]) + 1:], size=9.5, after=2)
    if source: SRC(source)
def BREAK(): doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

S_D = "phase_d_arms.csv, phase_d_contrasts.csv, phase_d.json (second-judge analysis)"
S_DER = "derived.json (built from the files listed in Appendix A)"
S_PB = "recall_by_bin.csv, items.csv (position analysis, Phase B)"

# ---------- title ----------
P(("Revision report for co-authors",), size=20, after=2)
P("Is Truncation Enough? Budget-matched context compression for Bangla RAG: second judge, audit, held-out recall and answer position", size=11.5, color="444444", after=2)
P("Manuscript audited: manuscripts 15 (Information format, PDF of 21 December 2026). Status: for discussion; nothing has been changed in the manuscript.", size=9.5, color="666666", after=10)

# ---------- 1 summary ----------
H("1. Summary")
P(("What was done. ",), "We re-checked every number in the paper against the raw records, judged all 1,874 Gemini answers at the 512-token setting with a second, independent LLM judge, "
  "measured how often each method keeps the answer text on 1,390 held-out questions, and measured where the answer sits in the retrieved text. No new answers were generated.")
P(("What changed. ",), "Several errors in earlier drafts were found and traced to their causes (Section 4). manuscripts 15 already has the correct values for all of them. "
  "What it still lacks is the full second-judge result, the held-out comparison with full context, and a qualification that ties the main claim to answer position.")
P(("What needs a decision. ",), "Eleven items, listed as a checklist in Section 11, including the AI-use statement, the reweighted agreement in Table 9 of manuscripts 15, and how to word the claim that truncation \u201cmatched\u201d full context.")
P(("Five most important findings",), keep=True)
s_all = AC["answerable_strict"]
N(("The second judge does not change any conclusion. ",), f"It agreed with the original judge on the strict correct/not-correct decision for {s_all['agree']:,} of {s_all['n']:,} answers ({s_all['pct']:.1f}%, kappa {s_all['kappa']:.3f}). "
  f"M1 minus dense top-5 stays near zero ({con('M1_B512 - dense_top5_C1', 'gpt-oss-120b', 'family1_strict')} points) and M1 still beats M2 (Holm p = {pv(MF['gpt-oss-120b']['primary_holm']['M1_B512 - M2_B512'])}).")
N(("On held-out questions, truncation keeps the answer less often than full context. ",), f"Evidence recall was {HR['M1']['pct']}% for M1 against {HR['dense_top5']['pct']}% for dense top-5 and {HR['M3_BGERerank_B512']['pct']}% for M3 reranking.")
r = lambda s, b, a: PB[("all", "offset_bin", b, s)]
N(("The reason is answer position. ",), f"M1 kept every answer that started within the first 500 tokens, in both sets, and kept {r('heldout', '500+', 'M1')['M1_k']} of {r('heldout', '500+', 'M1')['n']} held-out answers that started later. "
  f"Late answers are common in the held-out set ({r('heldout', '500+', 'M1')['n']} of 1,390) and rare in the test set ({r('test', '500+', 'M1')['n']} of 224).")
N(("Reranking recovers most of the loss. ",), f"M3 kept {r('heldout', '500+', 'M3')['M3_k']} of the {r('heldout', '500+', 'M3')['n']} late held-out answers. These are string-match counts, an upper bound on usable evidence, not accuracy.")
N(("The reweighted agreement in Table 9 of manuscripts 15 (97.1%) is too high. ",), f"Judging every answer in the same sampling frame gives {T9['frame_census']['pct']}% ({T9['frame_census']['agree']}/{T9['frame_census']['n']}); "
  f"all 1,874 answers give {AC['all_4way']['pct']:.1f}%. The cause is described in Section 8.")
BREAK()

# ---------- 2 why ----------
H("2. Why this revision was done")
P("The previous submission was desk-rejected. Reasons given by the journal: to be filled in by the authors.")
P("The plan was to make every reported number traceable to the raw records, to test whether the results depend on the original LLM judge, and to check whether the main result (rank-order truncation matches full context) "
  "holds beyond the 224 answerable test items. Figure 1 shows the order of the work.")
P("All checks were made against manuscripts 15, the Information-format version (PDF compiled 21 December 2026). Its LaTeX source was not available to us, so text locations below refer to section and table numbers in the PDF.")
FIGURE("fig1_workflow.png", "Figure 1. Revision workflow. Steps 1\u20135 are done; the permutation test and the held-out accuracy run are planned but not run.", 16.0)

# ---------- 3 methods ----------
H("3. Methods in plain words")
H("3.1 Study design", 2)
P("The test split has 275 Bangla questions: 224 answerable and 51 unanswerable (36 made by deleting the evidence passage and 15 naturally unanswerable). For each question, passages are retrieved with a dense retriever. "
  "Seven \u201carms\u201d decide what context the generator (gemini-3.1-flash-lite) sees: no context (C0), the full top-5 passages, and five methods that keep at most 512 tokens (RawTrunc, M1, M2, M3, M4). "
  "Each answer is labelled by a frozen LLM judge (gemini-3.5-flash-lite) as yes, partly, no or abstained. Strict accuracy counts only yes.")
T([["Arm", "What the generator sees"], ["C0", "No passages"], ["Dense top-5", "Top-5 passages, no budget"], ["RawTrunc", "Top-5 passages cut at 512 tokens"],
   ["M1 truncation", "Top-10 passages in rank order, cut at 512 tokens"], ["M2 sentence selection", "Sentences most similar to the question, up to 512 tokens"],
   ["M3 rerank", "Top-10 passages reordered by a cross-encoder, cut at 512 tokens"], ["M4 LLMLingua-2", "Top-5 passages with words deleted by a compressor, cut at 512 tokens"]],
  [4.2, 12.3], caption="Table R1. The seven context arms (budget B = 512 tokens, counted with the o200k tokenizer).", source="manuscripts 15, Section 3.2")
H("3.2 The audit", 2)
P("Every number in the earlier drafts was recomputed from the saved generation and judgment records with independent scripts. Where a number differed, we traced the difference to a specific cause in the analysis code before correcting it (Section 4).")
H("3.3 The second judge", 2)
P(f"The second judge was openai/gpt-oss-120b, called through OpenRouter with Groq as the only permitted provider and fallbacks disabled, at temperature 0, seed 20261110 and low reasoning effort. "
  f"It received exactly the frozen judge prompt: the question, the gold answer, the context sent to the generator and the model answer. The prompt does not name the arm. "
  f"It judged all {D['judged']['n']:,} answers (224 answerable items in seven arms and 51 unanswerable items in six arms, because RawTrunc was run only on answerable items). "
  f"Identical prompts were judged once, so {D['judged']['distinct_prompts']:,} distinct calls covered all answers (Figure 2).")
P(f"Repeatability: the provider accepts a seed but does not promise identical outputs. We repeated {REP['correct|all']['n']} judgments over two access routes (direct to Groq and through OpenRouter). "
  f"The correctness label changed in {REP['correct|all']['flips']} ({REP['correct|all']['pct']:.1f}%, 95% CI [{REP['correct|all']['ci95'][0]:.1f}, {REP['correct|all']['ci95'][1]:.1f}]).")
P(f"Cost: {COST['calls']:,} calls, {COST['tokens']:,} tokens, US${COST['usd']:.2f}, with {COST['failures']} failures. The run took place on 20 December 2026 between {COST['first'][11:16]} and {COST['last'][11:16]} UTC.")
FIGURE("fig2_judging_design.png", "Figure 2. Judging design. Both judges see the same frozen prompt; only the correctness label is analysed.", 16.0)
H("3.4 Contrasts and the Holm correction", 2)
P("A contrast is the difference in strict accuracy between two arms on the same items (in percentage points). Its 95% interval comes from resampling items 10,000 times (seed 20261110). "
  "Testing many contrasts inflates the chance of a false positive, so p-values are Holm-adjusted within a family fixed in advance. "
  "manuscripts 15 uses a primary family of five contrasts (M1 vs dense top-5, M1 vs M2, and dense top-5, M1 and M2 each vs C0) and a sensitivity family of four (M1 vs dense top-5, M2, M3 and M4). "
  "All other comparisons, including abstention, are reported with intervals only.")
H("3.5 Held-out evidence recall", 2)
P("The budgeted methods were also applied to 1,390 Bangla TyDi questions that were never used to build or tune anything. No answers were generated for them. "
  "Instead we measure evidence recall: whether the gold answer string appears in the context the generator would have received (after normalising Unicode, digits, case and spaces).")
P(("What it can and cannot show. ",), "Recall shows whether the evidence survived the cut. It is an upper bound on usable evidence: a short answer or a number can match by chance, and a present string does not mean the generator would use it. "
  "It is not accuracy. Accuracy on these questions needs a generation and judging run, which is planned (Section 9).")
H("3.6 The position analysis", 2)
P(f"For every item we recorded the rank of the first passage that contains the gold string and the number of tokens before the first match. The top-10 lists of the test items were re-retrieved locally and matched the stored fingerprint for {PD['top10_hash_ok']} of 275 items. "
  "Two offset definitions are used, and each table says which:")
B(("Top-5 context: ",), "tokens before the first match in the dense top-5 context. This is the definition of manuscripts 15, Figure 9a; our recount reproduces its bins (155, 29, 8, 6) and median (40.5).")
B(("Top-10 list: ",), "tokens before the first match in the rank-ordered top-10 passages, the text M1 reads. This is used in the new tables and in Figure 9 of this report. It differs from the top-5 definition only for answers found at ranks 6\u201310.")
P(f"Done: the natural-position analysis (Section 7). Planned, not run: a permutation test that moves the gold passage to fixed ranks. Of the 224 answerable test items, {PD['gold_in_top10']} have the gold string in the top 10; "
  f"{PD['need_replacement']} have more than one gold-bearing passage and would need clean replacement passages from ranks 11\u2013100, which exist for all of them ({PD['no_clean_replacement']} would be dropped). Also planned: an accuracy run on held-out questions.")

# ---------- 4 errors ----------
H("4. Errors found and corrected")
P("Each error below was found by the audit, traced to a cause in the analysis code, and corrected in the corrected numbers file. The right-hand column says whether manuscripts 15 already shows the correct value.")
T([["Symptom", "Cause", "Draft affected", "manuscripts 15"],
   ["M1 vs dense top-5 reported as \u22123.66 points on 82 items; abstention contrasts on 18 items", "The summary script read only a 100-item checkpoint folder and skipped missing items without checking n", "v5 submission (Figure 3A, Section 3.2)", "Correct: 0.0 [\u22123.1, 3.1] on 224 items; abstention on all 51"],
   ["Qwen counts wrong in 12 cells (e.g. C0 strict 27.7% instead of 14.3%)", "Judge labels were joined to answers without the generator, so Gemini labels overwrote Qwen labels on 100 items", "v5 submission (Table 3B, Figure 7, abstract)", "Correct (Table 8: 14.3, 76.7, 75.0, 67.4)"],
   ["Qwen contrasts had the wrong sign", "The helper returned other minus M1 under keys named M1 minus other", "v5 submission (Section 4.3)", "Correct (Section 4.5: \u22121.8 and +7.6)"],
   ["Figure 3 rows mislabelled", "Five points were drawn with four labels, so labels shifted by one row", "v5 submission (Figure 3A)", "Appears correct (Figure 5a labels checked as text only)"],
   ["M1 vs M4 interval [14.29, 25.45]", "Older value copied into the text; the numbers file says 13.84", "v5 submission (Section 4.1)", "Correct: [13.8, 25.4]"],
   ["Judge named gemini-2.5-flash-lite with seed 20261110", "Judge model and seed copied from an earlier configuration", "v5 submission (Section 3.2)", "Correct name (gemini-3.5-flash-lite); seed not stated"],
   ["Qwen judge agreement given as 60.0% in a summary file", "The summary file joined labels without the generator (same cause as the Qwen counts)", "Summary file only; drafts quoted 91.0% / 99.0%", "Correct (Table 9: 99.0%)"]],
  [4.2, 5.1, 3.4, 3.8], size=8, caption="Table R2. Errors found by the audit.", source="audit/manuscript_impact.md, audit/contrasts_before_after.csv, manuscripts 15")

# ---------- 5 second judge ----------
H("5. Results: second judge on all answers")
P(f"The second judge was stricter in every arm (Figure 3). The drop was largest without context: C0 fell from {ARMS[('C0','frozen','strict')]['pct']}% to {ARMS[('C0','gpt-oss-120b','strict')]['pct']}%. "
  f"For the context arms it was 0.9 to 2.2 points. The ranking of the arms did not change.")
FIGURE("fig3_strict_both_judges.png", "Figure 3. Strict accuracy per arm under both judges (224 answerable items). Filled: frozen judge; open: second judge. Bars: 95% Wilson intervals.", 14.5, source=S_D)
pf, ps = MF["frozen"]["primary_holm"], MF["gpt-oss-120b"]["primary_holm"]; sf, ss = MF["frozen"]["sensitivity_holm"], MF["gpt-oss-120b"]["sensitivity_holm"]
rows = [["Contrast", "Family", "Frozen judge", "Holm p", "Second judge", "Holm p"]]
for c, lab, fam, src in (("M1_B512 - dense_top5_C1", "M1 \u2212 dense top-5", "Primary", "P"), ("M1_B512 - M2_B512", "M1 \u2212 M2", "Primary", "P"), ("dense_top5_C1 - C0", "Dense top-5 \u2212 C0", "Primary", "P"),
                         ("M1_B512 - C0", "M1 \u2212 C0", "Primary", "P"), ("M2_B512 - C0", "M2 \u2212 C0", "Primary", "P"), ("M1_B512 - M2_B512", "M1 \u2212 M2", "Sensitivity", "S"),
                         ("M1_B512 - M3_BGERerank_B512", "M1 \u2212 M3", "Sensitivity", "S"), ("M1_B512 - M4_LLMLingua2_B512", "M1 \u2212 M4", "Sensitivity", "S"), ("M1_B512 - RawTrunc_B512", "M1 \u2212 RawTrunc", "None", None)):
    f1 = pf if src == "P" else sf; f2 = ps if src == "P" else ss
    rows.append([lab, fam, con(c), pv(f1[c]) if src else "no test", con(c, "gpt-oss-120b"), pv(f2[c]) if src else "no test"])
T(rows, [3.3, 2.0, 3.4, 1.6, 3.4, 1.6], caption="Table R3. Paired contrasts in strict accuracy (percentage points, 95% bootstrap interval) with Holm-adjusted p in the families of manuscripts 15.", source=S_D + "; Holm values recomputed in " + S_DER)
P(f"Under the frozen judge we obtain p = {pv(pf['M1_B512 - M2_B512'])} for M1 vs M2 in the primary family; manuscripts 15 reports 0.035. The cause of this small difference was not checked; the most likely one is resampling noise between two bootstrap implementations that use the same seed. "
  f"The sensitivity value ({pv(sf['M1_B512 - M2_B512'])}) matches the paper\u2019s 0.052.")
FIGURE("fig4_forest_contrasts.png", "Figure 4. Paired contrasts under both judges. Upper block: M1 against each other arm at B = 512; lower block: the C0 contrasts. Holm p: dense and M2 rows from the primary family, M3 and M4 rows from the sensitivity family; RawTrunc is not tested.", 15.5, source=S_D)
a4, ast = AC["all_4way"], AC["answerable_strict"]
P(f"Agreement (Figure 5): over all {a4['n']:,} answers the two judges gave the same four-way label to {a4['agree']:,} ({a4['pct']:.1f}%, 95% CI [{a4['ci'][0]:.1f}, {a4['ci'][1]:.1f}]; kappa {a4['kappa']:.3f} [{a4['kappa_ci'][0]:.3f}, {a4['kappa_ci'][1]:.3f}]). "
  f"On the strict decision for answerable items: {ast['agree']:,} of {ast['n']:,} ({ast['pct']:.1f}% [{ast['ci'][0]:.1f}, {ast['ci'][1]:.1f}]; kappa {ast['kappa']:.3f} [{ast['kappa_ci'][0]:.3f}, {ast['kappa_ci'][1]:.3f}]). "
  "Intervals resample items, because each item contributes up to seven answers. Agreement was lowest for C0, where the frozen judge accepted more answers given from memory.")
FIGURE("fig5_agreement_per_arm.png", "Figure 5. Agreement between the judges on the strict decision, per arm (224 answerable items). (a) Raw agreement; (b) Cohen\u2019s kappa. Bars: 95% item-bootstrap intervals.", 15.5, source=S_DER)
P(("Does any conclusion change? ",), "No. Under the second judge M1 and dense top-5 remain indistinguishable, M1 remains above M2 in the primary family and just outside significance in the sensitivity family (as under the frozen judge), "
  f"M3 remains indistinguishable from M1, and M4 remains clearly below. RawTrunc and M1 had identical contexts on {RT['identical_context']} of {RT['n']} answerable items, so their near-zero difference is largely built in.")

# ---------- 6 abstention ----------
H("6. Results: abstention on unanswerable items")
P("In manuscripts 15 an answer counts as an abstention when its text equals the abstention sentinel, so abstention does not depend on either judge; our judge-based count gives the same rates under both judges (Figure 6). "
  "The paper reports abstention differences as intervals without hypothesis tests, and this report does the same.")
P(f"M1 abstained more often than dense top-5 ({con('M1_B512 - dense_top5_C1', 'frozen', 'family2_abstention_paper')} points) and M3 ({con('M1_B512 - M3_BGERerank_B512', 'frozen', 'family2_abstention_paper')}); "
  f"the differences with M2 ({con('M1_B512 - M2_B512', 'frozen', 'family2_abstention_paper')}) and M4 ({con('M1_B512 - M4_LLMLingua2_B512', 'frozen', 'family2_abstention_paper')}) are less certain. "
  "As the paper notes, part of this comes from the removal-based items, some of which are still answerable from other passages; arms that pass more text see more of that leaked text.")
FIGURE("fig6_abstention.png", "Figure 6. Abstention on the 51 unanswerable items (RawTrunc was not run on them). Bars: 95% Wilson intervals. Identical under both judges.", 14.0, source=S_D)

# ---------- 7 held-out and position ----------
H("7. Results: held-out recall and answer position")
P(("Upper bound, not accuracy. ",), "Every number in this section is string-match evidence recall: the share of items whose gold string appears in the context. It is an upper bound on usable evidence and says nothing directly about answer accuracy.")
P(f"On the 1,390 held-out questions (Figure 7), dense top-5 kept the gold string for {HR['dense_top5']['pct']}% [{HR['dense_top5']['wilson'][0]}, {HR['dense_top5']['wilson'][1]}], M3 for {HR['M3_BGERerank_B512']['pct']}% "
  f"[{HR['M3_BGERerank_B512']['wilson'][0]}, {HR['M3_BGERerank_B512']['wilson'][1]}], M2 for {HR['M2_B512']['pct']}%, M1 for {HR['M1']['pct']}% and M4 for {HR['M4_LLMLingua2_B512']['pct']}%. "
  f"Paired differences for M1: {D['heldout_contrasts']['M1_B512_minus_dense_top5']} points against dense top-5 and {D['heldout_contrasts']['M1_B512_minus_M3_BGERerank_B512']} against M3.")
FIGURE("fig7_heldout_recall.png", "Figure 7. Evidence recall at B = 512 on 1,390 held-out questions (dense top-5 has no budget). Bars: 95% Wilson intervals; labels: share and count.", 13.0, source="contrasts_before_after.csv (counts from the phase-4 per-question records and the baseline context cache); intervals in " + S_DER)
rs = D["rank_share"]
P(f"The answers sit deeper in the held-out set (Figure 8). The first gold passage was at rank 1 for {rs['test']['1']} of 224 test items ({pct(rs['test']['1'], 224)}) and {rs['heldout']['1']} of 1,390 held-out items ({pct(rs['heldout']['1'], 1390)}).")
FIGURE("fig8_rank_share.png", "Figure 8. Rank of the first passage that contains the gold string, test vs held-out. Labels: item counts.", 13.5, source=S_PB)
lt, lh = r("test", "500+", ""), r("heldout", "500+", "")
P(f"Figure 9 is the main position result. M1 kept the gold string for every item where it started within the first 500 tokens, in both sets, and for {lt['M1_k']} of {lt['n']} test and {lh['M1_k']} of {lh['n']} held-out items where it started later. "
  f"Late answers are common in the held-out set ({lh['n']} of 1,390) and rare in the test set ({lt['n']} of 224), which explains most of M1\u2019s held-out loss. "
  f"M3 kept {lh['M3_k']} of the {lh['n']} late held-out answers, so reranking recovers most of them. M2 loses some answers at every position.")
FIGURE("fig9_recall_by_offset.png", "Figure 9. Evidence recall at B = 512 by the number of tokens before the first gold string (top-10 list definition), (a) test and (b) held-out. Items without the gold string in the top 10 are excluded.", 16.0, source=S_PB)
rows = [["Offset bin", "Test n", "Dense", "M1", "M2", "M3", "Held-out n", "Dense", "M1", "M2", "M3"]]
for b in ("0-99", "100-249", "250-499", "500+", "none", "total"):
    t, h = PB[("all", "offset_bin", b, "test")], PB[("all", "offset_bin", b, "heldout")]
    cell = lambda x, a: f'{x[a+"_k"]}/{x["n"]}' if int(x["n"]) else "\u2014"
    rows.append([b.replace("-", "\u2013").replace("none", "not in top 10"), t["n"]] + [cell(t, a) for a in ("dense_top5", "M1", "M2", "M3")] + [h["n"]] + [cell(h, a) for a in ("dense_top5", "M1", "M2", "M3")])
T(rows, [2.2, 1.2, 1.5, 1.5, 1.5, 1.5, 1.6, 1.6, 1.6, 1.6, 1.6], size=7.8, caption="Table R4. Evidence recall at B = 512 by token-offset bin (top-10 list definition): items keeping the gold string / items in the bin.", source=S_PB)
P(f"The equal held-out values for dense top-5 and M3 in the 500+ bin ({L5['dense']}/{L5['n']} each) are a coincidence, not a bug: only {L5['both']} items are kept by both; {L5['dense_only']} are kept only by dense top-5 and {L5['M3_only']} only by M3. "
  f"Dense top-5 keeps exactly the {L5['gold_rank_1_5']} late items whose answer is in the top 5 (it has no budget) and none of the {L5['gold_rank_6_10']} whose answer is only at ranks 6\u201310.")
rows = [["Rank bin", "Test n", "Dense", "M1", "M2", "M3", "Held-out n", "Dense", "M1", "M2", "M3"]]
for b in ("1", "2", "3", "4-5", "6-10", "none"):
    t, h = PB[("all", "rank_bin", b, "test")], PB[("all", "rank_bin", b, "heldout")]
    cell = lambda x, a: f'{x[a+"_k"]}/{x["n"]}'
    rows.append([b.replace("-", "\u2013").replace("none", "not in top 10"), t["n"]] + [cell(t, a) for a in ("dense_top5", "M1", "M2", "M3")] + [h["n"]] + [cell(h, a) for a in ("dense_top5", "M1", "M2", "M3")])
T(rows, [2.2, 1.2, 1.5, 1.5, 1.5, 1.5, 1.6, 1.6, 1.6, 1.6, 1.6], size=7.8, caption="Table R5. Evidence recall at B = 512 by rank of the first gold passage.", source=S_PB)
rows = [["Subset", "Set", "n", "Dense", "M1", "M2", "M3"]]
for sub, lab in (("one_gold_passage", "Exactly one gold-bearing passage"), ("gold_longer_than_3", "Gold string longer than 3 characters")):
    for s, sl in (("test", "Test"), ("heldout", "Held-out")):
        x = PB[(sub, "offset_bin", "total", s)]; rows.append([lab, sl, x["n"]] + [f'{x[a+"_pct"]}%' for a in ("dense_top5", "M1", "M2", "M3")])
T(rows, [5.4, 1.8, 1.3, 1.8, 1.8, 1.8, 1.8], size=8.5, caption="Table R6. Evidence recall at B = 512 in two subsets.", source=S_PB)
P("Dropping short gold strings, which could match by chance, changes almost nothing. Held-out items with a single gold-bearing passage are a small and harder group, so they are not a like-for-like comparison with the test set.")
P(f"For reference, with the top-5 context definition of manuscripts 15, Figure 9a, the median offset is {D5['test']['median']} tokens on the test set and {D5['heldout']['median']} on the held-out set; "
  f"{D5['test']['at_or_after_512']} of {D5['test']['n']} test and {D5['heldout']['at_or_after_512']} of {D5['heldout']['n']:,} held-out gold strings start at token 512 or later.", )
SRC("dense_top5_offsets.json (position analysis, Phase B)")

# ---------- 8 table 9 ----------
H("8. Diagnosis of Table 9 in manuscripts 15")
so, sn, fc = T9["sample_old_labels"], T9["sample_new_labels"], T9["frame_census"]
P(f"Table 9 of manuscripts 15 gives 97.1% \u201creweighted\u201d agreement for the 100 sampled Gemini answers. Reweighting estimates agreement for the whole sampling frame: four arms on 100 items, 400 answers. "
  f"Now that every answer has been judged, that frame can be measured directly: {fc['agree']} of {fc['n']} ({fc['pct']}%). Over all {a4['n']:,} answers it is {a4['pct']:.1f}%.")
P(("Cause. ",), f"The reweighting arithmetic is right: recomputing it from the sampling manifest and the original labels reproduces {so['ipw_pct']:.1f}% ({so['observed']}/{so['n']} observed). The estimate is high for two reasons.")
ez = T9["easy_stratum_census"]; ev = T9["hard_evidence_counts"]
_NUM[0] = 0
N(("The \u201ceasy\u201d stratum carries most of the weight and its sample happened to have no disagreements. ",),
  f"In the dense, M1 and M2 arms only {ez['dense_top5_C1']['hard']}, {ez['M1_B512']['hard']} and {ez['M2_B512']['hard']} of 100 items were classed as hard, so each sampled easy answer stood for about five. "
  f"All {T9['sample_by_stratum']['easy'][1]} sampled easy answers agreed, but in the full frame {ez['dense_top5_C1']['easy_disagree'] + ez['M1_B512']['easy_disagree'] + ez['M2_B512']['easy_disagree']} of "
  f"{ez['dense_top5_C1']['easy'] + ez['M1_B512']['easy'] + ez['M2_B512']['easy']} easy answers in these arms disagree.")
N(("The hard-row rule did not work as designed. ",), f"It was meant to flag abstentions and Qwen-based evidence as hard, but only Gemini judge labels were ever flagged ({ev.get('gemini:judge_no', 0)} \u201cno\u201d, {ev.get('gemini:judge_partly', 0)} \u201cpartly\u201d). "
  f"Between {ez['dense_top5_C1']['easy_frozen_abstained']} and {ez['M2_B512']['easy_frozen_abstained']} abstentions per arm were therefore treated as easy.")
N(("Labels vary slightly between runs. ",), f"With the new labels the same reweighting gives {sn['ipw_pct']:.1f}% ({sn['observed']}/{sn['n']} observed).")
P("Two replacement versions follow. Both leave the human-audit rows unchanged.")
T([["Comparison", "n", "Agreement (%)", "Kappa", "Replaces IPW column"],
   ["Gemini answers (sample)", "100", "91.0 [83.8, 95.2]", "0.871 [0.786, 0.942]", f"{fc['pct']} measured on all {fc['n']} answers in the frame"],
   ["Qwen answers (sample)", "100", "99.0 [94.6, 99.8]", "0.984 [0.949, 1.000]", "Cannot be measured (Qwen answers were not all re-judged): remove"],
   ["All answers (sample)", "200", "95.0 [91.0, 97.3]", "0.927 [0.882, 0.970]", "\u2014"]],
  [4.0, 1.2, 3.2, 3.4, 4.7], size=8, caption="Table R7. Replacement A: keep the 200-answer sample, replace the reweighted column with the measured value.", source="manuscripts 15, Table 9 (sample rows); " + S_DER)
T([["Comparison", "n", "Agreement (%)", "Kappa"],
   ["Gemini answers, all arms, four-way label", f"{a4['n']:,}", f"{a4['pct']:.1f} [{a4['ci'][0]:.1f}, {a4['ci'][1]:.1f}]", f"{a4['kappa']:.3f} [{a4['kappa_ci'][0]:.3f}, {a4['kappa_ci'][1]:.3f}]"],
   ["Gemini answers, answerable items, strict decision", f"{ast['n']:,}", f"{ast['pct']:.1f} [{ast['ci'][0]:.1f}, {ast['ci'][1]:.1f}]", f"{ast['kappa']:.3f} [{ast['kappa_ci'][0]:.3f}, {ast['kappa_ci'][1]:.3f}]"],
   ["Qwen answers (sample), four-way label", "100", "99.0 [94.6, 99.8]", "0.984 [0.949, 1.000]"]],
  [6.8, 1.6, 3.6, 4.5], size=8, caption="Table R8. Replacement B: report the full re-judging for Gemini answers and keep the Qwen sample row (no reweighting).", source=S_DER + "; Qwen row from manuscripts 15, Table 9")
P("Our suggestion is replacement B, because it measures what the reweighting tried to estimate. The choice is to be decided by the authors.")

# ---------- 9 still to run ----------
H("9. What is still to run")
B(("Accuracy on held-out questions. ",), "Generate and judge answers for M1, M3 and dense top-5 on the held-out questions, or on the late-answer subset, to see whether the recall gap becomes an accuracy gap. Scope and budget: to be decided.")
B(("Permutation test. ",), f"Move the gold passage to ranks 1, 2, 3, 5, 7 and 10 in otherwise unchanged top-10 lists and measure recall for each method; {PD['gold_in_top10']} test items qualify. Permuted contexts are artificial and would be reported as a stress test, not as natural performance.")
B(("Cost estimate. ",), "An estimate for an accuracy version of the permutation test has not yet been made.")

# ---------- 10 changes ----------
H("10. Changes needed in manuscripts 15")
P("OLD text is quoted from the PDF. NEW text is a draft for the authors to edit; nothing has been applied. \u201cAlready correct\u201d marks locations that need no change.")
DR = ROOT / "results/judge2_all_arms/corrected/draft_text_information.md"
dt = DR.read_text(encoding="utf-8")
def between(a, b=None):
    i = dt.index(a) + len(a); j = dt.index(b, i) if b else len(dt); return dt[i:j].strip().strip('"')
def quote(start):  # full quoted sentence that begins with start inside a WITH "..." line
    i = dt.index('WITH "' + start) + 6; j = dt.index('\n', i); return "\u201c" + dt[i:j].rstrip().rstrip('"') + "\u201d"
CH = [
 ["Abstract", "\u201cOn our Bangla benchmark, the cut was enough: at 512 tokens it matched full top-5 context with half the prompt tokens, and neither sentence selection nor LLMLingua-2 beat it.\u201d",
  "\u201cOn our Bangla test split, the cut was enough: at 512 tokens it matched the accuracy of full top-5 context with half the prompt tokens, and neither sentence selection nor LLMLingua-2 beat it. On 1,390 held-out questions, however, it kept the answer evidence less often than full context (76.6% vs. 87.2%).\u201d (wording of the match claim: to be decided, Section 11)"],
 ["Section 3.4 (held-out set-up)", "\u201ceach arm is applied unchanged at each budget\u201d", "Add: \u201cdense top-5 is included as the uncompressed reference, and M3 and M4 are applied at B = 512 only\u201d."],
 ["Section 3.4 (run dates)", "\u201cand Qwen3.8-27B and gpt-oss-120b through the Groq API; all generation and judging runs took place between 24 November and 11 December 2026.\u201d", quote("and Qwen3.8-27B")],
 ["Section 3.5 (second judge)", "\u201cAn independent judge (openai/gpt-oss-120b, no fallback model) labelled 200 answers sampled from a 100-item subset\u2026\u201d", "Add after the sample description: \u201c" + between("ADD after the description of the 200-answer sample: \"", "\n") + "\u201d"],
 ["Section 4.3 (held-out paragraph)", "\u201cThe M1\u2013M2 gap on the test split should not be read as a general property of sentence selection\u2026 shows where M2512 lost evidence on them.\u201d", quote("The held-out questions qualify")],
 ["Section 4.4 (position)", "\u201cCorpora in which answers lie deeper in the ranked list were not tested; reranking or selection may compare more favourably there.\u201d", quote("In the held-out questions answers lie deeper")],
 ["Section 4.6 (second judge)", "\u201cThe frozen judge and the independent judge gave the same correctness label to 190 of 200 sampled answers\u2026\u201d", "Add after the first paragraph: \u201c" + between("ADD after the first paragraph: \"", "\n") + "\u201d"],
 ["Section 5.1", "\u201cOn this benchmark, truncation was enough at 512 tokens.\u201d", "\u201cOn the test split, truncation was enough at 512 tokens.\u201d Add at the end of the first paragraph: \u201c" + between("ADD at the end of the first paragraph: \"", "\n") + "\u201d"],
 ["Section 5.3", "\u201cand with an independent judge in 190 of 200\u201d; \u201canswers tend to occur early (median offset 40.5 tokens)\u201d",
  "\u201cand with an independent judge in 1,488 of 1,568 cases on the full set of answerable items\u201d; \u201canswers in the test split occur early (median offset 40.5 tokens, against 89.5 in the held-out questions)\u201d"],
 ["Table 7 (manuscripts 15)", "Held-out recall given for M1 and M2 only", f"Add held-out recall at B = 512: dense top-5 {HR['dense_top5']['pct']} [{HR['dense_top5']['wilson'][0]}, {HR['dense_top5']['wilson'][1]}], M3 {HR['M3_BGERerank_B512']['pct']} [{HR['M3_BGERerank_B512']['wilson'][0]}, {HR['M3_BGERerank_B512']['wilson'][1]}], M4 {HR['M4_LLMLingua2_B512']['pct']} [{HR['M4_LLMLingua2_B512']['wilson'][0]}, {HR['M4_LLMLingua2_B512']['wilson'][1]}]. M1 (76.6) and M2 (76.9) already correct."],
 ["Table 9 (manuscripts 15)", "Gemini reweighted agreement 97.1; Qwen 99.7", "Replacement A or B (Section 8): to be decided."],
 ["Conclusions", "\u201cTruncation matched full top-5 context within about 3 percentage points at half the prompt tokens,\u201d", "\u201cOn the test split, truncation matched the accuracy of full top-5 context within about 3 percentage points at half the prompt tokens, although on held-out questions it kept the answer evidence less often (76.6% vs. 87.2%);\u201d. Also: \u201cTesting corpora in which answers lie deeper\u2026\u201d becomes \u201cMeasuring accuracy where answers lie deeper\u2026\u201d."],
 ["References", "Ref. 41 DOI \u201c10.18653/2026.findings-aacl.151\u201d; Ref. 6 \u201cVuli\u00b4c\u201d in the extracted text", "Check the DOI (other ACL DOIs in the list have the form 10.18653/v1/\u2026); typeset \u201cVuli\u0107\u201d with a proper accent. To be decided after a click-test."],
 ["Already correct", "Corrected Qwen numbers (Table 8, Section 4.5); M1 vs dense on 224 items (Table 5); M1\u2013M4 interval; RawTrunc identity (250 of 275); abstention intervals without tests (Section 4.4); judge model name", "No change needed."]]
for loc, old, new in CH:
    P((loc,), size=10.5, keep=True, after=1)
    q = P(("OLD  ",), old, size=9.5, color="555555", keep=True, after=1); q.paragraph_format.left_indent = Cm(0.5)
    q = P(("NEW  ",), new, size=9.5, after=7); q.paragraph_format.left_indent = Cm(0.5)
SRC("manuscripts 15 (OLD); draft_text_information.md and patch_map_manuscripts15.md (NEW)")

# ---------- 11 decisions ----------
H("11. Decisions needed from the authors")
for t in ["The AI-use statement: Section 3.6 says Claude wrote the analysis scripts and drafted parts of the text; the Acknowledgments say Claude and ChatGPT were used \u201csolely for grammatical polishing\u201d. These must be made consistent.",
          "Whether the full second-judge result (all 1,874 answers) goes into the abstract.",
          "Whether to keep the reweighted agreement in Table 9 (replacement A) or replace it with the full re-judging (replacement B).",
          "The \u201cto our knowledge\u201d hedge: the Introduction has it, but the abstract says \u201cnone of the nine methods we reviewed reports this comparison\u201d without it.",
          "Reference 41: the DOI does not follow the 10.18653/v1/\u2026 form used by the other ACL entries.",
          "Reference 6: \u201cVuli\u0107\u201d is typeset with a detached accent in the PDF text.",
          "A click-test of every DOI before submission (not done here).",
          "How to reword the claim that truncation \u201cmatched\u201d full context so that it is tied to answer position (for example, \u201cwhen answers occur within the first 500 tokens of the ranked list\u201d).",
          "Whether to run the held-out accuracy run and the permutation test before resubmission (Section 9).",
          "Which offset definition to use in the paper (top-5 context, as now, or top-10 list).",
          "The desk-rejection reasons to record in Section 2 of this report."]:
    p = P("\u2610  " + t); p.paragraph_format.left_indent = Cm(0.4); p.paragraph_format.space_after = Pt(3)

# ---------- 12 release ----------
H("12. What must be released")
B("The second-judge labels for all 1,874 answers, the repeat-run comparison, and the run log without any account details.")
B("The analysis scripts and outputs for the audit, held-out recall and the position analysis.")
B("The corrected numbers file, replacing the old master numbers file.")
B("An archived code release with its own DOI, cited in the Data Availability Statement (the current statement names release v1.0.2 without a DOI).")

# ---------- appendix ----------
H("Appendix A. Results and their source files")
APP = [["Result", "Source file"],
 ["Strict accuracy and abstention per arm, both judges", "phase_d_arms.csv"], ["Paired contrasts and raw p-values, both judges", "phase_d_contrasts.csv"],
 ["Judge agreement per arm; repeatability; cost; RawTrunc identity", "phase_d.json"], ["Holm values in the paper\u2019s families; item-bootstrap agreement intervals; Table 9 diagnosis", "derived.json (built from the files above and below)"],
 ["Second-judge labels for 1,874 answers", "openrouter/judgments.jsonl"], ["Second-judge responses, usage and cost", "openrouter/responses.jsonl"],
 ["Frozen-judge labels and prompts", "frozen judgment records read by the second-judge scripts"], ["Audit: before/after contrasts", "audit/contrasts_before_after.csv"],
 ["Audit: causes and affected numbers", "audit/manuscript_impact.md"], ["Corrected numbers file", "corrected/manuscript_numbers_corrected.json"],
 ["Held-out recall, dense top-5, M1, M2", "phase4_per_query_metrics.jsonl"], ["Held-out contexts, M3 and M4", "baseline_contexts.jsonl"],
 ["Test contexts sent to the generator", "contexts.jsonl"], ["Test top-100 rankings (re-retrieved, fingerprint-checked)", "test_rankings_top100.jsonl"],
 ["Gold rank, offset and recall per item", "position_test/phase_b/items.csv"], ["Recall by rank and offset bin", "position_test/phase_b/recall_by_bin.csv"],
 ["Top-5 offsets as in Figure 9a", "position_test/phase_b/dense_top5_offsets.json"], ["200-answer second-judge sample and weights", "second_judge_sample_200.json"],
 ["Original second-judge labels (sample)", "checkpoints/judges_second.jsonl"], ["100-item subset", "groq_subset_100_ids.json"],
 ["Draft replacement text", "corrected/draft_text_information.md"], ["Patch list mapped to manuscripts 15", "corrected/patch_map_manuscripts15.md"],
 ["Manuscript audited", "manuscripts 15.pdf"]]
T(APP, [9.6, 6.9], size=8, caption="Table R9. Results and their source files.")

# footer page numbers
for s in doc.sections:
    p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind: f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), kind); r._r.append(f)
        else: it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = text; r._r.append(it)
    r.font.size = Pt(8.5)
out = FC / "Revision_Report_for_Coauthors.docx"; doc.save(out); print(out)
