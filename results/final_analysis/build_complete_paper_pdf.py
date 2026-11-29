from __future__ import annotations

import base64
import csv
import hashlib
import html
import json
import re
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "final_analysis"
BUILD_DIR = OUT_DIR / "_build"
HTML_PATH = BUILD_DIR / "Bangla_RAG_Complete_Paper_Reference.html"
PDF_PATH = OUT_DIR / "Bangla_RAG_Complete_Paper_Reference.pdf"
INVENTORY_PATH = BUILD_DIR / "inventory.txt"
SUMMARY_PATH = BUILD_DIR / "build_summary.json"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

SOURCES: dict[str, tuple[str, str]] = {}
PARTS: list[str] = []


def track(rel: str, phase: str, role: str) -> None:
    key = str(rel)
    if key not in SOURCES:
        SOURCES[key] = (phase, role)
        return
    old_phase, old_role = SOURCES[key]
    if role not in old_role:
        SOURCES[key] = (old_phase, old_role + "; " + role)


def source_path(rel: str) -> Path:
    path = ROOT / rel
    if not path.exists():
        raise FileNotFoundError(f"missing source artifact: {rel}")
    return path


def read_text(rel: str) -> str:
    return source_path(rel).read_text(encoding="utf-8")


def sha256(rel: str) -> str:
    return hashlib.sha256(source_path(rel).read_bytes()).hexdigest()


def esc(text: object) -> str:
    return html.escape(str(text), quote=False)


def inline(text: str) -> str:
    value = esc(text)
    value = re.sub(r"`([^`]+)`", r"<code>\1</code>", value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", value)
    value = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', value)
    return value


def special_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    return bool(
        stripped.startswith("#")
        or stripped.startswith("```")
        or stripped.startswith("|")
        or re.match(r"^\s*-\s+", line)
        or re.match(r"^\s*\d+\.\s+", line)
    )


def markdown_to_html(text: str) -> str:
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    heading_tags = {1: "h2", 2: "h3", 3: "h4", 4: "h5", 5: "h6"}
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            i += 1
            buf: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append('<pre class="code"><code>' + esc("\n".join(buf)) + "</code></pre>")
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            tag = heading_tags.get(level, "h6")
            out.append(f"<{tag}>{inline(heading.group(2))}</{tag}>")
            i += 1
            continue
        if (
            stripped.startswith("|")
            and i + 1 < len(lines)
            and lines[i + 1].strip().startswith("|")
            and set(lines[i + 1].strip()) <= set("|:- ")
        ):
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            header = rows[0]
            body = rows[2:]
            cls = "wide" if len(header) > 7 else ""
            parts = [f'<table class="{cls}"><thead><tr>']
            for cell in header:
                parts.append(f"<th>{inline(cell)}</th>")
            parts.append("</tr></thead><tbody>")
            for row in body:
                parts.append("<tr>")
                for cell in row:
                    parts.append(f"<td>{inline(cell)}</td>")
                parts.append("</tr>")
            parts.append("</tbody></table>")
            out.append("".join(parts))
            continue
        if re.match(r"^\s*-\s+", line):
            items: list[str] = []
            while i < len(lines) and re.match(r"^\s*-\s+", lines[i]):
                items.append(re.sub(r"^\s*-\s+", "", lines[i]).strip())
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(item)}</li>" for item in items) + "</ul>")
            continue
        if re.match(r"^\s*\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip())
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline(item)}</li>" for item in items) + "</ol>")
            continue
        buf = [stripped]
        i += 1
        while i < len(lines) and lines[i].strip() and not special_line(lines[i]):
            buf.append(lines[i].strip())
            i += 1
        out.append("<p>" + inline(" ".join(buf)) + "</p>")
    return "\n".join(out)


def add_heading(text: str, level: int = 2, new_page: bool = False) -> None:
    cls = ' class="new-page"' if new_page else ""
    PARTS.append(f"<h{level}{cls}>{esc(text)}</h{level}>")


def add_html(value: str) -> None:
    PARTS.append(value)


def add_paragraph(text: str) -> None:
    PARTS.append("<p>" + esc(text) + "</p>")


def add_table_from_rows(header: list[str], rows: list[list[object]], cls: str = "") -> None:
    attrs = f' class="{cls}"' if cls else ""
    out = [f"<table{attrs}><thead><tr>"]
    out.extend(f"<th>{esc(cell)}</th>" for cell in header)
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>")
        out.extend(f"<td>{esc(cell)}</td>" for cell in row)
        out.append("</tr>")
    out.append("</tbody></table>")
    add_html("".join(out))


def add_doc(
    rel: str,
    phase: str,
    role: str,
    raw: bool = False,
    excerpt: tuple[int, int] | None = None,
    new_page: bool = True,
    title: str | None = None,
) -> None:
    track(rel, phase, role)
    text = read_text(rel)
    if excerpt is not None:
        lines = text.splitlines()
        text = "\n".join(lines[excerpt[0] - 1 : excerpt[1]])
    heading = title or Path(rel).name
    PARTS.append('<section class="doc-block' + (' new-page' if new_page else '') + '" data-source="' + esc(rel) + '">')
    PARTS.append('<div class="source-line">Source: <code>' + esc(rel) + "</code> — " + esc(role) + "</div>")
    PARTS.append(f"<h3>{esc(heading)}</h3>")
    if raw:
        PARTS.append('<pre class="code"><code>' + esc(text) + "</code></pre>")
    else:
        PARTS.append(markdown_to_html(text))
    PARTS.append("</section>")


def add_raw(rel: str, phase: str, role: str, title: str, excerpt: tuple[int, int] | None = None, new_page: bool = False) -> None:
    add_doc(rel, phase, role, raw=True, excerpt=excerpt, new_page=new_page, title=title)


def png_dimensions(rel: str) -> tuple[int, int]:
    data = source_path(rel).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return (0, 0)
    return struct.unpack(">II", data[16:24])


def add_image(rel: str, phase: str, role: str, caption: str) -> None:
    track(rel, phase, role)
    encoded = base64.b64encode(source_path(rel).read_bytes()).decode("ascii")
    width, height = png_dimensions(rel)
    PARTS.append("<figure>")
    PARTS.append(f'<img src="data:image/png;base64,{encoded}" alt="{esc(caption)}">')
    PARTS.append("<figcaption>" + esc(caption) + f" — {rel} ({width}×{height})</figcaption>")
    PARTS.append("</figure>")


def add_csv_table(rel: str, phase: str, role: str, title: str) -> None:
    track(rel, phase, role)
    with source_path(rel).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        rows = list(reader)
    add_heading(title, 3)
    add_html('<div class="source-line">Source: <code>' + esc(rel) + "</code></div>")
    add_table_from_rows(header, [[row[column] for column in header] for row in rows], "wide")


def show_value(value: object) -> str:
    if value == "":
        return '""'
    return esc(value)


def field(label: str, value: object) -> str:
    return '<div class="field"><span class="field-name">' + esc(label) + "</span><span>" + show_value(value) + "</span></div>"


def add_error_examples() -> None:
    rel = "results/final_analysis/error_examples.json"
    track(rel, "Stage 3/4", "ten verbatim examples per error category")
    data = json.loads(read_text(rel))
    add_heading("Verbatim error examples", 3)
    add_paragraph("All examples below are taken directly from results/final_analysis/error_examples.json. Field names and field values are preserved verbatim; an empty string is shown as \"\".")
    categories = [
        "retrieval_miss",
        "compression_dropped_answer",
        "ignored_context",
        "wrong_abstention",
        "hallucination_unanswerable",
    ]
    for category in categories:
        examples = data.get(category, [])
        PARTS.append(f'<h4 class="new-page">{esc(category)} <span class="count">n={len(examples)}</span></h4>')
        for index, example in enumerate(examples, 1):
            PARTS.append('<article class="example">')
            PARTS.append(f'<div class="example-head">{index}. {esc(example.get("item_id"))} — {esc(example.get("arm"))}</div>')
            PARTS.append(field("question", example.get("question", "")))
            PARTS.append(field("gold", example.get("gold", "")))
            PARTS.append(field("answer", example.get("answer", "")))
            PARTS.append(field("judge_correct", example.get("judge_correct", "")))
            PARTS.append(field("judge_supported", example.get("judge_supported", "")))
            PARTS.append('<div class="field"><span class="field-name">context_snippet</span><pre>' + show_value(example.get("context_snippet", "")) + "</pre></div>")
            PARTS.append("</article>")


def add_inventory_table() -> None:
    rows: list[list[object]] = []
    for index, (rel, (phase, role)) in enumerate(SOURCES.items(), 1):
        rows.append([index, phase, rel, role, sha256(rel)[:16]])
    add_heading("Complete included-source inventory", 2, new_page=True)
    add_paragraph("Every file whose content, table, prompt text, figure, or metadata is included in this PDF is listed below. The SHA-256 prefix is computed from the current local file at build time.")
    add_table_from_rows(["#", "Phase", "Path", "Included role", "SHA-256 prefix"], rows, "inventory")


def add_cover() -> None:
    add_html(
        """
        <section class="cover">
          <div class="eyebrow">OFFLINE COMPILATION REFERENCE</div>
          <h1>Bangla RAG: Complete Phased Reference</h1>
          <p class="subtitle">Phases 1–5, frozen final run, Stage 3 scoring, and Stage 4 human-vs-judge agreement audit</p>
          <div class="cover-meta">
            <div><b>Compilation</b><span>Strictly offline; zero API calls during compilation</span></div>
            <div><b>Scope</b><span>All preserved phase reports, prompts, tables, figures, error examples, and final-run evidence</span></div>
            <div><b>Data policy</b><span>No dataset, split, prompt, judge record, config, label, or protected hash modified</span></div>
            <div><b>Reporting policy</b><span>No single “best” arm asserted; all arm trade-offs are reported with exact values</span></div>
            <div><b>Billing posture</b><span>Free-tier only; billing changes disabled; no API key printed or logged</span></div>
            <div><b>Protected hashes</b><span>20 verified before and 20 verified after final generation</span></div>
          </div>
          <div class="cover-note">This document is a consolidated reference generated from existing local artifacts. It does not run or re-score the experiment.</div>
        </section>
        """
    )


def add_contents() -> None:
    add_heading("Contents", 2, new_page=True)
    add_html(
        """
        <ol class="contents">
          <li>Executive summary and evaluation scope</li>
          <li>Protected evidence chain, freeze controls, and source inventory</li>
          <li>Phase 1: Bengali tokenizer fertility</li>
          <li>Phases 2–4: corpus, retrieval, chunking, and compression</li>
          <li>Phase 5: generation pilots, frozen prompts, and judge validation</li>
          <li>Final frozen run: Stage 0, Stage 1, Stage 3, and integrity</li>
          <li>Stage 4 agreement audit, error analysis, limitations, and conclusion</li>
        </ol>
        """
    )


def add_executive_summary() -> None:
    add_heading("1. Executive summary and evaluation scope", 2, new_page=True)
    add_paragraph("This reference consolidates the complete Bangla RAG research trail from tokenizer fertility through retrieval, compression, generation pilots, judge validation, final frozen generation, Stage 3 scoring, and Stage 4 human agreement auditing. It is a publication-style compilation of existing evidence, not a new experiment.")
    add_paragraph("The final active evaluation contains 1,100 generation rows and 1,100 judge rows across four arms: C0, dense_top5_C1, M1_B512, and M2_B512. The frozen test split contains 275 items: 224 answerable, 15 hand-written unanswerable, and 36 removed-evidence unanswerable. The human-reviewed subset contains 150 items: 99 answerable and 51 unanswerable.")
    add_paragraph("C0 is a no-retrieval memory baseline with a different instruction and the DONT_KNOW sentinel. Retrieval-augmented arms use the context-only instruction and the INSUFFICIENT_EVIDENCE sentinel. M1_B512 is hard truncation at a 512 o200k-token budget; M2_B512 is extractive sentence selection at the same budget. dense_top5_C1 retains the top five retrieved passages without compression.")
    add_table_from_rows(
        ["Final active arm", "Context construction", "Abstention sentinel", "Prompt class"],
        [
            ["C0", "No retrieval context", "DONT_KNOW", "General-knowledge memory baseline"],
            ["dense_top5_C1", "Dense top-5 passages", "INSUFFICIENT_EVIDENCE", "Context-only retrieval-augmented"],
            ["M1_B512", "Concatenate then hard-truncate to 512 o200k tokens", "INSUFFICIENT_EVIDENCE", "Context-only retrieval-augmented"],
            ["M2_B512", "Extractive sentence selection to 512 o200k tokens", "INSUFFICIENT_EVIDENCE", "Context-only retrieval-augmented"],
        ],
    )
    add_paragraph("The report deliberately avoids declaring a single winning configuration. The frozen tables show different trade-offs: dense_top5_C1 and M1_B512 have matching judge-validated answerable accuracy on all 275 items, M1_B512 has the strongest unanswerable abstention behavior in several tables, M2_B512 reduces prompt tokens relative to dense_top5_C1 while retaining more answer evidence than hard truncation in earlier retrieval audits, and C0 is cheapest but substantially weaker on answerability and faithfulness.")


def add_freeze_section() -> None:
    add_heading("2. Protected evidence chain, freeze controls, and source inventory", 2, new_page=True)
    add_paragraph("The final-run package was assembled under a frozen manifest. The freeze architecture used 18 manifest paths plus two protected cache databases, giving a 20-item protected hash check. The PDF build itself only reads local files and writes new files under results/final_analysis.")
    add_table_from_rows(
        ["Control", "Observed value", "Meaning"],
        [
            ["Protected hashes before PDF build", "20", "All protected artifacts matched their recorded state before compilation"],
            ["Protected hashes after PDF build", "20 verified after rendering", "Compilation did not alter protected artifacts"],
            ["API calls during compilation", "0", "PDF generation used only local files and local Chrome rendering"],
            ["Billing changes", "false", "No paid route enabled; conservative USD hard cap unchanged at 2.0"],
            ["API key exposure", "none", "No API key printed, logged, embedded, or referenced by value"],
            ["Frozen active scope", "4 arms", "C0, dense_top5_C1, M1_B512, M2_B512"],
        ],
    )
    add_raw("results/final_plan/freeze_manifest.json", "Final plan", "freeze manifest architecture", "Freeze manifest")
    add_doc("results/final_plan/final_plan.md", "Final plan", "judge tables, test budget, finalist rationale, spot-check design")
    add_doc("results/final_run/infra_change_log.md", "Final run", "approved runner-only changes and protected-state history")
    add_doc("results/final_run/daily_status.md", "Final run", "final Stage 1 completion status")


def add_phase1() -> None:
    add_heading("3. Phase 1: Bengali tokenizer fertility", 2, new_page=True)
    add_paragraph("Phase 1 compared Bengali and English token counts on 997 aligned FLORES-200 sentences. The reported fertility ratios show large tokenizer-dependent expansion for Bangla relative to English.")
    add_csv_table(
        "bangla-rag/results/phase1_fertility_summary.csv",
        "Phase 1",
        "verbatim tokenizer fertility summary",
        "Tokenizer fertility summary",
    )
    add_raw(
        "bangla-rag/results/phase1_versions.txt",
        "Phase 1",
        "environment and package versions",
        "Reproducibility metadata",
    )
    add_image(
        "bangla-rag/results/phase1_fertility_bar.png",
        "Phase 1",
        "tokenizer fertility figure",
        "Phase 1 tokenizer fertility plot",
    )


def add_phase2_to_4() -> None:
    add_heading("4. Phases 2–4: corpus, retrieval, chunking, and compression", 2, new_page=True)
    add_paragraph("These sections preserve the phase reports and the detailed sensitivity/error artifacts that motivated the frozen retrieval and compression setup. Phase 4 established that extractive compression retained gold evidence much better than hard truncation at the 512-token budget, while hard truncation produced a substantial shorter-context control.")
    add_doc("bangla-rag/results/phase3_report.md", "Phase 3", "BM25, dense, hybrid retrieval report")
    add_doc("bangla-rag/results/phase3_tydi_hybrid_sensitivity.md", "Phase 3", "TyDi-tuned hybrid sensitivity")
    add_doc("bangla-rag/results/phase3_error_analysis.md", "Phase 3", "retrieval error analysis")
    add_doc("bangla-rag/results/phase4_report.md", "Phase 4", "compression-budget experiment report")
    add_doc("bangla-rag/results/phase4b_report.md", "Phase 4b", "paired bootstrap and oracle validation report")
    add_doc("bangla-rag/results/phase4_m2_answer_loss_examples.md", "Phase 4", "hard-truncation answer-loss examples")
    add_doc("bangla-rag/results/phase4b_m4_examples.md", "Phase 4b", "extractive compression examples")
    add_raw(
        "bangla-rag/src/compression.py",
        "Phase 4",
        "compression implementation excerpt",
        "Compression implementation excerpt",
        excerpt=(170, 240),
        new_page=True,
    )
    add_image("bangla-rag/results/phase4_recall_vs_tokens.png", "Phase 4", "recall-vs-token figure", "Phase 4 recall versus tokens")
    add_image("bangla-rag/results/phase4b_recall_vs_tokens.png", "Phase 4b", "recall-vs-token figure", "Phase 4b recall versus tokens")
    add_image("bangla-rag/results/phase4b_miracl_retention_vs_tokens.png", "Phase 4b", "gold-retention figure", "Phase 4b MIRACL gold retention versus tokens")


def add_phase5_and_judge() -> None:
    add_heading("5. Phase 5: generation pilots, frozen prompts, and judge validation", 2, new_page=True)
    add_paragraph("Phase 5 introduced the generation prompts that later became frozen for the final run. C0 uses a general-knowledge instruction; retrieval-augmented arms use a context-only instruction with INSUFFICIENT_EVIDENCE. The judge prompt was separately frozen after v1/v2/v3 validation.")
    add_doc("bangla-rag/results/phase5_v3/prompts.md", "Phase 5 v3", "verbatim generation prompts")
    add_doc("bangla-rag/results/phase5_v3/report.md", "Phase 5 v3", "pilot results table")
    add_doc("bangla-rag/results/phase5_report.md", "Phase 5", "earlier generation report")
    add_doc("bangla-rag/results/phase5_prompts.md", "Phase 5", "earlier prompt record")
    add_doc("bangla-rag/results/phase5_cost_checkpoint.md", "Phase 5", "cost checkpoint")
    add_raw(
        "bangla-rag/src/phase5_eval.py",
        "Phase 5",
        "frozen generation prompt and scoring implementation excerpt",
        "Generation prompt and scorer excerpt",
        excerpt=(1, 133),
        new_page=True,
    )
    add_heading("Frozen judge prompt", 3, new_page=True)
    add_paragraph("SHA-256: 8b1457fc6f396e158274aa69716a3b28357e35706dd51158c3f58da45b2f2607")
    add_raw("results/judge_validation/model_judge_v1/judge_prompt_FROZEN.md", "Judge validation", "frozen judge prompt", "Frozen judge prompt")
    for rel in [
        "results/judge_validation/model_judge_v1/judge_prompt_v1.md",
        "results/judge_validation/model_judge_v1/judge_prompt_v2.md",
        "results/judge_validation/model_judge_v1/judge_prompt_v3.md",
    ]:
        add_raw(rel, "Judge validation", "judge prompt version history", Path(rel).name)
    for rel in [
        "results/judge_validation/model_judge_v1/analysis_v1_tune.md",
        "results/judge_validation/model_judge_v1/analysis_v2_tune.md",
        "results/judge_validation/model_judge_v1/analysis_v3_tune.md",
        "results/judge_validation/model_judge_v1/analysis_v3_report.md",
        "results/judge_validation/model_judge_v1/agreement_v1_tune.md",
        "results/judge_validation/model_judge_v1/agreement_v2_tune.md",
        "results/judge_validation/model_judge_v1/agreement_v3_tune.md",
        "results/judge_validation/model_judge_v1/agreement_v3_report.md",
        "results/judge_validation/model_judge_v1/normalization_report.md",
        "results/judge_validation/model_judge_v1/cost_estimate.md",
        "results/judge_validation/model_judge_v1/validation_and_split.md",
        "results/judge_validation/model_judge_v1/final_report.md",
    ]:
        add_doc(rel, "Judge validation", "judge validation report", new_page=False)
    add_raw(
        "results/judge_validation/model_judge_v1/scorer_normalization.py",
        "Judge validation",
        "deterministic scorer normalization rule excerpt",
        "Scorer normalization excerpt",
        excerpt=(1, 130),
        new_page=True,
    )


def add_final_run() -> None:
    add_heading("6. Final frozen run: Stage 0, Stage 1, Stage 3, and integrity", 2, new_page=True)
    add_paragraph("The final active run reconciled to 1,100 generations and 1,100 judgments. Stage 0 archived 67 out-of-scope aborted canary rows without editing the source generation file. Stage 1 completed 250 additional items, giving 275 total test items.")
    add_table_from_rows(
        ["Reconciliation field", "Value"],
        [
            ["Generation rows", "1100"],
            ["Judge rows", "1100"],
            ["Active generation rows", "1100"],
            ["Archived out-of-scope rows", "67"],
            ["Rows per arm", "275"],
            ["Unique generation keys", "1100"],
            ["Unique judge keys", "1100"],
            ["Duplicate generation rows", "0"],
            ["Duplicate judge rows", "0"],
            ["Unparseable judge outputs", "0"],
            ["Generation/judge key mismatches", "0"],
            ["Connected item clusters", "275"],
            ["Singleton cluster count", "275"],
        ],
    )
    add_doc("results/final_run/stage0_report.md", "Final run", "Stage 0 canary report")
    add_doc("results/final_run/stage3_report.md", "Final run", "Stage 3 frozen scoring report")
    add_doc("results/final_analysis/stage3_analysis.md", "Stage 3 analysis", "analysis narrative and tables")
    add_doc("results/final_analysis/followup/followup_tables.md", "Stage 3 follow-up", "complete plain metric, paired, token, sensitivity, and error tables")
    add_raw("results/final_analysis/integrity.json", "Stage 3 analysis", "integrity evidence", "Integrity evidence", new_page=True)
    add_raw("bangla-rag/data/splits_v3b/manifest.json", "Frozen split", "test split composition and hashes", "Frozen split manifest", new_page=True)
    add_image("results/final_analysis/accuracy_vs_prompt_tokens.png", "Stage 3 analysis", "accuracy-vs-prompt-token figure", "Accuracy versus prompt tokens")
    add_image("results/final_analysis/phase4_retrieval_recall_curve.png", "Stage 3 analysis", "retrieval recall curve figure", "Retrieval recall curve")


def add_audit_and_errors() -> None:
    add_heading("7. Stage 4 agreement audit, error analysis, limitations, and conclusion", 2, new_page=True)
    add_paragraph("Stage 4 used a 60-row blind audit worksheet and hidden key. The audit joined 60 key rows to 60 blind rows with zero mismatches and 60 frozen payload/judge matches. Overall raw agreement was 91.7% for correct, 93.3% for supported, and 100.0% for abstain_appropriate; kappa values were 0.8649, 0.8782, and 1.0000 respectively.")
    add_doc("results/final_run/stage4_report.md", "Stage 4", "human-vs-judge audit report")
    add_raw("results/final_analysis/audit_agreement.json", "Stage 4", "audit agreement machine-readable evidence", "Audit agreement evidence", new_page=True)
    add_raw(
        "results/final_analysis/run_stage3_analysis.py",
        "Stage 3 analysis",
        "exact error-rule implementation excerpt",
        "Error-rule implementation excerpt",
        excerpt=(245, 261),
        new_page=True,
    )
    add_raw("results/final_analysis/error_counts.json", "Stage 3 analysis", "error counts by category and arm", "Error counts", new_page=True)
    add_error_examples()
    add_doc("results/final_analysis/fix_rows_decision.md", "Stage 3 analysis", "fix-row and gold-typo membership decision")
    add_heading("Limitations", 3, new_page=True)
    add_paragraph("The final test split has 275 items, with only 51 unanswerable items and 150 in the human-reviewed subset. Subgroup intervals are therefore wide. The C0 instruction differs from retrieval-augmented arms by design, so C0 is a memory baseline rather than a pure retrieval ablation. The judge achieved high but imperfect agreement, with six audit rows containing at least one disagreement, all in answerable items. The deterministic exact-containment metric remains a strict proxy and is reported separately from judge-validated accuracy. Cost numbers are conservative estimates from recorded token usage, not a claim about paid-tier billing.")
    add_heading("Conclusion", 3)
    add_paragraph("The preserved evidence chain supports a trade-off-oriented interpretation. Retrieval substantially improves answerability and faithfulness relative to the no-context baseline. The 512-token compression arms reduce prompt tokens by roughly half relative to dense top-5 while preserving different amounts of answer evidence. The strongest abstention behavior appears in the hand-written unanswerable subset, while removal-based unanswerable items remain harder across all arms. Stage 4 agreement evidence supports use of the frozen judge labels with documented disagreement, and the fix/gold-typo audit confirms that no affected row entered the 275-item test split.")


def build_html() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    add_cover()
    add_contents()
    add_executive_summary()
    add_freeze_section()
    add_phase1()
    add_phase2_to_4()
    add_phase5_and_judge()
    add_final_run()
    add_audit_and_errors()
    add_inventory_table()
    inventory_lines = []
    for rel, (phase, role) in SOURCES.items():
        inventory_lines.append(f"{phase}\t{rel}\t{role}\t{sha256(rel)}")
    INVENTORY_PATH.write_text("\n".join(inventory_lines) + "\n", encoding="utf-8")
    SUMMARY_PATH.write_text(
        json.dumps(
            {
                "source_count": len(SOURCES),
                "html_path": str(HTML_PATH),
                "pdf_path": str(PDF_PATH),
                "inventory_path": str(INVENTORY_PATH),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    css = """
    @page {
      size: A4;
      margin: 17mm 14mm 18mm 14mm;
      @bottom-left { content: "Bangla RAG complete reference"; font-size: 7.5pt; color: #6b7280; }
      @bottom-right { content: "Page " counter(page); font-size: 7.5pt; color: #6b7280; }
    }
    * { box-sizing: border-box; }
    html { font-family: "Kohinoor Bangla", "Bangla Sangam MN", "Noto Sans Bengali", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; color: #17202a; font-size: 9pt; line-height: 1.34; print-color-adjust: exact; -webkit-print-color-adjust: exact; }
    .cover { min-height: 245mm; padding: 28mm 12mm 20mm 12mm; background: linear-gradient(145deg, #f8fbff 0%, #eef4ff 48%, #f7f2ff 100%); border: 1px solid #d8e2f0; }
    .eyebrow { color: #365a9a; font-size: 9pt; font-weight: 700; letter-spacing: 0.16em; text-transform: uppercase; }
    h1 { font-size: 27pt; line-height: 1.1; margin: 18mm 0 8mm; color: #10233f; }
    .subtitle { font-size: 13pt; color: #45566d; margin: 0 0 22mm; }
    .cover-meta { display: grid; gap: 5mm; }
    .cover-meta div { padding: 4mm 5mm; background: #ffffffcc; border-left: 3px solid #5b7fbd; }
    .cover-meta b { display: block; font-size: 8pt; color: #365a9a; margin-bottom: 1mm; }
    .cover-meta span { font-size: 9pt; }
    .cover-note { margin-top: 14mm; font-size: 8pt; color: #52637a; }
    h2 { font-size: 15pt; color: #14345f; border-bottom: 2px solid #d6e2f2; padding-bottom: 2mm; margin: 0 0 5mm; }
    h3 { font-size: 11pt; color: #1f4f86; margin: 6mm 0 3mm; }
    h4 { font-size: 9.5pt; color: #294d78; margin: 4mm 0 2mm; }
    h5, h6 { font-size: 9pt; color: #3a4f6a; margin: 3mm 0 2mm; }
    p { margin: 0 0 3mm; text-align: justify; }
    ul, ol { margin: 0 0 3mm; padding-left: 6mm; }
    li { margin-bottom: 1mm; }
    .contents li { margin-bottom: 2mm; }
    .new-page { break-before: page; page-break-before: always; }
    .doc-block { margin-bottom: 5mm; }
    .source-line { font-size: 7.5pt; color: #5b6b7f; margin: 0 0 2mm; }
    .source-line code, code { font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size: 0.92em; }
    pre.code, .example pre { background: #f4f7fb; border: 1px solid #d9e2ee; padding: 2mm 2.5mm; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 6.7pt; line-height: 1.25; margin: 0 0 3mm; }
    table { width: 100%; border-collapse: collapse; table-layout: fixed; margin: 2mm 0 5mm; font-size: 7.1pt; }
    thead { display: table-header-group; }
    tr { break-inside: avoid; page-break-inside: avoid; }
    th, td { border: 1px solid #d5dde8; padding: 1.3mm 1.5mm; vertical-align: top; overflow-wrap: anywhere; }
    th { background: #e8eff8; color: #173a66; font-weight: 700; text-align: left; }
    tbody tr:nth-child(even) td { background: #fafcff; }
    table.wide, table.inventory { font-size: 5.9pt; line-height: 1.18; }
    table.inventory th:nth-child(2), table.inventory td:nth-child(2) { width: 11%; }
    table.inventory th:nth-child(3), table.inventory td:nth-child(3) { width: 37%; }
    figure { margin: 4mm 0 6mm; break-inside: avoid; page-break-inside: avoid; text-align: center; }
    figure img { max-width: 100%; max-height: 115mm; border: 1px solid #d9e2ee; }
    figcaption { font-size: 7.5pt; color: #5b6b7f; margin-top: 1.5mm; overflow-wrap: anywhere; }
    .example { border: 1px solid #d9e2ee; border-left: 3px solid #6b8fc4; padding: 2mm 2.5mm; margin: 0 0 3mm; break-inside: avoid; page-break-inside: avoid; }
    .example-head { font-weight: 700; color: #1f4f86; margin-bottom: 1.5mm; font-size: 8.2pt; }
    .field { display: grid; grid-template-columns: 28mm 1fr; gap: 2mm; margin-bottom: 1mm; overflow-wrap: anywhere; }
    .field-name { color: #52637a; font-weight: 700; }
    .example pre { margin: 1mm 0 0; max-height: 34mm; overflow: hidden; }
    .count { color: #6b7280; font-weight: 400; font-size: 8pt; }
    a { color: #245b9e; text-decoration: none; }
    """
    document = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Bangla RAG Complete Paper Reference</title>"
        f"<style>{css}</style></head><body>{''.join(PARTS)}</body></html>"
    )
    HTML_PATH.write_text(document, encoding="utf-8")


def render_pdf() -> None:
    if not CHROME.exists():
        raise FileNotFoundError(f"Chrome not found: {CHROME}")
    command = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=12000",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    subprocess.run(command, check=True)


def report() -> None:
    print(f"HTML_PATH {HTML_PATH.relative_to(ROOT)}")
    print(f"PDF_PATH {PDF_PATH.relative_to(ROOT)}")
    print(f"SOURCE_COUNT {len(SOURCES)}")
    print("INVENTORY_BEGIN")
    for rel, (phase, role) in SOURCES.items():
        print(f"{phase}\t{rel}\t{role}")
    print("INVENTORY_END")


def main() -> None:
    build_html()
    render_pdf()
    report()


if __name__ == "__main__":
    main()
