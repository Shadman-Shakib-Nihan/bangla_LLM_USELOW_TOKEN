from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from run_judge import cohen_kappa
from scorer_normalization import score_row

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
COLUMNS = ("correct", "supported", "abstain_appropriate")
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261112


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_records(version: str, split: str) -> list[dict[str, Any]]:
    path = HERE / f"judge_{version}_{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def column_values(records: list[dict[str, Any]], column: str) -> tuple[list[str], list[str]]:
    human_key = "human_" + column
    judge_key = "judge_" + column
    human = [str(r.get(human_key, "")) for r in records]
    judge = [str(r.get(judge_key, "")) for r in records]
    return human, judge


def metrics(human: list[str], judge: list[str]) -> dict[str, Any]:
    if not human:
        return {"n": 0, "agreement": 0.0, "kappa": 0.0}
    agree = sum(a == b for a, b in zip(human, judge))
    return {
        "n": len(human),
        "agreement": round(agree / len(human), 6),
        "kappa": round(cohen_kappa(human, judge), 6),
        "agreed": agree,
    }


def confusion(human: list[str], judge: list[str]) -> dict[str, Any]:
    labels = sorted(set(human) | set(judge))
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for h, j in zip(human, judge):
        if h in index and j in index:
            matrix[index[h]][index[j]] += 1
    return {"labels": labels, "matrix": matrix, "rows": "human", "cols": "judge"}


def bootstrap(human: list[str], judge: list[str], rng: random.Random) -> dict[str, Any]:
    if not human:
        return {"n": 0, "agreement_ci95": [0.0, 0.0], "kappa_ci95": [0.0, 0.0]}
    agreements: list[float] = []
    kappas: list[float] = []
    n = len(human)
    for _ in range(BOOTSTRAP_B):
        idx = [rng.randrange(n) for _ in range(n)]
        sample_h = [human[i] for i in idx]
        sample_j = [judge[i] for i in idx]
        agreements.append(sum(a == b for a, b in zip(sample_h, sample_j)) / n)
        kappas.append(cohen_kappa(sample_h, sample_j))
    agreements.sort()
    kappas.sort()
    lo = int(0.025 * BOOTSTRAP_B)
    hi = int(0.975 * BOOTSTRAP_B) - 1
    return {
        "n": n,
        "bootstrap_samples": BOOTSTRAP_B,
        "agreement_ci95": [round(agreements[lo], 6), round(agreements[hi], 6)],
        "kappa_ci95": [round(kappas[lo], 6), round(kappas[hi], 6)],
    }


def hidden_gold_coverage(records: list[dict[str, Any]]) -> dict[str, Any]:
    seen: set[str] = set()
    for source in ("phase5_v3/label_sheet.csv",):
        path = ROOT / "bangla-rag/results" / source
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    if str(row.get("matches_hidden_gold", "")).strip():
                        seen.add(str(row.get("row_id", "")))
    path = ROOT / "results/judge_validation/judge_label_sheet.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("matches_hidden_gold", "")).strip():
                    seen.add("dev:" + str(row.get("row_id", "")))
    return {
        "applicable": bool(seen),
        "n_labeled_rows": len(seen),
        "note": "Human sheets have no matches_hidden_gold labels; hidden-gold matching is reported as not applicable."
        if not seen else f"Hidden-gold labels present for {len(seen)} rows.",
    }


def deterministic_comparison(records: list[dict[str, Any]]) -> dict[str, Any]:
    joined: dict[str, dict[str, str]] = {}
    with (HERE / "joined_rows.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            joined[row["qualified_row_id"]] = row
    deterministic: list[str] = []
    human_correct: list[str] = []
    judge_correct: list[str] = []
    for rec in records:
        source = joined.get(str(rec.get("qualified_row_id", "")), {})
        scored = score_row(
            {
                "category": source.get("category", str(rec.get("category", ""))),
                "gold_answer": source.get("gold_answer", ""),
                "model_answer": source.get("model_answer", ""),
                "config": source.get("config", ""),
            },
            "baseline", "substring", None,
        )
        deterministic.append(scored["label"])
        human_correct.append(str(rec.get("human_correct", "")))
        judge_correct.append(str(rec.get("judge_correct", "")))
    return {
        "deterministic_vs_human": metrics(human_correct, deterministic),
        "deterministic_vs_judge": metrics(judge_correct, deterministic),
        "human_vs_judge": metrics(human_correct, judge_correct),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--split", choices=("tune", "report"), required=True)
    args = parser.parse_args()

    records = [r for r in load_records(args.version, args.split) if not r.get("parse_error")]
    rng = random.Random(BOOTSTRAP_SEED)
    per_column: dict[str, Any] = {}
    matrices: dict[str, Any] = {}
    bootstraps: dict[str, Any] = {}
    for column in COLUMNS:
        human, judge = column_values(records, column)
        per_column[column] = metrics(human, judge)
        matrices[column] = confusion(human, judge)
        bootstraps[column] = bootstrap(human, judge, rng)

    payload = {
        "version": args.version,
        "split": args.split,
        "n_records": len(records),
        "columns": per_column,
        "deterministic_scorer": deterministic_comparison(records),
        "hidden_gold": hidden_gold_coverage(records),
    }
    write_json(HERE / f"analysis_{args.version}_{args.split}.json", payload)
    write_json(HERE / f"confusion_{args.version}_{args.split}.json", matrices)
    write_json(HERE / f"bootstrap_{args.version}_{args.split}.json", bootstraps)

    disagreements = [
        r for r in records
        if any(
            str(r.get("human_" + c, "")) != str(r.get("judge_" + c, ""))
            for c in COLUMNS
        )
    ]
    fields = [
        "qualified_row_id", "item_id", "source", "category", "gold_typo",
        "human_correct", "judge_correct", "human_supported", "judge_supported",
        "human_abstain_appropriate", "judge_abstain_appropriate",
        "judge_reason", "human_notes",
    ]
    with (HERE / f"disagreements_{args.version}_{args.split}.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rec in disagreements:
            writer.writerow({k: rec.get(k, "") for k in fields})

    lines = [
        f"# Judge analysis: {args.version} / {args.split}", "",
        f"n = **{len(records)}**", "",
        "| column | agreement | kappa | agreement 95% CI | kappa 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for column in COLUMNS:
        m = per_column[column]
        b = bootstraps[column]
        lines.append(
            f"| {column} | {m['agreement']:.4f} | {m['kappa']:.4f} | "
            f"[{b['agreement_ci95'][0]:.4f}, {b['agreement_ci95'][1]:.4f}] | "
            f"[{b['kappa_ci95'][0]:.4f}, {b['kappa_ci95'][1]:.4f}] |"
        )
    lines.extend([
        "", "## Confusion matrices", "",
    ])
    for column in COLUMNS:
        cm = matrices[column]
        lines.extend([
            f"### {column} (rows=human, cols=judge)", "",
            "| | " + " | ".join(cm["labels"]) + " |",
            "|---|" + "---:|" * len(cm["labels"]),
        ])
        for label, row in zip(cm["labels"], cm["matrix"]):
            lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
        lines.append("")
    lines.extend([
        "## Deterministic scorer comparison", "",
        f"- vs human: agreement {payload['deterministic_scorer']['deterministic_vs_human']['agreement']:.4f}, "
        f"kappa {payload['deterministic_scorer']['deterministic_vs_human']['kappa']:.4f}",
        f"- vs judge: agreement {payload['deterministic_scorer']['deterministic_vs_judge']['agreement']:.4f}, "
        f"kappa {payload['deterministic_scorer']['deterministic_vs_judge']['kappa']:.4f}",
        "", f"Disagreements: **{len(disagreements)}** "
        f"(see `disagreements_{args.version}_{args.split}.csv`).",
        "", f"Hidden-gold matching: {payload['hidden_gold']['note']}",
    ])
    (HERE / f"analysis_{args.version}_{args.split}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    if args.split == "tune":
        revision_path = HERE / "prompt_revisions.json"
        revisions = json.loads(revision_path.read_text(encoding="utf-8")) if revision_path.exists() else {"versions": []}
        entry = {
            "version": args.version,
            "metrics": per_column,
            "n_records": len(records),
            "deterministic_scorer": payload["deterministic_scorer"],
            "n_disagreements": len(disagreements),
        }
        revisions["versions"] = [v for v in revisions["versions"] if v["version"] != args.version] + [entry]
        revisions["versions"].sort(key=lambda v: v["version"])
        write_json(revision_path, revisions)

    print(json.dumps({
        "version": args.version, "split": args.split, "n": len(records),
        "columns": {k: {"agreement": v["agreement"], "kappa": v["kappa"]} for k, v in per_column.items()},
        "n_disagreements": len(disagreements),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
