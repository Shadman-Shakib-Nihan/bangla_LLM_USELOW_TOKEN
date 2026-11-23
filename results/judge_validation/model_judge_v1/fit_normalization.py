from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from run_judge import cohen_kappa
from scorer_normalization import all_configs, score_row

HERE = Path(__file__).resolve().parent
ROWS_PATH = HERE / "joined_rows.csv"
FIT_PATH = HERE / "normalization.json"
REPORT_PATH = HERE / "normalization_report.json"
REPORT_MD = HERE / "normalization_report.md"


def load_rows() -> list[dict[str, str]]:
    with ROWS_PATH.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def evaluate(rows: list[dict[str, str]], config: dict[str, Any]) -> dict[str, Any]:
    human: list[str] = []
    predicted: list[str] = []
    abst_human: list[str] = []
    abst_pred: list[str] = []
    for row in rows:
        result = score_row(row, config["variant"], config["rule"], config["threshold"] or 0.75)
        human.append(row["human_correct"])
        predicted.append(result["label"])
        abst_human.append("yes" if row["human_correct"] == "abstained" else "no")
        abst_pred.append("yes" if result["abstained"] else "no")
    agree = sum(a == b for a, b in zip(human, predicted)) / len(rows) if rows else 0.0
    abst_agree = sum(a == b for a, b in zip(abst_human, abst_pred)) / len(rows) if rows else 0.0
    return {
        "n": len(rows),
        "correct_agreement": round(agree, 6),
        "correct_kappa": round(cohen_kappa(human, predicted), 6),
        "abstain_agreement": round(abst_agree, 6),
        "abstain_kappa": round(cohen_kappa(abst_human, abst_pred), 6),
        "objective": round(agree, 6),
    }


def config_key(config: dict[str, Any]) -> str:
    return f"{config['variant']}|{config['rule']}|{config['threshold']}"


def main() -> int:
    rows = load_rows()
    tune = [r for r in rows if r["split"] == "tune"]
    report = [r for r in rows if r["split"] == "report"]
    tune_items = {r["item_id"] for r in tune}
    report_items = {r["item_id"] for r in report}
    if tune_items & report_items:
        raise SystemExit("[stop] tune/report item leakage")

    scores = [{"config": c, "tune": evaluate(tune, c)} for c in all_configs()]
    ranked = sorted(
        scores,
        key=lambda item: (
            -item["tune"]["objective"],
            -item["tune"]["correct_kappa"],
            -item["tune"]["abstain_agreement"],
            config_key(item["config"]),
        ),
    )
    selected = ranked[0]
    fit = {
        "status": "fit_on_tune_only",
        "fit_split": "tune",
        "fit_item_ids": sorted(tune_items),
        "n_fit_rows": len(tune),
        "selected_config": selected["config"],
        "selected_tune_metrics": selected["tune"],
        "tune_leaderboard": [
            {"config": item["config"], "metrics": item["tune"]} for item in ranked[:10]
        ],
        "note": "No report-split labels or judge outputs were used to select the normalization.",
    }
    FIT_PATH.write_text(json.dumps(fit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    baseline = next(s for s in scores if config_key(s["config"]) == "baseline|substring|None")
    before = evaluate(report, baseline["config"])
    after = evaluate(report, selected["config"])

    judge_paths = sorted(
        p for p in HERE.glob("judge_*_report.jsonl")
        if ".bak" not in p.name
    )
    judge_path: Path | None = None
    frozen_path = HERE / "frozen_prompt.json"
    if frozen_path.exists():
        version = json.loads(frozen_path.read_text(encoding="utf-8"))["version"]
        candidate = HERE / f"judge_{version}_report.jsonl"
        if candidate in judge_paths:
            judge_path = candidate
    if judge_path is None and judge_paths:
        judge_path = judge_paths[0]
    judge_by_split: dict[str, Any] = {}
    if judge_path is not None:
        judged = [json.loads(line) for line in judge_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        judge_map = {r["qualified_row_id"]: r for r in judged if r.get("split") == "report"}
        for name, config in (("before", baseline["config"]), ("after", selected["config"])):
            human: list[str] = []
            judge: list[str] = []
            for row in report:
                rec = judge_map.get(row["qualified_row_id"])
                if not rec or not rec.get("judge_correct"):
                    continue
                human.append(row["human_correct"])
                judge.append(str(rec["judge_correct"]))
            if human:
                judge_by_split[name] = {
                    "n": len(human),
                    "agreement_vs_judge": round(sum(a == b for a, b in zip(human, judge)) / len(human), 6),
                    "kappa_vs_judge": round(cohen_kappa(human, judge), 6),
                }

    payload = {
        "fit": fit,
        "report_split": {
            "n_rows": len(report),
            "before_baseline": before,
            "after_selected": after,
            "delta_correct_agreement": round(after["correct_agreement"] - before["correct_agreement"], 6),
            "delta_correct_kappa": round(after["correct_kappa"] - before["correct_kappa"], 6),
            "against_frozen_judge": judge_by_split,
            "baseline_config": baseline["config"],
            "selected_config": selected["config"],
        },
    }
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Scorer normalization", "",
        "Fit on **tune only**; report split used strictly for before/after evaluation.", "",
        f"Selected: `{selected['config']}`", "",
        "| split / setting | correct agreement | correct kappa | abstain agreement | abstain kappa |",
        "|---|---:|---:|---:|---:|",
        f"| tune (selected) | {selected['tune']['correct_agreement']:.4f} | {selected['tune']['correct_kappa']:.4f} | {selected['tune']['abstain_agreement']:.4f} | {selected['tune']['abstain_kappa']:.4f} |",
        f"| report (before, baseline) | {before['correct_agreement']:.4f} | {before['correct_kappa']:.4f} | {before['abstain_agreement']:.4f} | {before['abstain_kappa']:.4f} |",
        f"| report (after, selected) | {after['correct_agreement']:.4f} | {after['correct_kappa']:.4f} | {after['abstain_agreement']:.4f} | {after['abstain_kappa']:.4f} |",
        "",
        f"Delta correct agreement on report: **{payload['report_split']['delta_correct_agreement']:+.4f}**.",
    ]
    if judge_by_split:
        lines.extend(["", "Agreement of human labels with the deterministic scorer, restricted to report rows judged by the frozen prompt:", ""])
        for name, values in judge_by_split.items():
            lines.append(f"- {name}: n={values['n']}, agreement={values['agreement_vs_judge']:.4f}, kappa={values['kappa_vs_judge']:.4f}")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "selected_config": selected["config"],
        "tune_objective": selected["tune"]["objective"],
        "report_before": before["correct_agreement"],
        "report_after": after["correct_agreement"],
        "fit_split": "tune",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
