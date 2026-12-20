"""Summarize bridge/responses.jsonl (no API calls)."""
import json, unicodedata
from collections import Counter
from pathlib import Path
B = Path(__file__).resolve().parents[1] / "bridge"
R = [json.loads(l) for l in open(B / "responses.jsonl")]
by = {(r["step"], r["arm"], r["item_id"]): r for r in R}
keys = json.load(open(B / "selection.json"))["items"]
nf = lambda s: " ".join(unicodedata.normalize("NFC", s).split())
a = [by[("a", ar, i)] for ar, i in keys]; b = [by[("b", ar, i)] for ar, i in keys]; c = [by[("c", ar, i)] for ar, i in keys]
st = lambda x: x == "yes"
def agree(rows, strict=True):
    f = (lambda r: st(r["labels"]["correct"]) == st(r["saved_label"]["correct"])) if strict else (lambda r: r["labels"]["correct"] == r["saved_label"]["correct"])
    return sum(f(r) for r in rows if r["parse_ok"])
def per_arm(rows, fn): return {ar: fn([r for r in rows if r["arm"] == ar]) for ar in ("dense_top5_C1", "M1_B512", "M3_BGERerank_B512")}
u = lambda rows, k: sum(int(r["usage"].get(k) or 0) for r in rows)
rt = lambda rows: sum(int((r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) for r in rows)
cost = lambda rows: round(sum(float(r["usage"].get("cost") or 0) for r in rows), 6)
S = {"calls": len(R), "cost_usd": cost(R),
     "providers": dict(Counter(r["provider"] for r in R)), "models_returned": dict(Counter(r["model_returned"] for r in R)),
     "gen": {"exact_match": sum(r["exact_match"] for r in a), "match_after_nfc_whitespace": sum(nf(r["text"]) == nf(r["saved_text"]) for r in a),
             "exact_by_arm": per_arm(a, lambda x: sum(r["exact_match"] for r in x)), "parse_fail": sum(not r["parse_ok"] for r in a),
             "finish": dict(Counter(r["finish_reason"] for r in a)), "reasoning_tokens": rt(a), "prompt_tokens": u(a, "prompt_tokens"),
             "completion_tokens": u(a, "completion_tokens"), "cost_usd": cost(a),
             "differences": [{"arm": r["arm"], "item_id": r["item_id"], "saved": r["saved_text"], "new": r["text"]} for r in a if not r["exact_match"]]},
     "judge_b_saved_answers": {"strict_agree": agree(b), "fourway_agree": agree(b, False), "parse_fail": sum(not r["parse_ok"] for r in b),
             "strict_by_arm": per_arm(b, agree), "reasoning_tokens": rt(b), "cost_usd": cost(b),
             "disagreements": [{"arm": r["arm"], "item_id": r["item_id"], "saved": r["saved_label"]["correct"], "new": r["labels"]["correct"]} for r in b if r["parse_ok"] and r["labels"]["correct"] != r["saved_label"]["correct"]]},
     "judge_c_new_answers": {"strict_agree": agree(c), "fourway_agree": agree(c, False), "parse_fail": sum(not r["parse_ok"] for r in c),
             "strict_by_arm": per_arm(c, agree), "reasoning_tokens": rt(c), "cost_usd": cost(c),
             "disagreements": [{"arm": r["arm"], "item_id": r["item_id"], "saved": r["saved_label"]["correct"], "new": r["labels"]["correct"]} for r in c if r["parse_ok"] and r["labels"]["correct"] != r["saved_label"]["correct"]]},
     "strict_yes": {"saved": sum(st(r["saved_label"]["correct"]) for r in b), "b": sum(st(r["labels"]["correct"]) for r in b if r["parse_ok"]), "c": sum(st(r["labels"]["correct"]) for r in c if r["parse_ok"])},
     "price_check": {}}
# implied price per token vs listed standard AI Studio price
for step, (pi, po) in (("a", (0.25, 1.5)), ("b", (0.30, 2.5)), ("c", (0.30, 2.5))):
    rows = [r for r in R if r["step"] == step]; listed = sum(int(r["usage"]["prompt_tokens"]) * pi / 1e6 + int(r["usage"]["completion_tokens"]) * po / 1e6 for r in rows)
    S["price_check"][step] = {"billed": cost(rows), "listed_standard": round(listed, 6), "ratio": round(cost(rows) / listed, 4)}
P = S["gen"]["parse_fail"] == 0 and S["judge_b_saved_answers"]["parse_fail"] == 0 and S["judge_c_new_answers"]["parse_fail"] == 0
S["pass"] = {"b_strict>=28": S["judge_b_saved_answers"]["strict_agree"] >= 28, "c_strict>=28": S["judge_c_new_answers"]["strict_agree"] >= 28,
             "no_parse_failures": P, "gen_reasoning_tokens_zero": S["gen"]["reasoning_tokens"] == 0}
S["pass"]["overall"] = all(S["pass"].values())
json.dump(S, open(B / "summary.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
