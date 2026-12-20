"""Free OpenRouter metadata requests: model list, provider endpoints for the two Gemini models, account credits. Key read from .env, never printed or saved."""
import json, re, sys, urllib.error, urllib.request
from pathlib import Path
from dotenv import dotenv_values
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parents[1] / "provider_check"
KEY = dotenv_values(ROOT / "bangla-rag/.env").get("OPENROUTER_API_KEY")
if not KEY: sys.exit("[stop] OPENROUTER_API_KEY missing")
def get(path, auth=True):
    h = {"Authorization": "Bearer " + KEY} if auth else {}
    try:
        with urllib.request.urlopen(urllib.request.Request("https://openrouter.ai/api/v1" + path, headers=h), timeout=60) as x: return json.load(x)
    except urllib.error.HTTPError as e:
        print(f"[stop] HTTP {e.code} on {path}"); sys.exit(1)
models = get("/models", auth=False)["data"]
want = {"gen": "gemini-3.1-flash-lite", "judge": "gemini-3.5-flash-lite"}
found = {r: [m for m in models if m["id"].split("/")[-1].startswith(n)] for r, n in want.items()}
out = {"n_models": len(models), "matches": {r: [{k: m.get(k) for k in ("id", "canonical_slug", "pricing", "supported_parameters", "context_length")} for m in v] for r, v in found.items()}}
for r, v in found.items():
    for m in v:
        ep = get(f"/models/{m['id']}/endpoints", auth=False)["data"]
        out.setdefault("endpoints", {})[m["id"]] = [{k: e.get(k) for k in ("provider_name", "tag", "name", "pricing", "supported_parameters", "quantization", "max_completion_tokens", "status")} for e in ep.get("endpoints", [])]
cr = get("/credits")["data"]; out["credits"] = {"total_credits": cr.get("total_credits"), "total_usage": cr.get("total_usage"), "balance": round(cr["total_credits"] - cr["total_usage"], 6)}
json.dump(out, open(OUT / "metadata.json", "w"), indent=1)
s = json.dumps(out); assert KEY not in s
for r, v in out["matches"].items(): print(r, [m["id"] for m in v])
print(json.dumps(out["endpoints"], indent=1)[:6000]); print("credits", out["credits"])
