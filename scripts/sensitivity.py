"""Exploratory, written AFTER seeing the results (not pre-registered): the confirmatory contrasts without the 'done' rule.
Reason: for the final-line rule the answers to one-word label probes usually end with the word DONE on the same line ('Answer: Linotype DONE'), which the strict last-line checker rejects; the rule is at 32% (en), 12% (pt_a) and 0% (pt_b) and drives much of the difference."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml"))
raw = json.loads((ROOT / "results" / "raw.json").read_text(encoding="utf-8"))
P, items = raw["probes"], raw["items"]
sc = defaultdict(list)
for it in items:
    sc[(it["id"], it["arm"], it["lang"])].append(float(it["ok"]))
def S(a, lg): return np.array([np.mean(sc[(p["id"], a, lg)]) for p in P])
kind = np.array([p["kind"] for p in P]); rule = np.array([p["rule"] for p in P]); soft = kind == "soft"
rules = sorted(set(rule) - {"done"})
rng = np.random.default_rng(CFG["bootstrap_seed"]); draws = rng.integers(0, len(rules), size=(CFG["bootstrap"], len(rules)))
L = ["| Contrast, 8 rules without done | Population | Difference (pp) | 95% CI (pp) | one-sided p |", "|---|---|---|---|---|"]
for lang in ("pt", "en"):
    for a in ("pt_a", "pt_b"):
        d = S("en", lang) - S(a, lang); per = np.array([d[soft & (rule == r)].mean() for r in rules]); bt = np.array([per[x].mean() for x in draws])
        L.append(f"| en - {a} | soft, prompts in {'Portuguese' if lang == 'pt' else 'English'} | {100 * per.mean():+.1f} | [{100 * np.quantile(bt, .025):+.1f}, {100 * np.quantile(bt, .975):+.1f}] | {float((bt <= 0).mean()):.4g} |")
(ROOT / "results" / "sensitivity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
