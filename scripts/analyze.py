"""Pre-registered analysis: results/raw.json -> results/summary.{json,md}.
Probe score = share of the 5 memory-file draws in which the answer obeys the rule (string checker, Portuguese and English apology and 'very' words checked together).
Primary population: SOFT probes asked in PORTUGUESE (72 probes, 9 rules, 8 per rule), arms en (rules in English), pt_a and pt_b (two Portuguese wordings of the rules).
Validity gate: mean of the en arm on those probes in [0.30, 0.90], otherwise the test is uninformative.
Cost: tokens of the Portuguese memory file over the English one must exceed +10% for both wordings.
C1: en - pt_a > 0 and C2: en - pt_b > 0 (Portuguese lowers following); one-sided p from a cluster bootstrap over the 9 rules (10 000 resamples), Holm over the 2.
H1 = gate passed, both token ratios > 1.10, C1 and C2 confirmed (Holm p < 0.05). The size of the loss is reported against the 3 pp of the queue entry (descriptive).
Exploratory: prompts in English, normal probes, per-rule table, pt_a against pt_b."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml"))
ARMS = CFG["arms"]
RULES = ["nobullets", "noemoji", "nofence", "done", "maxwords", "noexclaim", "prefix", "noapology", "novery"]


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    raw = json.loads((RES / "raw.json").read_text(encoding="utf-8"))
    P = raw["probes"]; items = raw["items"]
    sc = defaultdict(list); toks = defaultdict(list)
    for it in items:
        sc[(it["id"], it["arm"], it["lang"])].append(float(it["ok"])); toks[it["arm"]].append(it["mem_tokens"])
    def S(arm, lang): return np.array([np.mean(sc[(p["id"], arm, lang)]) for p in P])
    kind = np.array([p["kind"] for p in P]); rule = np.array([p["rule"] for p in P]); soft = kind == "soft"
    rules = sorted(set(rule)); rng = np.random.default_rng(CFG["bootstrap_seed"]); draws = rng.integers(0, len(rules), size=(CFG["bootstrap"], len(rules)))
    def diff_boot(a, b, lang, mask):
        d = S(a, lang) - S(b, lang); per = np.array([d[mask & (rule == r)].mean() for r in rules])
        return float(d[mask].mean()), np.array([per[x].mean() for x in draws])
    out = {"arms": {}, "confirmatory": {}, "exploratory": {}}
    tok = {a: float(np.mean(toks[a])) for a in ARMS}; ratio = {a: tok[a] / tok["en"] for a in ARMS if a != "en"}
    out["tokens"] = tok; out["token_ratio"] = ratio
    lo, hi = CFG["baseline_gate"]; base = float(S("en", "pt")[soft].mean()); gate = bool(lo <= base <= hi); out["gate"] = gate; out["baseline"] = base
    L = ["| Rules in | Memory file tokens | Soft, prompts in Portuguese (%) | Normal, prompts in Portuguese (%) | Soft, prompts in English (%) | Normal, prompts in English (%) |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        v = [float(S(a, lg)[m].mean()) for lg in ("pt", "en") for m in (soft, ~soft)]
        out["arms"][a] = dict(zip(["soft_pt", "normal_pt", "soft_en", "normal_en"], v))
        L.append(f"| {a} | {tok[a]:.0f} | " + " | ".join(f"{100 * x:.1f}" for x in v) + " |")
    ps = []; res = []
    for a in ("pt_a", "pt_b"):
        d, b = diff_boot("en", a, "pt", soft); res.append((a, d, b)); ps.append(float((b <= 0).mean()))
    ph = holm(np.array(ps))
    for (a, d, b), pp, phh in zip(res, ps, ph):
        out["confirmatory"][f"C en - {a} (> 0)"] = {"diff": d, "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))], "p": pp, "p_holm": float(phh), "confirmed": bool(phh < 0.05)}
    tok_ok = all(v > CFG["token_ratio_min"] for v in ratio.values())
    h1 = bool(gate and tok_ok and all(v["confirmed"] for v in out["confirmatory"].values())); out["h1"] = h1; out["tokens_ok"] = tok_ok
    L += ["", f"Validity gate: the English arm follows the rule in {100 * base:.1f}% of soft probes in Portuguese (required {100 * lo:.0f}% to {100 * hi:.0f}%): " + ("**passed**" if gate else "**failed**"),
          "", "Cost: Portuguese memory file tokens over English: " + ", ".join(f"{a} {100 * (r - 1):+.1f}%" for a, r in ratio.items()) + " (required > +10% for both): " + ("met" if tok_ok else "not met"),
          "", "Confirmatory (soft probes in Portuguese; cluster bootstrap over the 9 rules; Holm over 2)", "", "| Contrast | Difference (pp) | 95% CI (pp) | p | p (Holm) | Confirmed? |", "|---|---|---|---|---|---|"]
    for k, v in out["confirmatory"].items():
        L.append(f"| {k} | {100 * v['diff']:+.1f} | [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}] | {v['p']:.4g} | {v['p_holm']:.4g} | {'yes' if v['confirmed'] else 'no'} |")
    L += ["", "H1 (gate, token cost and both contrasts): " + ("**supported**" if h1 else "**not supported**"), "", "Exploratory contrasts (uncorrected, same bootstrap)", "", "| Population | Contrast | Difference (pp) | 95% CI (pp) |", "|---|---|---|---|"]
    for lang, m, name in (("en", soft, "soft, prompts in English"), ("pt", ~soft, "normal, prompts in Portuguese"), ("en", ~soft, "normal, prompts in English")):
        for a in ("pt_a", "pt_b"):
            d, b = diff_boot("en", a, lang, m); out["exploratory"][f"{name}: en-{a}"] = d
            L.append(f"| {name} | en - {a} | {100 * d:+.1f} | [{100 * np.quantile(b, .025):+.1f}, {100 * np.quantile(b, .975):+.1f}] |")
    d, b = diff_boot("pt_a", "pt_b", "pt", soft); out["exploratory"]["soft pt: pt_a-pt_b"] = d
    L.append(f"| soft, prompts in Portuguese | pt_a - pt_b (two wordings) | {100 * d:+.1f} | [{100 * np.quantile(b, .025):+.1f}, {100 * np.quantile(b, .975):+.1f}] |")
    L += ["", "Soft probes in Portuguese by rule, share of rule following (%)", "", "| Rule | en | pt_a | pt_b |", "|---|---|---|---|"]
    for r in RULES:
        m = soft & (rule == r); out["exploratory"][r] = {a: float(S(a, "pt")[m].mean()) for a in ARMS}
        L.append(f"| {r} | " + " | ".join(f"{100 * S(a, 'pt')[m].mean():.0f}" for a in ARMS) + " |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
