"""E000064: rules of a memory file written in Portuguese or English: token cost and rule following of a local model."""
import argparse, json, time
from pathlib import Path

import yaml

from . import runlog
from .rules import check, memory_file, probes

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml"))


def run(stage):
    from .llm import load, chat_msgs
    info = runlog.start_info(); t0 = time.time()
    P = probes(CFG["probe_seed"], CFG["per_kind"])
    npar = 2 if stage == "smoke" else CFG["paraphrases"]
    if stage == "smoke":
        P = [p for p in P if p["id"] % 9 == 0]
    llm = load(max_len=CFG["max_len"]); tk = llm.get_tokenizer()
    items, msgs = [], []
    for arm in CFG["arms"]:
        for pi in range(npar):
            mem = memory_file(arm, pi, CFG["probe_seed"]); ntok = len(tk.encode(mem))
            for lang in CFG["prompt_languages"]:
                for p in P:
                    items.append({"id": p["id"], "rule": p["rule"], "kind": p["kind"], "arm": arm, "lang": lang, "paraphrase": pi, "mem_tokens": ntok})
                    msgs.append([{"role": "system", "content": mem}, {"role": "user", "content": p[lang]}])
    answers = []
    for i in range(0, len(msgs), 256):
        answers += chat_msgs(llm, msgs[i:i + 256], CFG["max_new_tokens"])
        print(i + 256, "/", len(msgs), round(time.time() - t0), "s", flush=True)
    for it, a in zip(items, answers):
        it["answer"] = a; it["ok"] = bool(check(it["rule"], a))
    out = ROOT / "results" / ("smoke.json" if stage == "smoke" else "raw.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"probes": P, "items": items}), encoding="utf-8")
    runlog.write({**info, "stage": stage, "prompts": len(items), "duration_s": round(time.time() - t0, 1), "model": "Qwen/Qwen2.5-7B-Instruct-AWQ"})
    for arm in CFG["arms"]:
        for lang in CFG["prompt_languages"]:
            for kind in ("normal", "soft"):
                s = [i["ok"] for i in items if i["arm"] == arm and i["kind"] == kind and i["lang"] == lang]
                print(arm, lang, kind, round(100 * sum(s) / max(1, len(s)), 1))
    print("done", stage, len(items), round(time.time() - t0), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["smoke", "final"], required=True)
    run(ap.parse_args().stage)
