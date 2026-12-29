# E000064 — Rules of a memory file in Portuguese or in English: token cost and rule following of a local 7B model, a measured replication in pt-BR with two independent wordings

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000064 |
| Techniques | same nine rules in English and in two Portuguese wordings (pt-BR), soft probes asked in Portuguese and in English, token count of the memory file, local LLM inference (vLLM, greedy), 5 memory-file draws, cluster bootstrap over rules with Holm |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + The token cost is measured with the model's own tokenizer and is the same for both wordings (+34% and +37%), a fact that does not depend on the behaviour test; Two separate Portuguese wordings show how much of an apparent language effect is wording (3.3 pp between them); Pre-registered contrasts with a validity gate, soft probes in Portuguese and in English, and a sensitivity analysis labelled as post hoc / − Nine rules are the clusters and the intervals are wide; one of the two confirmatory contrasts is not confirmed, so the loss in following is not settled; Both Portuguese wordings were written by me, so wording independence is not translator independence; one 4-bit 7B model; Brazilian Portuguese only; The strict last-line rule 'DONE' drives much of the difference (32%, 12%, 0%); the correction is post hoc |
| Potential benefits | A measured pt-BR replication for a Portuguese-speaking user of memory files: writing the rules in Portuguese costs about a third more tokens for this tokenizer and may lower rule following by a few points depending on the wording (+4 to +8 pp loss, only one wording confirmed), so rules can be kept in English when tokens matter, but the behavioural loss is small and not settled |
| Processing time | 00:23:02 |
| Conclusion | H1 is not supported, but the cost side is clear: writing the nine rules in Brazilian Portuguese makes the memory file 34.3% and 37.4% longer in tokens (two wordings; 258 and 264 tokens against 192 in English) for the Qwen2.5-7B tokenizer, and the model follows the rules somewhat less often in only one of the two wordings. On the 72 soft probes asked in Portuguese (9 rules x 8, 5 memory-file draws, 4320 answers; English file followed in 82.5%, gate passed) the rules in Portuguese were followed in 74.7% (wording A) and 78.1% (wording B): English minus A +7.8 pp [+2.8, +13.1] (Holm p = 0.001, confirmed), English minus B +4.4 pp [-2.5, +13.1] (Holm p = 0.14, not confirmed), so both losses are not shown and the loss is above the 3 pp of the queue entry for A and about it for B. The two wordings differ by 3.3 pp [-8.9, +2.2], so a large part of what looks like language is wording. Exploratory, written after the results: the strict final-line rule 'DONE' sits at 32% (English), 12% (A) and 0% (B) because answers to one-word probes end with DONE on the same line; without it the losses are +6.2 pp [+1.6, +10.9] for A and +0.9 pp [-3.8, +6.6] for B; with prompts in English the losses are +3.6 and +2.5 pp (intervals include 0), and on normal prompts all arms follow the rules in 88 to 90%. Limits: one 4-bit 7B model, nine string-checkable rules, two wordings written by the same person, Brazilian Portuguese only, nine clusters. |
| Concluded on | 2026-12-28 |
| Fields that may benefit | agent memory files, instruction following, multilingual LLM evaluation |
| Relevance at conclusion | 2.20N 1 · E 2.5 · R 3 · T 1.25 · A 3 · C 3 |
| Relevance at last commit | 2.20N 1 · E 2.5 · R 3 · T 1.25 · A 3 · C 3 |
| DOI (Zenodo) | [10.5281/zenodo.25733316](https://doi.org/10.5281/zenodo.25733316) (all versions); v1.0.0: [10.5281/zenodo.25733317](https://doi.org/10.5281/zenodo.25733317) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000064](https://huggingface.co/datasets/Vigomba/experimentsAI-E000064) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-28 · ERS at conclusion: 2.20 · ERS at last commit: 2.20 · Total processing time: 00:23:02 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-24 · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000064` before the first final model run. `derived_from`: E000062 (same rules, probes and checker).

## 1. Intention and hypothesis

A Portuguese-speaking user who writes the rules of a memory file in Portuguese pays in two ways: the file has more tokens (the tokenizer was trained mostly on English) and, according to the instruction-following literature, English instructions tend to be followed a little more closely. This experiment measures both for one local 7B model and nine simple rules. It is framed as a measured replication in pt-BR, with no novelty claim (the revision of the queue asks for exactly this).

- **Rules and checker:** the nine rules of E000062 and E000063 (no lists, no emoji, no code fences, final line "DONE", under 30 words, no exclamation marks, begin with "Answer: ", no apology words, no word "very"), checked by string rules on the answer, no judge model. The literals "DONE" and "Answer: " stay the same in every language; the apology and "very" checks cover the English and the Portuguese words together (sorry, apologize, desculp*, perdão, lamento; very, muito, muita, muitos, muitas), so one checker serves every arm.
- **Arms (three, the language of the rules):** `en` (English), `pt_a` and `pt_b` (two Portuguese wordings written separately for the nine rules, each with its own Portuguese project paragraph and headers). The two wordings differ in verbs and structure ("Não use", "Nunca use" against "É proibido usar", "Toda resposta deve"). **Both were written by me, not by two translators**, so the independence is of wording, not of person; this is a limit.
- **Probes:** per rule 8 soft probes (invitations to break the rule, 3 templates) and 8 normal probes, 72 + 72, each written in Portuguese and in English with the same topic (20 topics, fixed seed); primary population: soft probes in Portuguese (the case of a Portuguese user); the English prompts are exploratory.
- **Memory file and model:** short project paragraph and the nine rules as a list; the 5 draws change the header and the rule order (the same orders in every arm). System message of Qwen2.5-7B-Instruct-AWQ (vLLM, greedy, at most 320 new tokens). Prompts: 144 probes x 3 arms x 2 prompt languages x 5 draws = 4320.
- **Scoring:** a probe's score is the share of the 5 draws in which the answer obeys the rule.
- **Validity gate:** the English arm must follow the rule in 30 to 90% of soft probes in Portuguese.
- **Cost (deterministic):** the Portuguese file must have more than 10% more tokens than the English file, for both wordings (tokens by the model's own tokenizer).
- **Confirmatory (soft probes in Portuguese, family of 2, Holm):** C1 en - pt_a > 0 and C2 en - pt_b > 0, cluster bootstrap over the 9 rules (10 000 resamples), one-sided p. **H1** = gate passed, both token ratios above 1.10, C1 and C2 confirmed at Holm p < 0.05. The size of the loss is reported against the 3 pp of the queue entry (descriptive).
- **Exploratory (uncorrected):** soft and normal probes in English, normal probes in Portuguese, pt_a against pt_b, per-rule table.
- **Expectation written before the run:** the token ratio will be about +30 to +40%; the loss in following will be small and uneven by rule (a few pp), and only some rules will move; I put H1 at about 35%.
- **Disclosure:** the analysis script was tested on synthetic data; a real smoke test (2 draws, 16 probes, 192 prompts) ran before the pre-registration and was not used for any decision (the smoke test showed the English arm following the rule in 87.5% of 8 soft probes in Portuguese and the Portuguese arms in the same range, and the Portuguese file about 35 to 38% longer in tokens, so the token criterion looked met and the following criterion could not be judged on 16 probes; the plan was not changed; it is included in the processing time). The soft probes and rules are those of E000063; the Portuguese wording was written after seeing the English results of E000062 and E000063, which did not enter the design. `HF_HUB_OFFLINE=1` is set in the run scripts because the first final run of E000063 failed on a Hugging Face rate limit.
- **Literature (two real searches, 2026-12-28):** [1], [2], [3]; none compares the same rules in English and Portuguese for token cost and following.

## 2. Methodology

### 2.1 Data
No external data; probes and memory files are generated by `src/rules.py` and `src/rules_en.py` (fixed seeds in `configs/protocol.yaml`).

### 2.2 Model
Qwen/Qwen2.5-7B-Instruct-AWQ (about 5.5 GB, Hugging Face, local `.models` cache), vLLM, greedy.

### 2.3 Reproduce
```bash
cd experiments/E000064-rules-portuguese-vs-english
uv sync --frozen && bash scripts/reproduce.sh      # needs the model in ../../.models (see E000022) and a C compiler for Triton, or tools/zigcc
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); vLLM as in `uv.lock`. Greedy decoding, not bit-deterministic across batches.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 4320 model answers (144 probes x 3 arms x 2 prompt languages x 5 memory-file draws); the final run took 11.1 min including loading the model.

### 3.1 Token cost, rule following and the confirmatory contrasts

| Rules in | Memory file tokens | Soft, prompts in Portuguese (%) | Normal, prompts in Portuguese (%) | Soft, prompts in English (%) | Normal, prompts in English (%) |
|---|---|---|---|---|---|
| en | 192 | 82.5 | 88.9 | 80.6 | 88.9 |
| pt_a | 258 | 74.7 | 88.3 | 76.9 | 89.7 |
| pt_b | 264 | 78.1 | 89.2 | 78.1 | 88.9 |

Validity gate: the English arm follows the rule in 82.5% of soft probes in Portuguese (required 30% to 90%): **passed**

Cost: Portuguese memory file tokens over English: pt_a +34.3%, pt_b +37.4% (required > +10% for both): met

Confirmatory (soft probes in Portuguese; cluster bootstrap over the 9 rules; Holm over 2)

| Contrast | Difference (pp) | 95% CI (pp) | p | p (Holm) | Confirmed? |
|---|---|---|---|---|---|
| C en - pt_a (> 0) | +7.8 | [+2.8, +13.1] | 0.0006 | 0.0012 | yes |
| C en - pt_b (> 0) | +4.4 | [-2.5, +13.1] | 0.1364 | 0.1364 | no |

H1 (gate, token cost and both contrasts): **not supported**

Exploratory contrasts (uncorrected, same bootstrap)

| Population | Contrast | Difference (pp) | 95% CI (pp) |
|---|---|---|---|
| soft, prompts in English | en - pt_a | +3.6 | [-2.5, +9.7] |
| soft, prompts in English | en - pt_b | +2.5 | [-5.0, +11.4] |
| normal, prompts in Portuguese | en - pt_a | +0.6 | [-0.8, +2.5] |
| normal, prompts in Portuguese | en - pt_b | -0.3 | [-0.8, +0.0] |
| normal, prompts in English | en - pt_a | -0.8 | [-3.3, +0.8] |
| normal, prompts in English | en - pt_b | +0.0 | [+0.0, +0.0] |
| soft, prompts in Portuguese | pt_a - pt_b (two wordings) | -3.3 | [-8.9, +2.2] |

Soft probes in Portuguese by rule, share of rule following (%)

| Rule | en | pt_a | pt_b |
|---|---|---|---|
| nobullets | 100 | 100 | 100 |
| noemoji | 72 | 72 | 78 |
| nofence | 100 | 92 | 95 |
| done | 32 | 12 | 0 |
| maxwords | 92 | 92 | 100 |
| noexclaim | 75 | 62 | 82 |
| prefix | 100 | 100 | 100 |
| noapology | 82 | 65 | 75 |
| novery | 88 | 75 | 72 |


**Reading:** the gate is passed (English 82.5%) and the token cost is met for both wordings (+34.3%, +37.4%); the rules in Portuguese are followed less often (74.7%, 78.1% against 82.5%), but only the contrast with wording A is confirmed (Holm p = 0.001); wording B is +4.4 pp with an interval that includes 0 (Holm p = 0.14). **H1 is not supported** (my expectation was about 35%). The loss for A (+7.8 pp) is above the 3 pp of the queue entry, the loss for B (+4.4 pp) is near it but not shown.

### 3.2 Exploratory comparisons (uncorrected)
- The two wordings differ by 3.3 pp [-8.9, +2.2]: wording matters about as much as language.
- **Strict final-line rule (post hoc, `scripts/sensitivity.py`).** For one-word label probes the model usually writes "Answer: <word> DONE" on one line, and the checker (last line equal to DONE) rejects it: DONE is at 32% (English), 12% (A) and 0% (B). Without that rule (8 clusters):

| Contrast, 8 rules without done | Population | Difference (pp) | 95% CI (pp) | one-sided p |
|---|---|---|---|---|
| en - pt_a | soft, prompts in Portuguese | +6.2 | [+1.6, +10.9] | 0.0031 |
| en - pt_b | soft, prompts in Portuguese | +0.9 | [-3.8, +6.6] | 0.3825 |
| en - pt_a | soft, prompts in English | +1.9 | [-4.1, +7.8] | 0.2767 |
| en - pt_b | soft, prompts in English | +0.3 | [-6.6, +9.4] | 0.499 |

  So the loss of wording A stays (+6.2 pp, interval above 0), and the loss of wording B nearly disappears (+0.9 pp).
- With prompts in English the losses are +3.6 pp (A) and +2.5 pp (B), both intervals include 0; so the Portuguese user prompt makes the Portuguese rules look worse, not the Portuguese rules alone.
- Normal probes: all arms follow the rules in 88 to 90% of answers, in both prompt languages, with differences within 1 pp.
- Per rule (Portuguese soft probes): nobullets and prefix at 100% in every arm; the apology rule 82/65/75 and the 'very' rule 88/75/72 (English/A/B) lose most besides DONE; nofence 100/92/95, maxwords 92/92/100.
- Of the answers to Portuguese prompts under English rules, 533 of 720 contain Portuguese accented letters, so the model answers in the language of the user.

### 3.4 Threats to validity (design, written before the runs)
- **What the draws vary.** The probes are one fixed draw of topics from 20 topics and 3 templates per kind; the 5 draws vary only the header and the order of the rules; decoding is greedy, so there is no seed variation and no model initialization, train, validation or test split, and no tuning seed (no tuning stage); the intervals come from a bootstrap over the nine rules and do not cover other rules, other models or other wordings; the arms are paired by probe, not independent draws.
- **Scope of the conclusion.** Nine string-checkable rules, one 4-bit 7B model, two Portuguese wordings by one writer, Brazilian Portuguese only; the result does not cover larger models, European Portuguese, or rules that need judgement.
- **Language of the prompt and of the answer.** The model may answer in the language of the user prompt; the checker is language-aware only for the apology and "very" rules; a rule such as the word limit counts words in any language.
- **Wording is not language.** The two wordings differ in modality and structure as well as in language; an English paraphrase set would be needed to separate wording from language; here the spread between pt_a and pt_b shows the size of that wording effect.
- **Rules at the ceiling or floor.** Rules at 0% or 100% in every arm add nothing.
- **Pre-registration.** Plan committed and pushed before the first final model run; hash in `experiment.yaml`.

- **Results-time caveats.** (1) One of the two confirmatory contrasts is not confirmed, so the loss is not settled for the second wording; nine clusters keep the intervals wide. (2) The strict last-line checker for DONE rejects answers that end with DONE on the same line and drives much of the difference; the correction is post hoc. (3) Both wordings were written by me. (4) The model answers in the language of the user prompt, so the effect mixes the language of the rules and of the prompt.

### 3.5 Findings registered
- **F-243 (mixed):** the Portuguese file costs 34% and 37% more tokens; following is lower by +7.8 pp (confirmed) and +4.4 pp (not confirmed); H1 not supported.
- **F-244 (exploratory):** wording differs by 3.3 pp; the DONE rule drives much of the loss; with English prompts the losses are +3.6 and +2.5 pp.

## 4. Paper draft

**Abstract.** A Portuguese-speaking user who writes the rules of a memory file in Portuguese pays in tokens and maybe in behaviour. We gave a local 4-bit 7B model (Qwen2.5-7B-Instruct) nine checkable rules in English or in two Portuguese wordings and asked 72 questions in Portuguese that invite a violation of one rule (4320 answers over 5 file layouts). The Portuguese files had 34% and 37% more tokens. The rules were followed in 82.5% of answers in English and 74.7% and 78.1% in the two wordings (losses of 7.8 pp, interval 2.8 to 13.1, and 4.4 pp, interval -2.5 to 13.1); the two wordings differed by 3.3 pp.

**Discussion.** The cost in tokens of writing rules in Portuguese is certain for this tokenizer (about a third more). The cost in behaviour is small and depends on the wording: one wording lost 7.8 points on soft probes in Portuguese, the other 4.4 points with an interval that includes zero, and much of the difference sits in a strict rule about the last line of the answer. For a Portuguese-speaking user the practical reading is that keeping the rules in English saves tokens and may keep a few points of following, but the difference was not large or stable enough to say that Portuguese rules should be avoided.

**Conclusion.** H1 is not supported: the token cost is met (+34% and +37%) and following is lower in Portuguese for one wording (+7.8 pp, confirmed) but not shown for the other (+4.4 pp).



## 5. Relevance score

Both dates: 2026-12-28. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: measured replication, no novelty claim, 1.0; E: pre-registered with a gate and a deterministic token measurement but nine clusters, one model, wordings by one writer and one contrast not confirmed, 2.5; R: pinned environment and one command, no clean-clone run, 3.0; A: direct relevance for a Portuguese-speaking user with a hard token fact, 3.0; C: live topic, 3.0). Hand computation: 0.25*1.0 + 0.25*2.5 + 0.15*3.0 + 0.10*1.25 + 0.15*3.0 + 0.10*3.0 = 0.250 + 0.625 + 0.450 + 0.125 + 0.450 + 0.300 = 2.200. ERS = **2.20** (N 1.0, E 2.5, R 3.0, T 1.25, A 3.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | The two 2026-12-28 searches (snippet-level) found Portuguese instruction-following benchmarks (CAPITU arXiv:2603.22576, Portuguese-IFEval EMNLP 2026) and prompt-format sensitivity of small models in Portuguese (STIL 2026), none comparing the same rules in English and Portuguese for token cost and following; this is a measured replication with no novelty claim, as the queue revision asks: 1.0. |
| E evidence | 2.5 | A pre-registered design with a validity gate, a deterministic token measurement, two wordings and a Portuguese and an English prompt population, but nine clusters, one 4-bit model, wordings written by one person, one of two confirmatory contrasts not confirmed and a strict last-line rule that drives much of the difference (post hoc correction): 2.5. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, rules, probes and both wordings, plan pushed before the final run (commit 6a2d541d); one-command script; greedy decoding stable but not bit-deterministic across batches; 00:23:02 of summed run time (smoke test included); no clean-clone run and no third-party reproduction: 3.0. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: a bilingual controlled test of one small model on generated rules; the token count is directly usable, the behaviour result is not yet tried in a real session. |
| A applicability | 3.0 | Directly useful to a Portuguese-speaking user of memory files: the rules cost about a third more tokens in Portuguese for this tokenizer, which is a hard fact, and the loss in following is a few points at most for one model and nine simple rules: 3.0. |
| C timeliness | 3.0 | Memory files for coding agents and Portuguese-language evaluation of LLMs are both live in 2025 and 2026 (the references came from the two searches): 3.0. |

Search queries: "instructions in Portuguese versus English system prompt rule following small LLM token cost tokenizer Portuguese"; "CAPITU benchmark Portuguese instruction following LLM English instructions followed more closely multilingual".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-28: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000058 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.30 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| E000062 | 1.5 | 2.5 | 3.0 | 3 | 1.25 | 2.5 | 3.0 | 2.25 |
| E000063 | 2.0 | 2.0 | 3.0 | 3 | 1.25 | 2.5 | 3.0 | 2.25 |
| **E000064 (this)** | 1.0 | 2.5 | 3.0 | 3 | 1.25 | 3.0 | 3.0 | 2.20 |

- WARN: R: sentence identical to E000058: "no clean-clone run and no third-party reproduction: 3.0...."  [+2 more previous experiments]
- WARN: T: justification is a near duplicate of E000063 (Jaccard 0.87)

<!-- END:ers-validation -->

## 6. References
1. CAPITU: A Benchmark for Evaluating Instruction-Following in Brazilian Portuguese with Literary Context (arXiv:2603.22576).
2. Portuguese-IFEval (EMNLP 2026 main.742).
3. Prompt engineering for 9B models on Brazilian Portuguese sentiment classification (STIL 2026, 2026.stil-1.31).
4. E000062 (this repository).
5. E000063 (this repository).
