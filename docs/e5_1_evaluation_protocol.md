# E5.1 Evaluation Protocol: lmms-eval with Answer Extraction

This document describes how E5.1 (diagnostic sweep on BLINK and MMVP) is evaluated, where the
protocol deviates from stock lmms-eval, why, and what must be checked before the numbers go into
the paper.

## 1. Summary

All models are run through **lmms-eval**: its datasets, prompts, model wrapper and decoding.
Two things differ from a stock run:

1. **Answer extraction.** We score lmms-eval's saved responses with our own extractor, which reads
   the option letter from the `<CONCLUSION>` span. lmms-eval's task parsers expect a bare letter
   and fail on LLaVA-CoT-formatted answers.
2. **MMVP generation length.** `max_new_tokens` is raised from 16 to 1024 for every model, because
   16 tokens truncates reasoning responses before they reach an answer.

The model inputs are otherwise identical to a stock run. The resulting numbers should be described
as *"lmms-eval inference with answer extraction from the final-answer span"*, not as official
lmms-eval scores.

## 2. Models

| Key | Model | Checkpoint passed to lmms-eval |
|---|---|---|
| `base` | Qwen2.5-VL-7B-Instruct | `Qwen/Qwen2.5-VL-7B-Instruct` (HF Hub) |
| `sft_baseline` | SFT on LLaVA-CoT (E4.1) | LoRA merged into the base model (`merge_adapters.py`) |
| `rl_grpo` | GRPO on the GeoQA+ subset of LLaVA-CoT (E4.2, seed 42) | LoRA merged into the base model |

Both fine-tuned models were trained on LLaVA-CoT, whose target format is:

```
<SUMMARY> … </SUMMARY>
<CAPTION> … </CAPTION>
<REASONING> … </REASONING>
<CONCLUSION> … </CONCLUSION>
```

## 3. What is identical to stock lmms-eval

| Component | Setting |
|---|---|
| Harness | `python -m lmms_eval --model qwen2_5_vl --batch_size 1 --log_samples` |
| BLINK | Task group `blink`, 14 sub-tasks, `BLINK-Benchmark/BLINK`, **val** split (test answers are hidden) |
| MMVP | Task `mmvp`, `lmms-lab-eval/MMVP`, 300 questions forming 150 image pairs |
| Prompts | lmms-eval defaults, including the instruction to answer with the option letter only |
| Image preprocessing | lmms-eval's Qwen2.5-VL wrapper defaults |
| Decoding | Greedy (no sampling), single run |
| Seeds | lmms-eval defaults (random 0, numpy/torch 1234) |
| Metric definitions | Accuracy; MMVP pair accuracy (a pair counts only if both questions are correct) |

The responses we score are exactly the ones lmms-eval generated and saved in
`*_samples_<task>.jsonl`. We do not re-run inference outside the harness.

## 4. Deviation 1: answer extraction

### 4.1 Problem

The fine-tuned models ignore the "respond with the letter only" instruction and always answer in
the four-tag format. lmms-eval's BLINK and MMVP parsers then return an empty prediction even when
the conclusion is correct. Example from the SFT model's BLINK Counting samples:

| Item | Model's `<CONCLUSION>` | Target | lmms-eval parsed | lmms-eval verdict |
|---|---|---|---|---|
| val_Counting_1 | D | (D) | "" | wrong |
| val_Counting_2 | D | (D) | "" | wrong |
| val_Counting_3 | B | (B) | "" | wrong |
| val_Counting_4 | B | (B) | "" | wrong |
| val_Counting_5 | D | (A) | "" | wrong |
| val_Counting_6 | A | (A) | "" | wrong |

Five of six answers are correct, yet all six were scored wrong. Over the full benchmark, stock
lmms-eval reported 0.45% (SFT) and 1.13% (RL) on BLINK, far below chance (25–50% depending on the
sub-task). That number measures parser failure, not model ability.

The MMVP parser fails differently: it does not return an empty answer but picks up a letter-like
token from the reasoning text, apparently the first standalone "A", which is often an article
("A round flame…"). Its scores look plausible, but individual items are scored at random. In the
smoke test (RL model, first five MMVP items):

| Item | Model's `<CONCLUSION>` | Target | lmms-eval parsed | Our extraction |
|---|---|---|---|---|
| mmvp 3 | B | B | A (wrong) | B (correct) |
| mmvp 4 | B | A | A (correct) | B (wrong) |

The totals happen to agree (60% each), but the per-item verdicts differ and lmms-eval's pair
accuracy is 0% against our 50%. lmms-eval's unmodified MMVP scores are therefore also unusable
for the fine-tuned models, even where they look reasonable.

### 4.2 Extractor

Implemented in `common/scoring_logic.py:extract_choice_letter` and applied by
`common/lmms_eval_runner.py` to every saved sample.

1. If the response contains `<CONCLUSION>`, only the text inside it is searched. A missing closing
   tag is tolerated. Otherwise the whole response is searched.
2. Within that text, the first rule that matches wins:
   1. A leading option letter: `B`, `(B)`, `B.`, `(B) Closed`
   2. `answer is B` / `Answer: B`
   3. A parenthesised letter anywhere: `(B)`
   4. Any standalone capital `A`–`H`
3. If nothing matches, the prediction is empty, the item is scored as wrong and it is counted as
   *unparsed*.

The target letter is taken from lmms-eval's `target` field (`(D)` → `D`). The same extractor is
used for all three models and both benchmarks.

### 4.3 Precedent

Extracting the final answer from a reasoning trace is standard practice when evaluating
chain-of-thought models. Evaluation harnesses do it too: VLMEvalKit uses an LLM to map free-form
responses to an option, and lmms-eval can strip `<think>` blocks via `reasoning_tags`. What matters
is that the extractor is fixed in advance, identical across models, disclosed, and validated
(Section 7).

## 5. Deviation 2: MMVP generation length

lmms-eval's MMVP task sets `max_new_tokens: 16`. The fine-tuned models always begin with
`<SUMMARY> I will examine the image…`, so every response is cut off before `<CONCLUSION>`. In the
first run, 100% of MMVP responses were unparseable.

We pass `--gen_kwargs max_new_tokens=1024` (`lmms_eval.gen_kwargs` in `config.yaml`) for **all**
models, which matches BLINK's own default of 1024. The base model is still run with this limit,
so the comparison stays fair. Greedy decoding and the task's stop sequences are not changed.

**Verified in the smoke test (2026-12-09):** the applied `configs.mmvp.generation_kwargs` were
`max_new_tokens: 1024`, `temperature: 0.0`, `do_sample: false`, `until: ["\n\n"]`, so lmms-eval
merges `--gen_kwargs` into the task defaults. BLINK's settings are unchanged, since its default
is already 1024.

## 6. Metrics and statistics

| Quantity | Definition |
|---|---|
| Accuracy | Correct / total, as a percentage. Unparsed responses count as wrong. |
| 95% CI | Wilson score interval (`common/stats.py:wilson_ci`) |
| MMVP pair accuracy | Items `(0,1), (2,3), …` share an image pair; a pair is correct only if both are correct. |
| BLINK by sub-task | Accuracy per lmms-eval sub-task (`blink_counting`, `blink_jigsaw`, …) |
| Unparsed rate | Share of responses where the extractor found no letter |
| Pairwise Δ | Difference in accuracy between two models, in percentage points |
| Significance | McNemar's test with continuity correction on items answered by both models (`common/stats.py:mcnemar_test`) |

The stock lmms-eval score is kept alongside each re-scored result as `lmms_eval_official`.

## 7. Validation checklist (before reporting)

- [ ] **Agreement on the base model.** The base model should answer with bare letters, which
  lmms-eval's parser handles. Our score and `lmms_eval_official` for `base` should therefore agree
  closely. Record the difference per benchmark. A large gap means the extractor or the
  re-implemented metric differs from lmms-eval and must be investigated before using any numbers.
  *Smoke test (5 items per task):* exact agreement on BLINK (58.57 vs 58.57), MMVP accuracy
  (60.0 vs 60.0) and MMVP pair accuracy (50.0 vs 50.0). Repeat on the full run.
- [ ] **Manual audit.** Read about 50 randomly sampled responses per fine-tuned model per benchmark
  and confirm the extracted letter matches the model's intended answer. Record the error rate.
  Watch for the last-resort rule matching a word ("A dog…" → `A`).
- [ ] **Unparsed rate.** Should be low for every model. A high rate means the model's format
  isn't covered, for example conclusions that state the option's value ("3") instead of its letter.
- [ ] **MMVP generation settings** confirmed as in Section 5.
- [ ] **Sanity check against published numbers.** The base model's scores should be in the range
  reported for Qwen2.5-VL-7B on BLINK and MMVP. Differences in prompts or image resolution
  across papers make small gaps normal.

If the audit finds false matches, add a *strict* variant (letter only from inside `<CONCLUSION>`,
no fallbacks) and report strict and lenient scores side by side.

## 8. Known limitations

- **Base vs. fine-tuned is not like-for-like in reasoning.** Under the benchmark prompt the base
  model answers directly, while the fine-tuned models reason first. The base→fine-tuned difference
  therefore combines the effect of training with "direct answer vs. reasoning first".
- **Lost instruction-following is itself a finding.** Both fine-tuned models ignore an explicit
  output-format instruction. This is relevant to E5.5 (CoT quality) and should be reported, not
  hidden by the extractor.
- **Single greedy run, one RL seed.** Confidence intervals reflect item sampling only, not
  training variance.
- **BLINK val only.** Test-split answers are not public.
- **Fallback rules can over-match.** See the audit in Section 7.

## 9. Reproducing

Run each model separately; results accumulate in `outputs/e5_1/per_model/`.

```bash
bash scripts/setup_harness.sh                     # lmms-eval in its own venv (once)
python merge_adapters.py --config config.yaml     # merged SFT / RL checkpoints (once)

# Smoke test first: 5 items per task, written to outputs/*_smoke only
python E5_1_diagnostic_sweep.py --config config.yaml --smoke

python E5_1_diagnostic_sweep.py --config config.yaml --models base
python E5_1_diagnostic_sweep.py --config config.yaml --models sft_baseline
python E5_1_diagnostic_sweep.py --config config.yaml --models rl_grpo

# Re-score all saved lmms-eval outputs and rebuild the report (no inference)
python E5_1_diagnostic_sweep.py --config config.yaml --rescore-only
```

BLINK requires a Hugging Face token (`export HF_TOKEN=…`). A full BLINK + MMVP run takes about
6–7 hours per fine-tuned model on an L4, mostly because of the long reasoning responses.

| Output | Contents |
|---|---|
| `outputs/lmms_eval/<model>/` | Raw lmms-eval output: results JSON, per-sample JSONL, `lmms_eval.log` |
| `outputs/e5_1/per_model/<model>.json` | Re-scored results and per-item correctness for one model |
| `outputs/e5_1/results.json` | All models combined |
| `outputs/e5_1/report.md` | Main table, pairwise tests, BLINK by sub-task, format compliance |

## 10. Suggested wording for the paper

> We evaluate all models with lmms-eval on BLINK (val) and MMVP, using its default prompts and
> greedy decoding. The fine-tuned models answer in the LLaVA-CoT format and do not follow the
> instruction to output a single option letter, so lmms-eval's default parsers mis-score them:
> the BLINK parser finds no answer (<2% accuracy) and the MMVP parser reads stray letters from the
> reasoning text. We therefore extract the answer letter from the `<CONCLUSION>` span, falling back
> to the full response, and apply the same extractor to every model. On the base model, which
> answers with bare letters, our scores agree with lmms-eval's to within X pp. We raise MMVP's
> generation limit from 16 to 1024 tokens for all models so that reasoning responses are not
> truncated. Appendix Y reports the share of unparseable responses and lmms-eval's unmodified scores.

Fill in X once the base-model agreement check (Section 7) is done.
