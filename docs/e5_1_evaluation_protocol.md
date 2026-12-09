# E5.1 Evaluation Protocol: lmms-eval with Answer Extraction

This document describes how E5.1 (diagnostic sweep on BLINK, MMVP and MathVerse) is evaluated, where the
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
3. **MathVerse scoring without an LLM judge.** The paper and lmms-eval's stock task extract and
   judge answers with GPT-4(o). We run MathVerse through lmms-eval as a custom task
   (`lmms_eval_tasks/mathverse_nojudge/`) that keeps the stock dataset, prompt and image handling
   but scores with deterministic rules (Section 6). No outside model is used anywhere.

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
| MathVerse | `CaraJ/MathVerse-lmmseval`, `testmini_version_split`: 5 problem versions × 788 = 3,940 items, plus Text Only (`testmini_text_only`, 788 items, no image) reported separately. Prompt `query_wo` (the stock 0-shot "format-prompt"); same `doc_to_visual` as stock |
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
(Section 8).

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

## 6. Deviation 3: MathVerse without a GPT judge

### 6.1 Problem

lmms-eval has MathVerse tasks (`mathverse_testmini_*`), but their `process_results` always calls
`MathVerseEvaluator.score_answer` with `quick_match=False`, which sends every response to an OpenAI
GPT-4o judge (two calls: extraction, then a binary equivalence check). There is no setting that
turns this off. Without an API key every judge call fails and the item is **silently scored 0**.
The MathVerse paper uses the same two-step GPT-4 extraction and judging. We do not want any outside
model in the scoring loop, so neither path is usable.

### 6.2 Custom lmms-eval task

`lmms_eval_tasks/mathverse_nojudge/` is passed to lmms-eval with `--include_path` (set in
`config.yaml` as `lmms_eval.include_path`; `lmms_eval.task_map` maps `MathVerse` to the group
`mathverse_nojudge`). It defines one task per problem version, `mathverse_nojudge_text_dominant`,
`…_text_lite`, `…_vision_intensive`, `…_vision_dominant`, `…_vision_only`, plus the group.
`mathverse_nojudge_text_only` is a sixth task, mapped to its own benchmark `MathVerse_TextOnly`
and kept outside the group (Section 6.5).

| Component | vs. stock `mathverse_testmini_*` |
|---|---|
| Dataset, splits | Identical |
| Prompt | Identical: `doc["query_wo"]` (direct-answer "format-prompt", 0-shot) |
| Image | Identical: `doc["image"]` as RGB; no image when the field is empty (Text Only) |
| Generation settings | Identical (`max_new_tokens: 1024`, greedy, `until: ["ASSISTANT:"]`) |
| `process_results` | **Replaced**: rule-based scorer below; no network calls |
| Metric | `mathverse_rule_acc`: accuracy; group score weighted by size (all versions have 788 items) |

Each sample log keeps the fields needed to re-score offline (answer, question type, parsed options,
version, subfield), so `--rescore-only` applies scorer fixes without new inference.
lmms-eval's reported score and our re-score come from the same code and must agree exactly.

### 6.3 Rule-based scorer (`common/mathverse_scoring.py`)

1. **Final-answer span:** the `<CONCLUSION>` content (or the last `\boxed{}` inside it), else the
   last `\boxed{}`, else the text after the last "answer is" / "Answer:", else the last
   non-empty line.
2. **Multiple choice** (436 of 788 items per version):
   1. an explicit letter (`D`, `(D)`, `answer is D`) wins;
   2. otherwise the span's value is matched to the option contents parsed from the prompt's
      `Choices:` block ("140°" → D);
   3. otherwise a standalone capital, but only in a trusted or short span, since geometry
      answers are full of point names ("angle C").
   Dataset quirks handled: two "Choose 2 answers" items (gold `C\nD`, scored as a letter set), and
   four items whose gold is the option content (`False`, `090^\circ T`), which we map to its
   letter.
3. **Free form** (352 items per version, 277 with a numeric answer). The two answers are equal if
   any of these holds:
   - they are identical after normalisation (drop `$`, `\left`/`\right`, `\text{}`, units,
     degree signs; lower-case);
   - their numeric values agree: LaTeX `\frac`, `\sqrt`, `\pi` and labels such as
     `Area $=9\pi\,\mathrm{cm}^2$` are evaluated, and the values must be within 0.1% relative or
     equal after rounding to the gold answer's decimal places (`11.84` ≡ `11.8`, `28.27` ≡ `9\pi`);
   - they have the same shape and the same numbers: bearings `S 23.5° W`, points `(2,-2)`;
   - their intervals agree under the same labels: `domain: [-4,0) and range: (-3,1]`;
   - their expressions or equations are equivalent in sympy, equations up to a constant factor
     (`y=0.75x-4.5` ≡ `y+3=\frac34(x-2)`).
4. Responses with no extractable answer count as wrong and as *unparsed*.

`tests/test_mathverse_scoring.py` covers these rules with real testmini answers. Every gold answer
in all five versions scores as correct against itself.

### 6.4 What this changes relative to the paper

- **Scores are not directly comparable to GPT-judged MathVerse numbers.** Rules are stricter on
  answers that are correct but phrased unusually (e.g. an equation in a different form that sympy
  cannot parse, or domain and range given in reverse order). They are never more lenient on
  numbers than the stated tolerance. Expect rule-based accuracy to be somewhat *lower* than a GPT
  judge's on free-form items. MC items should be almost unaffected.
- **CoT-E (the paper's step-level GPT score) is not computed.** We report accuracy only.
- The **same scorer is applied to all three models**, so model comparisons are unaffected by the
  choice of scorer except through phrasing differences, which the audit below measures.

### 6.5 Text Only: does the diagram help?

Text Only poses the same 788 problems as Text Dominant with the diagram removed; the text still
contains all conditions. Comparing the two, per model and paired by `problem_index`, measures how
much each model actually uses the image:

- Text Dominant ≫ Text Only: the model reads and uses the diagram.
- Text Dominant ≈ Text Only: the model solves these problems from the text and ignores the image.
- A smaller gap after fine-tuning than for `base` means the GeoQA+ training, whose questions state
  the values in text, moved the model towards text-only solving.

This measures whether the diagram is used, not shortcuts: the Text Only text contains every
condition, so solving it is legitimate (the shortcut check is Section 6.6). Text Only is a separate benchmark,
`MathVerse_TextOnly`, so the MathVerse overall stays the five versions that include a diagram.
The paper also reports Text Only separately from its overall score; stock lmms-eval's `mathverse`
group lists it as one of several tasks but defines no combined score. `report.md` shows the
comparison under "MathVerse: does the diagram help?".

### 6.6 Shortcut check (E5.4): Vision Dominant without the image

Text Only (6.5) is *not* a shortcut test: its text was written to contain every condition, so
solving it is legitimate. The shortcut test needs items that should be unsolvable without the
image. In Vision Dominant the numeric conditions (angles, lengths) appear only in the diagram, while
the question and, for multiple choice, the options stay in the text. Example with the image
withheld: "As shown in the figure, DE parallel BC, then the size of angle CED is ()", options
40° / 60° / 120° / 140°. The angles needed to solve it are gone.

`mathverse_nojudge_vision_dominant_noimg` (benchmark `MathVerse_NoImage`) is identical to
`mathverse_nojudge_vision_dominant` (same split, prompt, decoding and scorer) except that
`doc_to_visual` returns no image. Keeping it inside lmms-eval means the with/without comparison
differs only in the image. That is why MathVerse is not run through `E5_4_shortcut_audit.py`, which
uses its own inference pipeline.

**Chance floor.** A random option on multiple-choice items and 0 on free form. Computed from the
options in the Vision Dominant prompts:

| Items | n | Chance |
|---|---|---|
| All | 788 | 14.3% |
| GeoQA source | 197 | 24.9% (all 4-option multiple choice) |
| Other sources | 591 | 10.8% |

**Reading the result:**
- Without-image accuracy near chance: no shortcut; Vision Dominant measures perception plus
  reasoning.
- Clearly above chance: answers come from option priors (e.g. typical angle values) or from
  recalling the problem.
- Above chance mainly on **GeoQA** items, and more for `sft_baseline` / `rl_grpo` than for
  `base`: consistent with memorisation of GeoQA-style problems from GeoQA+ training. Check the
  overlap between those items and the training questions before drawing that conclusion.

`report.md` shows the per-model paired comparison, split into GeoQA and other sources, under
"MathVerse shortcut check (E5.4)". The sample logs store each item's `source`, so `per_source`
tables also appear for every MathVerse benchmark. The chance column uses the full-set values above,
so it is only exact for complete runs (not `--smoke` or `--limit`).

## 7. Metrics and statistics

| Quantity | Definition |
|---|---|
| Accuracy | Correct / total, as a percentage. Unparsed responses count as wrong. |
| 95% CI | Wilson score interval (`common/stats.py:wilson_ci`) |
| MMVP pair accuracy | Items `(0,1), (2,3), …` share an image pair; a pair is correct only if both are correct. |
| BLINK by sub-task | Accuracy per lmms-eval sub-task (`blink_counting`, `blink_jigsaw`, …) |
| MathVerse by version | Accuracy per problem version (Text Dominant … Vision Only); overall = all 3,940 items pooled, equal to the mean of the five versions |
| MathVerse shortcut check | Vision Dominant accuracy with vs. without the image per model, on the problems in both, overall and for GeoQA vs. other sources; McNemar on the pairs; chance floor from Section 6.6 |
| MathVerse diagram effect | Text Dominant − Text Only accuracy per model, on the problems in both; McNemar on the pairs |
| MathVerse by question type / subfield | Multiple choice vs. free form; dataset `metadata.subfield` |
| Unparsed rate | Share of responses where the extractor found no letter |
| Pairwise Δ | Difference in accuracy between two models, in percentage points |
| Significance | McNemar's test with continuity correction on items answered by both models (`common/stats.py:mcnemar_test`) |

The stock lmms-eval score is kept alongside each re-scored result as `lmms_eval_official`.

## 8. Validation checklist (before reporting)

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
- [ ] **MathVerse harness vs. re-score.** `lmms_eval_official` and our score must be identical
  (same scorer). *Offline check with lmms-eval 0.7.4 and its `dummy` model, 3 items per version:*
  33.33 vs 33.33.
- [ ] **MathVerse scorer audit.** Each run writes `outputs/e5_1/mathverse_audit_<model>.csv`
  (and `mathverse_textonly_audit_<model>.csv`, `mathverse_noimage_audit_<model>.csv`)
  (gold, extracted answer, verdict, response tail). For each fine-tuned model, hand-check about
  100 free-form rows and 50 multiple-choice rows, and record precision (rule says correct and it
  is) and recall (truly correct and rule agrees). Report the agreement in the appendix.
- [ ] **Sanity check against published numbers.** The base model's scores should be in the range
  reported for Qwen2.5-VL-7B on BLINK and MMVP. Differences in prompts or image resolution
  across papers make small gaps normal.

If the BLINK/MMVP audit finds false matches, add a *strict* variant (letter only from inside `<CONCLUSION>`,
no fallbacks) and report strict and lenient scores side by side.

## 9. Known limitations

- **Base vs. fine-tuned is not like-for-like in reasoning.** Under the benchmark prompt the base
  model answers directly, while the fine-tuned models reason first. The base→fine-tuned difference
  therefore combines the effect of training with "direct answer vs. reasoning first".
- **Lost instruction-following is itself a finding.** Both fine-tuned models ignore an explicit
  output-format instruction. This is relevant to E5.5 (CoT quality) and should be reported, not
  hidden by the extractor.
- **Single greedy run, one RL seed.** Confidence intervals reflect item sampling only, not
  training variance.
- **BLINK val only.** Test-split answers are not public.
- **Fallback rules can over-match.** See the audit in Section 8.
- **MathVerse rule scoring is conservative on free-form answers** (Section 6.4) and its absolute
  numbers are not comparable with GPT-judged results in other papers.

## 10. Reproducing

Run each model separately; results accumulate in `outputs/e5_1/per_model/`.

```bash
bash scripts/setup_harness.sh                     # lmms-eval in its own venv (once)
python merge_adapters.py --config config.yaml     # merged SFT / RL checkpoints (once)

# Smoke test first: 5 items per task, written to outputs/*_smoke only
python E5_1_diagnostic_sweep.py --config config.yaml --smoke

python E5_1_diagnostic_sweep.py --config config.yaml --models base
python E5_1_diagnostic_sweep.py --config config.yaml --models sft_baseline
python E5_1_diagnostic_sweep.py --config config.yaml --models rl_grpo

# MathVerse (3,940 items): split across Colab sessions with --subtasks; runs merge automatically
python E5_1_diagnostic_sweep.py --config config.yaml --benchmarks MathVerse --smoke
python E5_1_diagnostic_sweep.py --config config.yaml --models base --benchmarks MathVerse
python E5_1_diagnostic_sweep.py --config config.yaml --models sft_baseline --benchmarks MathVerse \
    --subtasks text_dominant text_lite
python E5_1_diagnostic_sweep.py --config config.yaml --models sft_baseline --benchmarks MathVerse \
    --subtasks vision_intensive vision_dominant vision_only
# … same two commands for rl_grpo

# Text Only (788 items, no image): one run per model
python E5_1_diagnostic_sweep.py --config config.yaml --models base --benchmarks MathVerse_TextOnly
python E5_1_diagnostic_sweep.py --config config.yaml --models sft_baseline --benchmarks MathVerse_TextOnly
python E5_1_diagnostic_sweep.py --config config.yaml --models rl_grpo --benchmarks MathVerse_TextOnly

# E5.4 shortcut check (788 items, image withheld). The paired comparison needs each model's
# Vision Dominant results too (full MathVerse run, or --subtasks vision_dominant)
python E5_1_diagnostic_sweep.py --config config.yaml --models base --benchmarks MathVerse_NoImage
python E5_1_diagnostic_sweep.py --config config.yaml --models sft_baseline --benchmarks MathVerse_NoImage
python E5_1_diagnostic_sweep.py --config config.yaml --models rl_grpo --benchmarks MathVerse_NoImage

# Re-score all saved lmms-eval outputs and rebuild the report (no inference)
python E5_1_diagnostic_sweep.py --config config.yaml --rescore-only
```

BLINK requires a Hugging Face token (`export HF_TOKEN=…`). A full BLINK + MMVP run takes about
6–7 hours per fine-tuned model on an L4, mostly because of the long reasoning responses. A full
MathVerse run should take roughly 10–12 hours per fine-tuned model (estimated from the BLINK + MMVP
rate), hence the `--subtasks` split.

| Output | Contents |
|---|---|
| `outputs/lmms_eval/<model>/` | Raw lmms-eval output: results JSON, per-sample JSONL, `lmms_eval.log` |
| `outputs/e5_1/per_model/<model>.json` | Re-scored results and per-item correctness for one model |
| `outputs/e5_1/results.json` | All models combined |
| `outputs/e5_1/report.md` | Main table, pairwise tests, per-sub-task / question-type / subfield tables, format compliance |
| `outputs/e5_1/mathverse_audit_<model>.csv`, `mathverse_textonly_audit_<model>.csv`, `mathverse_noimage_audit_<model>.csv` | Per-item MathVerse gold, extraction and verdict, for the manual audit |

## 11. Suggested wording for the paper

> We evaluate all models with lmms-eval on BLINK (val) and MMVP, using its default prompts and
> greedy decoding. The fine-tuned models answer in the LLaVA-CoT format and do not follow the
> instruction to output a single option letter, so lmms-eval's default parsers mis-score them:
> the BLINK parser finds no answer (<2% accuracy) and the MMVP parser reads stray letters from the
> reasoning text. We therefore extract the answer letter from the `<CONCLUSION>` span, falling back
> to the full response, and apply the same extractor to every model. On the base model, which
> answers with bare letters, our scores agree with lmms-eval's to within X pp. We raise MMVP's
> generation limit from 16 to 1024 tokens for all models so that reasoning responses are not
> truncated. Appendix Y reports the share of unparseable responses and lmms-eval's unmodified scores.

For MathVerse:

> We evaluate MathVerse testmini (five problem versions, 3,940 items) through lmms-eval with the
> stock prompts and images. Instead of the GPT-4 answer extraction and judging used by the original
> benchmark, we score responses with deterministic rules: the final answer is taken from the
> `<CONCLUSION>` span or the last `\boxed{}`, options are matched by letter or by content, and
> free-form answers are compared numerically (0.1% tolerance or the gold answer's rounding), by
> structure, or by symbolic equivalence. A manual audit of N responses found the rules agree with
> human judgement on Z%. Because rules are stricter than an LLM judge on unusual phrasings, our
> absolute MathVerse numbers are not directly comparable with GPT-judged results, but all models
> are scored identically. We do not compute the CoT-E step score. To test whether models use the
> diagram at all, we also evaluate the Text Only version (the same problems without the diagram)
> and compare it with Text Dominant, paired by problem. As a shortcut check, we evaluate Vision
> Dominant with the image withheld, where the numeric conditions exist only in the diagram:
> accuracy above the chance floor of 14.3% indicates answers drawn from option priors or recall
> rather than from the image.

Fill in X once the base-model agreement check (Section 8) is done, and N and Z after the MathVerse
audit.
