# Final experiment workflow

The final Mini-Dev configurations share 500 question IDs across 11 SQLite databases. The official scoring code is pinned at `abd11b6db92a1c9f809b32f7564c7c71b34d67f0`. EX counts predictions with the same execution result as the reference SQL. The original reference self-check was 498/500 under the evaluator's 30-second budget. All reported EX scores retain the 500-question denominator.

## What the final system does

1. Schema V2 renders DDL, declared keys, and optional catalog descriptions into the prompt. The prompt budget determines which schema representation is used.
2. The greedy model produces one SQL query. Round 2 A2 used `best-step-564`; the final comparison uses the completed GRPO adapter.
3. A4 reuses the greedy query and samples three alternative candidates. When the greedy query receives an eligible SQLite error, the repair acts as a fallback for that candidate. The two integrated configurations use original one-pass repair or a two-stage diagnostic draft followed by SQL.
4. The selector groups distinct SQL candidates by complete read-only execution result. It retains an executable initial candidate unless a distinct, stronger, non-empty consensus supports switching. Reference SQL is used by the final evaluator after selection.

Both integrated runs used the same greedy predictions and the same three sampled candidates per question. Relative to GRPO greedy, original A4 gained 8 correct questions and lost 3. Replacing one-pass repair with two-stage repair gained 2 and lost 1 relative to original A4. This measures changes on one frozen development set.

## Set up the benchmark

From the repository root on Linux, use Python 3.10–3.12 for the documented setup and official evaluator:

```bash
./scripts/setup_environment.sh data
.venv/bin/python -m pip install -r requirements-evaluation.txt
.venv/bin/python scripts/download_bird.py --mini-dev
.venv/bin/python scripts/prepare_bird.py
.venv/bin/python scripts/setup_bird_evaluation.py
```

For GPU runs, prepare CUDA and use `./scripts/setup_environment.sh gpu`. Retain the CPU environment alongside it for SQLite subprocesses. Download the pinned `meta-llama/Meta-Llama-3-8B-Instruct` revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` into the Hugging Face cache in advance using an account with model access. The experiment launchers load local model files.

## Reproduce the final inference comparison from the archived GRPO run

Obtain the team archive `Agentic_BI_Final_Integration_2026-12-04.tar.gz` from the project owner separately. Unpack it into a workspace with sufficient storage. Use the archived integration directory, which contains `adapter/` and `grpo_reference/`, and the archived frozen Mini-Dev inputs from the sibling GRPO directory. Run the published entrypoint from this repository with a fresh copy of those two subdirectories, so existing results are available for comparison.

```bash
# Replace this with the absolute path of the directory you unpacked.
BACKUP=/absolute/path/to/unpacked-backup
ARCHIVED="$BACKUP/agentic-bi-integrated.OsORI2"
INPUTS="$BACKUP/agentic-bi-grpo.TGAUPh/resume_3600/mini_dev/inputs.jsonl"
RUN="$PWD/results/final-integration-reproduction"

mkdir "$RUN"
cp -R "$ARCHIVED/adapter" "$ARCHIVED/grpo_reference" "$RUN/"
export PYTHONPATH="$PWD/src"

.venv-gpu/bin/python scripts/run_integrated.py check --run-dir "$RUN" --inputs "$INPUTS"
.venv-gpu/bin/python -u scripts/run_integrated.py full --run-dir "$RUN" --inputs "$INPUTS"
for variant in a4 a4_cot; do
  .venv/bin/python scripts/evaluate_bird.py baseline --subset full \
    --inputs "$INPUTS" --predictions "$RUN/full/$variant.jsonl" \
    --output "$RUN/full/evaluation_$variant" || exit
done
```

The check verifies the frozen prompts, GRPO predictions and adapter digests without loading a GPU model. The experiment writes per-question records and two prediction files, then the official evaluator writes one `summary.json` per configuration. The checked-in launcher adds CLI paths around the archived implementation.

## Round 2 training and standalone inference

1. Retrieve training metadata and databases with `scripts/download_bird.py --train-metadata` and `scripts/download_bird.py --train-databases`, then use `scripts/prepare_bird.py`. The training archive is large.
2. Use `scripts/round2_preflight.py --output results/round2/preflight --max-length 3072` for the data audit. The run used 5,985 training examples from 62 databases and 616 validation examples from seven disjoint databases.
3. Train on the GPU with `scripts/round2_train.py --output results/round2/llama_3072_epoch2 --max-length 3072 --epochs 2 --complete-epochs --hours 14`. The published checkpoint was chosen on the fixed 100-item validation probe. Steps 564, 658 and 750 each achieved 73/100, so step 564 was retained.
4. Use `scripts/round2_minidev.py prepare` and `generate` for A2, `scripts/repair_bird.py` for A3, and `scripts/round2_agent_full.py` for A4. Run each with `--help` for paths and options. A4 checks the A2 and A3 evaluation integrity manifests, so score both on the current host before launching A4.

See [the learning curves](final-results/round2-learning-curves.png) for QLoRA loss and checkpoint selection. Those validation scores come from held-out training databases. The results table reports Mini-Dev EX.

## GRPO provenance

The GRPO run initialized from Round 2 `best-step-564`, sampled four SQL candidates per training prompt, and updated only the LoRA weights when candidates had different execution rewards. The run resumed from `adapter-3600` and covered all 5,985 training prompts. The final integration archive preserves the final and intermediate adapters, run manifests, group logs, and greedy evaluations. The repository includes the [original GRPO training code](../scripts/round7_grpo.py), the [archived resume launcher](../scripts/round7_grpo_resume.sh), and the [smoke-test summary](final-results/grpo-smoke-training.json). The [final inference entry point](../scripts/run_integrated.py) evaluates the integrated variants.

## Additional team comparisons

The QLoRA repair study reused A2 and the same 57 failed queries. The confidence of the comparisons rests on that fixed trigger set and the same Mini-Dev scorer. The no-example baseline produced the same predictions and outcomes as A3.

| QLoRA repair variant | Correct / 500 | EX |
| --- | ---: | ---: |
| [No examples (A3)](final-results/sharon-icl-no-examples.json) | 242 | 48.4% |
| [Fixed two examples](final-results/sharon-icl-fixed-two.json) | 243 | 48.6% |
| [Error-matched two examples](final-results/sharon-icl-matched-two.json) | 243 | 48.6% |
| [Two-stage repair](final-results/sharon-cot.json) | 245 | 49.0% |
| [Two-stage repair with two examples](final-results/sharon-cot-few-shot.json) | 244 | 48.8% |

The original paired comparisons record which question IDs changed for [one-pass prompting](final-results/sharon-icl-paired.json) and [two-stage repair](final-results/sharon-cot-paired.json). The EC2 recovery located the evaluation outputs and prompt manifests. The standalone repair-study scripts could not be located. The final inference entry point contains the two-stage repair implementation used in the integrated run.

The alternative fine-tuning study reported 26.0% EX for prefix tuning, 43.2% for the width-32 bottleneck, 45.8% for the width-320 bottleneck, and 17.4% for last-layer fine-tuning. These are single-generation scores from the contributor report. The recovered source includes [prefix tuning](../scripts/round3_prefix_train.py), the [width-32 bottleneck](../scripts/round4_adapter_train.py), [last-layer fine-tuning](../scripts/round5_last_layer_train.py), and the [width-320 bottleneck](../scripts/round6_bottleneck_320_train.py), with their model, launch, and evaluation scripts alongside them. The original run logs were on temporary storage and were unavailable for independent re-scoring.

## Committed evidence

The [result summaries](final-results/) are the compact original evaluation summaries for the named runs. Individual gold or predicted SQL rows, model weights, credentials, and training databases are kept outside the repository. See [official evaluation setup](BIRD_EVALUATION.md) for evaluator input and data layout.
