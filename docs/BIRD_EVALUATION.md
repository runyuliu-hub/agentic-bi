# Official BIRD EX Evaluation: Original 500-Example Mini-Dev

This CPU-only SQLite pipeline evaluates saved SQL without loading models or changing raw data.
A Gold sanity check validates the evaluation pipeline; **it is not Llama model accuracy**.

## Environment and version

Run from the project root:

```bash
.venv/bin/python -m pip install -r requirements-evaluation.txt
.venv/bin/python scripts/setup_bird_evaluation.py
```

The only added dependencies are `func-timeout==4.3.5`, `psycopg2-binary==2.9.9`, and
`PyMySQL==1.1.1`, which the official EX source imports. The latter two satisfy unconditional
imports; this project does not connect to MySQL or PostgreSQL. Do not install the entire
upstream macOS/Conda environment. CUDA, PyTorch, and model weights are unnecessary.

Official repository: <https://github.com/bird-bench/mini_dev>.
Pinned commit: `abd11b6db92a1c9f809b32f7564c7c71b34d67f0`.
`scripts/bird_evaluation.lock.json` pins SHA-256 hashes for five upstream files, checked during
setup and every evaluation. Unmodified upstream files live in `data/bird/evaluator/<commit>/`.
The commands above restore these dependencies and sources after cloning the project.

The runner supports Linux and uses one isolated forked worker at a time. Defaults are
30 seconds per Prediction/Gold pair and a 256 MiB worker address-space limit; the parent
uses additional memory. Results may vary with the operating system, SQLite version, and resources.

## Gold SQL sanity check

```bash
.venv/bin/python scripts/evaluate_bird.py gold --subset smoke
.venv/bin/python scripts/evaluate_bird.py gold --subset full
```

`smoke` uses the first two Pilot examples, `pilot` uses the deterministic 50-example subset,
and `full` uses all 500 examples. Gold mode uses each unchanged `SQL` value as both Prediction
and Ground Truth. Any failed example gives exit code 1 while retaining all results and failures.

The Gold source is the `SQL` field in `data/bird/raw/mini_dev_questions.json`. Each run checks
all original fields, ordering, and `target_sql` against `prepared/mini_dev.jsonl`.
`question_id` is not a consecutive 0..499 index. `sample_id=mini_dev_<question_id>`, while
`mini_dev_index` is the zero-based position in the full prepared file, assigned during Baseline input preparation.

The ZIP's `MINIDEV/mini_dev_sqlite_gold.sql` cannot be used directly:

| Zero-based index | Observed issue |
|---|---|
| 32, 498, 499 | Incorrect tab delimiter between SQL and db_id |
| 484, 485, 486 | Gold order differs from the current examples |
| 194 | Older SQL lacks `CAST(... AS REAL)` present in the current official JSON |

The ZIP's `mini_dev_sqlite.json` also differs from the current raw JSON at index 194.
The pipeline therefore derives Gold from the matching current raw/prepared JSON files,
without changing the ZIP or any raw file. Difficulty counts are 148 simple, 250 moderate, and 102 challenging.

## Evaluate real Baseline predictions

After GPU inference, retain the matching `*_predictions.jsonl` and `*_inputs.jsonl` files.
The existing `baseline.run_baseline` already writes both files. Place them under `results/`
and replace the run names below with the actual names:

```bash
# Two-example Pilot smoke from Notebook Section 8
.venv/bin/python scripts/evaluate_bird.py baseline --subset smoke \
  --predictions results/baseline_smoke_2_predictions.jsonl

# Complete deterministic 50-example Pilot
.venv/bin/python scripts/evaluate_bird.py baseline --subset pilot \
  --predictions results/baseline_pilot_50_predictions.jsonl

# After generating predictions for dev_samples on the GPU host
.venv/bin/python scripts/evaluate_bird.py baseline --subset full \
  --predictions results/baseline_full_500_predictions.jsonl
```

The script finds the sibling `*_inputs.jsonl` automatically; `--inputs /path/to/inputs.jsonl`
can override this. Baseline writes that file before inference, so it defines the intended
sample set and denominator. A missing file causes an explicit error; the evaluator never
infers the denominator from the available prediction rows. Smoke accepts any two valid
Mini-Dev examples; Pilot and Full must cover the exact 50/500-example sets.

Conversion follows the input manifest order and checks `sample_id`, `question_id`, `db_id`,
`mini_dev_index`, and `sample_index`. Prediction rows may be shuffled; duplicate/unknown IDs
or inconsistent fields cause errors. The first two Pilot examples have full-data indices
**110 and 394**, not the first two positions in the full Gold file.

Failure handling:

- Missing predictions, absent SQL, parsing failures, context overflow, and generation errors
  remain in the denominator. `SELECT FROM` is an explicitly invalid placeholder that receives
  zero from the official evaluator. Empty SQL is unsafe as a placeholder because it can match an empty Gold result.
- An `output_limit` record with a nonempty SQL candidate is evaluated unchanged, retaining its
  truncation warning. Without a candidate, it counts as a generation failure.
- `is_mock` must be `false`; Mock records and records without that flag are rejected.
- Low Baseline EX does not cause command failure. Invalid mappings, source checksums, or integrity checks do.

No real Llama predictions were available when the initial integration was validated.
Unit-test fixtures are not model experiment results.

## Notebook workflow

Section 10 of `notebooks/agentic_bi_project.ipynb` reads saved results through
`agentic_bi.evaluation_reporting`; this module never executes SQL. Sections 10.1-10.3 show
configuration, Gold EX, and failures, including the saved independent 120-second diagnostic.
The extended diagnostic launch cell has been removed.

Section 10.4 derives the prediction/input paths from Section 8's `BASELINE_RUN_NAME` using
`baseline.output_paths`. Set `BASELINE_EVAL_SUBSET` to `smoke`, `pilot`, or `full` and set
`RUN_BASELINE_EVALUATION = True` only when ready to evaluate existing predictions. It launches
the existing CLI in a separate CPU process with a new output directory. Use `EVALUATION_PYTHON`
to select an interpreter with the evaluation dependencies; the project `.venv` is preferred.

To display an existing evaluation without running SQL, leave the switch false and set
`BASELINE_EVAL_RUN_DIR` to its directory. The reader checks the experiment type, subset,
denominator, integrity status, and prediction-file hash before displaying model accuracy.
Missing predictions display: `Baseline predictions are not available yet.`

Section 10.5 keeps an explicit experiment-to-result-directory mapping. Unrun experiments
show `Not evaluated` and no EX value. Gold sanity results are rejected as model results.
Compare runs using the same sample set and execution conditions.

On the GPU host, run Sections 1-7, prepare Section 8 inputs, load the model explicitly,
then run Section 8.6 with a fresh run name. Start with two examples, evaluate them in Section 10,
then use separate run names for Pilot and Full. Full inference uses `dev_samples` in Section 8.2;
Pilot uses `pilot_samples`. Sections 9 and 11 retain the team's existing workspace.

## Official interface and adapter boundaries

Pinned source files:

- [evaluation_ex.py](https://github.com/bird-bench/mini_dev/blob/abd11b6db92a1c9f809b32f7564c7c71b34d67f0/evaluation/evaluation_ex.py)
- [evaluation_utils.py](https://github.com/bird-bench/mini_dev/blob/abd11b6db92a1c9f809b32f7564c7c71b34d67f0/evaluation/evaluation_utils.py)
- [run_evaluation.sh](https://github.com/bird-bench/mini_dev/blob/abd11b6db92a1c9f809b32f7564c7c71b34d67f0/evaluation/run_evaluation.sh)

Official arguments are `--predicted_sql_path`, `--ground_truth_path`, `--db_root_path`,
`--num_cpus`, `--meta_time_out`, `--diff_json_path`, `--sql_dialect`, and `--output_log_path`.
The upstream shell defaults to 16 processes; this project uses one worker on the shared host.

In this table, `\t` and `\n` denote actual tab and newline characters:

| Input | Format |
|---|---|
| Prediction | JSON object in insertion order: `{"0": "SELECT ...\t----- bird -----\tdb_id", ...}` |
| Gold | One `SQL\tdb_id\n` record per line |
| Difficulty | JSONL with at least `difficulty`, in the exact selected sample order |
| Database | `<db_root>/<db_id>/<db_id>.sqlite`; upstream concatenation requires a trailing `/` on the root |

Upstream ignores prediction keys, does not validate prediction db_id, uses the Gold database,
and pairs queries positionally with `zip`. The adapter validates identities before calling
`package_sqls`, then verifies lengths and lossless parser round trips. Gold with embedded
newlines/tabs that cannot be represented losslessly is rejected, not rewritten; none of the
current 500 Gold queries has this issue.

Scoring calls official `execute_model` -> `execute_sql` -> `calculate_ex`. EX compares sets
of result-row tuples, ignoring row order and duplicate multiplicity; column order matters.
There is no custom SQL comparator. When all difficulty groups are nonempty, aggregation uses
`compute_acc_by_diff`. For a small subset with missing groups, only the official per-query
0/1 scores are aggregated; an empty group is `null` in JSON and `nan` (N/A) in the text report.

Upstream connects with writable `sqlite3.connect(path)`, permits ATTACH, suppresses exception
details, and uses a thread timeout that may not stop SQLite work. Use the project entrypoint
for model SQL. Its isolated worker applies:

- URI `mode=ro` and `query_only=ON`, without copying the approximately 1.5 GB of databases or changing permissions;
- an authorizer allowing only SELECT, READ, FUNCTION, and RECURSIVE, rejecting writes, DDL,
  ATTACH/DETACH, PRAGMA, transactions, and file/extension functions; extension loading is disabled;
- a SQLite progress handler, the official timeout, and a parent-process hard timeout;
- execution-stage/error diagnostics and a worker memory limit;
- before/after SHA-256 checks of all 11 databases, input files, and recorded execution code.

These connection, observation, and resource controls preserve the official comparison for
successfully executed pairs. Timeouts and memory exhaustion remain real failures scored as zero.
Changing a limit, such as `--timeout 60`, creates a different experiment and requires a new directory.

### Optional failure diagnostics from the CLI

The Notebook has no Gold retry cell. Baseline evaluation uses
`EVALUATION_TIMEOUT_SECONDS = 30` and remains behind its manual launch switch.
Saved reports continue to display their actual historical timeout settings.

The diagnostic CLI also defaults to 30 seconds per Prediction/Gold pair. For an explicit
longer retry, use `--timeout` (maximum 1000) and select a failed sample with `--sample-id`:

```bash
.venv/bin/python scripts/diagnose_bird_failures.py \
  --run results/evaluation/gold_full_20261021T203558416994Z \
  --sample-id mini_dev_701 --timeout 1000
```

Without `--sample-id`, the CLI retries all failures. Unknown or duplicate IDs are rejected.
Each diagnostic uses the official scorer and read-only isolation, saves a new result
directory, and leaves the original full-dataset report unchanged.

The targeted read-only analysis below collects full EXPLAIN bytecode, indexes, and scalar
probe timings for `mini_dev_701` and `mini_dev_518`. Each scalar probe has a five-second
deadline. It creates an analysis artifact, not an EX score, and never rewrites Gold SQL:

```bash
.venv/bin/python scripts/analyze_bird_timeouts.py \
  --run results/evaluation/gold_full_20261021T203558416994Z
```

## Artifacts and reproducibility

Each run creates `results/evaluation/<mode>_<subset>_<UTC timestamp>/`. An explicit
`--output results/evaluation/my_unique_run` must not already exist. Results are covered by
the existing `.gitignore`; nothing is committed or pushed automatically.

| File | Contents |
|---|---|
| `manifest.json` | Official commit/hashes, data/code/database hashes, Python/SQLite/package versions, parameters |
| `predictions.json` | Official prediction format; the manifest explicitly identifies Gold mode |
| `gold.sql` | Gold queries aligned to the selected subset |
| `difficulty.jsonl` | Matching difficulty records |
| `mapping.jsonl` | Official index, original Mini-Dev index, IDs, SQL, generation status |
| `per_sample.jsonl` | Incrementally saved scores, timings, execution stages, errors |
| `failures.jsonl` | Zero-score examples and reasons; empty when all pass |
| `evaluation.log` | Parameters, progress, final summary |
| `official_ex.txt` | Difficulty EX table from the official print function |
| `summary.json` | Overall/group EX, execution counts, failure count, integrity outcome |
| `integrity.json` | Final hashes and whether recorded files changed |

A complete run requires `summary.json` and a passing `integrity.json`. Interrupted runs retain
written records and are not overwritten or resumed automatically. Database hashing can cause
brief I/O waits at the beginning and end of evaluation.

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src/agentic_bi/evaluation.py src/agentic_bi/evaluation_reporting.py \
  scripts/evaluate_bird.py scripts/setup_bird_evaluation.py \
  scripts/diagnose_bird_failures.py tests/test_evaluation.py tests/test_evaluation_reporting.py
```

SQL tests use temporary test databases, not model predictions. Official integration tests
explicitly skip if dependencies or pinned sources are absent; install them first to exercise those checks.

## Recorded checks: 2026-10-21

EC2 IMDSv2 identified a `t3.small`: 2 vCPUs, approximately 1.9 GiB RAM, and no NVIDIA GPU.
The environment used Python 3.12.3, SQLite 3.45.1, and the pinned dependencies above.
Each evaluation records adapter source hashes in its manifest.

Full run: `results/evaluation/gold_full_20261021T203558416994Z/`.
Conditions: 30 seconds per pair, one worker, 256 MiB worker address-space limit, denominator 500.

| Group | Correct / Examples | Official EX |
|---|---:|---:|
| Simple | 148 / 148 | 100.00% |
| Moderate | 249 / 250 | 99.60% |
| Challenging | 101 / 102 | 99.01960784313727% |
| Overall | 498 / 500 | 99.60% |

Both SQL executions completed for 498 examples. Two timed out with
`OperationalError: interrupted` and `deadline_exceeded=true`, so **100% was not reached**:

| Sample ID | Mini-Dev index | Database | Difficulty |
|---|---:|---|---|
| `mini_dev_701` | 340 | codebase_community | challenging |
| `mini_dev_518` | 393 | card_games | moderate |

Both passed identity, ordering, Gold, path, and official parser round-trip checks.
All recorded hashes were unchanged; all 11 database hashes also matched
`raw/download_manifest.json`. Gold mode returned exit code 1 and saved the full report.
The diagnostic comparison below records execution stages and timings for both failures.

Smoke: `results/evaluation/gold_smoke_20261021T203545465484Z/`, 2/2 and 100%, both moderate;
empty difficulty groups correctly show N/A.

Pilot: `results/evaluation/gold_pilot_20261021T204750965211Z/`, 50/50 and 100%; Simple 14/14,
Moderate 23/23, Challenging 13/13. Actual Pilot IDs were mapped to full Gold, and inputs and
databases were unchanged. Smoke, Pilot, and Full are separate Gold checks, not model scores.

### Timeout investigation

Independent failure-only runs:

- 120 seconds: `results/evaluation/diagnostic_20261021T204253466614Z/`
- 300 seconds: `results/evaluation/diagnostic_20261021T213042874676Z/`

Both used the same official scorer, unchanged Gold SQL, one worker, the same memory limit,
and read-only databases. Database hashes remained unchanged. Each timeout covers the
entire Prediction/Gold pair; neither is a complete 500-example evaluation.

| Sample | 30-second full run | 120-second diagnostic | 300-second diagnostic |
|---|---|---|---|
| `mini_dev_701` | First execution timed out, 30.0128 s | First execution timed out, 120.2944 s | First execution timed out, 300.3381 s, EX=0 |
| `mini_dev_518` | First execution timed out, 30.0069 s | Gold execution timed out, 120.0876 s | Both executions completed, 197.2943 s, official EX=1 |

Increasing the timeout helped `mini_dev_518`, but did not complete `mini_dev_701` within
300 seconds. The full 500-example score remains 498/500 (99.60%); this retry is not a new
full-dataset score, and its results must not be merged into the historical report.

Read-only evidence: `results/evaluation/timeout_plan_analysis_20261021T213926651839Z/analysis.json`.
This records the original SQL, complete EXPLAIN bytecode, index columns, bounded scalar
probes, SQLite 3.45.1, and unchanged before/after database hashes.

The bytecode shows repeated aggregate computation inside the outer join loops:

- `mini_dev_701`: outer-loop instructions 16-33 include `InitCoroutine` at address 19,
  restarting the aggregate at address 2. That aggregate scans all 40,325 users for
  `MAX(Reputation)`. The outer posts/users join contains 90,574 rows. Existing indexes
  cover Id, not Reputation. A complete execution of this plan implies approximately
  3,652,396,550 inner users-row visits per SQL.
- `mini_dev_518`: outer-loop instructions 60-77 include `InitCoroutine` at address 68,
  restarting MaxBanned at address 2. The 2,313 matching banned/card rows therefore cause
  repeated scans of 427,907 legalities rows, plus grouping/sorting. There is no legalities
  index. The corresponding full-plan scan volume is approximately 989,748,891 inner
  row visits per SQL.

These row-visit figures are derived from bytecode control flow and measured cardinalities,
not runtime instruction counters. Scalar probes and timing are analysis evidence, not an
alternative EX metric. No rewritten Gold, new index, database statistics change, or SQLite
upgrade was used to obtain the passing retry.

The observed repeated scans explain the high execution cost in the current environment.
They do not establish a general SQL correctness defect or prove that a particular SQLite
upgrade will fix the plan. Relevant upstream references are the
[subquery coroutine discussion](https://www.sqlite.org/optoverview.html#subquery_co_routines)
and [SQLite 3.45.1 bytecode implementation](https://github.com/sqlite/sqlite/blob/version-3.45.1/src/vdbe.c).

The reporting regression tests check that a successful retry displays Passed without
inheriting the original timeout flags. The validated suite contains 51 passing tests.

### Single-sample 1000-second diagnostic

Run: `results/evaluation/diagnostic_701_1000s_20261021T215422377633Z/`.
Only `mini_dev_701` was selected with `--sample-id mini_dev_701 --timeout 1000`;
`mini_dev_518` was not executed. At that time, CLI and Notebook diagnostic defaults were
120 and 300 seconds. The Notebook retry cell has since been removed and the CLI default
is now 30 seconds; these changes do not alter the historical run.

| Pair limit | Elapsed | Prediction completed | Gold completed | Official EX | Error |
|---:|---:|---|---|---:|---|
| 1000 s | 1000.3095 s | Yes | No | 0 | `OperationalError: interrupted` during Gold execution |

The unchanged SQL completed once as Prediction, but the second execution exceeded the
remaining pair deadline. Separate per-query timings were not recorded, so an exact
first-execution duration cannot be reported. The slight wall-time overshoot includes
timeout handling and worker cleanup. Total command time, including setup and hashing,
was 1009.9452 seconds. This remains a failed official pair, not a passing sanity check.

The `t3.small` had two vCPUs and approximately 197 MiB available memory before the run.
One worker retained the 256 MiB address-space limit and read-only protections. CPU credits
were unavailable: no instance IAM role, environment/shared credentials, AWS CLI, or boto3
was available. `resource_check.json` records resource snapshots and child CPU time.
The database hash and all 53 checked historical/evaluator/core files were unchanged.
The formal full-dataset result remains 498/500 (99.60%).
