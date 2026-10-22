# Team setup

1. Keep one private GitHub repository for code, configuration, and documentation.
2. Do not commit BIRD data, model weights, AWS keys, `.pem` files, or secrets.
3. Validate the shared data pipeline before starting model experiments.
4. Each teammate clones the same commit on their own EC2 instance and uses their own course credits.
5. Record the Git commit, instance type, AMI, commands, seed, and output path for every experiment.
6. Share code changes through branches. Experiment outputs under `results/` are ignored by Git;
   back them up separately and agree explicitly on any small metrics or plots to track.

Suggested branches: `data-pipeline`, `baseline`, `qlora`, `agent-repair`, and `report`.

## First commands for every teammate

```bash
git clone git@github.com:runyuliu-hub/agentic-bi.git
cd agentic-bi
git checkout -b <your-branch>
./scripts/setup_environment.sh data
source .venv/bin/activate
python scripts/download_bird.py --mini-dev --train-metadata
python scripts/prepare_bird.py
python scripts/smoke_test.py
```

Use [AWS + VS Code Remote-SSH](AWS_VSCODE.md) for connection and GPU environment setup.
Model owners can add `--train-databases` when ready for schema-grounded fine-tuning;
avoid repeating that large download on temporary instances unnecessarily.

## Evaluation handoff

Follow [BIRD evaluation](BIRD_EVALUATION.md) to install the lightweight evaluation dependencies
and fetch the pinned official evaluator. The Notebook's Section 10 reads saved reports by
default; copy the referenced result directories to a new host before displaying them.

For Baseline evaluation, retain the matching `*_inputs.jsonl` and `*_predictions.jsonl`
from Section 8. Use separate run names for Smoke, Pilot, and Full experiments, and retain
each evaluation directory without overwriting earlier results.
