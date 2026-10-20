# Team setup

1. Keep one private GitHub repository for code, configuration, and documentation.
2. Do not commit BIRD data, model weights, AWS keys, `.pem` files, or secrets.
3. Before the midterm, validate the shared pipeline on one machine.
4. After validation, each teammate clones the same commit on their own EC2 instance and uses their own course credits.
5. Record the Git commit, instance type, AMI, commands, seed, and output path for every experiment.
6. Push code changes through branches; store only small metrics and plots in GitHub.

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

Model owners can add `--train-databases` when they are ready for schema-grounded fine-tuning. Do not run that large download on every temporary instance unnecessarily.

