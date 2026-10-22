# Agentic BI

Shared, reproducible environment and BIRD dataset pipeline for the 11-785 project.

## Cost-conscious workflow

Environment setup and data validation run locally and do **not** require AWS or a GPU. The repository stores code and manifests only; BIRD data, database files, credentials, model weights, and outputs are ignored by Git.

```bash
./scripts/setup_environment.sh data
source .venv/bin/activate
python scripts/download_bird.py --mini-dev
python scripts/download_bird.py --train-metadata
python scripts/prepare_bird.py
python scripts/smoke_test.py
```

## Shared project notebook

Open `notebooks/agentic_bi_project.ipynb` in the VS Code Remote-SSH window and choose
`.venv/bin/python` as the kernel. Run the notebook top-to-bottom to rebuild and validate the
BIRD inputs, inspect dataset quality and schema coverage, and expose these handoff variables:

```python
train_samples      # 6,601 training metadata records
dev_samples        # 500 Mini-Dev records with SQLite paths and schemas
database_schemas   # profiles for the 11 Mini-Dev databases
```

Section 8 implements the zero-shot Llama Baseline workflow; Section 10 displays saved
official BIRD evaluation results and evaluates existing predictions when explicitly enabled.
GPU inference and Baseline evaluation default to disabled. Use the `.venv-gpu` kernel on
a prepared GPU host for inference. Sections 9 and 11 remain reserved for the team's
proposed model and results.
Generated data and figures remain ignored by Git.

The official EX pipeline is integrated with read-only SQLite protection. The saved full
Gold sanity check scored **498/500 (99.60%)** with a 30-second limit per Prediction/Gold pair;
two pairs timed out. This checks the pipeline and is not Llama accuracy. See
[`docs/BIRD_EVALUATION.md`](docs/BIRD_EVALUATION.md) for evaluator setup, commands, and logs.
Saved reports and datasets must be copied or recreated on a new host because Git excludes them.

The Mini-Dev download contains the original 500 examples across 11 SQLite databases.
The training metadata command adds 6,601 filtered examples (about 3 MB). The much larger
training database archive is deliberately not downloaded automatically; the model pipeline
will need it when schema-grounded fine-tuning begins.

On a machine with sufficient storage, prepare the full schema-grounded training set with:

```bash
python scripts/download_bird.py --train-databases
python scripts/prepare_bird.py
```

## Expected prepared files

```text
data/bird/prepared/
├── mini_dev.jsonl       # 500 evaluation examples with database paths
├── pilot_50.jsonl       # deterministic development subset
├── train_metadata.jsonl # 6,601 filtered training examples (when downloaded)
├── database_schemas.json # reusable Mini-Dev schema and database profiles
└── manifest.json        # counts, hashes, database inventory
```

## AWS / VS Code later

Clone this same private repository on each teammate's EC2 instance, run the setup script, and download data there. Do not copy `.pem` files into the repository. Install GPU dependencies only on an actual GPU machine:

```bash
./scripts/setup_environment.sh gpu
source .venv-gpu/bin/activate
python scripts/smoke_test.py --gpu
```

The GPU setup preserves a working PyTorch/CUDA installation supplied by an AWS Deep Learning AMI. If PyTorch is absent, install the wheel matching the instance's CUDA version first, then rerun the script.

See [`docs/AWS_VSCODE.md`](docs/AWS_VSCODE.md) for the EC2 and VS Code Remote-SSH handoff.
Team onboarding and branch conventions are in [`docs/TEAM_SETUP.md`](docs/TEAM_SETUP.md).

## Data sources

- BIRD Mini-Dev: <https://huggingface.co/datasets/birdsql/bird_mini_dev>
- BIRD filtered training set: <https://huggingface.co/datasets/birdsql/bird23-train-filtered>
- Official Mini-Dev repository: <https://github.com/bird-bench/mini_dev>

Dataset license: CC BY-SA 4.0. Follow the upstream dataset terms and keep the repository private.

