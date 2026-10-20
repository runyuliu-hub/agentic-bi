# AWS + VS Code Remote-SSH

## Launch checklist

Use the AWS account containing your own course credits. Choose the course-approved region and a current AWS Deep Learning AMI with PyTorch. During environment/data work, a GPU is unnecessary; use a GPU instance only for baseline inference or training. Allocate enough EBS storage for extracted databases, model weights, and checkpoints.

Security group inbound rules should allow SSH (TCP 22) only from your current IP. Never commit the `.pem` key.

## Connect from VS Code

1. Install the **Remote - SSH** extension locally.
2. Run `chmod 400 /path/to/key.pem` on macOS/Linux.
3. Add an entry to `~/.ssh/config`:

```sshconfig
Host agentic-bi-aws
    HostName <EC2-public-DNS>
    User ubuntu
    IdentityFile /absolute/path/to/key.pem
```

The username may differ by AMI; use the username shown by AWS. In VS Code, run **Remote-SSH: Connect to Host** and select `agentic-bi-aws`.

## Bootstrap the instance

```bash
git clone git@github.com:runyuliu-hub/agentic-bi.git
cd agentic-bi
./scripts/setup_environment.sh gpu   # use `data` on a CPU-only instance
source .venv-gpu/bin/activate        # use `.venv` for data mode
python scripts/download_bird.py --mini-dev --train-metadata
python scripts/prepare_bird.py
python scripts/smoke_test.py --gpu
```

Before stopping an instance, push code and small metrics to GitHub. Do not push databases, model weights, credentials, or checkpoints. Stop the instance whenever it is idle; terminate it only after confirming that all needed results are saved.
