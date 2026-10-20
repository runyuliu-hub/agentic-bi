# Team setup

1. Keep one private GitHub repository for code, configuration, and documentation.
2. Do not commit BIRD data, model weights, AWS keys, `.pem` files, or secrets.
3. Before the midterm, validate the shared pipeline on one machine.
4. After validation, each teammate clones the same commit on their own EC2 instance and uses their own course credits.
5. Record the Git commit, instance type, AMI, commands, seed, and output path for every experiment.
6. Push code changes through branches; store only small metrics and plots in GitHub.

Suggested branches: `data-pipeline`, `baseline`, `qlora`, `agent-repair`, and `report`.

