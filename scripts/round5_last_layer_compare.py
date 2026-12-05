from round3_prefix_compare_warmstart import RESULTS, R2, R3, evaluate, read
from agentic_bi.finetune import file_digest

bottle = RESULTS / "round4_bottleneck_adapter"
out = RESULTS / "round5_last_layer"
groups = [
    ("QLoRA", R2 / "a2_minidev", R2 / "llama_3072_epoch2", 83886080),
    ("Prefix", R3 / "minidev", R3, read(R3 / "smoke.json")["trainable"]),
    ("Bottleneck", bottle / "minidev", bottle, read(bottle / "smoke.json")["trainable"]),
    ("Last decoder layer", out / "minidev", out, read(out / "smoke.json")["trainable"]),
]
lines = ["| Method | Correct / 500 | EX | Best step | Trainable parameters |",
         "|---|---:|---:|---:|---:|"]
for name, folder, training, count in groups:
    assert file_digest(folder / "inputs.jsonl") == file_digest(groups[0][1] / "inputs.jsonl")
    scores = evaluate(folder / "predictions.jsonl", folder / "evaluation")
    step = read(training / "best_adapter.json")["step"]
    lines.append(f"| {name} | {scores['correct']} | {scores['EX (%)']:.1f}% | {step} | {count:,} |")
(out / "comparison.md").write_text("\n".join(lines) + "\n")
