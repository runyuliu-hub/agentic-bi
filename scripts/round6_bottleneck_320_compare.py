from round3_prefix_compare_warmstart import RESULTS, R2, R3, evaluate, read
from agentic_bi.finetune import file_digest

narrow = RESULTS / "round4_bottleneck_adapter"
last = RESULTS / "round5_last_layer"
out = RESULTS / "round6_bottleneck_320"
groups = [
    ("QLoRA", R2 / "a2_minidev", R2 / "llama_3072_epoch2", 83886080),
    ("Prefix", R3 / "minidev", R3, read(R3 / "smoke.json")["trainable"]),
    ("Last Layer", last / "minidev", last, read(last / "smoke.json")["trainable"]),
    ("Bottleneck 32", narrow / "minidev", narrow, read(narrow / "smoke.json")["trainable"]),
    ("Bottleneck 320", out / "minidev", out, read(out / "smoke.json")["trainable"]),
]
lines = ["| Method | Correct / 500 | EX | Best step | Trainable parameters |",
         "|---|---:|---:|---:|---:|"]
for name, folder, training, count in groups:
    assert file_digest(folder / "inputs.jsonl") == file_digest(groups[0][1] / "inputs.jsonl")
    scores = evaluate(folder / "predictions.jsonl", folder / "evaluation")
    step = read(training / "best_adapter.json")["step"]
    lines.append(f"| {name} | {scores['correct']} | {scores['EX (%)']:.1f}% | {step} | {count:,} |")
(out / "comparison.md").write_text("\n".join(lines) + "\n")
