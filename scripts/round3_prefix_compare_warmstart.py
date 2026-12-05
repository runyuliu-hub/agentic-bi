"""Summarize archived direct-generation predictions and official SQLite scores."""
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
R2 = RESULTS / "round2"
R3 = RESULTS / "round3_prefix_tuning_warmstart"


def read(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def evaluate(predictions, folder):
    preds = rows(predictions)
    scores = rows(folder / "per_sample.jsonl")
    assert len(preds) == len(scores) == 500
    assert [r["sample_id"] for r in preds] == [r["sample_id"] for r in scores]
    groups = Counter()
    for r in scores:
        error = r.get("execution_error", "").lower()
        if r["res"]:
            groups["correct"] += 1
        elif r["generation_status"] == "parse_error":
            groups["extraction_error"] += 1
        elif r["gold_executed"] and r["prediction_executed"]:
            groups["result_mismatch"] += 1
        elif r["prediction_executed"]:
            groups["gold_failure"] += 1
        elif any(term in error for term in ("syntax error","incomplete input","unrecognized token")):
            groups["sqlite_syntax_error"] += 1
        else:
            groups["other_prediction_failure"] += 1
    summary = read(folder / "summary.json")
    manifest = read(folder / "manifest.json")
    elapsed = datetime.fromisoformat(summary["finished_at_utc"]) - datetime.fromisoformat(manifest["started_at_utc"])
    return {"correct":groups["correct"],"EX (%)":groups["correct"]/5,
        "execution success (%)":sum(r["prediction_executed"] for r in scores)/5,
        "mean generation latency (s)":round(mean(r["generation_latency_seconds"] for r in preds if r.get("generation_latency_seconds") is not None),4),
        "evaluation runtime (s)":round(elapsed.total_seconds(),2), **groups}


def main():
    q = R2 / "llama_3072_epoch2"
    zero = evaluate(next(RESULTS.glob("baseline_full*predictions.jsonl")),next((RESULTS/"evaluation").glob("baseline_full*")))
    a2 = evaluate(R2/"a2_minidev/predictions.jsonl",R2/"a2_minidev/evaluation")
    prefix = evaluate(R3/"minidev/predictions.jsonl",R3/"minidev/evaluation")
    for d in [zero,a2,prefix]:
        d.update({"base model":"Llama-3-8B-Instruct","SQL repair":"No","agent pipeline":"No"})
    zero.update({"epochs":0,"trainable parameters":0,"trainable (%)":0})
    n = read(R3/"smoke.json")
    for d,folder,weights,params in [(a2,q,q/"best-step-564",83886080),(prefix,R3,R3/"final_adapter",n["trainable"])]:
        train = read(folder/"train_results.json")
        state = read(folder/"trainer_state.json")
        d.update({"training samples":5985,"epochs":state["epoch"],"optimizer steps":state["global_step"],
            "learning rate":0.0001,"scheduler":"cosine","effective batch size":16,
            "trainable parameters":params,"trainable (%)":round(100*params/(n["total"]-n["trainable"]+params),5),
            "training time (s)":train["train_runtime"],"mean training loss":train["train_loss"],
            "final logged training loss":next(r["loss"] for r in reversed(state["log_history"]) if "loss" in r),
            "adapter weight bytes":(weights/"adapter_model.safetensors").stat().st_size})
    prefix["final validation loss"]=read(R3/"validation_loss.json")["eval_loss"]
    prefix["peak allocated GPU bytes"]=read(R3/"resource_usage.json")["peak_allocated_bytes"]
    columns = [zero,a2,prefix]
    keys = sorted(set().union(*columns))
    lines = ["| Metric | Historical zero-shot | Round 2 A2 | Prefix |","|---|---:|---:|---:|"]
    lines.extend("| "+" | ".join([key]+[str(d.get(key,"N/A")) for d in columns])+" |" for key in keys)
    (R3/"comparison.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
