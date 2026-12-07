"""Lab 3 - the coordinator. Sends one LoRA adapter, averages what the sites send back (FedAvg), repeats.
The starting adapter is Lab 2's (lab3/use_cases.py)."""
import json
import os
from pathlib import Path

import torch
from flwr.app import ArrayRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from lab3.use_cases import USE_CASES

RESULTS = Path(os.environ.get("LAB_RESULTS", "/results"))  # the coordinator's volume

app = ServerApp()


def per_site(replies, weighted_by):
    """Keep each site's scores instead of averaging them."""
    return MetricRecord({f"{name}_site{int(r['metrics']['site'])}": value for r in replies
                         for name, value in r["metrics"].items() if name not in ("site", "num-examples")})


@app.main()
def main(grid: Grid, context: Context) -> None:
    torch.manual_seed(int(context.run_config["seed"]))
    _, Model = USE_CASES[context.run_config["use-case"]]
    adapter = Model().adapter            # a new, empty LoRA adapter

    strategy = FedAvg(min_train_nodes=1, min_evaluate_nodes=1, min_available_nodes=1, evaluate_metrics_aggr_fn=per_site)
    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(adapter),
        num_rounds=int(context.run_config["num-server-rounds"]),
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    scores = {rnd: dict(m) for rnd, m in result.evaluate_metrics_clientapp.items()}
    (RESULTS / "lab3.json").write_text(json.dumps({"run_config": dict(context.run_config), "scores": scores}, indent=1))
