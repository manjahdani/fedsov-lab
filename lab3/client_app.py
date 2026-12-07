"""Lab 3 - the site. Trains the shared LoRA adapter on its own data; only the adapter goes back.
Model and data are Lab 2's (lab3/use_cases.py)."""
import os

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from lab3.use_cases import USE_CASES

DATA = os.environ.get("SITE_DATA", "/data")  # the site's data volume

app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    load_data, Model = USE_CASES[context.run_config["use-case"]]
    train, _ = load_data(DATA)
    model = Model()
    model.set_adapter(msg.content["arrays"].to_torch_state_dict())
    model.fine_tune(train, steps=int(context.run_config["local-steps"]), seed=int(context.run_config["seed"]))
    content = RecordDict({"arrays": ArrayRecord(model.adapter), "metrics": MetricRecord({"num-examples": len(train)})})
    return Message(content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    load_data, Model = USE_CASES[context.run_config["use-case"]]
    _, val = load_data(DATA)
    model = Model()
    model.set_adapter(msg.content["arrays"].to_torch_state_dict())
    metrics = {"site": int(context.node_config["partition-id"]), **model.evaluate(val), "num-examples": len(val)}
    return Message(RecordDict({"metrics": MetricRecord(metrics)}), reply_to=msg)
