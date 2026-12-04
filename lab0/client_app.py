"""Lab 0 - the site. Runs the checks (checks.py) on its machine and sends the report back."""
from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp

from lab0.checks import run

app = ClientApp()


@app.query()
def query(msg: Message, context: Context):
    site = int(context.node_config["partition-id"])
    report = run(site, str(context.node_config["llm-url"]), str(context.node_config["llm-model"]))
    return Message(RecordDict({"config": ConfigRecord({"site": site, **report})}), reply_to=msg)
