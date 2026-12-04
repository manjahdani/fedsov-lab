import json
import os

from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp

from lab1.model import ask_model

DATA = os.environ.get("SITE_DATA", "/data")  # the site's data volume

app = ClientApp()


@app.query()
def query(msg: Message, context: Context):
    site = int(context.node_config["partition-id"])
    task = msg.content["config"]
    head = "\n".join(open(f"{DATA}/insilico_noisy_{'ABCDEF'[site]}_train.csv").read().splitlines()[:30])
    prompt = str(task["prompt"]).replace("{site_file}", head)
    answers = ask_model(str(context.node_config["llm-url"]), str(context.node_config["llm-model"]),
                        prompt, json.loads(task["questions"]))
    
    reply = ConfigRecord({"site": site, "answer": answers})
    return Message(RecordDict({"config": reply}), reply_to=msg)