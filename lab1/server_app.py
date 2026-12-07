"""Lab 1 - the coordinator. Sends every site the same prompt and saves the answers.

The run setting `questions` (pyproject.toml) picks an entry of QUESTIONS (prompt.py). Scoring is separate, outside lab1/ (see the Lab 1 page).
"""
import json
import os
from pathlib import Path

from flwr.app import ConfigRecord, Context, Message, MessageType, RecordDict
from flwr.serverapp import Grid, ServerApp

from lab1.prompt import QUESTIONS, build_prompt

RESULTS = Path(os.environ.get("LAB_RESULTS", "/results"))  # the coordinator's volume

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    name = str(context.run_config["questions"])
    task = {"prompt": build_prompt(name), "questions": json.dumps(QUESTIONS[name])}
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)

    messages = [
        Message(RecordDict({"config": ConfigRecord(task)}), message_type=MessageType.QUERY, dst_node_id=node_id)
        for node_id in grid.get_node_ids()
    ]
    for reply in grid.send_and_receive(messages):
        r = reply.content["config"]
        record = {"site": r["site"], "questions": name, "answer": json.loads(r["answer"])}
        (out / f"site{r['site']}.json").write_text(json.dumps(record, indent=1))
        print(f"site {r['site']}: {record['answer']}")
