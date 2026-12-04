"""Lab 0 - the coordinator. Asks every connected site for its report and prints one block per site."""
from flwr.app import Context, Message, MessageType, RecordDict
from flwr.serverapp import Grid, ServerApp

from lab0.checks import show

TIMEOUT = 600  # seconds to wait for the sites' reports (the first run downloads the models)

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    nodes = list(grid.get_node_ids())
    messages = [Message(RecordDict(), message_type=MessageType.QUERY, dst_node_id=node_id) for node_id in nodes]
    replies = list(grid.send_and_receive(messages, timeout=TIMEOUT))
    for reply in replies:
        if reply.has_content():
            report = dict(reply.content["config"])
            print(f"site {'ABCDEF'[report.pop('site')]}")
            show(report)
        else:  # the site's ClientApp crashed before it could report
            print(f"node {reply.metadata.src_node_id}\n  ECHEC ({reply.error.reason})")
    ok = sum(reply.has_content() for reply in replies)
    print(f"{ok} site(s) sur {len(nodes)} ont repondu")
