"""Lab 0 - check your setup alone, with one command, from the fedsov-lab folder:

    python -m lab0 A http://127.0.0.1:11434/v1 smollm2:360m      (your site, your model server, your model)
    python -m lab0 A http://127.0.0.1:11434/v1 ministral-3:3b WALT_FL/cam1      (image track: your camera's folder too)

1. In this terminal: your data, your model server, your compute.
2. The same through Flower: a coordinator and your site are started here, asked once, then stopped.
"""
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BIN = Path(sys.executable).parent  # flwr, flower-superlink and flower-supernode of this environment
letter, url, model = sys.argv[1:4]
site = "ABCDEF".index(letter)
os.environ.setdefault("SITE_DATA", str(Path("dataset_cho", f"site_{letter}").resolve()))
if len(sys.argv) > 4:
    os.environ["SITE_IMAGES"] = str(Path(sys.argv[4]).resolve())
os.environ["PATH"] = f"{BIN}{os.pathsep}{os.environ['PATH']}"  # as if the environment were activated

from lab0.checks import run, show  # noqa: E402  (reads SITE_DATA)


def tool(name: str) -> str:
    """flwr, flower-superlink or flower-supernode of this environment (with its .exe on Windows)."""
    return shutil.which(name, path=str(BIN)) or str(BIN / name)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


print("1. Dans ce terminal", flush=True)
show(run(site, url, model))

print("2. Par Flower (un coordinateur et votre site, sur cette machine)", flush=True)
home, link, node = tempfile.mkdtemp(), free_port(), free_port()  # its own Flower settings: yours are not touched
app = Path(home, "app")  # this repository's app, with lab 0 as its ServerApp and ClientApp
for package in ("lab0", "lab1", "lab2"):
    shutil.copytree(package, app / package, ignore=shutil.ignore_patterns("__pycache__"))
project = Path("pyproject.toml").read_text(encoding="utf-8")
project = re.sub(r'(?m)^serverapp = ".*"', 'serverapp = "lab0.server_app:app"', project)
project = re.sub(r'(?m)^clientapp = ".*"', 'clientapp = "lab0.client_app:app"', project)
(app / "pyproject.toml").write_text(project, encoding="utf-8")
Path(home, "config.toml").write_text(f'[superlink.lab0]\naddress = "127.0.0.1:{link}"\ninsecure = true\n')
os.environ["FLWR_HOME"] = home
log = open(Path(home, "flower.log"), "w")
started = [
    subprocess.Popen([tool("flower-superlink"), "--insecure", "--host", "127.0.0.1", "--port", str(link),
                      "--disable-runtime-dependency-installation"],  # this environment already has everything
                     stdout=log, stderr=log),
    subprocess.Popen([tool("flower-supernode"), "--insecure", "--superlink", f"127.0.0.1:{link}", "--port", str(node),
                      "--node-config", f"partition-id={site} llm-url='{url}' llm-model='{model}'"],
                     stdout=log, stderr=log),
]
try:
    time.sleep(10)  # the site connects to the coordinator
    subprocess.run([tool("flwr"), "run", str(app), "lab0", "--stream"])
finally:
    for process in started:
        process.terminate()
        process.wait()
    print(f"Journal de Flower : {log.name}")
