"""Lab 0 - what a site checks on its own machine: its data, its model server, its compute.

The same checks run twice: in your terminal (python -m lab0), then inside Flower (client_app.py).
"""
import json
import os
import platform
import re
import time
import tomllib
import urllib.request
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from lab1.model import ask_model
from lab1.prompt import QUESTIONS, build_prompt

DATA = os.environ.get("SITE_DATA", "/data")  # the site's data volume
IMAGES = os.environ.get("SITE_IMAGES")       # image track only: your camera's folder, WALT_FL/camN


def machine(site, url, model):
    return f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"


def compute(site, url, model):
    import torch
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        return f"GPU {gpu.name}, {gpu.total_memory / 2**30:.0f} Go"
    return "processeur"


def libraries(site, url, model):
    """Everything pyproject.toml lists, so that no lab stops on a missing import."""
    wanted = tomllib.loads(Path(__file__).parents[1].joinpath("pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    names = [re.match(r"[\w.-]+", line).group() for line in wanted]
    missing = [name for name in names if not installed(name)]
    if missing:
        raise RuntimeError(f"il manque {', '.join(missing)}")
    return f"{len(names)} bibliotheques presentes, flwr {version('flwr')}"


def installed(name):
    try:
        return bool(version(name))
    except PackageNotFoundError:
        return False


def data(site, url, model):
    rows = open(f"{DATA}/insilico_noisy_{'ABCDEF'[site]}_train.csv", encoding="utf-8").read().splitlines()
    return f"site {'ABCDEF'[site]}, {len(rows)} lignes"


def assistant(site, url, model):
    served = [m["id"] for m in json.load(urllib.request.urlopen(url + "/models", timeout=10))["data"]]
    if model not in served:
        raise RuntimeError(f"{model} n'est pas charge ; ce serveur propose : {', '.join(served) or 'aucun modele'}")
    start = time.perf_counter()
    answer = ask_model(url, model, build_prompt("trivial"), QUESTIONS["trivial"])
    return f"{model} repond en {time.perf_counter() - start:.0f} s : {json.loads(answer)['hello']}"


def forecaster(site, url, model):
    from lab2.timeseries.data import load_data
    from lab2.timeseries.model import TimeSeriesFM
    _, val = load_data(DATA)
    return f"Chronos-2 prevoit {len(val)} lots, erreur {TimeSeriesFM().evaluate(val)['ade']:.2f}"


def detector(site, url, model):
    from lab2.detection.data import load_data
    from lab2.detection.model import VisionLanguageFM
    _, val = load_data(IMAGES)
    return f"Florence-2 lit {len(val)} images, mAP50 {VisionLanguageFM().evaluate(val)['map50']:.2f}"


CHECKS = [machine, compute, libraries, data, assistant, forecaster] + ([detector] if IMAGES else [])


def run(site: int, url: str, model: str) -> dict:
    """Every check, one after the other; a failure is reported and the next check still runs."""
    report = {}
    for check in CHECKS:
        try:
            report[check.__name__] = check(site, url, model)
        except Exception as e:
            report[check.__name__] = f"ECHEC ({e.__class__.__name__}: {e})"
    return report


def show(report: dict):
    for name, result in report.items():
        print(f"  {name:<11} {result}")
