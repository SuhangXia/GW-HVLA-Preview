"""Multi-task dispatch by the public task configuration. Never uses scene identifiers."""

import importlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from .geo import T

ROOT = Path(__file__).absolute().parent
NAMES = ("family_grip", "family_stack", "family_tool", "family_diverse")


@lru_cache(None)
def family(t):
    if t in T:
        return None
    for name in NAMES:
        if not (ROOT / (name + ".py")).is_file():
            continue
        mod = importlib.import_module("." + name, __package__)
        if t in mod.TASKS:
            return mod
    return None


def names():
    import json

    return json.loads((ROOT / "all50.json").read_text())
