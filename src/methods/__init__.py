"""Registry of training methods. To add one: write src/methods/<name>.py with a Method subclass and add it here."""
from methods.baseline import Baseline
from methods.sex_head import SexHead

METHODS = {
    Baseline.name: Baseline,
    SexHead.name: SexHead,
}


def get_method(name, args=None):
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; registered: {sorted(METHODS)}")
    return METHODS[name](args)
