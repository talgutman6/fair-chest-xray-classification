"""Registry of training methods. To add one: write src/methods/<name>.py with a Method subclass and add it here."""
from methods.baseline import Baseline

METHODS = {
    Baseline.name: Baseline,
}


def get_method(name, args=None):
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; registered: {sorted(METHODS)}")
    return METHODS[name](args)
