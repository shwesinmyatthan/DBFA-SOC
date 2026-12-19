"""Locked joint cascade evaluator skeleton for frozen holdout bundles."""
import json


def load_summary(path):
    return json.load(open(path, encoding="utf-8"))
