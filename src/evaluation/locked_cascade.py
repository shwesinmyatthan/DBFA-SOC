"""Frozen summary loader for the locked joint cascade. Not a full bundle evaluator."""
import json


def load_summary(path):
    return json.load(open(path, encoding="utf-8"))
