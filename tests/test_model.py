import json


def test_model_quality_gate():
    m = json.load(open("metrics.json"))
    assert m["r2"] > 0.85
    assert m["mae"] < 500
