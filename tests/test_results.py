import json


def test_audit_result_json_round_trip(sample_result):
    restored = json.loads(sample_result.to_json())

    assert restored == sample_result.to_dict()
    assert restored["metadata"]["labels"]["positive"] == "approved"

    group = restored["by_group"][0]
    assert group["group_values"] == {"district": "North"}
    assert group["rates"]["selection_rate"]["value"] == 1.0
    assert group["rates"]["fpr"]["value"] is None
    assert group["rates"]["fpr"]["denominator"] == 0
    assert group["rates"]["fpr"]["undefined_reason"] == "No actual negatives."