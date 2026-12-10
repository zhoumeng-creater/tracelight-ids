import itertools
import json

import numpy as np
import pandas as pd
import pytest

from workflows.scan_teacher_audit.metrics import _normal_risk, strict_normal_line, summarize


def test_strict_budget_keeps_entire_tie_silent():
    line = strict_normal_line([0.0] * 246 + [0.6, 0.8, 0.8, 0.9, np.nan])
    assert line["scored_normal"] == 250
    assert (line["allowed_fp"], line["threshold"], line["calibration_fp"], line["tied_at_line"]) == (
        2,
        0.8,
        1,
        2,
    )
    assert strict_normal_line([])["threshold"] is None


def test_unknown_bounds_match_all_admissible_truth_and_alarm_assignments():
    labels = np.array(["normal", "normal", "unknown", "unknown", "unknown", "other_attack"])
    preds = np.array([1, -1, 1, 0, -1, 1])
    risk = _normal_risk(labels, np.ones(len(labels)), preds, True)
    rates = []
    for normal in itertools.product([False, True], repeat=3):
        den = np.array([True, True, *normal, False])
        for alarms in itertools.product([0, 1], repeat=2):
            decision = preds.copy()
            decision[decision < 0] = alarms
            rates.append(sum(decision[den]) / sum(den))
    assert risk["fpr_lower"] == min(rates)
    assert risk["fpr_upper"] == max(rates)
    assert _normal_risk(labels, np.ones(len(labels)), preds, False)["one_percent_status"] == "undetermined"


def test_flow_coverage_equal_event_oracle_and_support_are_json_ready():
    rows = []

    def add(capture, role, label, x, t, s, *, event=None, valid=True, service="web"):
        rows.append(
            dict(
                row_id=str(len(rows)),
                capture=capture,
                role=role,
                label=label,
                feature=x,
                teacher=t,
                student17=s,
                event_id=event,
                publication_valid=valid,
                service=service,
            )
        )

    for _ in range(125):
        add("early", "calibration", "normal", 0, 0.5, 0.5)
    for i in range(100):
        add("dev", "development", "normal", int(i < 2), 0.1, 0.1)
    add("dev", "development", "tcp_scan", 1, 0.9, 0.9, event="e1")
    add("dev", "development", "tcp_scan", 1, 0.9, 0.5, event="e1")
    add("dev", "development", "tcp_scan", 2, 0.5, 0.9, event="e2")
    add("dev", "development", "tcp_scan", None, np.nan, np.nan, event="e2", valid=False)
    add("dev", "development", "unknown", 0, 0.8, np.nan, service=None)
    for label, t in [("normal", 0.2), ("normal", 0.4), ("tcp_scan", 0.8), ("tcp_scan", 0.8)]:
        add("train", "fit", label, 0, t, 0.5)
    result = summarize(
        pd.DataFrame(rows),
        ["feature"],
        score_columns={"teacher": "teacher", "student17": "student17"},
        complete_captures={"dev"},
        expected_events={"dev": ["e1", "e2"]},
        expected_services={"dev": ["absent"]},
    )
    json.dumps(result, allow_nan=False)
    d = result["captures"]["dev"]
    assert d["feature_oracle"]["known_event_fractional_oracle_upper"] == pytest.approx(0.75)
    assert d["feature_oracle"]["last_class_fraction"] == 0.5
    assert d["feature_oracle"]["unresolved_population"]
    assert d["events"][0]["teacher_vs_students"]["student17"]["all_known_scan"]["teacher_only"] == 1
    e2 = d["events"][1]
    assert e2["extraction_coverage"] == 0.5
    assert e2["teacher_vs_students"]["student17"]["all_known_scan"]["neither"] == 1
    assert d["normal_risk_by_service"]["absent"]["student17"]["one_percent_status"] == "undetermined"
    support = result["support_by_frozen_student"]["student17"]
    assert (support["matched_hard_scan_normal_pairs"], support["teacher_higher"]) == (2, 2)
    assert support["teacher_orders_scan_higher_student_does_not"] == 2
    assert support["different_score_unordered_pairs"] == 1
    assert not result["strong_no_teacher_A_evaluated"]


def test_no_input_normals_never_enlarge_primary_budget():
    cases = [("early", "calibration", "normal", True, 0.1)] * 125
    cases += [("run", "development", "normal", True, 0.9)] * 2
    cases += [("run", "development", "normal", True, 0.1)] * 98
    cases += [("run", "development", "normal", False, np.nan)] * 100
    cases += [("run", "development", "tcp_scan", True, 0.9)]
    df = pd.DataFrame(cases, columns=["capture", "role", "label", "publication_valid", "teacher"])
    df["student17"] = df.teacher
    df["row_id"] = range(len(df))
    df["event_id"] = np.where(df.label == "tcp_scan", "only", "")
    df["service"] = "icmp"
    df["x"] = 1
    result = summarize(
        df, ["x"], score_columns={"teacher": "teacher", "student17": "student17"}, complete_captures={"run"}
    )["captures"]["run"]
    primary = result["normal_risk"]["teacher"]
    end = result["end_to_end_normal_risk"]["teacher"]
    assert (primary["known_normal"], primary["confirmed_fp"], primary["one_percent_status"]) == (
        100,
        2,
        "exceeds",
    )
    assert (end["known_normal"], end["confirmed_fp"], end["one_percent_status"]) == (200, 2, "within")
    assert result["normal_risk_by_service"]["icmp"]["teacher"]["known_normal"] == 100
    assert result["end_to_end_normal_risk_by_service"]["icmp"]["teacher"]["known_normal"] == 200
    assert result["feature_oracle"]["known_normal_integer_fp_budget"] == 1
    assert result["feature_oracle"]["known_event_fractional_oracle_upper"] == pytest.approx(0.01)
