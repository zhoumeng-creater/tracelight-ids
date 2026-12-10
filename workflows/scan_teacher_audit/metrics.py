"""Offline audit of frozen scores. Each input row represents one original flow."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd


LABELS = {"normal", "tcp_scan", "other_attack", "unknown"}
DEFAULT_MODELS = ("teacher", "student17", "student29", "student43")


def _ratio(num, den):
    return float(num) / int(den) if den else None


def _scores(series):
    return pd.to_numeric(series, errors="raise").to_numpy(dtype=float, na_value=np.nan)


def strict_normal_line(scores, *, per_thousand=8):
    """Choose the largest attainable alarm set within floor(N * rate), using strict >."""
    if not isinstance(per_thousand, int) or not 0 <= per_thousand < 1000:
        raise ValueError("per_thousand must be an integer in [0, 1000)")
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    finite = scores[np.isfinite(scores)]
    n = len(finite)
    budget = n * per_thousand // 1000
    if not n:
        return dict(
            threshold=None, scored_normal=0, allowed_fp=0, calibration_fp=None, tied_at_line=0, comparison=">"
        )
    rank = n - budget - 1
    threshold = float(np.partition(finite, rank)[rank])
    return dict(
        threshold=threshold,
        scored_normal=n,
        allowed_fp=budget,
        calibration_fp=int(np.count_nonzero(finite > threshold)),
        tied_at_line=int(np.count_nonzero(finite == threshold)),
        comparison=">",
    )


def _decisions(score, valid, threshold):
    # -1 = unresolved. A flow explicitly rejected by the extractor cannot trigger this detector.
    pred = np.full(len(score), -1, dtype=np.int8)
    pred[valid == 0] = 0
    if threshold is not None:
        use = (valid == 1) & np.isfinite(score)
        pred[use] = score[use] > threshold
    return pred


def _normal_risk(labels, valid, pred, complete):
    normal = labels == "normal"
    unknown = labels == "unknown"
    b, u = int(normal.sum()), int(unknown.sum())
    fp = int(np.count_nonzero(normal & (pred == 1)))
    missing = int(np.count_nonzero(normal & (pred == -1)))
    u_alarm = int(np.count_nonzero(unknown & (pred == 1)))
    u_miss = int(np.count_nonzero(unknown & (pred == -1)))
    u_quiet = u - u_alarm - u_miss
    # For the lower bound only quiet (or potentially quiet) unknowns become normal.
    # For the upper bound only alerting (or potentially alerting) unknowns become normal.
    lo_num, lo_den = fp, b + u_quiet + u_miss
    hi_num, hi_den = fp + missing + u_alarm + u_miss, b + u_alarm + u_miss
    if b == 0 and u:
        if lo_den == 0:
            lo_num, lo_den = 1, 1
        if hi_den == 0:
            hi_num, hi_den = 0, 1
    lower, upper = _ratio(lo_num, lo_den), _ratio(hi_num, hi_den)
    status = "undetermined"
    if complete and b and 100 * lo_num > lo_den:
        status = "exceeds"
    elif complete and b and 100 * hi_num <= hi_den:
        status = "within"
    return dict(
        rows=len(labels),
        known_normal=b,
        known_scan=int((labels == "tcp_scan").sum()),
        known_other_attack=int((labels == "other_attack").sum()),
        unknown_label=u,
        known_normal_with_input=int(np.count_nonzero(normal & (valid == 1))),
        known_normal_without_input=int(np.count_nonzero(normal & (valid == 0))),
        known_normal_input_unknown=int(np.count_nonzero(normal & (valid == -1))),
        confirmed_fp=fp,
        known_normal_missing_decision=missing,
        known_normal_fpr=_ratio(fp, b) if not missing else None,
        unknown_alert=u_alarm,
        unknown_quiet=u_quiet,
        unknown_missing_decision=u_miss,
        lower_fp_fraction=([lo_num, lo_den] if lo_den else None),
        upper_fp_fraction=([hi_num, hi_den] if hi_den else None),
        fpr_lower=lower,
        fpr_upper=upper,
        normal_denominator_may_be_zero=(b == 0),
        declared_complete=bool(complete),
        one_percent_status=status,
    )


def _grid(t, s):
    return {
        "both": int(((t == 1) & (s == 1)).sum()),
        "teacher_only": int(((t == 1) & (s == 0)).sum()),
        "student_only": int(((t == 0) & (s == 1)).sum()),
        "neither": int(((t == 0) & (s == 0)).sum()),
        "unresolved": int(((t == -1) | (s == -1)).sum()),
    }


def _event_record(event, subset, teacher, students):
    scans = subset[subset["label"] == "tcp_scan"]
    valid = scans["_input"].to_numpy()
    t = scans["_pred_" + teacher].to_numpy()
    pairs = {}
    for name in students:
        s = scans["_pred_" + name].to_numpy()
        pairs[name] = {
            "all_known_scan": _grid(t, s),
            "extracted_known_scan": _grid(t[valid == 1], s[valid == 1]),
        }
    return {
        "event_id": event,
        "known_scan": len(scans),
        "extracted_known_scan": int((valid == 1).sum()),
        "no_input_known_scan": int((valid == 0).sum()),
        "input_unknown_known_scan": int((valid == -1).sum()),
        "extraction_coverage": _ratio((valid == 1).sum(), len(scans)),
        "unknown_label_rows_with_event_id": int((subset["label"] == "unknown").sum()),
        "teacher_vs_students": pairs,
    }


def _oracle(block, features, expected, complete):
    """Fractional last class gives a favorable bound for indivisible equal-input groups."""
    scan = block["label"].eq("tcp_scan")
    normal = block["label"].eq("normal")
    identified = scan & block["event_id"].ne("")
    denom = block.loc[identified, "event_id"].value_counts()
    missing_events = sorted(set(expected) - set(denom.index))
    unknown = int(block["label"].eq("unknown").sum())
    no_id = int((scan & ~identified).sum())
    budget = int(normal.sum()) // 100
    result = {
        "known_normal": int(normal.sum()),
        "known_scan": int(scan.sum()),
        "unknown_label": unknown,
        "event_count_with_known_scan": len(denom),
        "expected_without_known_scan": missing_events,
        "scan_without_event_id": no_id,
        "known_normal_integer_fp_budget": budget,
        "known_event_fractional_oracle_upper": None,
        "equal_input_classes": 0,
        "unresolved_population": bool(
            not complete or unknown or no_id or missing_events or not len(denom) or not normal.any()
        ),
        "scope": "equal-weight observed scan events; known normal rows in this capture",
    }
    if not len(denom):
        return result
    # Equal weight per event, including all its known scans in the denominator.
    weight = np.zeros(len(block))
    weight[identified] = block.loc[identified, "event_id"].map(1.0 / denom).to_numpy() / len(denom)
    valid = block["_input"].to_numpy()
    relevant = (identified | normal).to_numpy() & (valid == 1)
    keys = block.loc[relevant, features].copy()
    finite = np.ones(len(keys), dtype=bool)
    for col in features:
        keys[col] = pd.to_numeric(keys[col], errors="raise")
        finite &= np.isfinite(_scores(keys[col]))
    idx = np.flatnonzero(relevant)
    unknown_input_gain = float(weight[valid == -1].sum() + weight[idx[~finite]].sum())
    result["unknown_input_known_scan"] = int(((valid == -1) & identified.to_numpy()).sum())
    result["unkeyed_extracted_rows"] = int((~finite).sum())
    # Missing input status or an unusable numeric key is granted perfect separation for an upper bound.
    if result["unknown_input_known_scan"] or result["unkeyed_extracted_rows"]:
        result["unresolved_population"] = True
    keys = keys.loc[finite]
    keys["_normal_cost"] = normal.to_numpy()[idx[finite]].astype("int64")
    keys["_scan_gain"] = weight[idx[finite]]
    groups = keys.groupby(features, sort=False, observed=True)[["_normal_cost", "_scan_gain"]].sum()
    cost = groups["_normal_cost"].to_numpy()
    gain = groups["_scan_gain"].to_numpy()
    zero_cost = float(gain[cost == 0].sum())
    purchase = np.flatnonzero((cost > 0) & (gain > 0))
    order = purchase[np.argsort(-(gain[purchase] / cost[purchase]), kind="stable")]
    ordered_cost = cost[order]
    spent = np.cumsum(ordered_cost)
    whole = int(np.searchsorted(spent, budget, side="right"))
    used = int(spent[whole - 1]) if whole else 0
    attained = zero_cost + unknown_input_gain + float(gain[order[:whole]].sum())
    fraction = 0.0
    if whole < len(order) and budget > used:
        fraction = (budget - used) / int(ordered_cost[whole])
        attained += fraction * float(gain[order[whole]])
    result.update(
        equal_input_classes=len(groups),
        zero_normal_cost_event_recall=zero_cost,
        favorable_gain_for_missing_input_information=unknown_input_gain,
        whole_paid_classes=whole,
        normal_cost_before_last_fraction=used,
        last_class_fraction=float(fraction),
        known_event_fractional_oracle_upper=float(np.clip(attained, 0, 1)),
    )
    return result


def _support(data, calibration, teacher, student, extra):
    """Use earlier-normal ranks as frozen difficulty bands, without enumerating all pairs."""
    tcol, scol = "_score_" + teacher, "_score_" + student
    cal = calibration.loc[(calibration["label"] == "normal") & (calibration["_input"] == 1), scol].to_numpy()
    cal = np.sort(cal[np.isfinite(cal)])
    record = {
        "student_reference": student,
        "calibration_normal_rows": len(cal),
        "rows_examined": len(data),
        "eligible_for_difficulty": 0,
        "eligible_for_teacher_permutation": 0,
        "near_line_scan_rows": 0,
        "matched_hard_scan_normal_pairs": 0,
        "teacher_higher": 0,
        "teacher_tied": 0,
        "teacher_lower": 0,
        "pairs_with_missing_teacher": 0,
        "teacher_orders_scan_higher_student_does_not": 0,
        "student_orders_scan_higher_teacher_does_not": 0,
        "both_order_scan_higher": 0,
        "neither_orders_scan_higher": 0,
        "matched_distinct_normal_rows": 0,
        "exchangeable_rows": 0,
        "rows_in_strata_with_distinct_teacher_scores": 0,
        "different_score_unordered_pairs": 0,
        "permutation_strata": 0,
        "expected_changed_rows_under_uniform_permutation": 0.0,
        "no_exchange_or_no_score_variation": True,
    }
    if not len(cal) or data.empty:
        return record
    valid = (data["_input"] == 1) & data["label"].isin(["normal", "tcp_scan"]) & np.isfinite(data[scol])
    src = data.loc[valid, ["capture", "label", "row_id", tcol, scol, *extra]].copy()
    if src.empty:
        return record
    src["_key"] = src["row_id"].astype(str)
    # Per-thousand tails. Search from the left counts all calibration ties as at least as high.
    at_least = len(cal) - np.searchsorted(cal, src[scol].to_numpy(), side="left")
    bands = np.select(
        [
            1000 * at_least <= 8 * len(cal),
            1000 * at_least <= 10 * len(cal),
            1000 * at_least <= 20 * len(cal),
            1000 * at_least <= 50 * len(cal),
        ],
        [0, 1, 2, 3],
        default=4,
    )
    # A large score tie may straddle the budget although its upper-tail rank exceeds 2%.
    line = strict_normal_line(cal)["threshold"]
    bands[src[scol].to_numpy() == line] = -1
    src["_band"] = bands
    record["eligible_for_difficulty"] = len(src)
    record["near_line_scan_rows"] = int(((src["_band"] <= 2) & src["label"].eq("tcp_scan")).sum())
    # Missing stratum attributes cannot establish exchangeability.
    usable = np.isfinite(src[tcol]) & src[extra].notna().all(axis=1)
    for col in extra:
        usable &= ~src[col].astype("string").str.strip().eq("").fillna(True)
    perm = src.loc[usable]
    record["eligible_for_teacher_permutation"] = len(perm)
    strata = ["capture", "label", "_band", *extra]
    group_ids = perm.groupby(strata, sort=False, observed=True).ngroup()
    if len(perm):
        sizes = group_ids.value_counts(sort=False)
        hist = perm.groupby([group_ids, tcol], sort=False, observed=True).size()
        square_sum = hist.pow(2).groupby(level=0).sum().reindex(sizes.index)
        different = sizes.pow(2) - square_sum
        record.update(
            permutation_strata=len(sizes),
            exchangeable_rows=int(sizes[sizes >= 2].sum()),
            rows_in_strata_with_distinct_teacher_scores=int(sizes[different > 0].sum()),
            different_score_unordered_pairs=int(different.sum() // 2),
            expected_changed_rows_under_uniform_permutation=float((different / sizes).sum()),
            no_exchange_or_no_score_variation=not bool((different > 0).any()),
        )

    # One nearest normal per scan in the same capture and difficulty band (top 2%).
    # Neither the matching nor tie resolution consults the teacher. A normal may be reused.
    normal_ids = set()
    for _, group in src[src["_band"] <= 2].groupby(["capture", "_band"], sort=False, observed=True):
        scans = group[group["label"] == "tcp_scan"]
        normals = group[group["label"] == "normal"].sort_values([scol, "_key"])
        if scans.empty or normals.empty:
            continue
        normals = normals.drop_duplicates(scol, keep="first")
        ns = normals[scol].to_numpy()
        ss = scans[scol].to_numpy()
        right = np.clip(np.searchsorted(ns, ss), 0, len(ns) - 1)
        left = np.maximum(right - 1, 0)
        choice = np.where(np.abs(ss - ns[left]) <= np.abs(ss - ns[right]), left, right)
        normal_ids.update(normals["_key"].to_numpy()[np.unique(choice)])
        a = scans[tcol].to_numpy()
        b = normals[tcol].to_numpy()[choice]
        knew = np.isfinite(a) & np.isfinite(b)
        record["matched_hard_scan_normal_pairs"] += len(scans)
        record["pairs_with_missing_teacher"] += int((~knew).sum())
        record["teacher_higher"] += int(np.count_nonzero(knew & (a > b)))
        record["teacher_tied"] += int(np.count_nonzero(knew & (a == b)))
        record["teacher_lower"] += int(np.count_nonzero(knew & (a < b)))
        teacher_correct = a > b
        student_correct = ss > ns[choice]
        record["teacher_orders_scan_higher_student_does_not"] += int(
            np.count_nonzero(knew & teacher_correct & ~student_correct)
        )
        record["student_orders_scan_higher_teacher_does_not"] += int(
            np.count_nonzero(knew & ~teacher_correct & student_correct)
        )
        record["both_order_scan_higher"] += int(np.count_nonzero(knew & teacher_correct & student_correct))
        record["neither_orders_scan_higher"] += int(
            np.count_nonzero(knew & ~teacher_correct & ~student_correct)
        )
    record["matched_distinct_normal_rows"] = len(normal_ids)
    return record


def _catalog(pairs):
    result = {}
    if isinstance(pairs, Mapping):
        pairs = [(cap, event) for cap, events in pairs.items() for event in events]
    for cap, event in () if pairs is None else pairs:
        result.setdefault(str(cap), set()).add(str(event))
    return result


def summarize(
    frame,
    features,
    *,
    score_columns=None,
    teacher="teacher",
    complete_captures=(),
    permutation_strata=None,
    expected_events=None,
    expected_services=None,
):
    """Compute JSON-ready metrics. Completeness must come from an external inventory.

    Required metadata: row_id, capture, event_id, role, label, service, publication_valid.
    Missing labels/services may be null. A missing score is an unresolved decision unless
    publication_valid is explicitly false (the deployed classifier receives no input).
    score_columns maps model names to frame columns. Feature columns are numeric values
    read by the student; downstream deterministic preprocessing may merge additional keys.
    expected_events / expected_services can be (capture, name) pairs or mappings to lists.
    The input contract assigns the earlier normal block role=calibration before evaluation.
    """
    features = list(features)
    if not features or len(set(features)) != len(features):
        raise ValueError("feature columns must be nonempty and unique")
    scores = {name: name for name in DEFAULT_MODELS} if score_columns is None else dict(score_columns)
    if teacher not in scores or len(scores) < 2:
        raise ValueError("provide a teacher and at least one frozen student")
    extra = list(permutation_strata or ())
    metadata = ["row_id", "capture", "event_id", "role", "label", "service", "publication_valid"]
    if not frame.columns.is_unique or len(set(extra)) != len(extra):
        raise ValueError("duplicate column or stratification field")
    if any(c in {"capture", "label", "row_id", "_band", "_key"} or c.startswith("_score_") for c in extra):
        raise ValueError("capture and label are already included in the permutation strata")
    if any(
        c.startswith(("_score_", "_pred_")) or c in {"_input", "_normal_cost", "_scan_gain"} for c in features
    ):
        raise ValueError("feature name collides with an internal numeric field")
    required = set(metadata + features + extra)
    if required - set(frame):
        raise ValueError(f"missing input columns: {sorted(required - set(frame))}")
    work = frame[list(dict.fromkeys(metadata + features + extra))].copy(deep=False).reset_index(drop=True)
    ids = work["row_id"].astype("string")
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("row_id must be present and globally unique")
    if work["capture"].isna().any() or work["capture"].astype(str).str.strip().eq("").any():
        raise ValueError("capture must be present")
    work["capture"] = work["capture"].astype(str)
    work["event_id"] = work["event_id"].astype("string").fillna("").str.strip()
    work["service"] = (
        work["service"].astype("string").fillna("").str.strip().replace("", "__unknown_service__")
    )
    work["label"] = work["label"].astype("string").fillna("unknown").replace("", "unknown")
    if not work["label"].isin(LABELS).all():
        raise ValueError("label must be normal, tcp_scan, other_attack or unknown")
    if not work["role"].isin(["calibration", "development", "fit"]).all():
        raise ValueError("role must be calibration, development or fit")
    validity = work["publication_valid"].astype("string").str.strip().str.lower().fillna("")
    options = {"true": 1, "1": 1, "1.0": 1, "false": 0, "0": 0, "0.0": 0, "": -1}
    if not validity.isin(options).all():
        raise ValueError("invalid publication_valid flag")
    work["_input"] = validity.map(options).astype("int8")
    absent_scores = []
    for name, col in scores.items():
        if col not in frame:
            absent_scores.append(name)
            work["_score_" + name] = np.nan
        else:
            work["_score_" + name] = _scores(frame[col])
    cal = work[work["role"].eq("calibration")]
    normal = cal[cal["label"].eq("normal")]
    eligible = normal[normal["_input"] == 1]
    lines = {}
    for name in scores:
        lines[name] = strict_normal_line(eligible["_score_" + name])
        lines[name].update(
            known_normal=len(normal),
            known_normal_with_input=len(eligible),
            missing_valid_normal_scores=len(eligible) - lines[name]["scored_normal"],
        )
        lines[name]["complete_for_known_eligible_normal"] = bool(
            lines[name]["scored_normal"]
            and not lines[name]["missing_valid_normal_scores"]
            and not (normal["_input"] == -1).any()
        )
        work["_pred_" + name] = _decisions(
            work["_score_" + name].to_numpy(), work["_input"].to_numpy(), lines[name]["threshold"]
        )
    complete = set(map(str, complete_captures))
    events = _catalog(expected_events)
    services = _catalog(expected_services)
    dev = work[work["role"].eq("development")]
    students = [name for name in scores if name != teacher]
    captures = {}
    grouped = dev.groupby("capture", sort=False, observed=True)
    other_roles = set(work.loc[~work["role"].eq("development"), "capture"]) - set(grouped.indices)
    capture_names = sorted((set(grouped.indices) | set(events) | set(services)) - other_roles)
    for capture in capture_names:
        block = grouped.get_group(capture) if capture in grouped.indices else dev.iloc[:0]
        is_complete = capture in complete and len(block) > 0

        def risks(group, primary):
            use = group[group["_input"] == 1] if primary else group
            labels = use["label"].to_numpy(dtype=str)
            valid = use["_input"].to_numpy()
            uncertain = int(((group["_input"] == -1) & group["label"].isin(["normal", "unknown"])).sum())
            results = {}
            for name in scores:
                risk = _normal_risk(labels, valid, use["_pred_" + name].to_numpy(), is_complete)
                risk["normal_or_unknown_with_unverified_eligibility"] = uncertain
                if not lines[name]["complete_for_known_eligible_normal"] or (primary and uncertain):
                    risk["one_percent_status"] = "undetermined"
                results[name] = risk
            return results

        service_groups = block.groupby("service", sort=False, observed=True)
        listed = sorted(set(service_groups.indices) | services.get(capture, set()))
        by_service = {}
        end_to_end_by_service = {}
        for name in listed:
            group = service_groups.get_group(name) if name in service_groups.indices else block.iloc[:0]
            by_service[name] = risks(group, True)
            end_to_end_by_service[name] = risks(group, False)
            # Unassigned services can hide normals or alerts in any named service.
            if name != "__unknown_service__" and "__unknown_service__" in service_groups.indices:
                unknown_service = service_groups.get_group("__unknown_service__")
                relevant = unknown_service["label"].isin(["normal", "unknown"])
                for result, ambiguous in [
                    (by_service[name], relevant & (unknown_service["_input"] != 0)),
                    (end_to_end_by_service[name], relevant),
                ]:
                    if ambiguous.any():
                        for risk in result.values():
                            risk["one_percent_status"] = "undetermined"
                            risk["unassigned_service_can_change_denominator"] = True
        event_groups = block.groupby("event_id", sort=False, observed=True)
        observed = set(block.loc[block["label"].eq("tcp_scan"), "event_id"]) - {""}
        event_records = []
        for event in sorted(observed | events.get(capture, set())):
            subset = event_groups.get_group(event) if event in event_groups.indices else block.iloc[:0]
            event_records.append(_event_record(event, subset, teacher, students))
        published = block[block["_input"] == 1]
        oracle = _oracle(published, features, events.get(capture, set()) | observed, is_complete)
        oracle["input_population"] = "publication_valid_only"
        oracle["rows_with_unknown_input_eligibility"] = int((block["_input"] == -1).sum())
        if oracle["rows_with_unknown_input_eligibility"]:
            oracle["unresolved_population"] = True
        captures[capture] = {
            "coverage_declared_complete": bool(is_complete),
            "rows": len(block),
            "publication_valid_rows": len(published),
            "normal_risk": risks(block, True),
            "normal_risk_by_service": by_service,
            "end_to_end_normal_risk": risks(block, False),
            "end_to_end_normal_risk_by_service": end_to_end_by_service,
            "missing_service_rows": int(block["service"].eq("__unknown_service__").sum()),
            "unknown_label_without_event_id": int(
                (block["label"].eq("unknown") & block["event_id"].eq("")).sum()
            ),
            "all_scan_event_denominators_confirmed": bool(
                is_complete
                and event_records
                and not block["label"].eq("unknown").any()
                and not (block["label"].eq("tcp_scan") & block["event_id"].eq("")).any()
                and all(r["known_scan"] > 0 for r in event_records)
            ),
            "unassigned_scan_rows": int((block["label"].eq("tcp_scan") & block["event_id"].eq("")).sum()),
            "events": event_records,
            "feature_oracle": oracle,
        }
    fit = work[work["role"].eq("fit")]
    support_data = dev if fit.empty else fit
    fit_event_rows = fit[fit["event_id"].ne("")]
    fit_events = [
        {"capture": str(capture), **_event_record(str(event), subset, teacher, students)}
        for (capture, event), subset in fit_event_rows.groupby(
            ["capture", "event_id"], sort=False, observed=True
        )
    ]
    return {
        "calibration": lines,
        "calibration_source_captures": sorted(set(cal["capture"])),
        "primary_risk_population": "all protocols, publication_valid=True only",
        "end_to_end_risk_population": "all original flow rows; confirmed no-input rows never alarm",
        "missing_score_columns": absent_scores,
        "captures": captures,
        "fit_events_descriptive_only": fit_events,
        "support_role": "development_descriptive_only" if fit.empty else "fit",
        "support_strata": ["capture", "label", "calibration_tail_band", *extra],
        "hard_pair_rule": "One nearest frozen-student-score normal per scan in the same capture and earlier-normal tail band (0.8%, 1%, 2%, or tied at cutoff); normals may be reused.",
        "support_by_frozen_student": {n: _support(support_data, cal, teacher, n, extra) for n in students},
        "reference_kind": "historical_frozen_students",
        "strong_no_teacher_A_evaluated": False,
        "independent_event_replications_established": False,
        "interpretation": "Row coverage and an equal-input oracle do not establish a training effect or independent replications.",
    }
