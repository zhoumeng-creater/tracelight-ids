"""Release plumbing on a synthetic development recording; no external-site data or training."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from workflows.scan_teacher_audit import models, run


def test_release_entry_writes_traceable_results_under_project(tmp_path, monkeypatch):
    from workflows.scan_teacher_audit.chengdu import DEV

    n = 304
    data = pd.DataFrame({f: np.arange(n, dtype="float32") for f in models.FEATURE_COLUMNS})
    data["row_id"] = [f"row-{i}" for i in range(n)]
    data["capture"] = ["early"] * 200 + [DEV] * 104
    data["event_id"] = [""] * 302 + ["evt", "evt"]
    data["role"] = ["calibration"] * 200 + ["development"] * 104
    data["label"] = ["normal"] * 302 + ["tcp_scan", "tcp_scan"]
    data["service"] = "tcp/502"
    data["publication_valid"] = [True] * 303 + [False]

    def source(args, folder):
        data.to_parquet(folder / "chengdu_flows.parquet", index=False)
        return {"complete_captures": [DEV], "expected_events": [[DEV, "evt"]]}

    class FixtureScorer:
        def student_inputs(self, frame):
            return frame.to_numpy(dtype=np.float32)

        def score(self, frame):
            return {name: self.student_inputs(frame)[:, 0] / 400 for name in run.SCORES}

        def check_numerics(self, frame):
            return {"rows": len(frame)}

        def manifest(self):
            return {"fixture": True}

    monkeypatch.setattr(run, "prepare", source)
    monkeypatch.setattr(run, "replay", lambda project: {"fixture_history": True})
    monkeypatch.setattr(run, "inspect_inputs", lambda args: {"missing_inputs": [], "cuda_available": False})
    monkeypatch.setattr(models, "load_frozen_models", lambda *args, **kwargs: FixtureScorer())
    assert run.main(["run", "--project-root", str(tmp_path), "--device", "cpu"]) == 0
    output = tmp_path / "实验归档" / run.BATCH
    archive = next(output.glob("*.zip"))
    receipt = json.loads(Path(str(archive) + ".sha256.json").read_text(encoding="utf-8"))
    assert receipt["bytes"] == archive.stat().st_size
    assert receipt["sha256"] == run.digest(archive)
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert {
            "event_pairs.csv",
            "normal_risk.csv",
            "input_bound_and_signal.csv",
            "run.json",
            "cic_historical_recount.json",
            "resources.csv",
            "registration.json",
        } <= set(z.namelist())
        assert json.loads(z.read("run.json"))["trained_models"] == 0
        assert pd.read_csv(z.open("event_pairs.csv"))["no_input_known_scan"].eq(1).all()
        assert set(pd.read_csv(z.open("normal_risk.csv"))["population"]) == {"valid_input", "all_flows"}
