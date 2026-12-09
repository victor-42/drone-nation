import json

import pytest

from dn_learning.infra import RunLogger
from dn_learning.registry import find_policy, list_runs, load_run
from dn_learning.train_local_nav import TrainLocalNavConfig


def test_runlogger_layout_and_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("DN_RUNS_DIR", str(tmp_path))
    lg = RunLogger("local_nav", "unit", TrainLocalNavConfig(), tensorboard=False)
    lg.log({"ep/success": 0.5, "stage": "soft"}, 1)
    (lg.dir / "ckpt" / "it000010.pt").write_bytes(b"x")
    (lg.dir / "ckpt" / "it000002.pt").write_bytes(b"x")
    (lg.dir / "exports" / "it000010.onnx").write_bytes(b"x")
    lg.set_status("finished", iteration=10, best={"checkpoint": "ckpt/it000010.pt", "metric": "ep/success", "value": 0.5})
    lg.close()
    idx = [json.loads(line) for line in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert not idx[-1]["dir"].startswith("/")                 # no machine-specific absolute path
    runs = list_runs("local_nav")
    assert len(runs) == 1 and runs[0].state == "finished" and runs[0].name == "unit"
    r = load_run(lg.dir)
    assert [c.iteration for c in r.checkpoints() if c.kind == "iter"] == [2, 10]
    assert r.latest_checkpoint().name == "it000010.pt"
    assert r.best_checkpoint().name == "it000010.pt"
    assert r.metrics()[0]["ep/success"] == 0.5
    assert find_policy("latest").suffix == ".onnx"
    assert find_policy("unit:pt").name == "it000010.pt"
    with pytest.raises(FileNotFoundError):
        find_policy("nope")
