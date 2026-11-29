"""Two-process CPU data-parallel run (gloo). Marked ``slow``.

NOT executed on the Windows development machine: gloo cannot resolve a device there (Docker Desktop
hostname mapping), so this test skips itself on that specific error. It is intended for Linux CI and
for the A100 server (``pytest -m slow tests/integration/test_distributed_cpu.py``).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_two_process_cpu_ddp(cfg_factory: Any, tmp_path: Path) -> None:
    cfg = cfg_factory(
        distributed={"backend": "accelerate"},
        training={"max_steps": 4, "eval_steps": 2},
        output={"directory": str(tmp_path / "out"), "save_steps": 2},
        evaluation={"enabled": False},
    )
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    port = str(29000 + os.getpid() % 1000)
    base = {**os.environ, "HF_HUB_OFFLINE": "1", "FORGELLM_RUNS_DIR": str(tmp_path / "reg"), "USE_LIBUV": "0",
            "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port, "WORLD_SIZE": "2", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    procs = [
        subprocess.Popen(
            [sys.executable, "-m", "forgellm.cli.main", "train", "-c", str(cfg_path), "--run-id", "ddp-test-1"],
            env={**base, "RANK": str(r), "LOCAL_RANK": str(r)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        for r in (0, 1)
    ]
    results = [(p.communicate(timeout=900), p.returncode) for p in procs]
    err = "\n".join(e for (_, e), _ in results)
    if any(rc != 0 for _, rc in results) and "unsupported gloo device" in err:
        pytest.skip("gloo is not usable on this machine (hostname/device resolution)")
    assert all(rc == 0 for _, rc in results), err[-3000:]
    from forgellm.experiments import RunStore

    rec = RunStore(tmp_path / "reg").load("ddp-test-1")
    assert rec.status == "completed" and rec.global_step == 4  # one shared run record, written by rank 0 only
    assert [e["type"] for e in rec.events].count("completed") == 1
