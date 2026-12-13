"""The S3 backend against a real HTTP S3 endpoint (a standalone ``moto`` server) through the real boto3 client.

The unit tests use an in-memory fake client; these tests exercise the code that talks to boto3 for real: request signing,
``endpoint_url`` handling, multipart uploads, listing/pagination and the whole checkpoint + artifact upload of a training run.
(Real AWS S3 / MinIO were not available: MinIO's community binaries are no longer distributed.)
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("moto.server")
boto3 = pytest.importorskip("boto3")

from forgellm.core.engine import TrainingEngine  # noqa: E402
from forgellm.storage import fetch_directory, is_complete  # noqa: E402
from forgellm.storage.s3 import S3StorageBackend  # noqa: E402
from tests.unit import test_storage as contract  # noqa: E402  (module import: its tests must not be collected here)

pytestmark = pytest.mark.integration


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def s3_endpoint() -> Iterator[str]:
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "moto.server", "-H", "127.0.0.1", "-p", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.2)
        else:
            pytest.fail("moto server did not start")
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture(autouse=True)
def _aws_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # throw-away values for the local emulator only (boto3 resolves credentials from the environment)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


def _bucket(endpoint: str, name: str) -> S3StorageBackend:
    boto3.client("s3", endpoint_url=endpoint, region_name="us-east-1").create_bucket(Bucket=name)
    return S3StorageBackend(name, endpoint_url=endpoint, region="us-east-1")


def test_contract_against_a_real_s3_endpoint(s3_endpoint: str, tmp_path: Path) -> None:
    backend = _bucket(s3_endpoint, "contract")
    for sub in ("h", "p"):
        (tmp_path / sub).mkdir()
    contract.test_backend_contract(backend)
    contract.test_download_upload_helpers(backend, tmp_path / "h")
    contract.test_publish_directory_marker_semantics(backend, tmp_path / "p")


def test_large_object_multipart_roundtrip_and_pagination(s3_endpoint: str, tmp_path: Path) -> None:
    backend = _bucket(s3_endpoint, "large")
    big = tmp_path / "big.bin"
    big.write_bytes(bytes(range(256)) * (12 * 1024 * 1024 // 256))  # 12 MiB: above the multipart threshold
    backend.upload_file(big, "big/big.bin")
    out = backend.download_file("big/big.bin", tmp_path / "dl" / "big.bin")
    assert out.read_bytes() == big.read_bytes()
    for i in range(1105):  # more than one 1000-key listing page
        backend.write(f"many/k{i:04d}", b"x")
    assert len(list(backend.list("many"))) == 1105


def test_training_run_uploads_checkpoints_and_artifacts_to_s3(s3_endpoint: str, cfg_factory: Any, tmp_path: Path) -> None:
    backend = _bucket(s3_endpoint, "models")
    cfg = cfg_factory(
        storage={"artifact_uri": "s3://models/exp", "upload_checkpoints": True, "upload_artifacts": True, "endpoint_url": s3_endpoint, "region": "us-east-1"},
        output={"directory": str(tmp_path / "out"), "export_on_finish": ["adapter"]},
        evaluation={"enabled": False},
    )
    rec = TrainingEngine(runs_dir=tmp_path / "reg").train(cfg)
    assert rec.status == "completed", rec.failure
    assert is_complete(backend, f"exp/{rec.run_id}/checkpoints/checkpoint-4")
    assert is_complete(backend, f"exp/{rec.run_id}/artifacts/adapter/v1")
    out = fetch_directory(backend, f"exp/{rec.run_id}/artifacts/adapter/v1", tmp_path / "fetched")
    assert (out / "adapter_model.safetensors").exists() and (out / "tokenizer_config.json").exists()
    assert rec.remote_uri == f"s3://models/exp/{rec.run_id}"
