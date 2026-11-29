"""StorageBackend contract tests across Local, S3 (in-memory fake client) and HDFS (pyarrow LocalFileSystem)."""

from __future__ import annotations

import datetime as dt
import io
from pathlib import Path
from typing import Any

import pytest

from forgellm.errors import StorageError
from forgellm.storage import (
    COMPLETE_MARKER,
    LocalStorageBackend,
    StorageBackend,
    fetch_directory,
    is_complete,
    locate_file,
    locate_prefix,
    materialize,
    parse_uri,
    publish_directory,
)
from forgellm.storage.hdfs import HDFSStorageBackend
from forgellm.storage.s3 import S3StorageBackend


class ClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeS3Client:
    """Just enough of the boto3 S3 client API, in memory. Object stores have no rename: none is offered."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.calls: list[str] = []

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        self.calls.append("head")
        if (Bucket, Key) not in self.objects:
            raise ClientError("404")
        return {"ContentLength": len(self.objects[(Bucket, Key)]), "LastModified": dt.datetime.now(dt.UTC), "ETag": '"abc"'}

    def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:
        self.calls.append("put")
        self.objects[(Bucket, Key)] = Body

    def upload_fileobj(self, fh: Any, Bucket: str, Key: str) -> None:
        self.calls.append("upload")
        self.objects[(Bucket, Key)] = fh.read()

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise ClientError("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def copy(self, src: dict[str, str], Bucket: str, Key: str) -> None:
        self.objects[(Bucket, Key)] = self.objects[(src["Bucket"], src["Key"])]

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)

    def delete_objects(self, Bucket: str, Delete: dict[str, Any]) -> None:
        for o in Delete["Objects"]:
            self.objects.pop((Bucket, o["Key"]), None)

    def get_paginator(self, name: str) -> Any:
        client = self

        class P:
            def paginate(self, Bucket: str, Prefix: str = "", Delimiter: str | None = None) -> Any:
                contents = [
                    {"Key": k, "Size": len(v), "LastModified": dt.datetime.now(dt.UTC), "ETag": '"abc"'}
                    for (b, k), v in sorted(client.objects.items())
                    if b == Bucket and k.startswith(Prefix)
                ]
                yield {"Contents": contents}

        return P()


@pytest.fixture(params=["local", "s3", "hdfs"])
def backend(request: pytest.FixtureRequest, tmp_path: Path) -> StorageBackend:
    if request.param == "local":
        return LocalStorageBackend(tmp_path / "store")
    if request.param == "s3":
        return S3StorageBackend("bucket", prefix="runs/x", client=FakeS3Client())
    import pyarrow.fs as pafs

    (tmp_path / "hdfs").mkdir()
    # a chroot'ed local filesystem behaves like HDFS paths ("/a/b") without Windows drive-letter quirks
    return HDFSStorageBackend("nn", 8020, fs=pafs.SubTreeFileSystem(str(tmp_path / "hdfs"), pafs.LocalFileSystem()))


def test_backend_contract(backend: StorageBackend) -> None:
    assert not backend.exists("a/b.txt")
    info = backend.write("a/b.txt", b"hello")
    assert info.size == 5 and backend.exists("a/b.txt")
    assert backend.read("a/b.txt") == b"hello" and backend.read_text("a/b.txt") == "hello"
    backend.write("a/c.bin", io.BytesIO(b"\x00\x01\x02"))
    assert backend.get_metadata("a/c.bin").size == 3
    names = sorted(o.path for o in backend.list("a"))
    assert names == ["a/b.txt", "a/c.bin"]
    assert backend.copy("a/b.txt", "z/copy.txt").size == 5 and backend.read("z/copy.txt") == b"hello"
    with pytest.raises(StorageError):
        backend.write("a/b.txt", b"x", overwrite=False)
    backend.write("a/b.txt", b"new")  # overwrite allowed by default
    assert backend.read("a/b.txt") == b"new"
    with pytest.raises(StorageError):
        backend.get_metadata("missing")
    backend.delete("a/c.bin")
    assert not backend.exists("a/c.bin")
    backend.delete("a", recursive=True)
    assert not backend.exists("a/b.txt") and backend.exists("z/copy.txt")


def test_download_upload_helpers(backend: StorageBackend, tmp_path: Path) -> None:
    src = tmp_path / "f.bin"
    src.write_bytes(b"x" * 5000)
    backend.upload_file(src, "up/f.bin")
    out = backend.download_file("up/f.bin", tmp_path / "dl" / "f.bin")
    assert out.read_bytes() == b"x" * 5000
    assert not list((tmp_path / "dl").glob("*.part"))


def test_publish_directory_marker_semantics(backend: StorageBackend, tmp_path: Path) -> None:
    d = tmp_path / "ckpt"
    (d / "sub").mkdir(parents=True)
    (d / "model.bin").write_bytes(b"weights")
    (d / "sub" / "cfg.json").write_text('{"a": 1}', encoding="utf-8")
    assert not is_complete(backend, "ck/step-1")
    manifest = publish_directory(backend, d, "ck/step-1", metadata={"step": 1})
    assert is_complete(backend, "ck/step-1") and {f["path"] for f in manifest["files"]} == {"model.bin", "sub/cfg.json"}
    with pytest.raises(StorageError, match="already published"):
        publish_directory(backend, d, "ck/step-1")
    fetched = fetch_directory(backend, "ck/step-1", tmp_path / "fetched")
    assert (fetched / "model.bin").read_bytes() == b"weights" and (fetched / "sub" / "cfg.json").exists()
    # corruption is detected on fetch
    backend.write("ck/step-1/model.bin", b"tampered")
    with pytest.raises(StorageError, match="checksum"):
        fetch_directory(backend, "ck/step-1", tmp_path / "fetched2")
    # an upload without the marker is "incomplete": readers must refuse it
    backend.write("ck/step-2/model.bin", b"partial")
    assert not is_complete(backend, "ck/step-2")
    with pytest.raises(StorageError, match="incomplete"):
        fetch_directory(backend, "ck/step-2", tmp_path / "fetched3")
    # overwrite removes the marker first, then rewrites it last
    publish_directory(backend, d, "ck/step-1", overwrite=True)
    assert backend.exists(f"ck/step-1/{COMPLETE_MARKER}")


def test_s3_marker_is_written_last() -> None:
    client = FakeS3Client()
    s3 = S3StorageBackend("b", client=client)
    order: list[str] = []
    orig_put, orig_up = client.put_object, client.upload_fileobj
    client.put_object = lambda Bucket, Key, Body: (order.append(Key), orig_put(Bucket, Key, Body))[1]  # type: ignore[assignment]
    client.upload_fileobj = lambda fh, Bucket, Key: (order.append(Key), orig_up(fh, Bucket, Key))[1]  # type: ignore[assignment]
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        for i in range(3):
            (Path(td) / f"f{i}.bin").write_bytes(b"d" * 10)
        publish_directory(s3, td, "p")
    assert order[-1] == f"p/{COMPLETE_MARKER}" and len(order) == 4


def test_s3_never_receives_credentials() -> None:
    import inspect

    sig = inspect.signature(S3StorageBackend.__init__)
    assert not [p for p in sig.parameters if any(w in p for w in ("secret", "access_key", "password", "token"))]


def test_local_backend_rejects_path_escape(tmp_path: Path) -> None:
    b = LocalStorageBackend(tmp_path / "root")
    with pytest.raises(StorageError, match="escapes"):
        b.write("../outside.txt", b"x")
    with pytest.raises(StorageError, match="directory"):
        (tmp_path / "root" / "d").mkdir(parents=True)
        b.delete("d")


def test_uri_parsing_and_location(tmp_path: Path) -> None:
    assert parse_uri("C:\\data\\x.jsonl").scheme == ""
    assert parse_uri("/data/x.jsonl").scheme == ""
    assert parse_uri("file:///C:/data/x.jsonl").path == "C:/data/x.jsonl"
    p = parse_uri("s3://bucket/a/b.jsonl")
    assert (p.scheme, p.netloc, p.path) == ("s3", "bucket", "/a/b.jsonl")
    assert parse_uri("hdfs://nn:8020/user/x").netloc == "nn:8020"
    f = tmp_path / "d.txt"
    f.write_text("x", encoding="utf-8")
    loc = locate_file(str(f))
    assert loc.key == "d.txt" and loc.backend.read(loc.key) == b"x"
    assert locate_prefix(str(tmp_path)).key == ""
    assert materialize(str(f), None, tmp_path / "cache") == f
    with pytest.raises(StorageError, match="not found"):
        materialize(str(tmp_path / "nope"), None, tmp_path / "cache")
    with pytest.raises(StorageError, match="unsupported storage scheme"):
        locate_file("ftp://host/x")


def test_missing_optional_dependency_message(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    from forgellm.errors import OptionalDependencyError

    real_import = importlib.import_module

    def fake(name: str, *a: Any, **k: Any) -> Any:
        if name.startswith("boto3") or name.startswith("botocore"):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", fake)
    with pytest.raises(OptionalDependencyError, match=r"forgellm\[s3\]"):
        S3StorageBackend("bucket")


def test_s3_data_source_is_materialized_locally(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from forgellm.config.runtime import StorageConfig
    from forgellm.data.readers import iter_raw

    client = FakeS3Client()
    client.objects[("bkt", "data/train.jsonl")] = b'{"prompt": "a", "completion": "b"}\n{"prompt": "c", "completion": "d"}\n'
    import forgellm.storage.factory as factory

    monkeypatch.setattr(factory, "_remote_backend", lambda p, cfg: S3StorageBackend(p.netloc, client=client))
    items = list(iter_raw("s3://bkt/data/train.jsonl", storage_cfg=StorageConfig(), cache_dir=tmp_path / "cache"))
    assert [i.data["prompt"] for i in items] == ["a", "c"]
    assert list((tmp_path / "cache" / "remote").rglob("train.jsonl"))
