"""Versioned artifact export: LoRA adapter, merged model, full model.

Every export directory contains weights + tokenizer + ``training_config.yaml`` +
``model_metadata.json`` + ``manifest.json`` (sha256 of every file). Export fails loudly if the
tokenizer files cannot be included - a model without its tokenizer is never silently produced.
"""

from __future__ import annotations

import builtins
import fnmatch
import shutil
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from forgellm import __version__
from forgellm.config.root import ForgeConfig
from forgellm.errors import ForgeError, ModelCompatibilityError
from forgellm.experiments.records import RunRecord, RunStore, now_iso
from forgellm.log import get_logger
from forgellm.utils.hashing import sha256_file
from forgellm.utils.imports import package_version, require
from forgellm.utils.io import atomic_write_text, read_json, write_json

log = get_logger("artifacts")
EXCLUDE = ("optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state*.pth", "trainer_state.json", "training_args.bin", "forgellm_checkpoint.json")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt", "merges.txt", "sentencepiece.bpe.model")
KINDS = ("adapter", "merged", "full")


class ArtifactRef(BaseModel):
    artifact_id: str
    kind: str
    version: int
    path: str
    source_checkpoint: str | None = None
    created_at: str
    files: int = 0
    total_bytes: int = 0
    notes: list[str] = Field(default_factory=list)


def _excluded(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in EXCLUDE)


def _has_tokenizer(d: Path) -> bool:
    return (d / "tokenizer_config.json").exists() and any((d / f).exists() for f in TOKENIZER_FILES)


class ArtifactManager:
    def __init__(self, run_dir: str | Path, record: RunRecord, cfg: ForgeConfig, store: RunStore | None = None, task: str = "causal_lm") -> None:
        self.task = task  # causal_lm | seq2seq
        self.run_dir = Path(run_dir)
        self.record = record
        self.cfg = cfg
        self.store = store
        self.root = self.run_dir / "artifacts"

    # ------------------------------------------------------------------ versions
    def versions(self, kind: str) -> list[int]:
        d = self.root / kind
        if not d.exists():
            return []
        return sorted(int(p.name[1:]) for p in d.iterdir() if p.is_dir() and p.name[1:].isdigit() and (p / "manifest.json").exists())

    def next_version(self, kind: str) -> int:
        v = self.versions(kind)
        return (v[-1] + 1) if v else 1

    def latest(self, kind: str) -> Path | None:
        v = self.versions(kind)
        return self.root / kind / f"v{v[-1]}" if v else None

    def list(self) -> list[dict[str, Any]]:
        out = []
        for kind in KINDS:
            for v in self.versions(kind):
                out.append(read_json(self.root / kind / f"v{v}" / "manifest.json"))
        return out

    # ------------------------------------------------------------------ helpers
    def _metadata(self, kind: str, source: Path | None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        r, c = self.record, self.cfg
        meta = {
            "artifact_kind": kind,
            "run_id": r.run_id,
            "experiment": r.experiment_name,
            "created_at": now_iso(),
            "forgellm_version": __version__,
            "base_model": {"name_or_path": c.model.name_or_path, "revision": c.model.revision, "family": r.model_family},
            "training": {"objective": c.training.objective, "method": c.training.method, "seed": c.experiment.seed},
            "lora": c.lora.model_dump() if c.training.method != "full" else None,
            "quantization": c.quantization.model_dump() if c.quantization.enabled else None,
            "dataset": {"fingerprint": r.dataset_fingerprint, "version": r.dataset_version},
            "tokenizer_fingerprint": r.tokenizer_fingerprint,
            "config_hash": r.config_hash,
            "source_checkpoint": str(source) if source else None,
            "software": {k: package_version(k) for k in ("torch", "transformers", "peft", "trl", "accelerate")},
        }
        meta.update(extra or {})
        return meta

    def _finalize(self, kind: str, version: int, out: Path, source: Path | None, meta_extra: dict[str, Any] | None, notes: builtins.list[str]) -> ArtifactRef:
        write_json(out / "model_metadata.json", self._metadata(kind, source, meta_extra))
        atomic_write_text(out / "training_config.yaml", yaml.safe_dump(self.cfg.to_dict(), sort_keys=False, allow_unicode=True))
        if not _has_tokenizer(out):
            raise ForgeError(
                f"export of '{kind}' would lose the tokenizer: no tokenizer files in {out}. "
                "Refusing to produce an artifact without its tokenizer."
            )
        files = []
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "manifest.json":
                files.append({"path": p.relative_to(out).as_posix(), "size": p.stat().st_size, "sha256": sha256_file(p)})
        ref = ArtifactRef(
            artifact_id=f"{self.record.run_id}/{kind}/v{version}",
            kind=kind,
            version=version,
            path=str(out),
            source_checkpoint=str(source) if source else None,
            created_at=now_iso(),
            files=len(files),
            total_bytes=sum(f["size"] for f in files),
            notes=notes,
        )
        write_json(out / "manifest.json", ref.model_dump(mode="json") | {"file_list": files})
        self.record.artifact_paths.setdefault(kind, []).append(str(out))
        self.record.event("export", f"{ref.artifact_id} -> {out}")
        if self.store is not None:
            self.store.save(self.record)
        log.info("artifact exported", extra={"id": ref.artifact_id, "path": str(out), "files": ref.files})
        return ref

    def _new_dir(self, kind: str) -> tuple[int, Path]:
        v = self.next_version(kind)
        out = self.root / kind / f"v{v}"
        out.mkdir(parents=True, exist_ok=False)
        return v, out

    def _copy_checkpoint(self, source: Path, out: Path) -> None:
        for p in source.iterdir():
            if _excluded(p.name):
                continue
            dest = out / p.name
            if p.is_dir():
                shutil.copytree(p, dest)
            else:
                shutil.copy2(p, dest)

    def _ensure_tokenizer(self, out: Path, tokenizer: Any | None) -> None:
        if _has_tokenizer(out):
            return
        if tokenizer is None:
            tok_path = self._tokenizer_source()
            if tok_path is None:
                return
            transformers = require("transformers", extra="train", purpose="Tokenizer export")
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                tok_path, trust_remote_code=bool(self.cfg.tokenizer.trust_remote_code), local_files_only=bool(self.cfg.model.local_files_only)
            )
        tokenizer.save_pretrained(out)

    def _tokenizer_source(self) -> str | None:
        return self.cfg.tokenizer.name_or_path or self.cfg.model.name_or_path

    # ------------------------------------------------------------------ exports
    def export_adapter(self, checkpoint: Path, *, tokenizer: Any | None = None) -> ArtifactRef:
        if self.cfg.training.method == "full":
            raise ModelCompatibilityError("this run used full fine-tuning: there is no LoRA adapter to export (use --format full)")
        if not (checkpoint / "adapter_config.json").exists():
            raise ModelCompatibilityError(f"{checkpoint} contains no adapter_config.json - not a LoRA/QLoRA checkpoint")
        v, out = self._new_dir("adapter")
        try:
            self._copy_checkpoint(checkpoint, out)
            self._ensure_tokenizer(out, tokenizer)
            return self._finalize("adapter", v, out, checkpoint, None, [])
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise

    def export_full(self, checkpoint: Path, *, tokenizer: Any | None = None) -> ArtifactRef:
        if self.cfg.training.method != "full":
            raise ModelCompatibilityError("'full' export applies to full fine-tuning runs; use --format adapter or merged")
        v, out = self._new_dir("full")
        try:
            self._copy_checkpoint(checkpoint, out)
            self._ensure_tokenizer(out, tokenizer)
            return self._finalize("full", v, out, checkpoint, None, [])
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise

    def export_merged(self, checkpoint: Path, *, tokenizer: Any | None = None, verify: bool = True, dtype: str | None = None) -> ArtifactRef:
        """Merge the adapter into an **unquantized** base model (merging into 4-bit weights is lossy/unsupported)."""
        if self.cfg.training.method == "full":
            return self.export_full(checkpoint, tokenizer=tokenizer)
        torch = require("torch", extra="train", purpose="Model merging")
        transformers = require("transformers", extra="train", purpose="Model merging")
        peft = require("peft", extra="train", purpose="Model merging")
        from forgellm.models.loader import (
            dtype_kwarg_name,  # local import: keeps module import light
        )

        prec = dtype or ("fp32" if self.cfg.hardware.precision in {"auto", "fp32"} else self.cfg.hardware.precision)
        td = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[prec]
        notes: list[str] = []
        if self.cfg.quantization.enabled:
            notes.append("adapter was trained on a quantized base; it is merged into the full-precision base weights (small numeric drift vs. training is expected)")
        auto_cls = transformers.AutoModelForSeq2SeqLM if self.task == "seq2seq" else transformers.AutoModelForCausalLM
        base = auto_cls.from_pretrained(
            self.cfg.model.name_or_path,
            revision=self.cfg.model.revision,
            trust_remote_code=bool(self.cfg.model.trust_remote_code),
            local_files_only=bool(self.cfg.model.local_files_only),
            cache_dir=self.cfg.model.cache_dir,
            low_cpu_mem_usage=True,
            **{dtype_kwarg_name(): td},
        )
        tok = tokenizer
        if tok is None and _has_tokenizer(checkpoint):
            tok = transformers.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        if tok is not None and len(tok) > base.get_input_embeddings().weight.shape[0]:
            base.resize_token_embeddings(len(tok), pad_to_multiple_of=8)
        pm = peft.PeftModel.from_pretrained(base, str(checkpoint))
        pm.eval()
        diff: float | None = None
        probe = None
        if verify:
            vocab = base.get_input_embeddings().weight.shape[0]
            probe = torch.randint(0, min(vocab, 1000), (1, 16))
            pkw = {"decoder_input_ids": probe} if self.task == "seq2seq" else {}
            with torch.no_grad():
                ref_logits = pm(input_ids=probe, **pkw).logits.float()
        merged = pm.merge_and_unload()
        merged.eval()
        if verify and probe is not None:
            with torch.no_grad():
                new_logits = merged(input_ids=probe, **pkw).logits.float()
            diff = float((ref_logits - new_logits).abs().max())
            tol = 1e-3 if prec == "fp32" else 0.25
            if diff > tol:
                raise ForgeError(f"merged model diverges from adapter model (max |dlogit| = {diff:.4g} > {tol}); refusing to export")
            notes.append(f"merge verified: max |dlogit| vs adapter model = {diff:.3g}")
        v, out = self._new_dir("merged")
        try:
            merged.save_pretrained(out, safe_serialization=True)
            self._ensure_tokenizer(out, tok)
            return self._finalize("merged", v, out, checkpoint, {"merge": {"dtype": prec, "max_abs_logit_diff": diff}}, notes)
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise

    # ------------------------------------------------------------------ verification
    @staticmethod
    def verify(path: str | Path) -> builtins.list[str]:
        """Re-hash every file against ``manifest.json``; returns a list of problems (empty = intact)."""
        d = Path(path)
        mf = d / "manifest.json"
        if not mf.exists():
            return [f"missing manifest.json in {d}"]
        problems: list[str] = []
        for f in read_json(mf).get("file_list", []):
            p = d / f["path"]
            if not p.exists():
                problems.append(f"missing file {f['path']}")
            elif p.stat().st_size != f["size"] or sha256_file(p) != f["sha256"]:
                problems.append(f"checksum mismatch: {f['path']}")
        if not _has_tokenizer(d):
            problems.append("tokenizer files are missing")
        return problems
