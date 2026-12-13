"""Data pipeline: ingest -> validate/normalize -> dedup -> leakage check -> split -> encode -> report.

Streaming and chunk-friendly: only 64-bit key hashes (dedup/leakage) and 4-byte length samples are
kept in memory; records flow to JSONL shards on disk. Every rejected record is written to
``rejected.jsonl`` with a reason code (nothing is dropped silently).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import tempfile
from array import array
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from pydantic import BaseModel, Field

from forgellm.config.root import ForgeConfig
from forgellm.data.formats import (
    ProcessResult,
    Reason,
    RecordProcessor,
    Rejection,
    dedup_key,
    leakage_key,
    split_key_text,
)
from forgellm.data.keyset import KeySet, make_keyset
from forgellm.data.quality import (
    DatasetSourceVersion,
    DatasetVersion,
    LengthAccumulator,
    QualityReport,
    SplitReport,
    histogram_edges,
)
from forgellm.data.readers import SourceInfo, describe_source, iter_raw
from forgellm.data.split import assign_split, load_hashes, save_hashes
from forgellm.errors import DataError
from forgellm.log import get_logger
from forgellm.tokenization.encoder import SFTEncoder
from forgellm.tokenization.loader import TokenizerBundle
from forgellm.tokenization.packing import pack_examples
from forgellm.tokenization.seq2seq import Seq2SeqEncoder
from forgellm.utils.hashing import canonical_json, sha256_obj
from forgellm.utils.io import robust_replace, write_json

log = get_logger("data")
SPLITS = ("train", "validation", "test")
ENCODED_FORMATS = {"chat", "instruction", "prompt_completion", "text"}
CACHE_FORMAT_VERSION = 2


class PreparedSplit(BaseModel):
    name: str
    canonical_path: str
    encoded_path: str | None = None
    packed_path: str | None = None
    count: int = 0
    encoded_count: int | None = None
    fingerprint: str | None = None


class PreparedData(BaseModel):
    directory: str
    fingerprint: str
    version: DatasetVersion
    report: QualityReport
    splits: dict[str, PreparedSplit] = Field(default_factory=dict)
    from_cache: bool = False
    encoded: bool = False
    gate_failure: str | None = None  # why this dataset must not be trained on (None = all quality gates passed)

    def training_path(self, split: str) -> Path | None:
        s = self.splits.get(split)
        if s is None:
            return None
        if split == "train" and s.packed_path:
            return Path(self.directory) / s.packed_path
        if self.encoded:
            return Path(self.directory) / s.encoded_path if s.encoded_path else None
        return Path(self.directory) / s.canonical_path

    def canonical(self, split: str) -> Path | None:
        s = self.splits.get(split)
        return Path(self.directory) / s.canonical_path if s else None

    def hashes(self, split: str) -> set[int]:
        return load_hashes(Path(self.directory) / "hashes" / f"{split}.u64")


class _SplitState:
    def __init__(self, name: str, root: Path, encode: bool) -> None:
        self.name = name
        self.rep = SplitReport(name=name)
        self.canon_path = root / "canonical" / f"{name}.jsonl"
        self.enc_path = root / "encoded" / f"{name}.jsonl" if encode else None
        self.canon_path.parent.mkdir(parents=True, exist_ok=True)
        self.canon_fh: IO[str] = open(self.canon_path, "w", encoding="utf-8", newline="\n")
        self.enc_fh: IO[str] | None = None
        if self.enc_path is not None:
            self.enc_path.parent.mkdir(parents=True, exist_ok=True)
            self.enc_fh = open(self.enc_path, "w", encoding="utf-8", newline="\n")
        self.sha = hashlib.sha256()
        self.keys: array = array("Q")
        self.char_len = LengthAccumulator()
        self.tok_len = LengthAccumulator()
        self.reasons: Counter[str] = Counter()
        self.unknown: Counter[str] = Counter()

    def close(self) -> None:
        self.canon_fh.close()
        if self.enc_fh:
            self.enc_fh.close()


class DataPipeline:
    def __init__(
        self,
        cfg: ForgeConfig,
        *,
        bundle: TokenizerBundle | None = None,
        storage_cfg: Any = None,
        progress: Callable[[str, int], None] | None = None,
        task: str = "causal_lm",
    ) -> None:
        self.cfg = cfg
        self.task = task  # causal_lm (tier 1) | seq2seq (tier 2)
        self.dcfg = cfg.dataset
        self.rules = cfg.dataset.quality
        self.bundle = bundle
        self.storage_cfg = storage_cfg if storage_cfg is not None else cfg.storage
        self.progress = progress
        self.fmt = self.dcfg.format
        self.encode = bundle is not None and self.fmt in ENCODED_FORMATS
        self.encoder: SFTEncoder | Seq2SeqEncoder | None = None
        if self.encode and bundle is not None:
            enc_cls = Seq2SeqEncoder if task == "seq2seq" else SFTEncoder
            self.encoder = enc_cls(bundle, self.dcfg, cfg.tokenizer, self.rules)
        self.processor = RecordProcessor(self.fmt, self.rules, self.dcfg.column_mapping)

    # ------------------------------------------------------------------ sources / cache
    def _sources(self) -> dict[str, str]:
        d = self.dcfg
        out = {"train": d.train_path}
        if d.validation_path:
            out["validation"] = d.validation_path
        if d.test_path:
            out["test"] = d.test_path
        return out

    def _describe(self) -> dict[str, SourceInfo]:
        return {
            role: describe_source(
                uri,
                file_format=self.dcfg.file_format,
                storage_cfg=self.storage_cfg,
                cache_dir=self.dcfg.cache_dir,
                hf_revision=self.dcfg.hf_revision,
            )
            for role, uri in self._sources().items()
        }

    def cache_key(self, sources: dict[str, SourceInfo]) -> str:
        d = self.dcfg.model_dump(mode="json", exclude={"cache_dir", "version", "train_path", "validation_path", "test_path"})
        tok_part: dict[str, Any] | None = None
        if self.encode and self.bundle is not None:
            t = self.cfg.tokenizer
            tok_part = {
                "fp": self.bundle.fingerprint,
                "add_eos": t.add_eos,
                "add_bos": t.add_bos,
                "assistant_mask": t.assistant_mask,
            }
        return sha256_obj(
            {
                "v": CACHE_FORMAT_VERSION,
                "task": self.task,
                "dataset": d,
                "sources": {r: s.fingerprint for r, s in sources.items()},
                "tokenizer": tok_part,
                "seed": self.cfg.split_seed,
            }
        )[:24]

    # ------------------------------------------------------------------ public API
    def expected_dir(self) -> Path:
        """Where ``prepare`` will place (or find) its output; used by non-main ranks to wait for rank 0."""
        return Path(self.dcfg.cache_dir) / "prepared" / self.cache_key(self._describe())

    def run(self, *, mode: str = "prepare", force: bool = False) -> PreparedData:
        """``prepare`` writes to (and reuses) the cache; ``validate`` works in a temp dir and discards it."""
        if self.fmt in ENCODED_FORMATS and self.encoder is not None and self.fmt != "text" and (
            self.dcfg.prompt_mode == "chat_template" or self.fmt == "chat"
        ):
            problems = self.encoder.self_test()
            if problems:
                raise DataError("chat template check failed:\n  - " + "\n  - ".join(problems))
        sources = self._describe()
        for role, s in sources.items():
            if not s.pinned:
                log.warning("Hugging Face dataset is not pinned to a revision", extra={"split": role, "uri": s.uri})
        key = self.cache_key(sources)
        cache_root = Path(self.dcfg.cache_dir)
        final = cache_root / "prepared" / key
        if mode == "prepare" and not force and (final / "_COMPLETE").exists():
            log.info("using cached prepared dataset", extra={"dir": str(final)})
            return self._load(final, from_cache=True)

        if mode == "validate":
            work = Path(tempfile.mkdtemp(prefix="forgellm-validate-"))
        else:
            work = cache_root / "prepared" / f"{key}.partial"
            if work.exists():
                shutil.rmtree(work)
            work.mkdir(parents=True)
        try:
            prepared, fatal = self._build(work, sources)
            if mode == "validate":
                # the report is returned (so the CLI can print it) with the gate verdict attached
                return prepared
            if fatal:
                # a failed build is NEVER marked complete: the next run re-validates and fails again.
                # It is kept (reports + rejected.jsonl) under <key>.failed for diagnosis.
                failed = cache_root / "prepared" / f"{key}.failed"
                if failed.exists():
                    shutil.rmtree(failed)
                robust_replace(work, failed)
                raise DataError(fatal, details={"report": str(failed / "quality_report.json")})
            if final.exists():
                shutil.rmtree(final)
            (work / "_COMPLETE").write_text(datetime.now(UTC).isoformat(), encoding="utf-8")
            robust_replace(work, final)
            return self._relocate(prepared, final)
        finally:
            if mode == "validate":
                shutil.rmtree(work, ignore_errors=True)

    # ------------------------------------------------------------------ build
    def _build(self, work: Path, sources: dict[str, SourceInfo]) -> tuple[PreparedData, str | None]:
        d, rules = self.dcfg, self.rules
        states = {n: _SplitState(n, work, self.encode) for n in SPLITS}
        rejected_fh = open(work / "rejected.jsonl", "w", encoding="utf-8", newline="\n")
        edges = histogram_edges(d.max_seq_length)
        report = QualityReport(
            dataset_format=self.fmt,
            tokenizer=self.bundle.name if self.bundle else None,
            max_seq_length=d.max_seq_length,
            leakage_policy=rules.leakage_policy,
        )
        eval_keys: dict[str, set[int]] = {"validation": set(), "test": set()}
        derived = {"validation": d.validation_split, "test": d.test_split}

        def reject(role: str, item_index: int, source: str, rej: Rejection, raw: Any = None) -> None:
            st = states[role]
            st.reasons[rej.reason.value] += 1
            if rej.reason == Reason.DUPLICATE:
                st.rep.duplicates += 1
            elif rej.reason == Reason.LEAKAGE:
                st.rep.leakage += 1
            elif rej.reason in {
                Reason.OVER_LENGTH,
                Reason.FULLY_MASKED,
                Reason.TEMPLATE_ERROR,
                Reason.UNDER_MIN_TOKENS,
            }:
                st.rep.encode_rejected += 1
            else:
                st.rep.invalid += 1
            preview = canonical_json(raw)[:500] if raw is not None else None
            rejected_fh.write(
                json.dumps(
                    {"split": role, "source": source, "index": item_index, "reason": rej.reason.value, "detail": rej.detail, "record": preview},
                    ensure_ascii=False,
                )
                + "\n"
            )

        keysets: list[KeySet] = []
        try:
            # eval splits first so their keys exist when train is checked for leakage
            for role in ("test", "validation", "train"):
                uri = sources.get(role)
                if uri is None:
                    continue
                st = states[role]
                st.rep.source = uri.uri
                seen = make_keyset(rules.dedup_backend, work / f"dedup_{role}.sqlite")
                keysets.append(seen)
                for item in iter_raw(
                    uri.uri,
                    file_format=d.file_format,
                    storage_cfg=self.storage_cfg,
                    cache_dir=d.cache_dir,
                    hf_revision=d.hf_revision,
                    hf_config_name=d.hf_config_name,
                    chunk_size=d.chunk_size,
                    max_samples=d.max_samples,
                ):
                    st.rep.total += 1
                    if self.progress and st.rep.total % d.chunk_size == 0:
                        self.progress(role, st.rep.total)
                    if item.error:
                        reject(role, item.index, item.source, Rejection(Reason.PARSE_ERROR, item.error))
                        continue
                    res: ProcessResult = self.processor.process(item.data)
                    for u in res.unknown_fields:
                        st.unknown[u] += 1
                    if res.rejection or res.record is None:
                        reject(role, item.index, item.source, res.rejection or Rejection(Reason.EMPTY_RECORD), item.data)
                        continue
                    rec = res.record
                    if rules.dedup != "none":
                        dk = dedup_key(rec, rules.dedup)
                        if not seen.add_new(dk):
                            reject(role, item.index, item.source, Rejection(Reason.DUPLICATE, f"duplicate of an earlier {role} record"), rec)
                            continue
                    lk = leakage_key(rec)
                    target = role
                    if role == "train" and (derived["validation"] > 0 or derived["test"] > 0):
                        target = assign_split(split_key_text(rec), self.cfg.split_seed, derived["validation"], derived["test"])
                    if role == "train" and target == "train":
                        hit = [s for s in ("validation", "test") if lk in eval_keys[s]]
                        if hit:
                            report.cross_split_overlap[f"train&{'+'.join(hit)}"] = report.cross_split_overlap.get(f"train&{'+'.join(hit)}", 0) + 1
                            if rules.leakage_policy != "warn":
                                reject(role, item.index, item.source, Rejection(Reason.LEAKAGE, f"identical (case/space-insensitive) to a {'/'.join(hit)} record"), rec)
                                continue
                    if target in eval_keys:
                        eval_keys[target].add(lk)
                    self._accept(states[target], rec, lk, edges, reject, role, item)
        finally:
            for ks in keysets:
                ks.close()
            rejected_fh.close()
            for st in states.values():
                st.close()

        return self._finalize(work, sources, states, report, edges)

    def _accept(self, st: _SplitState, rec: dict[str, Any], lk: int, edges: list[int], reject: Any, role: str, item: Any) -> None:
        line = canonical_json(rec)
        st.rep.valid += 1
        st.canon_fh.write(line + "\n")
        st.sha.update(line.encode("utf-8"))
        st.sha.update(b"\n")
        st.keys.append(lk)
        nbytes = len(line.encode("utf-8"))
        st.rep.estimated_size_bytes += nbytes
        st.char_len.add(len(line))
        if self.encoder is not None:
            out = self.encoder.encode(rec, self.fmt)
            st.tok_len.add(out.n_tokens)
            if out.rejection is not None:
                reject(st.name, item.index, item.source, out.rejection, rec)
                return
            if out.truncated:
                st.rep.truncated += 1
            if out.fully_masked:
                st.rep.fully_masked += 1
            for ex in out.examples:
                assert st.enc_fh is not None
                st.enc_fh.write(json.dumps(ex) + "\n")
                st.rep.encoded += 1
        elif self.bundle is not None and self.fmt in {"preference", "kto"}:
            tok = self.bundle.tokenizer
            if self.fmt == "preference":
                n = len(tok(rec["prompt"], add_special_tokens=False)["input_ids"]) + max(
                    len(tok(rec["chosen"], add_special_tokens=False)["input_ids"]),
                    len(tok(rec["rejected"], add_special_tokens=False)["input_ids"]),
                )
            else:
                n = len(tok(rec["prompt"] + rec["completion"], add_special_tokens=False)["input_ids"])
            st.tok_len.add(n)

    def _finalize(
        self,
        work: Path,
        sources: dict[str, SourceInfo],
        states: dict[str, _SplitState],
        report: QualityReport,
        edges: list[int],
    ) -> tuple[PreparedData, str | None]:
        d, rules = self.dcfg, self.rules
        prepared_splits: dict[str, PreparedSplit] = {}
        split_fps: dict[str, str] = {}
        for name, st in states.items():
            derived_split = name != "train" and name not in sources and (
                (name == "validation" and d.validation_split > 0) or (name == "test" and d.test_split > 0)
            )
            if name not in sources and not derived_split:
                for p in (st.canon_path, st.enc_path):
                    if p is not None and p.exists():
                        p.unlink()
                continue
            rep = st.rep
            rep.rejection_reasons = dict(st.reasons)
            rep.unknown_fields = dict(st.unknown)
            rep.char_length = st.char_len.stats()
            if len(st.tok_len):
                rep.token_length = st.tok_len.stats()
                rep.token_histogram = st.tok_len.histogram(edges)
                rep.estimated_tokens = rep.token_length.total
            rep.fingerprint = st.sha.hexdigest()
            split_fps[name] = rep.fingerprint
            save_hashes(work / "hashes" / f"{name}.u64", st.keys)
            ps = PreparedSplit(
                name=name,
                canonical_path=f"canonical/{name}.jsonl",
                encoded_path=f"encoded/{name}.jsonl" if st.enc_path else None,
                count=rep.valid,
                encoded_count=rep.encoded if st.enc_path else None,
                fingerprint=rep.fingerprint,
            )
            if name == "train" and d.packing and st.enc_path is not None:
                ps.packed_path = "encoded/train.packed.jsonl"
                assert ps.encoded_path is not None
                rep.packed_sequences = self._pack(work / ps.encoded_path, work / ps.packed_path)
            prepared_splits[name] = ps
            report.splits[name] = rep

        if self.bundle is None:
            report.warnings.append("no tokenizer was loaded: token statistics unavailable (character lengths only)")
        rules_hash = sha256_obj(rules.model_dump(mode="json") | {"format": self.fmt, "mapping": d.column_mapping})
        fingerprint = sha256_obj({"format": self.fmt, "splits": split_fps, "rules": rules_hash})
        version = DatasetVersion(
            version=d.version or f"auto-{fingerprint[:12]}",
            fingerprint=fingerprint,
            format=self.fmt,
            created_at=datetime.now(UTC).isoformat(),
            split_fingerprints=split_fps,
            split_counts={n: s.valid for n, s in report.splits.items()},
            sources={
                r: DatasetSourceVersion(uri=s.uri, kind=s.kind, fingerprint=s.fingerprint, size_bytes=s.size_bytes, pinned=s.pinned)
                for r, s in sources.items()
            },
            rules_hash=rules_hash,
            tokenizer_fingerprint=self.bundle.fingerprint if self.bundle and self.encode else None,
        )
        report.fingerprint, report.version = fingerprint, version.version

        # ---- gate checks (reports are written first, then the failure is raised)
        fatal: str | None = None
        train = report.splits.get("train")
        rows = sum(s.total for s in report.splits.values())
        bad = sum(s.invalid for s in report.splits.values())
        if train is None or train.valid == 0:
            fatal = "no valid training records remain after validation (see rejected.jsonl)"
        elif rows and bad / rows > rules.max_invalid_fraction:
            fatal = (
                f"{bad}/{rows} records ({bad / rows:.1%}) are invalid, above quality.max_invalid_fraction "
                f"({rules.max_invalid_fraction:.1%}); top reasons: {dict(Counter(report.rejection_totals()).most_common(3))}"
            )
        elif train.valid < rules.min_valid_records:
            fatal = f"only {train.valid} valid training records (< quality.min_valid_records={rules.min_valid_records})"
        if fatal is None and rules.leakage_policy == "error" and report.cross_split_overlap:
            fatal = f"train/evaluation leakage detected: {report.cross_split_overlap} (quality.leakage_policy: error)"
        if fatal is None:
            tot = report.rejection_totals()
            if self.dcfg.truncation == "error" and tot.get(Reason.OVER_LENGTH.value, 0):
                fatal = f"{tot[Reason.OVER_LENGTH.value]} record(s) exceed max_seq_length and dataset.truncation is 'error'"
            elif rules.on_fully_masked == "error" and tot.get(Reason.FULLY_MASKED.value, 0):
                fatal = f"{tot[Reason.FULLY_MASKED.value]} record(s) have no target tokens and quality.on_fully_masked is 'error'"
        if self.encoder is not None and self.encoder.anchor_fallbacks:
            report.warnings.append(
                f"{self.encoder.anchor_fallbacks} record(s) used the content_anchor loss-mask strategy because the chat "
                "template re-renders earlier turns differently (role headers are not trained; end-of-turn tokens are)"
            )
        if self.encoder is not None and train is not None and train.truncated:
            report.warnings.append(f"{train.truncated} training example(s) were truncated to {d.max_seq_length} tokens")
        if train is not None and train.fully_masked:
            report.warnings.append(f"{train.fully_masked} training example(s) had all labels masked (policy: {rules.on_fully_masked})")
        if self.encoder is not None and train is not None and train.encoded == 0 and train.valid > 0:
            fatal = fatal or "no training example survived tokenization (see rejected.jsonl for reasons)"

        write_json(work / "quality_report.json", report.model_dump(mode="json") | {"summary": report.summary()})
        write_json(work / "dataset_version.json", version.model_dump(mode="json"))
        prepared = PreparedData(
            directory=str(work),
            fingerprint=fingerprint,
            version=version,
            report=report,
            splits=prepared_splits,
            encoded=self.encode,
            gate_failure=fatal,
        )
        write_json(work / "prepared.json", prepared.model_dump(mode="json"))
        return prepared, fatal

    # ------------------------------------------------------------------ helpers
    def _pack(self, src: Path, dst: Path) -> int:
        def stream() -> Any:
            with open(src, encoding="utf-8") as fh:
                for line in fh:
                    yield json.loads(line)

        n = 0
        with open(dst, "w", encoding="utf-8", newline="\n") as out:
            for ex in pack_examples(stream(), self.dcfg.max_seq_length):
                out.write(json.dumps(ex) + "\n")
                n += 1
        return n

    @staticmethod
    def _relocate(p: PreparedData, final: Path) -> PreparedData:
        q = p.model_copy(update={"directory": str(final)})
        with contextlib.suppress(OSError):
            write_json(final / "prepared.json", q.model_dump(mode="json"))
        return q

    @staticmethod
    def _load(directory: Path, *, from_cache: bool) -> PreparedData:
        data = json.loads((directory / "prepared.json").read_text(encoding="utf-8"))
        data["directory"] = str(directory)
        data["from_cache"] = from_cache
        return PreparedData.model_validate(data)


def load_prepared(directory: str | Path) -> PreparedData:
    return DataPipeline._load(Path(directory), from_cache=True)
