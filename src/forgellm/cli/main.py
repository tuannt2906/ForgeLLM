"""``finetune`` / ``forgellm`` command line interface (Typer)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.markup import escape

from forgellm import __version__
from forgellm.cli import render
from forgellm.errors import ExitCode, ForgeError
from forgellm.log import configure_stdio_utf8, get_logger, setup_logging

app = typer.Typer(
    name="finetune",
    help="ForgeLLM - universal LLM fine-tuning framework. Run `finetune doctor` first.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
log = get_logger("cli")

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="YAML configuration file", exists=False)]
SetOpt = Annotated[list[str], typer.Option("--set", help="Override a config value: section.key=value (repeatable)")]
RunIdOpt = Annotated[str, typer.Option("--run-id", help="Run ID (or path to a run directory)")]
JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable JSON on stdout")]


class State:
    runs_dir: str | None = None


def _version(value: bool) -> None:
    if value:
        typer.echo(f"forgellm {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    runs_dir: Annotated[str | None, typer.Option("--runs-dir", envvar="FORGELLM_RUNS_DIR", help="Run registry directory (default ./runs)")] = None,
    log_level: Annotated[str, typer.Option("--log-level", help="DEBUG|INFO|WARNING|ERROR")] = "INFO",
    log_format: Annotated[str, typer.Option("--log-format", help="console|json")] = "console",
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True, help="Show version")] = False,
) -> None:
    configure_stdio_utf8()
    setup_logging(log_level, log_format)
    State.runs_dir = runs_dir


def _load(config: Path, sets: list[str] | None) -> Any:
    from forgellm.config import load_config

    return load_config(config, sets or [])


def _registry_note(c: Any) -> None:
    from forgellm.experiments.records import resolve_runs_dir

    c.print(f"[dim]run registry: {resolve_runs_dir(State.runs_dir)}[/dim]")


# ============================================================================= environment
@app.command("doctor")
def doctor(
    as_json: JsonOpt = False,
    strict: Annotated[bool, typer.Option("--strict", help="Exit non-zero on warnings too")] = False,
    path: Annotated[Path, typer.Option("--path", help="Directory whose free disk space is reported")] = Path("."),
) -> None:
    """Inspect hardware, drivers and libraries; report what can run on this machine."""
    from forgellm import sdk
    from forgellm.checks import CheckReport

    with render.stdout_to_stderr(as_json):
        info = sdk.doctor(path)
    rep = CheckReport.model_validate(info["checks"])
    if as_json:
        render.print_json(info)
    else:
        c = render.console()
        s = info["system"]
        c.print(f"[bold]ForgeLLM {info['forgellm_version']}[/bold]  python {s['python_version']}  {s['os']}")
        c.print(f"CPU: {s['cpu_model']} ({s['cpu_physical_cores']}c/{s['cpu_logical_cores']}t)  RAM: {s['ram_available_gb']}/{s['ram_total_gb']} GB")
        c.print(f"GPUs: {len(s['gpus'])}  driver: {s['driver_version']}  nvidia-smi CUDA: {s['nvidia_smi_cuda_version']}  "
                f"torch: {s['torch_version']} (CUDA build {s['torch_cuda_build']}, available={s['torch_cuda_available']})")
        render.print_checks(c, rep, "doctor")
        _registry_note(c)
    if not rep.ok or (strict and rep.warnings):
        raise typer.Exit(ExitCode.PREFLIGHT)


@app.command("inspect-model")
def inspect_model(
    model: Annotated[str, typer.Option("--model", help="Hugging Face model id or local directory")],
    revision: Annotated[str | None, typer.Option("--revision")] = None,
    trust_remote_code: Annotated[bool, typer.Option("--trust-remote-code", help="Explicit opt-in to run repository code")] = False,
    offline: Annotated[bool, typer.Option("--offline", help="Never touch the network")] = False,
    validate: Annotated[bool, typer.Option("--validate/--no-validate", help="Meta-device structural validation")] = True,
    budget_gb: Annotated[float | None, typer.Option("--budget-gb", help="VRAM budget for memory estimates")] = None,
    seq_len: Annotated[int, typer.Option("--seq-len")] = 2048,
    batch_size: Annotated[int, typer.Option("--batch-size")] = 1,
    as_json: JsonOpt = False,
) -> None:
    """Compatibility report for a model: family, capabilities, LoRA targets, memory estimates."""
    from forgellm import sdk

    with render.stdout_to_stderr(as_json):
        rep = sdk.inspect_model(model, revision=revision, trust_remote_code=trust_remote_code, offline=offline,
                                validate=validate, budget_gb=budget_gb, seq_len=seq_len, batch_size=batch_size)
    if as_json:
        render.print_json(rep.model_dump(mode="json"))
    else:
        c = render.console()
        c.print(f"[bold]{rep.name_or_path}[/bold]  type={rep.model_type}  family={rep.family}  tier={rep.tier}  support=[bold]{rep.support_level}[/bold]")
        if rep.n_params:
            c.print(f"parameters: {rep.n_params / 1e9:.3f}B  LoRA targets: {rep.lora_targets}  structure validated: {rep.structure_validated}")
        if rep.memory_estimates:
            from rich.table import Table

            t = Table(title=f"Estimated training memory (batch={batch_size}, seq={seq_len}, grad-ckpt on) - LOW confidence")
            for col in ("method", "total GB", "weights", "grads", "optimizer", "activations", "logits", "verdict"):
                t.add_column(col, justify="right" if col != "method" else "left")
            for m, e in rep.memory_estimates.items():
                g = e.as_gb()
                t.add_row(m, f"{g['total']:.1f}", f"{g['weights']:.1f}", f"{g['gradients']:.2f}", f"{g['optimizer']:.2f}",
                          f"{g['activations']:.1f}", f"{g['logits']:.1f}", e.verdict)
            c.print(t)
        render.print_checks(c, rep.checks, "model checks")
        c.print(f"[dim]{rep.caveat}[/dim]")
    if not rep.checks.ok:
        raise typer.Exit(ExitCode.MODEL)


@app.command("list-models")
def list_models(as_json: JsonOpt = False) -> None:
    """Registered model families and their declared capabilities."""
    from forgellm.models import default_registry

    caps = [a.capabilities for a in default_registry().adapters()]
    if as_json:
        render.print_json([c.model_dump(mode="json") for c in caps])
        return
    from rich.table import Table

    t = Table(title="Model families (capabilities are DECLARED; use inspect-model --validate for evidence)")
    for col in ("family", "tier", "model_types", "methods", "LoRA targets"):
        t.add_column(col, overflow="fold")
    for c_ in caps:
        t.add_row(c_.family, str(c_.tier), ", ".join(c_.model_types), ", ".join(c_.training_methods) or "-", ", ".join(c_.lora_target_modules) or "-")
    render.console().print(t)


# ============================================================================= config & data
@app.command("init")
def init(
    model: Annotated[str, typer.Option("--model", help="Hugging Face model id or local directory")],
    train: Annotated[str, typer.Option("--train", help="Training data: path or s3:// hdfs:// hf:// URI")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Where to write the YAML")] = Path("finetune.yaml"),
    data_format: Annotated[str, typer.Option("--format", help="chat | instruction | prompt_completion | preference | kto | text")] = "chat",
    validation: Annotated[str | None, typer.Option("--validation")] = None,
    test: Annotated[str | None, typer.Option("--test")] = None,
    objective: Annotated[str, typer.Option("--objective", help="sft | cpt | dpo | orpo | kto")] = "sft",
    method: Annotated[str, typer.Option("--method", help="auto | lora | qlora | full (auto never picks full)")] = "auto",
    name: Annotated[str | None, typer.Option("--name")] = None,
    seq_len: Annotated[int, typer.Option("--seq-len")] = 2048,
    revision: Annotated[str | None, typer.Option("--revision")] = None,
    pin_revision: Annotated[bool, typer.Option("--pin-revision/--no-pin-revision", help="Resolve the Hub revision to a commit hash")] = True,
    offline: Annotated[bool, typer.Option("--offline")] = False,
    trust_remote_code: Annotated[bool, typer.Option("--trust-remote-code")] = False,
    output_dir: Annotated[str | None, typer.Option("--output-dir")] = None,
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file")] = False,
    as_json: JsonOpt = False,
) -> None:
    """Generate a validated config for MODEL + dataset from the detected hardware (then run `train --dry-run`)."""
    from forgellm import sdk

    with render.stdout_to_stderr(as_json):
        res = sdk.init_config(
            model=model, train=train, data_format=data_format, validation=validation, test=test, objective=objective,
            method=method, name=name, seq_len=seq_len, revision=revision, pin_revision=pin_revision, offline=offline,
            trust_remote_code=trust_remote_code, output_dir=output_dir, write_to=out, force=force,
        )
    if as_json:
        render.print_json({k: v for k, v in res.items() if k != "yaml"})
        return
    c = render.console()
    c.print(f"[bold]wrote[/bold] {res['path']}  (method: [bold]{res['method']}[/bold], memory estimate fits: {res['fits']})")
    for n in res["notes"]:
        c.print(f"  - {escape(n)}")
    c.print(f"next: [bold]finetune train -c {res['path']} --dry-run[/bold]")


@app.command("show-config")
def show_config(config: ConfigOpt, sets: SetOpt = [], as_json: JsonOpt = False) -> None:  # noqa: B006
    """Print the fully resolved configuration (no hidden defaults) and its hash."""
    cfg = _load(config, sets)
    data = cfg.to_dict()
    if as_json:
        render.print_json({"config_hash": cfg.config_hash(), "config": data})
    else:
        sys.stdout.write(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        render.console(stderr=True).print(f"[dim]config hash: {cfg.config_hash()}[/dim]")


@app.command("validate-data")
def validate_data(
    config: ConfigOpt,
    sets: SetOpt = [],  # noqa: B006
    tokenize: Annotated[bool, typer.Option("--tokenize/--no-tokenize", help="Load the tokenizer for token statistics")] = True,
    report: Annotated[Path | None, typer.Option("--report", help="Write the quality report JSON here")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Validate the dataset (schema, nulls, duplicates, leakage, lengths) without writing a cache."""
    from forgellm import sdk
    from forgellm.utils.io import write_json

    cfg = _load(config, sets)
    c = render.console(stderr=True)
    with c.status("validating dataset..."), render.stdout_to_stderr(as_json):
        prepared = sdk.validate_data(cfg, tokenize=tokenize)
    rep = prepared.report
    payload = rep.model_dump(mode="json") | {"summary": rep.summary(), "gate_failure": prepared.gate_failure}
    if report:
        write_json(report, payload)
    if as_json:
        render.print_json(payload)
    else:
        render.print_quality_report(render.console(), rep)
        if prepared.gate_failure:
            render.console().print(f"[bold red]DATA GATE FAILED:[/bold red] {escape(prepared.gate_failure)}")
    if prepared.gate_failure:  # same verdict `train` would reach: validate-data must not exit 0 on data train rejects
        sys.stderr.write(f"error (DataError): {prepared.gate_failure}\n")
        raise typer.Exit(ExitCode.DATA)


@app.command("prepare-data")
def prepare_data(
    config: ConfigOpt,
    sets: SetOpt = [],  # noqa: B006
    force: Annotated[bool, typer.Option("--force", help="Rebuild even if a cached result exists")] = False,
    as_json: JsonOpt = False,
) -> None:
    """Validate, normalise, split, tokenize and cache the dataset for training."""
    from forgellm import sdk

    cfg = _load(config, sets)
    c = render.console(stderr=True)
    with c.status("preparing dataset..."), render.stdout_to_stderr(as_json):
        prepared = sdk.prepare_data(cfg, force=force)
    if as_json:
        render.print_json(prepared.model_dump(mode="json"))
        return
    out = render.console()
    render.print_quality_report(out, prepared.report)
    out.print(f"prepared dataset: [bold]{prepared.directory}[/bold] ({'cache hit' if prepared.from_cache else 'built'})")


# ============================================================================= training lifecycle
@app.command("train")
def train(
    config: ConfigOpt,
    sets: SetOpt = [],  # noqa: B006
    run_id: Annotated[str | None, typer.Option("--run-id", help="Explicit run ID (required for multi-process launches)")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Only validate config + hardware + model; do not train")] = False,
    print_config: Annotated[bool, typer.Option("--print-config", help="Print the resolved config first")] = False,
    as_json: JsonOpt = False,
) -> None:
    """Train a model (config -> preflight -> data -> training -> evaluation -> export)."""
    from forgellm import sdk

    cfg = _load(config, sets)
    c = render.console(stderr=True)
    if print_config:
        sys.stderr.write(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True))
    _registry_note(c)
    if dry_run:
        pf = sdk.preflight(cfg, runs_dir=State.runs_dir)
        render.print_checks(render.console(), pf.report, "preflight")
        if pf.memory:
            g = pf.memory.as_gb()
            render.console().print(f"memory estimate: {g['total']:.1f} GB of {g['budget']:.1f} GB budget -> {pf.memory.verdict} (confidence {pf.memory.confidence})")
        raise typer.Exit(ExitCode.OK if pf.ok else ExitCode.PREFLIGHT)
    with render.stdout_to_stderr(as_json):
        rec = sdk.train(cfg, run_id=run_id, runs_dir=State.runs_dir)
    _print_run_outcome(rec, as_json)


@app.command("resume")
def resume(
    run_id: RunIdOpt,
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint", help="Explicit checkpoint directory")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Resume an interrupted or failed run from its last complete checkpoint."""
    from forgellm import sdk

    _registry_note(render.console(stderr=True))
    with render.stdout_to_stderr(as_json):
        rec = sdk.resume(run_id, checkpoint=checkpoint, runs_dir=State.runs_dir)
    _print_run_outcome(rec, as_json)


def _print_run_outcome(rec: Any, as_json: bool) -> None:
    if as_json:
        render.print_json(rec.model_dump(mode="json"))
    else:
        c = render.console()
        style = {"completed": "green", "interrupted": "yellow", "failed": "red"}.get(rec.status, "white")
        c.print(f"Run ID: [bold]{rec.run_id}[/bold]  status: [{style}]{rec.status}[/{style}]  steps: {rec.global_step}  "
                f"train_loss: {render.fmt_float(rec.train_loss)}  eval_loss: {render.fmt_float(rec.eval_loss)}")
        c.print(f"run dir: {rec.run_dir}")
        if rec.last_checkpoint:
            c.print(f"last checkpoint: {rec.last_checkpoint}")
        if rec.evaluation_report:
            c.print(f"evaluation report: {rec.evaluation_report}")
        for kind, paths in rec.artifact_paths.items():
            c.print(f"artifact ({kind}): {paths[-1]}")
        if rec.status == "interrupted":
            c.print(f"resume with: [bold]finetune resume --run-id {rec.run_id}[/bold]")
    if rec.status == "interrupted":
        raise typer.Exit(ExitCode.INTERRUPTED)
    if rec.status == "failed":
        raise typer.Exit(ExitCode.TRAINING)


@app.command("evaluate")
def evaluate(
    run_id: RunIdOpt,
    which: Annotated[str, typer.Option("--which", help="best | last | auto")] = "auto",
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
    eval_data: Annotated[list[str], typer.Option("--eval-data", help="Extra evaluation set: name=path (repeatable)")] = [],  # noqa: B006
    eval_format: Annotated[str | None, typer.Option("--eval-format", help="Format of the --eval-data sets, e.g. multiple_choice (default: dataset.format)")] = None,
    compare: Annotated[bool | None, typer.Option("--compare/--no-compare", help="Compare against the base model")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Evaluate a run's checkpoint (loss, perplexity, generations, before/after comparison)."""
    from forgellm import sdk

    pairs: list[tuple[str, str]] = []
    for item in eval_data:
        if "=" not in item:
            raise typer.BadParameter(f"--eval-data expects name=path, got '{item}'")
        n, p = item.split("=", 1)
        pairs.append((n, p))
    _registry_note(render.console(stderr=True))
    with render.stdout_to_stderr(as_json):
        rep = sdk.evaluate(run_id, which=which, checkpoint=checkpoint, eval_data=pairs, compare_with_base=compare, eval_format=eval_format, runs_dir=State.runs_dir)
    data = rep.model_dump(mode="json")
    if as_json:
        render.print_json(data)
        return
    from rich.table import Table

    c = render.console()
    t = Table(title=f"Evaluation of {rep.run_id} ({rep.checkpoint})")
    for col in ("set", "n", "tokens", "loss", "perplexity", "base loss", "delta loss", "text metrics"):
        t.add_column(col, justify="right" if col != "set" else "left")
    for name, r in rep.tuned.items():
        b = rep.base[name] if rep.base and name in rep.base else None
        cmp = rep.comparison.get(name, {}).get("loss", {})
        t.add_row(name, str(r.n_evaluated), str(r.target_tokens), render.fmt_float(r.loss), render.fmt_float(r.perplexity, 2),
                  render.fmt_float(b.loss if b else None), render.fmt_float(cmp.get("delta")),
                  ", ".join(f"{k}={v:.3f}" for k, v in r.text_metrics.items()) or "-")
    c.print(t)
    for cv in rep.caveats[:2]:
        c.print(f"[dim]note: {cv}[/dim]")
    saved = sdk.list_runs(State.runs_dir)
    path = next((r.evaluation_report for r in saved if r.run_id == rep.run_id), None)
    c.print(f"report: {path}")


@app.command("export")
def export(
    run_id: RunIdOpt,
    fmt: Annotated[str, typer.Option("--format", help="adapter | merged | full")] = "adapter",
    which: Annotated[str, typer.Option("--which", help="best | last | auto")] = "auto",
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Export a versioned artifact (LoRA adapter, merged model or full model) with tokenizer + metadata."""
    from forgellm import sdk

    _registry_note(render.console(stderr=True))
    with render.stdout_to_stderr(as_json):
        ref = sdk.export(run_id, fmt, which=which, checkpoint=checkpoint, runs_dir=State.runs_dir)
    if as_json:
        render.print_json(ref.model_dump(mode="json"))
    else:
        c = render.console()
        c.print(f"exported [bold]{ref.artifact_id}[/bold] -> {ref.path}  ({ref.files} files, {ref.total_bytes / 2**20:.1f} MB)")
        for n in ref.notes:
            c.print(f"[dim]{n}[/dim]")


@app.command("generate")
def generate(
    run_id: Annotated[str | None, typer.Option("--run-id", help="Use a run's best/last checkpoint")] = None,
    artifact: Annotated[Path | None, typer.Option("--artifact", help="Use an exported artifact directory (adapter, merged or full)")] = None,
    prompt: Annotated[list[str], typer.Option("--prompt", "-p", help="Prompt (repeatable)")] = [],  # noqa: B006
    prompt_file: Annotated[Path | None, typer.Option("--prompt-file", help="Text file with one prompt per line")] = None,
    system: Annotated[str | None, typer.Option("--system", help="System message")] = None,
    which: Annotated[str, typer.Option("--which", help="best | last | auto (with --run-id)")] = "auto",
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens")] = 128,
    temperature: Annotated[float, typer.Option("--temperature", help="0 = greedy (reproducible)")] = 0.0,
    compare_base: Annotated[bool, typer.Option("--compare-base", help="Also generate with the base model")] = False,
    as_json: JsonOpt = False,
) -> None:
    """Try a fine-tuned model: generate from a run's checkpoint or from an exported artifact."""
    from forgellm import sdk

    prompts = list(prompt)
    if prompt_file is not None:
        prompts += [ln.strip() for ln in prompt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    _registry_note(render.console(stderr=True))
    with render.stdout_to_stderr(as_json):
        results = sdk.generate(
            prompts, run_id=run_id, artifact=artifact, system=system, which=which, checkpoint=checkpoint,
            max_new_tokens=max_new_tokens, temperature=temperature, compare_base=compare_base, runs_dir=State.runs_dir,
        )
    if as_json:
        render.print_json(results)
        return
    c = render.console()
    for r in results:
        c.print(f"[bold]> {escape(r['prompt'])}[/bold]")
        c.print(escape(r["generation"]))
        if "base_generation" in r:
            c.print(f"[dim]base model:[/dim] {escape(r['base_generation'])}")
        c.print()


@app.command("reproduce")
def reproduce(
    run_id: RunIdOpt,
    new_run_id: Annotated[str | None, typer.Option("--new-run-id")] = None,
    tolerance: Annotated[float, typer.Option("--tolerance", help="Relative tolerance for final losses (GPU kernels may need ~1e-2)")] = 1e-3,
    as_json: JsonOpt = False,
) -> None:
    """Re-run a completed run from its recorded config and report whether the results reproduce."""
    from forgellm import sdk

    _registry_note(render.console(stderr=True))
    with render.stdout_to_stderr(as_json):
        res = sdk.reproduce(run_id, new_run_id=new_run_id, tolerance=tolerance, runs_dir=State.runs_dir)
    if as_json:
        render.print_json(res)
    else:
        c = render.console()
        verdict = "[green]REPRODUCED[/green]" if res["reproduced"] else "[red]NOT reproduced[/red]"
        c.print(f"{verdict}: {res['original_run_id']} -> {res['new_run_id']}  (tolerance {res['tolerance']:g})")
        c.print("inputs identical: " + ", ".join(f"{k}={'yes' if v else 'NO'}" for k, v in res["inputs_identical"].items()))
        for k, v in res["software_differences"].items():
            c.print(f"  library {k}: {v['original']} -> {v['new']}")
        for k, v in res["metrics"].items():
            c.print(f"  {k}: {render.fmt_float(v['original'], 6)} vs {render.fmt_float(v['new'], 6)}  within tolerance: {v['within_tolerance']}")
    if not res["reproduced"]:
        raise typer.Exit(ExitCode.NOT_REPRODUCED)


@app.command("inspect-run")
def inspect_run(run_id: RunIdOpt, as_json: JsonOpt = False) -> None:
    """Show everything recorded about a run: config, hardware, dataset, metrics, checkpoints, artifacts."""
    from forgellm import sdk

    info = sdk.inspect_run(run_id, runs_dir=State.runs_dir)
    if as_json:
        render.print_json(info)
        return
    r = info["record"]
    c = render.console()
    c.print(f"[bold]{r['run_id']}[/bold]  status={r['status']}  experiment={r['experiment_name']}  kind={r['kind']}")
    c.print(f"model: {r['model_id']} @ {r['model_revision']} ({r['model_family']})  seed={r['seed']}  git={r['git_commit']}")
    c.print(f"dataset: version={r['dataset_version']} fingerprint={str(r['dataset_fingerprint'])[:16]}...  tokenizer={str(r['tokenizer_fingerprint'])[:16]}...")
    c.print(f"hardware: profile={r['hardware_profile']} {r['resolved_hardware']}  GPUs={[g['name'] for g in r['gpu_info']]}")
    c.print(f"time: {r['start_time']} -> {r['end_time']}  duration={r['duration_s']}s  resumes={r['resume_count']}")
    c.print(f"steps={r['global_step']} train_loss={render.fmt_float(r['train_loss'])} eval_loss={render.fmt_float(r['eval_loss'])} best_eval_loss={render.fmt_float(r['best_eval_loss'])}")
    if r["eval_metrics"]:
        c.print("eval metrics: " + ", ".join(f"{k}={render.fmt_float(v)}" for k, v in r["eval_metrics"].items()))
    c.print(f"run dir: {info['run_dir']}")
    for ck in info["checkpoints"]:
        c.print(f"  checkpoint step {ck['step']:>6}  {ck['path']}  resumable={ck['resumable']}")
    if info["incomplete_checkpoints"]:
        c.print(f"[yellow]incomplete checkpoints (ignored): {info['incomplete_checkpoints']}[/yellow]")
    for a in info["artifacts"]:
        c.print(f"  artifact {a['artifact_id']}  {a['path']}")
    if r["failure"]:
        c.print(f"[red]failure: {r['failure']['type']}: {r['failure']['message'][:300]}[/red]  resumable={r['failure']['resumable']}")
    c.print(f"[dim]config hash {r['config_hash']}; config stored in {info['run_dir']}/config.resolved.yaml[/dim]")


@app.command("list-runs")
def list_runs(as_json: JsonOpt = False, limit: Annotated[int, typer.Option("--limit")] = 50) -> None:
    """List runs in the registry."""
    from forgellm import sdk

    runs = sdk.list_runs(State.runs_dir)[-limit:]
    if as_json:
        render.print_json([r.model_dump(mode="json") for r in runs])
        return
    c = render.console()
    _registry_note(c)
    from rich.table import Table

    t = Table(title=f"{len(runs)} run(s)")
    for col in ("run id", "experiment", "kind", "status", "step", "train loss", "eval loss", "started", "duration"):
        t.add_column(col)
    for r in runs:
        t.add_row(r.run_id, r.experiment_name, r.kind, r.status, str(r.global_step), render.fmt_float(r.train_loss),
                  render.fmt_float(r.eval_loss), r.start_time or "-", f"{r.duration_s:.0f}s" if r.duration_s else "-")
    c.print(t)


@app.command("benchmark")
def benchmark(
    config: ConfigOpt,
    sets: SetOpt = [],  # noqa: B006
    steps: Annotated[int, typer.Option("--steps", help="Optimizer steps to measure")] = 10,
    profile: Annotated[bool, typer.Option("--profile", help="Also record a torch.profiler trace and the heaviest operators")] = False,
    as_json: JsonOpt = False,
) -> None:
    """Short real run: throughput (tokens/s), step time, peak memory vs. the estimate."""
    from forgellm import sdk

    cfg = _load(config, sets)
    with render.stdout_to_stderr(as_json):
        rep = sdk.benchmark(cfg, steps=steps, runs_dir=State.runs_dir, profile=profile)
    if as_json:
        render.print_json(rep)
        return
    c = render.console()
    c.print(f"[bold]benchmark[/bold] {rep.get('run_id')}  device={rep.get('device')} precision={rep.get('precision')} attention={rep.get('attention')}")
    tp = rep.get("throughput") or {}
    c.print(f"mean step time: {tp.get('mean_step_time_s')} s   throughput: {tp.get('tokens_per_second')} tokens/s")
    c.print(f"peak GPU memory: {rep.get('peak_gpu_memory_gb')} GB   estimate: {rep.get('estimated_total_gb')} GB   measured/estimate: {rep.get('estimate_vs_measured')}")
    for m in rep.get("memory_timeline") or []:
        gpu = f"gpu allocated {m['gpu_mem_allocated_gb']} GB (peak {m['gpu_mem_peak_gb']} GB)  " if "gpu_mem_allocated_gb" in m else ""
        c.print(f"  memory @ {m['event']:<16} step {m['step']:>3}  {gpu}host RSS {m['ram_used_gb']} GB")
    prof = rep.get("profile")
    if prof:
        c.print(f"profiler trace: {prof['trace']}")
        for op in prof["top_ops"][:8]:
            c.print(f"  {op['op'][:44]:<44} calls {op['calls']:>5}  self cpu {op['self_cpu_ms']:>9.2f} ms  self device {op['self_device_ms']:>9.2f} ms")


# ============================================================================= entry point
def _print_error(exc: BaseException) -> None:
    rid = getattr(exc, "forge_run_id", None)
    sys.stderr.write(f"error ({type(exc).__name__}): {exc}\n")
    if rid:
        sys.stderr.write(f"Run ID: {rid}  (see `finetune inspect-run --run-id {rid}`)\n")


def main(argv: list[str] | None = None) -> None:
    """Entry point. Maps every outcome to a stable exit code (see ``forgellm.errors.ExitCode``)."""
    configure_stdio_utf8()
    try:
        # standalone_mode=False: Click RETURNS the code of typer.Exit(n) instead of exiting
        rc = app(args=argv, standalone_mode=False)
    except KeyboardInterrupt:
        sys.stderr.write("interrupted\n")
        sys.exit(ExitCode.INTERRUPTED)
    except ForgeError as e:
        _print_error(e)
        sys.exit(e.exit_code)
    except Exception as e:
        # Typer vendors its own click: usage errors are duck-typed (they know how to render themselves)
        code = getattr(e, "exit_code", None)
        if callable(getattr(e, "show", None)) and isinstance(code, int):
            e.show()  # type: ignore[attr-defined]
            sys.exit(ExitCode.CONFIG if code == 2 else code)
        if type(e).__name__ == "Abort":
            sys.stderr.write("aborted\n")
            sys.exit(ExitCode.INTERRUPTED)
        _print_error(e)
        if "DEBUG" in (argv or sys.argv):
            import traceback

            traceback.print_exc()
        sys.exit(ExitCode.UNEXPECTED)
    sys.exit(rc if isinstance(rc, int) else ExitCode.OK)


if __name__ == "__main__":  # python -m forgellm.cli.main
    main()
