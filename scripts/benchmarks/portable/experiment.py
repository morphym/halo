"""Custom model comparisons using the unchanged reference recorder, launches and correctness checks."""

import json
import os
import shutil
import subprocess
import sys

import torch
import transformers
import yaml

from scripts.benchmarks.reference.compare import ensure_data, launch_plan
from scripts.benchmarks.reference.judging import judge_point, judge_row
from scripts.benchmarks.reference.launching import DOES_NOT_FIT, FITS, Job, launch, log_tail
from scripts.benchmarks.reference.provenance import (
    create_base_tree,
    directory_stats,
    head_state,
    interpreter_directories,
    kit_files,
    kit_fingerprint,
    require_data,
    tree_file_digests,
)
from scripts.benchmarks.reference.rows import CANONICAL_FILE, Point, data_dir, load_rows
from tests.common.equivalence.revisions import resolve_commit

SOURCE_ROW = "qwen3-4b-offline-grpo-1gpu"


def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def training_template(source, model, settings):
    template = yaml.safe_load(source)
    template.update(model_name_or_path=model["id"], model_revision=model["revision"])
    if settings["attention"]:
        template["attn_implementation"] = settings["attention"]
    return yaml.safe_dump(template, sort_keys=False)


def stage_rollouts(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    for original, target in (
        (source, destination),
        (source.with_suffix(".jsonl.sha256"), destination.with_suffix(".jsonl.sha256")),
    ):
        if not target.exists():
            shutil.copyfile(original, target)


def run(args, plan, gpu, repo):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.pop("TRITON_INTERPRET", None)
    os.environ.update(plan["profile"]["env"])
    if transformers.__version__ != "5.24.1":
        raise SystemExit(f"Use the pinned {plan['profile']['image']} image (Transformers 5.24.1)")
    if torch.cuda.device_count() != 1:
        raise SystemExit("The selected GPU must be the only CUDA-visible device")
    subprocess.run(
        [sys.executable, "-c", "import torch; torch.ones(1, device='cuda').add_(1); torch.cuda.synchronize()"],
        check=True,
    )
    root = args.root.resolve()
    out = args.out.resolve() if args.out else root / "results" / plan["profile"]["gpu"]
    if root.is_relative_to(repo) or out.is_relative_to(repo):
        raise SystemExit("Use scratch/result directories outside the source checkout")
    root.mkdir(parents=True, exist_ok=True)
    head = head_state(repo, exclude=(root, out))
    if head["modified"]:
        raise SystemExit("Commit the candidate first; comparisons require a clean checkout")
    base = resolve_commit(repo, args.base)
    baseline = create_base_tree(repo, base, root / "trees" / base)
    reference = load_rows()[SOURCE_ROW]
    kit = kit_fingerprint(repo, baseline, [*kit_files(repo, baseline), reference["config"]])
    if any(v["head"] != v["base"] for v in kit.values()):
        raise SystemExit("Reference kit/config differs between base and head; restore it before running")
    data = ensure_data(root, reference, [6144], baseline)
    canonical = data_dir(root, SOURCE_ROW, 6144) / CANONICAL_FILE
    base_digests = tree_file_digests(baseline)
    interpreter = directory_stats(interpreter_directories())
    results = {
        **plan,
        "base_commit": base,
        "head": head,
        "kit": kit,
        "data_sha256": data,
        "data_source_row": SOURCE_ROW,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "models": [],
    }
    publish(out / "plan.json", plan)
    for model in plan["models"]:
        experiment = {"model": model, "status": "running", "points": []}
        results["models"].append(experiment)
        publish(out / "summary.json", results)
        try:
            row = {
                **reference,
                "id": f"portable-{model['key']}-offline",
                "model": {"id": model["id"], "revision": model["revision"]},
            }
            target = data_dir(root, row["id"], 6144) / CANONICAL_FILE
            stage_rollouts(canonical, target)
            if require_data(root, row, [6144]) != data:
                raise RuntimeError("The copied rollout text differs from the base-built pinned set")
            text = training_template((repo / reference["config"]).read_text(), model, plan["profile"])
            job = Job(
                row=row,
                template=text,
                overrides=(),
                trees={"base": baseline, "head": repo},
                root=root,
                out=out / model["key"],
                timeout=args.timeout,
                identity=json.dumps(
                    {"head": head, "base": base, "model": model, "profile": plan["profile"], "gpu_uuid": gpu.uuid},
                    sort_keys=True,
                ),
                repo=repo,
                head=head,
                base_digests=base_digests,
                interpreter_stats=interpreter,
                warm_up="point",
            )
            points = [Point(6144, batch) for batch in plan["batches"][model["key"]]]
            recordings = {}
            for point, side, repeat in launch_plan(points, args.repeats):
                directory = job.out / point.key / f"{side}-{repeat + 1}"
                outcome, recording = launch(job, point, side, directory)
                if outcome not in (FITS, DOES_NOT_FIT):
                    raise RuntimeError(f"{outcome}: {directory}\n{log_tail(directory / 'launch.log')}")
                recordings.setdefault((point.key, side), []).append(recording)
            experiment["points"] = [
                judge_point(
                    point,
                    recordings[point.key, "base"],
                    recordings[point.key, "head"],
                    reference["checks"],
                    reference["unit"],
                )
                for point in points
            ]
            experiment["verdict"] = judge_row(experiment["points"])
            experiment["status"] = "complete" if experiment["verdict"]["pass"] else "failed_checks"
            if not any(p.get("base_rate") and p.get("head_rate") for p in experiment["points"]):
                experiment["status"] = "no_comparable_fit"
            experiment["wall_launch_seconds"] = sum(job.seconds)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            experiment.update(status="failed", error=str(error))
        if (
            head_state(repo, exclude=(root, out)) != head
            or require_data(root, reference, [6144]) != data
            or require_data(root, row, [6144]) != data
        ):
            raise RuntimeError("Source or canonical data changed during the comparison")
        publish(out / "summary.json", results)
    return int(any(m["status"] != "complete" for m in results["models"]))
