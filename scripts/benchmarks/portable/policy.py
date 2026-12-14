"""GPU selection and explicit portability limits of the measured refinement-3 runtime."""

import csv
import io
import os
import subprocess
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GPU:
    index: str
    uuid: str
    name: str
    total_mib: int
    free_mib: int
    capability: tuple[int, int]
    driver: str

    def record(self):
        return asdict(self)


def parse_inventory(text):
    result = []
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        index, uuid, name, total, free, capability, driver = (value.strip() for value in row)
        major, minor = map(int, capability.split("."))
        result.append(GPU(index, uuid, name, int(float(total)), int(float(free)), (major, minor), driver))
    return result


def gpu_kind(gpu):
    name = gpu.name.upper().replace(" ", "")
    if "H200" in name and gpu.capability == (9, 0):
        return "h200"
    if "RTX" in name and "PRO" in name and "6000" in name and gpu.capability[0] == 12:
        return "rtx-pro-6000"
    raise ValueError(f"Unsupported GPU {gpu.name}, SM{gpu.capability}; expected H200 or RTX PRO 6000 Blackwell")


def select_gpu(devices, device=None, visible=None):
    if device is not None:
        matches = [g for g in devices if device == g.index or g.uuid.startswith(device)]
    elif visible is not None:
        names = [v.strip() for v in visible.split(",") if v.strip()]
        if not names or names == ["-1"]:
            raise ValueError("CUDA_VISIBLE_DEVICES disables every GPU")
        if len(devices) > 1 and any(v.isdigit() for v in names):
            raise ValueError("On a multi-GPU host use --device <physical index or GPU UUID> to select one card")
        matches = [g for g in devices if any(v == g.index or g.uuid.startswith(v) for v in names)]
    else:
        matches = devices
    if len(matches) != 1:
        raise ValueError("Select exactly one GPU with --device <physical index or GPU UUID>")
    gpu_kind(matches[0])
    return matches[0]


def detect_gpu(device=None):
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.free,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(
            "GPU detection needs nvidia-smi. For a CPU-only preview use --gpu h200 or --gpu rtx-pro-6000"
        ) from error
    return select_gpu(parse_inventory(result.stdout), device, os.environ.get("CUDA_VISIBLE_DEVICES"))


def profile(kind, path="auto"):
    if kind not in ("h200", "rtx-pro-6000"):
        raise ValueError(f"Unknown GPU profile {kind}")
    if path not in ("auto", "sdpa-retention"):
        raise ValueError(f"Unknown execution path {path}")
    hopper = kind == "h200" and path == "auto"
    return {
        "gpu": kind,
        "image": f"public.ecr.aws/whitecircle/halo:{'hopper' if kind == 'h200' else 'blackwell'}-1.3.0",
        "attention": None if hopper else "sdpa",
        "env": {
            "HALO_OFFLINE_RETENTION": "on",
            "HALO_OFFLINE_UNPADDING": "auto" if hopper else "off",
            "HALO_OFFLINE_STEP": "auto" if hopper else "off",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        "optimization": "retention + unpadding + Hopper step"
        if hopper
        else "SDPA + retention; unpadding and Hopper step disabled",
    }


def model_keys(kind):
    return ["qwen3-4b", "qwen3-0.6b", "qwen3-1.7b", "qwen3-8b"] if kind == "h200" else ["qwen3-0.6b", "qwen3-1.7b"]


def batch_plan(kind, models, requested="auto"):
    """The fixed text set supports 100 steps at these batches without requiring a larger dataset."""
    if requested != "auto":
        batches = [int(value) for value in requested.split(",")]
        if not batches or len(set(batches)) != len(batches) or any(value < 1 or value > 64 for value in batches):
            raise ValueError("--batches must be distinct positive integers at most 64")
        return {model["key"]: batches for model in models}
    hopper = {
        "qwen3-0.6b": [1, 8, 16, 32, 64],
        "qwen3-1.7b": [1, 8, 16, 32],
        "qwen3-4b": [1, 8, 16],
        "qwen3-8b": [1, 8],
    }
    rtx = {"qwen3-0.6b": [1, 8, 16, 32], "qwen3-1.7b": [1, 8, 16], "qwen3-4b": [1, 8], "qwen3-8b": [1]}
    return {model["key"]: (hopper if kind == "h200" else rtx)[model["key"]] for model in models}
