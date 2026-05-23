import argparse
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(r"E:\Zuoye\data")
OUT_ROOT = ROOT / "output"


def run(cmd):
    print("\n" + "=" * 80)
    print(" ".join(str(x) for x in cmd))
    print("=" * 80)
    subprocess.run(cmd, cwd=ROOT, check=True)


def check_environment():
    print("Python:", sys.version.replace("\n", " "))
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. GPU training cannot run.")
    print("GPU:", torch.cuda.get_device_name(0))

    required = [
        "tinycudann",
        "diff_gaussian_rasterization",
        "simple_knn",
        "vector_quantize_pytorch",
        "plyfile",
        "PIL",
        "scipy",
    ]
    for name in required:
        __import__(name)
        print("OK:", name)


def train_cmd(scene, method, iters, flags):
    scene_path = DATA_ROOT / scene
    model_path = OUT_ROOT / f"{scene}_{method}"
    return [
        sys.executable,
        "train.py",
        "-s",
        str(scene_path),
        "-m",
        str(model_path),
        "--eval",
        "--white_background",
        "-r",
        "2",
        "--iterations",
        str(iters),
        "--test_iterations",
        str(iters),
        "--save_iterations",
        str(iters),
        *flags,
    ]


def main():
    parser = argparse.ArgumentParser(description="Run Compact-3DGS baseline and improvement experiments.")
    parser.add_argument("--iters", type=int, default=10_000, help="Training iterations per run.")
    parser.add_argument("--scene", choices=["all", "lego", "chair"], default="all")
    parser.add_argument("--method", choices=["all", "baseline", "adaptive", "adaptive_preserve"], default="all")
    parser.add_argument("--check-only", action="store_true", help="Only check environment and dataset paths.")
    args = parser.parse_args()

    check_environment()

    scenes = ["lego", "chair"] if args.scene == "all" else [args.scene]
    methods = {
        "baseline": [],
        "adaptive": ["--adaptive_mask", "--ema_window", "100"],
        "adaptive_preserve": [
            "--adaptive_mask",
            "--ema_window",
            "100",
            "--gradient_preserve",
            "--preserve_grad_quantile",
            "0.80",
        ],
    }
    selected_methods = methods if args.method == "all" else {args.method: methods[args.method]}

    for scene in scenes:
        scene_path = DATA_ROOT / scene
        if not (scene_path / "transforms_train.json").exists():
            raise SystemExit(f"Missing dataset: {scene_path}")
        if not (scene_path / "points3d.ply").exists():
            raise SystemExit(f"Missing cached point cloud: {scene_path / 'points3d.ply'}")
        print("Dataset OK:", scene_path)

    if args.check_only:
        print("Check-only completed. Ready for GPU training.")
        return

    for scene in scenes:
        for method, flags in selected_methods.items():
            run(train_cmd(scene, method, args.iters, flags))

    metric_dirs = []
    for scene in scenes:
        for method in selected_methods:
            metric_dirs.append(str(OUT_ROOT / f"{scene}_{method}"))

    run([sys.executable, "metrics.py", "-m", *metric_dirs])
    print("\nAll experiments completed. Outputs are in:", OUT_ROOT)


if __name__ == "__main__":
    main()
