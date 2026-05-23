import importlib
import sys

import torch

print("Python:", sys.version.replace("\n", " "))
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

required = [
    "tinycudann",
    "vector_quantize_pytorch",
    "diff_gaussian_rasterization",
    "simple_knn",
    "plyfile",
    "tqdm",
    "PIL",
    "scipy",
    "einops",
    "dahuffman",
]

missing = []
for name in required:
    try:
        importlib.import_module(name)
        print(f"OK: {name}")
    except Exception as exc:
        print(f"MISSING: {name} ({type(exc).__name__}: {exc})")
        missing.append(name)

if missing:
    raise SystemExit(f"Missing dependencies: {', '.join(missing)}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. GPU training cannot run.")

print("Environment is ready for GPU training.")
