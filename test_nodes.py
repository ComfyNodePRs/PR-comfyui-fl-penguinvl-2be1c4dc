"""
End-to-end test for FL PenguinVL nodes.
Simulates the ComfyUI environment and tests all nodes.
"""

import sys
import os
import types
import traceback
import argparse

# ── Setup: Mock comfy package BEFORE any imports that need it ──
COMFYUI_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_NAME = os.path.basename(THIS_DIR)  # "comfyui-fl-penguinvl"

# 1. Mock comfy.cli_args (needed by folder_paths)
comfy_pkg = types.ModuleType("comfy")
comfy_cli_args = types.ModuleType("comfy.cli_args")
comfy_cli_args.args = argparse.Namespace(base_directory=None)
comfy_pkg.cli_args = comfy_cli_args
sys.modules["comfy"] = comfy_pkg
sys.modules["comfy.cli_args"] = comfy_cli_args

# 2. Mock comfy.utils.ProgressBar
comfy_utils = types.ModuleType("comfy.utils")

class MockProgressBar:
    def __init__(self, total, node_id=None):
        self.total = total
        self.current = 0
    def update_absolute(self, value, total=None, preview=None):
        self.current = value
        print(f"  [progress] {value}/{self.total}")
    def update(self, value):
        self.current += value
        print(f"  [progress] {self.current}/{self.total}")

comfy_utils.ProgressBar = MockProgressBar
comfy_pkg.utils = comfy_utils
sys.modules["comfy.utils"] = comfy_utils

# 3. Add ComfyUI root to path and import folder_paths
sys.path.insert(0, COMFYUI_ROOT)
import folder_paths  # noqa: E402

# 4. Register our package in sys.modules so relative imports work
#    ComfyUI does this via its custom node loader; we simulate it here.
import importlib.util
spec = importlib.util.spec_from_file_location(
    PKG_NAME,
    os.path.join(THIS_DIR, "__init__.py"),
    submodule_search_locations=[THIS_DIR],
)
pkg_module = importlib.util.module_from_spec(spec)
sys.modules[PKG_NAME] = pkg_module

# Register sub-packages
for subpkg in ["fl_utils", "fl_nodes"]:
    subpkg_dir = os.path.join(THIS_DIR, subpkg)
    sub_spec = importlib.util.spec_from_file_location(
        f"{PKG_NAME}.{subpkg}",
        os.path.join(subpkg_dir, "__init__.py"),
        submodule_search_locations=[subpkg_dir],
    )
    sub_module = importlib.util.module_from_spec(sub_spec)
    sys.modules[f"{PKG_NAME}.{subpkg}"] = sub_module
    setattr(pkg_module, subpkg, sub_module)
    sub_spec.loader.exec_module(sub_module)

# Register individual modules
for subpkg, modules in [
    ("fl_utils", ["paths", "tensor_utils", "model_manager"]),
    ("fl_nodes", ["model_loader", "image_query", "video_query", "batch_image_query"]),
]:
    for mod_name in modules:
        mod_path = os.path.join(THIS_DIR, subpkg, f"{mod_name}.py")
        mod_spec = importlib.util.spec_from_file_location(
            f"{PKG_NAME}.{subpkg}.{mod_name}", mod_path
        )
        mod = importlib.util.module_from_spec(mod_spec)
        sys.modules[f"{PKG_NAME}.{subpkg}.{mod_name}"] = mod
        mod_spec.loader.exec_module(mod)
        setattr(sys.modules[f"{PKG_NAME}.{subpkg}"], mod_name, mod)

# Now execute the package __init__
spec.loader.exec_module(pkg_module)

# ── Helper ──
import torch
import numpy as np
from PIL import Image


def make_test_image(width=224, height=224):
    """Create a simple test image (red-green gradient)."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)  # R gradient
    arr[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]  # G gradient
    return Image.fromarray(arr)


def pil_to_comfyui_tensor(pil_img):
    """Convert PIL image to ComfyUI IMAGE tensor [1, H, W, 3] float32 0-1."""
    arr = np.array(pil_img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def run_test(name, fn):
    """Run a test function and report pass/fail."""
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"{'='*60}")
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as e:
        print(f"FAIL: {name}")
        traceback.print_exc()
        return False


# ── Grab classes from the registered package ──
FL_PenguinVL_LoadModel = pkg_module.NODE_CLASS_MAPPINGS["FL_PenguinVL_LoadModel"]
FL_PenguinVL_ImageQuery = pkg_module.NODE_CLASS_MAPPINGS["FL_PenguinVL_ImageQuery"]
FL_PenguinVL_VideoQuery = pkg_module.NODE_CLASS_MAPPINGS["FL_PenguinVL_VideoQuery"]
FL_PenguinVL_BatchImageQuery = pkg_module.NODE_CLASS_MAPPINGS["FL_PenguinVL_BatchImageQuery"]

_model_info = None


def test_tensor_utils():
    """Test: Tensor utility functions."""
    mod = sys.modules[f"{PKG_NAME}.fl_utils.tensor_utils"]

    test_tensor = torch.rand(224, 224, 3)
    pil = mod.comfyui_tensor_to_pil(test_tensor)
    assert pil.size == (224, 224)
    print("  comfyui_tensor_to_pil OK")

    batch = torch.rand(4, 224, 224, 3)
    pil_list = mod.comfyui_batch_to_pil_list(batch)
    assert len(pil_list) == 4
    print("  comfyui_batch_to_pil_list OK")

    batch = torch.rand(20, 224, 224, 3)
    sampled = mod.sample_frames_uniformly(batch, 8)
    assert sampled.shape[0] == 8
    print("  sample_frames_uniformly OK")

    batch = torch.rand(4, 224, 224, 3)
    sampled = mod.sample_frames_uniformly(batch, 8)
    assert sampled.shape[0] == 4
    print("  sample_frames_uniformly (no-op) OK")


def test_model_loader_node():
    """Test: Load model through the node."""
    global _model_info
    node = FL_PenguinVL_LoadModel()

    input_types = FL_PenguinVL_LoadModel.INPUT_TYPES()
    assert "required" in input_types
    assert "model_variant" in input_types["required"]
    print("  INPUT_TYPES OK")

    result = node.load_model(model_variant="2B", precision="auto", device="auto")
    assert len(result) == 1
    _model_info = result[0]
    assert "model" in _model_info
    assert "processor" in _model_info
    print(f"  Model: {type(_model_info['model']).__name__} on {_model_info['device']}")


def test_image_query_node():
    """Test: Single image query."""
    global _model_info
    assert _model_info is not None

    node = FL_PenguinVL_ImageQuery()
    test_img = make_test_image()
    img_tensor = pil_to_comfyui_tensor(test_img)
    print(f"  Image tensor shape: {img_tensor.shape}")

    result = node.query(
        model=_model_info,
        image=img_tensor,
        prompt="What do you see in this image? Reply in one sentence.",
        max_new_tokens=64,
        do_sample=False,
    )

    assert len(result) == 1
    text = result[0]
    assert isinstance(text, str) and len(text) > 0
    print(f"  Response: {text[:200]}")


def test_video_query_node():
    """Test: Video (multi-frame) query."""
    global _model_info
    assert _model_info is not None

    node = FL_PenguinVL_VideoQuery()
    frames = [pil_to_comfyui_tensor(make_test_image()) for _ in range(4)]
    batch_tensor = torch.cat(frames, dim=0)
    print(f"  Video tensor shape: {batch_tensor.shape}")

    result = node.query(
        model=_model_info,
        images=batch_tensor,
        prompt="What happens in this video? Reply in one sentence.",
        max_frames=4,
        max_new_tokens=64,
        do_sample=False,
    )

    assert len(result) == 1
    text = result[0]
    assert isinstance(text, str) and len(text) > 0
    print(f"  Response: {text[:200]}")


def test_batch_image_query_node():
    """Test: Batch image query."""
    global _model_info
    assert _model_info is not None

    node = FL_PenguinVL_BatchImageQuery()
    frames = [pil_to_comfyui_tensor(make_test_image()) for _ in range(2)]
    batch_tensor = torch.cat(frames, dim=0)
    print(f"  Batch tensor shape: {batch_tensor.shape}")

    result = node.query_batch(
        model=_model_info,
        images=batch_tensor,
        prompt="What color is this? One word.",
        max_new_tokens=32,
        do_sample=False,
        separator="\n---\n",
    )

    assert len(result) == 1
    text = result[0]
    assert isinstance(text, str) and len(text) > 0
    print(f"  Response: {text[:200]}")


def test_model_cache():
    """Test: Model cache operations."""
    mm = sys.modules[f"{PKG_NAME}.fl_utils.model_manager"]
    assert len(mm._MODEL_CACHE) > 0
    print(f"  Cache has {len(mm._MODEL_CACHE)} entries")

    mm.clear_model_cache()
    assert len(mm._MODEL_CACHE) == 0
    print("  Cache cleared successfully")


# ── Main ──
if __name__ == "__main__":
    results = {}

    results["tensor_utils"] = run_test("Tensor Utilities", test_tensor_utils)
    results["model_loader"] = run_test("Model Loader Node", test_model_loader_node)

    if results["model_loader"]:
        results["image_query"] = run_test("Image Query Node", test_image_query_node)
        results["video_query"] = run_test("Video Query Node", test_video_query_node)
        results["batch_query"] = run_test("Batch Image Query Node", test_batch_image_query_node)
        results["model_cache"] = run_test("Model Cache Operations", test_model_cache)
    else:
        print("\nSkipping inference tests (model failed to load)")

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}: {name}")
    print(f"\n{passed}/{total} tests passed")

    sys.exit(0 if passed == total else 1)
