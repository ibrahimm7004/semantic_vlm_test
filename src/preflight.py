import importlib
import platform
import sys
from typing import Any, Dict, Tuple


def get_env_report() -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "torch_version": None,
        "torchvision_version": None,
        "cuda_version": None,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_count": 0,
    }

    try:
        torch = importlib.import_module("torch")
        report["torch_version"] = getattr(torch, "__version__", None)
        version_obj = getattr(torch, "version", None)
        report["cuda_version"] = getattr(version_obj, "cuda", None) if version_obj is not None else None
        cuda_available = bool(torch.cuda.is_available())
        report["cuda_available"] = cuda_available
        if cuda_available:
            report["gpu_count"] = int(torch.cuda.device_count())
            if report["gpu_count"] > 0:
                report["gpu_name"] = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    try:
        torchvision = importlib.import_module("torchvision")
        report["torchvision_version"] = getattr(torchvision, "__version__", None)
    except Exception:
        pass

    try:
        report["platform_detail"] = platform.platform()
    except Exception:
        pass

    return report


def check_torchvision_ops() -> Tuple[bool, str | None]:
    try:
        torch = importlib.import_module("torch")
        torchvision = importlib.import_module("torchvision")
    except Exception as exc:
        return False, f"torch/torchvision import failed: {exc}"

    try:
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cpu", dtype=torch.float32)
        scores = torch.tensor([0.5], device="cpu", dtype=torch.float32)
        _ = torchvision.ops.nms(boxes, scores, 0.5)
        return True, None
    except Exception as exc:
        return False, str(exc)


def assert_torch_healthy(raise_on_fail: bool = True) -> Dict[str, Any]:
    report = get_env_report()
    ok, error = check_torchvision_ops()
    report["torchvision_ops_ok"] = ok
    report["torchvision_ops_error"] = error
    if not ok and raise_on_fail:
        raise RuntimeError(
            "torch/torchvision mismatch on this machine. "
            "On Vast PyTorch templates: do NOT pip install torch/torchvision in the venv. "
            "Recreate venv; install only requirements-core without torch/torchvision. "
            "If you must install via pip, pin compatible torch+torchvision wheels for your CUDA."
        )
    return report
