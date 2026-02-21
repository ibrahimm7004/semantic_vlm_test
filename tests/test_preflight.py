import importlib

import pytest

from src import preflight


def test_get_env_report_keys_when_torch_import_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None):  # type: ignore[override]
        if name in {"torch", "torchvision"}:
            raise ImportError("missing")
        return real_import(name, package)

    monkeypatch.setattr(preflight.importlib, "import_module", fake_import)
    report = preflight.get_env_report()
    assert isinstance(report, dict)
    for key in [
        "python_version",
        "platform",
        "torch_version",
        "torchvision_version",
        "cuda_version",
        "cuda_available",
        "gpu_name",
        "gpu_count",
    ]:
        assert key in report
    assert report["torch_version"] is None
    assert report["torchvision_version"] is None


def test_assert_torch_healthy_raises_with_remediation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preflight, "get_env_report", lambda: {"python_version": "3.11"})
    monkeypatch.setattr(preflight, "check_torchvision_ops", lambda: (False, "operator torchvision::nms does not exist"))
    with pytest.raises(RuntimeError) as exc:
        preflight.assert_torch_healthy(raise_on_fail=True)
    message = str(exc.value)
    assert "torch/torchvision mismatch on this machine" in message
    assert "do NOT pip install torch/torchvision" in message
