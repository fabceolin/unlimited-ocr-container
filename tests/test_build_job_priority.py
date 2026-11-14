import importlib
import sys
from pathlib import Path

import pytest
from kubernetes import config

ROOT = Path(__file__).resolve().parent.parent
BASE_ENV = {
    "OCR_IMAGE": "img:test",
    "OCR_HOST_DATA_DIR": "/d",
    "OCR_HOST_OUTPUTS_DIR": "/o",
    "OCR_HOST_LOG_DIR": "/l",
    "OCR_HOST_MODELS_DIR": "/m",
}
GPU_ENV = {"OCR_RUNTIME_CLASS": "nvidia", "OCR_GPU_COUNT": "1"}


def _recarregar(monkeypatch, **env):
    """Set env, stub the in-cluster config, and (re)import api/app.py."""
    for key in ("OCR_RUNTIME_CLASS", "OCR_GPU_COUNT", "OCR_PRIORITY_CLASS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in {**BASE_ENV, **env}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(config, "load_incluster_config", lambda: None)
    for sub in ("api", "scripts"):
        monkeypatch.syspath_prepend(str(ROOT / sub))
    if "app" in sys.modules:
        return importlib.reload(sys.modules["app"])
    return importlib.import_module("app")


def test_job_carrega_a_classe_oportunista(monkeypatch):
    app = _recarregar(
        monkeypatch, OCR_PRIORITY_CLASS="licityeasy-ocr-opportunistic", **GPU_ENV
    )
    job, _ = app.build_job("r1", "base", 1)
    spec = job.spec.template.spec
    assert spec.priority_class_name == "licityeasy-ocr-opportunistic"
    assert spec.termination_grace_period_seconds == 0


def test_sem_env_nao_pede_classe(monkeypatch):
    app = _recarregar(monkeypatch, OCR_PRIORITY_CLASS="", **GPU_ENV)
    spec = app.build_job("r1", "base", 1)[0].spec.template.spec
    assert spec.priority_class_name is None
    assert spec.termination_grace_period_seconds == 0


def test_job_sem_gpu_nao_recebe_classe(monkeypatch):
    app = _recarregar(monkeypatch, OCR_PRIORITY_CLASS="licityeasy-ocr-opportunistic")
    spec = app.build_job("r1", "base", 1)[0].spec.template.spec
    assert spec.priority_class_name is None
    assert spec.termination_grace_period_seconds == 0
