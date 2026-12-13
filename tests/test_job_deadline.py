"""The default Job deadline must cover the slowest measured document, retries included.

Measured 2026-12-12 on one RTX 3060 (eval/README.md): the 47 dense Diário do Executivo pages took
2825 s with every retry done (server start 99 s, raster 43 s, first pass 864 s, retries 1790 s),
about 60 s per page. Below that, the runner skips retries to meet the deadline, and loop pages stay cut.
"""
from pathlib import Path

import yaml

from test_build_job_priority import _recarregar

ROOT = Path(__file__).resolve().parent.parent
DENSE_PAGES = 47
DENSE_NEED_S = 2825


def test_default_deadline_covers_the_dense_gazette(monkeypatch):
    for key in ("OCR_JOB_ACTIVE_DEADLINE", "OCR_JOB_DEADLINE_BASE_S", "OCR_JOB_DEADLINE_PER_PAGE_S",
                "OCR_JOB_DEADLINE_MAX_S"):
        monkeypatch.delenv(key, raising=False)
    app = _recarregar(monkeypatch)
    assert app.job_deadline(DENSE_PAGES) >= DENSE_NEED_S


def test_chart_deadline_covers_the_dense_gazette():
    job = yaml.safe_load((ROOT / "charts/unlimited-ocr/values.yaml").read_text())["api"]["job"]
    scaled = job["deadlineBaseSeconds"] + job["deadlinePerPageSeconds"] * DENSE_PAGES
    deadline = min(max(job["activeDeadlineSeconds"], scaled), job["deadlineMaxSeconds"])
    assert deadline >= DENSE_NEED_S


def test_chart_and_api_defaults_agree(monkeypatch):
    for key in ("OCR_JOB_DEADLINE_BASE_S", "OCR_JOB_DEADLINE_PER_PAGE_S"):
        monkeypatch.delenv(key, raising=False)
    app = _recarregar(monkeypatch)
    job = yaml.safe_load((ROOT / "charts/unlimited-ocr/values.yaml").read_text())["api"]["job"]
    assert job["deadlinePerPageSeconds"] == app.JOB_DEADLINE_PER_PAGE_S
    assert job["deadlineBaseSeconds"] == app.JOB_DEADLINE_BASE_S
