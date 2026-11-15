"""OCR-SVC-2 (docs/spec-ocr-failure-reason-v1.md): the poll names why a Job failed.

A caller that keeps an attempt budget must not spend an attempt on a preemption. With
backoffLimit 0 a preempted Job used to fail exactly like a broken PDF (a plain 502), so the
poll now returns a closed `reason` and a boolean `ran`.
"""
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from kubernetes import client, config

ROOT = Path(__file__).resolve().parent.parent
BASE_ENV = {
    "OCR_IMAGE": "img:test",
    "OCR_HOST_DATA_DIR": "/d",
    "OCR_HOST_OUTPUTS_DIR": "/o",
    "OCR_HOST_LOG_DIR": "/l",
    "OCR_HOST_MODELS_DIR": "/m",
    "OCR_RUNTIME_CLASS": "nvidia",
    "OCR_GPU_COUNT": "1",
}


def _recarregar(monkeypatch, tmp_path, **env):
    for key in ("OCR_PRIORITY_CLASS", "OCR_API_LOG_DIR", "OCR_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    for key, value in {**BASE_ENV, "OCR_API_LOG_DIR": str(tmp_path), **env}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(config, "load_incluster_config", lambda: None)
    for sub in ("api", "scripts"):
        monkeypatch.syspath_prepend(str(ROOT / sub))
    if "app" in sys.modules:
        return importlib.reload(sys.modules["app"])
    return importlib.import_module("app")


def _condicao(tipo, razao, mensagem=""):
    return SimpleNamespace(type=tipo, status="True", reason=razao, message=mensagem)


def _status_falhou(*condicoes):
    return SimpleNamespace(succeeded=None, failed=1, active=None, conditions=list(condicoes))


def _pod(phase="Failed", started=False, disruption=False):
    estado = SimpleNamespace(
        running=None,
        terminated=SimpleNamespace(started_at="2026-11-14T22:00:00Z" if started else None),
        waiting=None,
    )
    conds = [SimpleNamespace(type="DisruptionTarget", status="True")] if disruption else []
    return SimpleNamespace(
        status=SimpleNamespace(
            phase=phase,
            conditions=conds,
            container_statuses=[SimpleNamespace(state=estado)] if started is not None else None,
        )
    )


class _Batch:
    def __init__(self, status):
        self.status = status

    def read_namespaced_job_status(self, name, namespace):
        return SimpleNamespace(status=self.status)


class _Core:
    def __init__(self, pods):
        self.pods = pods

    def list_namespaced_pod(self, namespace, label_selector):
        return SimpleNamespace(items=self.pods)


def test_job_falha_com_motivo_proprio_quando_o_pod_e_preemptado(monkeypatch, tmp_path):
    app = _recarregar(monkeypatch, tmp_path)
    job, _ = app.build_job("abcdef012345", "base", 1)
    politica = job.spec.pod_failure_policy
    assert politica is not None
    (regra,) = politica.rules
    assert regra.action == "FailJob"
    (padrao,) = regra.on_pod_conditions
    assert (padrao.type, padrao.status) == ("DisruptionTarget", "True")
    # restartPolicy Never is required by podFailurePolicy, and backoffLimit stays 0.
    assert job.spec.template.spec.restart_policy == "Never"
    assert job.spec.backoff_limit == 0


@pytest.mark.parametrize(
    "condicao, esperado",
    [
        (_condicao("Failed", "DeadlineExceeded"), "deadline_exceeded"),
        (_condicao("Failed", "PodFailurePolicy", "Pod has condition DisruptionTarget"), "preempted"),
        (_condicao("Failed", "BackoffLimitExceeded"), "error"),
        (_condicao("Failed", "AlgoNovo"), "error"),
    ],
)
def test_motivo_vem_da_condicao_failed_do_job(monkeypatch, tmp_path, condicao, esperado):
    app = _recarregar(monkeypatch, tmp_path)
    app.core_v1 = _Core([])
    falha = app.job_failure("ocr-api-abcdef012345", _status_falhou(condicao))
    assert falha["reason"] == esperado


def test_pod_com_disruption_target_e_preempcao_mesmo_sem_a_regra(monkeypatch, tmp_path):
    """A Job created before this change has no podFailurePolicy: read the pod instead."""
    app = _recarregar(monkeypatch, tmp_path)
    app.core_v1 = _Core([_pod(disruption=True, started=True)])
    falha = app.job_failure("ocr-api-abcdef012345", _status_falhou(_condicao("Failed", "BackoffLimitExceeded")))
    assert falha["reason"] == "preempted"


def test_ran_e_falso_quando_o_container_nunca_comecou(monkeypatch, tmp_path):
    app = _recarregar(monkeypatch, tmp_path)
    app.core_v1 = _Core([])  # the deadline removed the Pending pod
    falha = app.job_failure("ocr-api-abcdef012345", _status_falhou(_condicao("Failed", "DeadlineExceeded")))
    assert falha == {"reason": "deadline_exceeded", "ran": False}


def test_ran_e_verdadeiro_pelo_log_do_servidor_quando_o_pod_sumiu(monkeypatch, tmp_path):
    app = _recarregar(monkeypatch, tmp_path)
    (tmp_path / "sglang-api-abcdef012345.log").write_text("server started\n")
    app.core_v1 = _Core([])
    falha = app.job_failure("ocr-api-abcdef012345", _status_falhou(_condicao("Failed", "DeadlineExceeded")))
    assert falha == {"reason": "deadline_exceeded", "ran": True}


def test_ran_e_verdadeiro_pelo_estado_do_container(monkeypatch, tmp_path):
    app = _recarregar(monkeypatch, tmp_path)
    app.core_v1 = _Core([_pod(started=True)])
    falha = app.job_failure("ocr-api-abcdef012345", _status_falhou(_condicao("Failed", "BackoffLimitExceeded")))
    assert falha == {"reason": "error", "ran": True}


def test_poll_de_job_falho_devolve_502_com_motivo_e_ran(monkeypatch, tmp_path):
    app = _recarregar(monkeypatch, tmp_path)
    app.batch_v1 = _Batch(_status_falhou(_condicao("Failed", "PodFailurePolicy", "DisruptionTarget")))
    app.core_v1 = _Core([_pod(disruption=True, started=False)])
    resposta = app.ocr_async_result(request_id="abcdef012345", raw=False, x_api_key=None)
    assert resposta.status_code == 502
    corpo = json.loads(resposta.body)
    assert corpo["status"] == "failed"
    assert corpo["reason"] == "preempted"
    assert corpo["ran"] is False
    assert corpo["request_id"] == "abcdef012345"
    # Old clients read only `detail`; it stays a human-readable string.
    assert isinstance(corpo["detail"], str) and "ocr-api-abcdef012345" in corpo["detail"]


def test_health_anuncia_a_capacidade(monkeypatch, tmp_path):
    app = _recarregar(monkeypatch, tmp_path)
    corpo = app.health()
    assert corpo["status"] == "ok"
    assert "ocr-failure-reason/v1" in corpo["capabilities"]
