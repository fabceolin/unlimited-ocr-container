"""Testes da lógica de tique do ensaio_dry.main(), sem GPU: condições, avisos e estado."""
import datetime as dt
import json

import pytest

import ensaio_dry as e


@pytest.fixture
def mundo(tmp_path, monkeypatch):
    avisos = []
    monkeypatch.setattr(e, "SAIDA", tmp_path)
    monkeypatch.setattr(e, "ESTADO", tmp_path / "estado.json")
    monkeypatch.setattr(e, "AVISO_CONDICOES", tmp_path / "aviso-condicoes.txt")
    monkeypatch.setattr(e, "LOGS", tmp_path / "log")
    monkeypatch.setattr(e, "avisar", lambda t, c, n="INFO": avisos.append((t, n)) or [])
    monkeypatch.setenv("MODO", "ensaio")
    monkeypatch.setenv("SO_EM", "2026-12-13")
    estado = {"hora": dt.time(8, 0), "ok": False, "rodou": 0}

    def agora():
        return dt.datetime.combine(dt.date(2026, 12, 13), estado["hora"], tzinfo=e.BRT)

    monkeypatch.setattr(e, "agora", agora)
    monkeypatch.setattr(e, "condicoes", lambda: (estado["ok"], "cond"))

    def ensaio():
        estado["rodou"] += 1
        return "OK", "resumo"

    monkeypatch.setattr(e, "ensaio", ensaio)
    monkeypatch.setattr(e, "montar_relatorio", lambda *a: ("ATENÇÃO", "parcial"))
    return estado, avisos


def test_condicoes_falsas_avisam_so_no_primeiro_tique(mundo):
    estado, avisos = mundo
    for h in (dt.time(8, 0), dt.time(8, 15), dt.time(8, 30)):
        estado["hora"] = h
        assert e.main() == 0
    assert [t for t, _ in avisos] == ["Ensaio do DRY: esperando as condições"]
    assert not e.ESTADO.exists()


def test_ultimo_tique_desiste(mundo):
    estado, avisos = mundo
    estado["hora"] = dt.time(17, 45)
    e.main()
    assert avisos[-1] == ("Ensaio do DRY: não partiu hoje", "ATENÇÃO")
    assert json.loads(e.ESTADO.read_text())["estado"] == "desistiu"
    avisos.clear()
    e.main()
    assert avisos == []


def test_condicoes_valem_roda_uma_vez(mundo):
    estado, avisos = mundo
    estado["ok"] = True
    e.main()
    e.main()
    assert estado["rodou"] == 1
    assert [t for t, _ in avisos] == ["Ensaio do DRY: começou", "Ensaio do DRY: terminou"]


def test_pod_morto_avisa_uma_vez(mundo):
    estado, avisos = mundo
    e.ESTADO.write_text(json.dumps({"estado": "iniciado", "lendo": "tcero/dry-a"}))
    e.main()
    e.main()
    assert [t for t, n in avisos] == ["Ensaio do DRY: o pod morreu no meio"]
    assert json.loads(e.ESTADO.read_text())["estado"] == "morreu"


def test_outro_dia_nao_faz_nada(mundo, monkeypatch):
    estado, avisos = mundo
    estado["ok"] = True
    monkeypatch.setenv("SO_EM", "2026-12-14")
    e.main()
    assert estado["rodou"] == 0 and avisos == []
