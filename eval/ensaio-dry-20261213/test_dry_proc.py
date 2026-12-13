"""Testes do processador do ensaio. Rodam na imagem unlimited-ocr-gpu (torch e sglang), sem GPU."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from dry_proc import DryNGramProcessor  # noqa: E402

VOCAB = 128831
DRY = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_last_n": 256, "dry_breakers": []}


def _req(saida):
    return SimpleNamespace(origin_input_ids=[5, 6], output_ids=list(saida), rid="t")


def _rodar(params_por_linha):
    logits = torch.zeros(len(params_por_linha), VOCAB)
    return DryNGramProcessor()(logits, params_por_linha)


def test_pune_so_a_linha_com_dry():
    laco = [10, 11, 12, 10, 11, 12, 10, 11]
    com = {**DRY, "__req__": _req(laco)}
    sem = {"__req__": _req(laco)}
    out = _rodar([com, sem])
    assert out[0, 12].item() < -0.5
    assert torch.count_nonzero(out[0]).item() == 1
    assert torch.count_nonzero(out[1]).item() == 0


def test_ngram_do_servidor_continua_valendo(tmp_path):
    # n-gram de 3: o prefixo "10 11" já veio seguido de 12, então o 12 vira -inf.
    params = {**DRY, "__req__": _req([10, 11, 12, 10, 11]), "ngram_size": 3, "window_size": 128,
              "dry_log": str(tmp_path / "dry.log"), "dry_rotulo": "teste"}
    out = _rodar([params])
    assert out[0, 12].item() == float("-inf")
    assert "teste" in (tmp_path / "dry.log").read_text()


def test_servidor_reimporta_a_classe_pelo_nome():
    s = DryNGramProcessor.to_str()
    codigo = ("import sys, json; from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor; "
              "p = CustomLogitProcessor.from_str(sys.stdin.read()); print(type(p).__module__, type(p).__name__)")
    env = {**os.environ, "PYTHONPATH": str(AQUI)}
    r = subprocess.run([sys.executable, "-c", codigo], input=s, capture_output=True, text=True, env=env,
                       cwd="/", timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().endswith("dry_proc DryNGramProcessor")
    assert json.loads(s)["callable"]
