"""Processador do ensaio: o DRY de dry_core por cima do processador do servidor.

Liga por pedido: só os pedidos com custom_params["dry_multiplier"] > 0 levam a punição. O resto
segue para DeepseekOCRNoRepeatNGramLogitProcessor sem mudança (n-gram, guarda de página, parada
periódica). O servidor importa este módulo pelo nome (dill guarda a classe por referência): o
diretório dele precisa estar no PYTHONPATH do servidor.

O DRY lê req.output_ids. Com o overlap schedule ligado, essa lista chega um token atrasada, e a
punição cai no token errado: rode o servidor com --disable-overlap-schedule.
"""
from __future__ import annotations

import os
import time

import torch
from sglang.srt.sampling.custom_logit_processor import DeepseekOCRNoRepeatNGramLogitProcessor

from dry_core import ESTRUTURA, penalidades

REGISTRO_A_CADA = 500


def _registrar(params: dict, req, evento: str) -> None:
    caminho = params.get("dry_log")
    if not caminho:
        return
    try:
        with open(caminho, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {params.get('dry_rotulo', '?')} pid={os.getpid()} "
                    f"req={getattr(req, 'rid', id(req))} {evento}\n")
    except OSError:
        pass


def _config(params: dict, multiplicador: float) -> dict:
    return {
        "multiplicador": multiplicador,
        "base": float(params.get("dry_base") or 1.75),
        "permitido": int(params.get("dry_allowed_length") or 2),
        "janela": int(params.get("dry_last_n") or 256),
        "quebras": frozenset(int(t) for t in params.get("dry_breakers") or ()) | ESTRUTURA,
    }


class DryNGramProcessor(DeepseekOCRNoRepeatNGramLogitProcessor):
    """DRY por pedido, depois o processador do servidor."""

    def __call__(self, logits, custom_param_list=None):
        if custom_param_list:
            linhas, colunas, valores = [], [], []
            vocab = logits.shape[-1]
            for b, params in enumerate(custom_param_list):
                if not params:
                    continue
                try:
                    multiplicador = float(params.get("dry_multiplier") or 0)
                except (TypeError, ValueError):
                    multiplicador = 0.0
                req = params.get("__req__")
                if multiplicador <= 0 or req is None:
                    continue
                cfg = getattr(req, "_dry_cfg", None)
                if cfg is None:
                    cfg = _config(params, multiplicador)
                    req._dry_cfg = cfg
                    req._dry_passos = 0
                    _registrar(params, req, "ativo")
                pen = penalidades(req.output_ids, **cfg)
                if not pen:
                    continue
                req._dry_passos += 1
                if req._dry_passos % REGISTRO_A_CADA == 0:
                    _registrar(params, req, f"passos_punidos={req._dry_passos}")
                for t, p in pen.items():
                    if 0 <= t < vocab:
                        linhas.append(b)
                        colunas.append(t)
                        valores.append(-p)
            if linhas:
                idx = torch.tensor([linhas, colunas], dtype=torch.int64)
                val = torch.tensor(valores, dtype=torch.float32)
                if logits.is_cuda:
                    idx = idx.pin_memory().to(logits.device, non_blocking=True)
                    val = val.pin_memory().to(logits.device, non_blocking=True)
                logits.index_put_((idx[0], idx[1]), val.to(logits.dtype), accumulate=True)
        return super().__call__(logits, custom_param_list)
