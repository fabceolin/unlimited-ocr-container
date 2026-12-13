"""Aviso no Telegram (bot do Grafana) e no ntfy, como em deploy/conferencia-backup/conferencia.py.

As credenciais vêm do Secret `notificacao` (TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, NTFY_TOKEN). Nenhum erro
sobe: o aviso devolve a lista de canais que falharam, sem segredo na mensagem.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

NIVEIS = {"OK": (3, "white_check_mark"), "ATENÇÃO": (4, "warning"), "FALHOU": (5, "rotating_light"),
          "INFO": (2, "information_source")}


def _telegram(token: str, chat: str, titulo: str, corpo: str) -> None:
    dados = urllib.parse.urlencode({"chat_id": chat, "text": f"{titulo}\n\n{corpo}"[:4000]}).encode()
    pedido = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=dados)
    with urllib.request.urlopen(pedido, timeout=20) as resposta:
        if not json.load(resposta).get("ok"):
            raise RuntimeError("o Telegram respondeu ok=false")


def _ntfy(base: str, topico: str, token: str, titulo: str, corpo: str, nivel: str) -> None:
    prioridade, etiqueta = NIVEIS[nivel]
    dados = json.dumps({"topic": topico, "title": titulo, "message": corpo[:3900],
                        "priority": prioridade, "tags": [etiqueta, "mag"]}).encode("utf-8")
    pedido = urllib.request.Request(
        base.rstrip("/") + "/", data=dados,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(pedido, timeout=20) as resposta:
        if resposta.status != 200:
            raise RuntimeError(f"o ntfy respondeu {resposta.status}")


def _sem_segredo(erro: Exception) -> str:
    if isinstance(erro, urllib.error.HTTPError):
        return f"HTTP {erro.code}"
    if isinstance(erro, urllib.error.URLError):
        return f"rede: {type(erro.reason).__name__}"
    return type(erro).__name__ + (f": {erro}" if isinstance(erro, (RuntimeError, KeyError, ValueError)) else "")


def avisar(titulo: str, corpo: str, nivel: str = "INFO") -> list[str]:
    env = os.environ
    falhas = []
    try:
        _telegram(env["TELEGRAM_TOKEN"], env["TELEGRAM_CHAT_ID"], titulo, corpo)
    except Exception as erro:  # noqa: BLE001
        falhas.append(f"telegram: {_sem_segredo(erro)}")
    try:
        _ntfy(env.get("NTFY_URL", "http://ntfy.ntfy.svc"), env.get("NTFY_TOPICO", "uops"), env["NTFY_TOKEN"],
              titulo, corpo, nivel)
    except Exception as erro:  # noqa: BLE001
        falhas.append(f"ntfy: {_sem_segredo(erro)}")
    print(f"aviso [{nivel}] {titulo!r}: " + ("; ".join(falhas) if falhas else "Telegram e ntfy ok"), flush=True)
    return falhas
