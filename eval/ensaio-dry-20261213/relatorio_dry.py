"""Relatório do ensaio do DRY: um resumo curto (para o celular) e um relatorio.md completo.

Lê o que ensaio_dry.py gravou em <saida>/<braço>/. Mede, por entrada e braço:
- laço: loop_guard.has_loop (o da API) e o detector do PR #118 (repetition_guard, do fork AIwork4me);
- recall contra a referência, nas páginas em laço que têm texto de referência;
- palavras, tempo e tokens da 1ª passada; páginas a mais e vazias (o duplo <PAGE>);
- dano: páginas que mudaram (semelhança de palavras < 0,9) contra o controle, separando as
  que o controle leu sem laço (mudança suspeita) das que ele leu com laço (mudança esperada).
"""
from __future__ import annotations

import argparse
import difflib
import json
import statistics
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import grounding_to_markdown as g2m  # noqa: E402
import loop_guard  # noqa: E402
import repetition_guard as pr118  # noqa: E402
import score as sc  # noqa: E402

BRACOS = ("controle", "dry-a", "dry-b")
PDFS = {"diario47": "paginas-medicao", "tcero": "real-infra-tcero"}
LIMIAR_MUDOU = 0.9


def _md(corpo: str) -> str:
    return g2m.v2_to_markdown(g2m.parse_v2_document("<PAGE>" + corpo))


def _corpos(v2: Path) -> list[str]:
    head, *corpos = v2.read_text(encoding="utf-8").split("<PAGE>")
    return corpos if not head.strip() else [head, *corpos]


def _pagina(corpo: str, ref: str | None = None) -> dict:
    texto = _md(corpo)
    info = {"palavras": sc.words(texto), "laco": loop_guard.has_loop(corpo),
            "laco_pr118": pr118.is_looping_output("<PAGE>" + corpo), "vazia": not sc.words(texto)}
    if ref is not None:
        info["recall"] = sc.score([ref], [texto])["per_page"][0]["recall"]
    return info


def _parecido(a: list[str], b: list[str]) -> float:
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _ler_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def medir_laco(saida: Path, refs: Path) -> dict:
    out = {}
    for braco in BRACOS:
        d = saida / braco / "laco"
        metr = {m["pagina"]: m for m in _ler_jsonl(d / "metricas.jsonl")}
        paginas = {}
        for f in sorted(d.glob("*.md")):
            ref_p = refs / f"{f.stem.split('_')[0]}.txt"
            ref = ref_p.read_text(encoding="utf-8") if ref_p.exists() else None
            info = _pagina(f.read_text(encoding="utf-8"), ref)
            info.update({k: metr.get(f.stem, {}).get(k) for k in ("s", "tokens")})
            paginas[f.stem] = info
        if paginas:
            out[braco] = paginas
    return out


def medir_pdf(saida: Path, stem: str) -> dict:
    out = {}
    for braco in BRACOS:
        v2 = saida / braco / f"{stem}.v2.md"
        mj = saida / braco / f"{stem}.metrics.json"
        if not v2.exists() or not mj.exists():
            continue
        m = json.loads(mj.read_text(encoding="utf-8"))
        out[braco] = {"metricas": m, "paginas": [_pagina(c) for c in _corpos(v2)]}
    return out


def _producao(caminho: Path) -> dict | None:
    if not caminho.exists():
        return None
    m = json.loads(caminho.read_text(encoding="utf-8"))
    prob = list((m.get("first_pass_problems") or {}).values())
    return {"s": m.get("first_pass_s"), "pages_out": m.get("pages_out"), "pages_sent": m.get("pages_sent"),
            "vazias": prob.count("empty"), "lacos": prob.count("loop"),
            "tokens": (m.get("usage") or {}).get("completion_tokens")}


def _atividade(log: Path) -> dict:
    ativ: dict[str, dict] = {}
    if not log.exists():
        return ativ
    for linha in log.read_text(encoding="utf-8").splitlines():
        partes = linha.split()
        if len(partes) < 5:
            continue
        a = ativ.setdefault(partes[1], {"pedidos": 0, "passos_punidos_max": 0})
        if partes[4] == "ativo":
            a["pedidos"] += 1
        elif partes[4].startswith("passos_punidos="):
            a["passos_punidos_max"] = max(a["passos_punidos_max"], int(partes[4].split("=")[1]))
    return ativ


def montar(saida: Path, refs: Path, producao: dict[str, Path], log: Path, estado: dict) -> tuple[str, str]:
    laco = medir_laco(saida, refs)
    pdfs = {nome: medir_pdf(saida, stem) for nome, stem in PDFS.items()}
    ativ = _atividade(log)
    curto, md = [], ["# Ensaio do DRY no Unlimited-OCR-2", ""]
    md += [f"Estado: {json.dumps(estado, ensure_ascii=False)}", ""]

    if laco:
        md += ["## Páginas em laço (imagem por página)", "",
               "| braço | páginas | laço (API) | laço (PR #118) | recall mediano | palavras | tempo (s) |",
               "|---|---|---|---|---|---|---|"]
        for braco, pags in laco.items():
            rec = [p["recall"] for p in pags.values() if "recall" in p]
            rec_m = f"{statistics.median(rec):.3f}" if rec else "-"
            lac = sum(p["laco"] for p in pags.values())
            lac2 = sum(p["laco_pr118"] for p in pags.values())
            pal = sum(len(p["palavras"]) for p in pags.values())
            tempo = sum(p.get("s") or 0 for p in pags.values())
            md.append(f"| {braco} | {len(pags)} | {lac} | {lac2} | {rec_m} | {pal} | {tempo:.0f} |")
            curto.append(f"Laço ({len(pags)} p) {braco}: {lac} em laço, recall {rec_m}, {tempo:.0f} s")
        md += ["", "| página | " + " | ".join(laco) + " |", "|---|" + "---|" * len(laco)]
        for pid in next(iter(laco.values())):
            cel = []
            for pags in laco.values():
                p = pags.get(pid)
                if p is None:
                    cel.append("-")
                    continue
                rec = f"rec {p['recall']:.2f} " if "recall" in p else ""
                cel.append(f"{rec}{len(p['palavras'])} pal{' LAÇO' if p['laco'] or p['laco_pr118'] else ''}")
            md.append(f"| {pid} | " + " | ".join(cel) + " |")
        md.append("")

    for nome, bracos in pdfs.items():
        if not bracos:
            continue
        prod = _producao(producao.get(nome, Path("/nao")))
        md += [f"## {nome} ({PDFS[nome]}.pdf, 1ª passada, sem releitura)", "",
               "| braço | tempo (s) | páginas devolvidas | vazias a mais descartadas | vazias | laço (API) | laço (PR #118) | palavras | mudou, controle sem laço | mudou, controle com laço |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        if prod:
            md.append(f"| produção (overlap ligado, 12/12) | {prod['s']} | {prod['pages_out']}/{prod['pages_sent']} | - | "
                      f"{prod['vazias']} | {prod['lacos']} | - | - | - | - |")
        ctrl = bracos.get("controle")
        for braco, d in bracos.items():
            m, pags = d["metricas"], d["paginas"]
            mud_ok = mud_laco = "-"
            lista_mud = []
            if ctrl and braco != "controle" and len(ctrl["paginas"]) == len(pags):
                mud_ok = mud_laco = 0
                for i, (pc, pb) in enumerate(zip(ctrl["paginas"], pags), 1):
                    r = _parecido(pc["palavras"], pb["palavras"])
                    if r < LIMIAR_MUDOU:
                        if pc["laco"] or pc["laco_pr118"]:
                            mud_laco += 1
                        else:
                            mud_ok += 1
                            lista_mud.append(f"{i} ({r:.2f}; {len(pc['palavras'])}→{len(pb['palavras'])} pal)")
            linha = (f"| {braco} | {m.get('first_pass_s')} | {m.get('pages_out')}/{m.get('pages_sent')} | "
                     f"{m.get('dropped_empty_pages', 0)} | {sum(p['vazia'] for p in pags)} | "
                     f"{sum(p['laco'] for p in pags)} | {sum(p['laco_pr118'] for p in pags)} | "
                     f"{sum(len(p['palavras']) for p in pags)} | {mud_ok} | {mud_laco} |")
            md.append(linha)
            curto.append(f"{nome} {braco}: {m.get('first_pass_s')} s, {m.get('pages_out')}/{m.get('pages_sent')} p, "
                         f"laço {sum(p['laco'] for p in pags)}, vazias {sum(p['vazia'] for p in pags)}"
                         + (f", mudou sem laço {mud_ok}" if mud_ok != "-" else ""))
            if lista_mud:
                md.append(f"|  | páginas sem laço no controle que mudaram: {', '.join(lista_mud[:30])} |||||||||")
        if prod:
            curto.append(f"{nome} produção 12/12 (overlap): {prod['s']} s, {prod['pages_out']}/{prod['pages_sent']} p, "
                         f"laço {prod['lacos']}, vazias {prod['vazias']}")
        md.append("")

    md += ["## Atividade do DRY (log do processador)", "", f"`{json.dumps(ativ, ensure_ascii=False)}`", ""]
    curto.append("DRY ativo: " + (", ".join(f"{k} {v['pedidos']} pedidos" for k, v in ativ.items()) or "nenhum pedido"))
    return "\n".join(curto), "\n".join(md)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--saida", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--producao", default="", help="nome=caminho.metrics.json, separados por vírgula")
    a = p.parse_args()
    prod = dict(x.split("=", 1) for x in a.producao.split(",") if x)
    curto, md = montar(Path(a.saida), Path(a.ref), {k: Path(v) for k, v in prod.items()}, Path(a.log), {})
    print(curto)
    print("-" * 40)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
