"""Ensaio do DRY no Unlimited-OCR-2 (13/12/2026), dentro da imagem unlimited-ocr-gpu:e5ecab9.

Cada tique do CronJob (a cada 15 min, das 08:00 às 17:45) roda este roteiro:

1. Dia diferente de SO_EM, ou estado.json já existe: sai (o ensaio já partiu, terminou ou desistiu).
2. Confere as condições de partida: hora 08-22, Ollama < 2 GiB na GPU, MemAvailable >= 40 GiB e pressão de
   memória do kubepods.slice (some avg10) < 5. Não valem: avisa no 1º tique e desiste no último.
3. Valem: grava o estado, avisa, sobe um servidor SGLang com --disable-overlap-schedule e roda a
   1ª passada (sem releitura) de três braços em três entradas, entrada por entrada:
   controle (servidor de hoje), dry-a (DRY do llama.cpp, permitido 2) e dry-b (permitido 4, tags de
   tabela como quebra). Entradas: as 14 páginas em laço de 12/12, o diário de 47 páginas e o tcero.
4. Guarda a cada 1 s: pressão > 10 ou 21:50 matam o servidor. Antes de cada leitura, só parte se
   ela cabe até as 21:45.
5. Relatório em relatorio.md e aviso com o resumo no Telegram e no ntfy.

MODO=teste só confere as condições e manda um aviso [teste]: nada de GPU.
"""
from __future__ import annotations

import datetime as dt
import importlib.machinery
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

CODIGO = Path(__file__).resolve().parent
sys.path.insert(0, str(CODIGO))

from avisar import avisar  # noqa: E402

BRT = dt.timezone(dt.timedelta(hours=-3))
DADOS = Path("/data/medicao-teto-20261212")
REFS = CODIGO.parent / "ref"
SAIDA = Path("/workspace/outputs/ensaio-dry-20261213")
LOGS = Path("/workspace/log/ensaio-dry-20261213")
ESTADO = SAIDA / "estado.json"
AVISO_CONDICOES = SAIDA / "aviso-condicoes.txt"
PSI = Path(os.environ.get("PSI_KUBEPODS", "/host/kubepods-memory.pressure"))
PROMETHEUS = os.environ.get("PROMETHEUS", "http://licitaeasy-observability-prometheus.licitaeasy.svc:9090")
PRODUCAO = {"diario47": Path("/workspace/outputs/medicao-teto-20261212/r5-novo/paginas-medicao.metrics.json"),
            "tcero": Path("/workspace/outputs/medicao-teto-20261212/r6-editais/real-infra-tcero.metrics.json")}
PARTIR_ATE = dt.time(17, 40)   # o último tique é 17:45
PARAR = dt.time(21, 45)        # nenhuma leitura começa se não acaba antes
MATAR = dt.time(21, 50)        # a guarda mata o servidor
LIMITE_PSI = 10.0
LEMBRETE = ("Para apagar o CronJob, o Secret e o namespace de nada: "
            "bash ~/.local/state/licityeasy/ocr-dry/aplicar.sh remover")

QUEBRAS = json.loads((CODIGO / "quebras.json").read_text())
DRY_A = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_last_n": 256,
         "dry_breakers": QUEBRAS["linha"]}
DRY_B = {**DRY_A, "dry_allowed_length": 4, "dry_breakers": QUEBRAS["linha"] + QUEBRAS["tabela"]}
BRACOS = {"controle": None, "dry-a": DRY_A, "dry-b": DRY_B}
# Estimativa da 1ª passada (s), antes de o controle medir a de hoje: produção de 12/12 x 1,5.
ESTIMATIVA = {"laco": 14 * 90, "diario47": 1300, "tcero": 860}
PDFS = {"diario47": DADOS / "pdf-r5/paginas-medicao.pdf", "tcero": DADOS / "editais/real-infra-tcero.pdf"}


def agora() -> dt.datetime:
    return dt.datetime.now(BRT)


def hoje_as(h: dt.time) -> dt.datetime:
    return dt.datetime.combine(agora().date(), h, tzinfo=BRT)


# --- condições de partida -----------------------------------------------------------------------
def psi_kubepods() -> float | None:
    try:
        for linha in PSI.read_text().splitlines():
            if linha.startswith("some"):
                return float(linha.split()[1].split("=")[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def mem_disponivel_gib() -> float | None:
    try:
        for linha in Path("/proc/meminfo").read_text().splitlines():
            if linha.startswith("MemAvailable:"):
                return int(linha.split()[1]) / 1048576
    except (OSError, ValueError):
        return None
    return None


def ollama_gib() -> float | None:
    # Memória de vídeo das GPUs do Ollama (as P40 e as 3060 alocadas ao namespace ollama), pelo DCGM.
    # O working set do namespace contava o cache de leitura do arquivo do modelo: em 13/12 ele ficou em
    # 6,2 GiB por horas com as GPUs em 0 MiB, e barrou a partida sem modelo carregado.
    consulta = ('sum(DCGM_FI_DEV_FB_USED{modelName=~".*P40.*"} or DCGM_FI_DEV_FB_USED{namespace="ollama"})'
                '/1024')
    url = f"{PROMETHEUS}/api/v1/query?" + urllib.parse.urlencode({"query": consulta})
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            return float(json.load(r)["data"]["result"][0]["value"][1])
    except Exception:  # noqa: BLE001
        return None


def condicoes() -> tuple[bool, str]:
    h = agora().time()
    oll, mem, psi = ollama_gib(), mem_disponivel_gib(), psi_kubepods()
    ok = (dt.time(8) <= h < dt.time(22) and oll is not None and oll < 2 and mem is not None and mem >= 40
          and psi is not None and psi < 5)
    fmt = lambda v, f: "desconhecido" if v is None else f.format(v)  # noqa: E731
    texto = (f"hora {h:%H:%M}, Ollama na GPU {fmt(oll, '{:.1f} GiB')} (< 2), MemAvailable {fmt(mem, '{:.1f} GiB')} "
             f"(>= 40), pressão de memória {fmt(psi, '{:.2f}')} (< 5)")
    return ok, texto


def gravar_estado(**campos) -> dict:
    atual = json.loads(ESTADO.read_text()) if ESTADO.exists() else {}
    atual.update(campos, atualizado=agora().isoformat(timespec="seconds"))
    ESTADO.write_text(json.dumps(atual, ensure_ascii=False, indent=1))
    return atual


# --- guarda ---------------------------------------------------------------------------------------
class Guarda(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.proc: subprocess.Popen | None = None
        self.motivo: str | None = None
        self.fim = threading.Event()

    def run(self) -> None:
        while not self.fim.is_set():
            p = psi_kubepods()
            if p is not None and p > LIMITE_PSI:
                self.motivo = f"pressão de memória do kubepods.slice some avg10={p:.2f} > {LIMITE_PSI}"
            elif agora() >= hoje_as(MATAR):
                self.motivo = f"relógio: {MATAR:%H:%M}"
            if self.motivo:
                print(f"GUARDA: {self.motivo}; mato o servidor", flush=True)
                if self.proc and self.proc.poll() is None:
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                return
            self.fim.wait(1)


# --- leitura --------------------------------------------------------------------------------------
def carregar_runner():
    sys.path.insert(0, "/usr/local/bin")
    loader = importlib.machinery.SourceFileLoader("gpu_infer", "/usr/local/bin/unlimited-ocr-gpu")
    spec = importlib.util.spec_from_loader("gpu_infer", loader)
    g = importlib.util.module_from_spec(spec)
    loader.exec_module(g)
    return g


def cabe(estimativa_s: float) -> bool:
    return agora() + dt.timedelta(seconds=estimativa_s) <= hoje_as(PARAR)


def ensaio() -> tuple[str, str]:
    g = carregar_runner()
    os.environ["PYTHONPATH"] = f"{CODIGO}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")
    LOGS.mkdir(parents=True, exist_ok=True)
    dry_log = LOGS / "dry-ativo.log"
    args = g.parse_args(["--image_dir", str(DADOS), "--output_dir", str(SAIDA), "--gpu", "0",
                         "--server_log", str(LOGS / "sglang.log"), "--max_page_tokens", "12000",
                         "--retry_mode", "off"])
    model_path = g.resolve_model(args.model_dir, args.model_revision)
    env = g.server_env(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
    base_url = f"http://127.0.0.1:{args.port}"

    braco_atual: dict = {}
    original = g.build_payload

    def build_payload(a, parts, ngram, mode):
        p = original(a, parts, ngram, mode)
        p["custom_params"].update(braco_atual)
        return p

    g.build_payload = build_payload
    paginas_laco = [l.strip() for l in (DADOS / "paginas_laco.txt").read_text().split() if l.strip()]
    tempos: dict[str, float] = {}
    feitos, pulados, falhas = [], [], []
    parada: str | None = None

    def ler(entrada: str, destino: Path, ngram: str) -> None:
        if entrada == "laco":
            (destino / "laco").mkdir(exist_ok=True)
            with open(destino / "laco" / "metricas.jsonl", "a", encoding="utf-8") as m:
                for rel in paginas_laco:
                    caminho = DADOS / rel
                    payload = g.build_payload(args, [g.image_part(str(caminho), args.jpeg_quality)], ngram, "gundam")
                    r = g.stream_request(base_url, payload, args.request_timeout)
                    corpo = g.split_pages(r["text"])
                    texto = corpo[0] if corpo else ""
                    (destino / "laco" / f"{caminho.stem}.md").write_text(texto, encoding="utf-8")
                    u = r.get("usage") or {}
                    m.write(json.dumps({"pagina": caminho.stem, "s": r["elapsed_s"],
                                        "tokens": u.get("completion_tokens")}) + "\n")
                    m.flush()
        else:
            args.pdf = str(PDFS[entrada])
            metr = g.parse_pdf(args, base_url, ngram, destino)
            (destino / f"{PDFS[entrada].stem}.metrics.json").write_text(
                json.dumps(metr, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    guarda = Guarda()
    with open(args.server_log, "w", encoding="utf-8") as log_fh:
        cmd = g.server_command(args, model_path) + ["--disable-overlap-schedule"]
        proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
        guarda.proc = proc
        guarda.start()
        try:
            g.wait_for_server(proc, base_url, args.server_timeout)
            print("servidor pronto (sem overlap)", flush=True)
            from sglang.srt.sampling.custom_logit_processor import DeepseekOCRNoRepeatNGramLogitProcessor

            from dry_proc import DryNGramProcessor
            proc_str = {"controle": DeepseekOCRNoRepeatNGramLogitProcessor.to_str(),
                        "dry": DryNGramProcessor.to_str()}
            for entrada in ("laco", "diario47", "tcero"):
                for braco, dry in BRACOS.items():
                    est = tempos.get(entrada, ESTIMATIVA[entrada]) * (1.0 if braco == "controle" else 1.5)
                    if guarda.motivo or not cabe(est):
                        pulados.append(f"{entrada}/{braco}")
                        continue
                    braco_atual.clear()
                    if dry:
                        braco_atual.update(dry, dry_rotulo=f"{braco}:{entrada}", dry_log=str(dry_log))
                    ngram = proc_str["dry" if dry else "controle"]
                    destino = SAIDA / braco
                    destino.mkdir(parents=True, exist_ok=True)
                    gravar_estado(lendo=f"{entrada}/{braco}")
                    print(f"== {entrada} / {braco} (estimativa {est:.0f} s)", flush=True)
                    t0 = time.monotonic()
                    try:
                        ler(entrada, destino, ngram)
                    except Exception as erro:  # noqa: BLE001
                        if guarda.motivo or proc.poll() is not None:
                            raise
                        falhas.append(f"{entrada}/{braco}: {type(erro).__name__}: {str(erro)[:200]}")
                        print(f"   falhou: {falhas[-1]}", flush=True)
                        continue
                    dur = time.monotonic() - t0
                    if braco == "controle":
                        tempos[entrada] = dur
                    feitos.append(f"{entrada}/{braco} {dur:.0f} s")
                    print(f"   {entrada}/{braco}: {dur:.0f} s", flush=True)
        except Exception as erro:  # noqa: BLE001
            parada = guarda.motivo or f"o servidor parou ({type(erro).__name__}: {str(erro)[:200]})"
            traceback.print_exc()
            print(f"ensaio interrompido: {parada}", flush=True)
        finally:
            guarda.fim.set()
            g.stop_server(proc)
    parada = parada or guarda.motivo
    estado = gravar_estado(estado="terminado" if not (parada or pulados or falhas) else "parcial",
                           feitos=feitos, pulados=pulados, falhas=falhas, parada=parada, lendo=None)
    return montar_relatorio(estado, dry_log, parada, pulados, falhas, feitos)


def montar_relatorio(estado: dict, dry_log: Path, motivo: str | None, pulados: list[str],
                     falhas: list[str], feitos: list[str]) -> tuple[str, str]:
    import relatorio_dry

    curto, md = relatorio_dry.montar(SAIDA, REFS, PRODUCAO, dry_log, estado)
    (SAIDA / "relatorio.md").write_text(md, encoding="utf-8")
    nivel = "OK"
    extra = []
    if motivo:
        nivel = "ATENÇÃO"
        extra.append(f"O ensaio parou antes do fim: {motivo}.")
    if pulados:
        nivel = "ATENÇÃO"
        extra.append(f"Não couberam até {PARAR:%H:%M}: {', '.join(pulados)}.")
    if falhas:
        nivel = "ATENÇÃO"
        extra.append(f"Leituras que falharam: {'; '.join(falhas)}.")
    if not feitos:
        nivel = "FALHOU"
        extra.append("Nenhuma leitura terminou.")
    return nivel, "\n".join(extra + [curto, "Detalhe: /srv/unlimited-ocr/outputs/ensaio-dry-20261213/relatorio.md",
                                      LEMBRETE])


def main() -> int:
    modo = os.environ.get("MODO", "ensaio")
    SAIDA.mkdir(parents=True, exist_ok=True)
    if modo == "teste":
        ok, texto = condicoes()
        avisar("[teste] Ensaio do DRY: CronJob armado",
               f"Condições agora: {texto} ({'valem' if ok else 'não valem'}). O ensaio parte às 08:00 de "
               f"{os.environ.get('SO_EM', '?')} se elas valerem; senão tenta a cada 15 min até 17:45.", "INFO")
        return 0

    so_em = os.environ.get("SO_EM", "")
    if so_em and so_em != agora().date().isoformat():
        print(f"SO_EM={so_em}, hoje é {agora().date()}: nada a fazer.")
        return 0
    if ESTADO.exists():
        estado = json.loads(ESTADO.read_text())
        print(f"estado.json já existe: {json.dumps(estado, ensure_ascii=False)[:300]}")
        # Forbid: este tique só roda sem outro Job ativo. "iniciado" aqui quer dizer que o pod do ensaio
        # morreu sem chegar ao relatório (OOM, prazo do Job, reinício do nó).
        if estado.get("estado") == "iniciado":
            estado = gravar_estado(estado="morreu", parada="o pod do ensaio parou sem relatório")
            try:
                nivel, corpo = montar_relatorio(estado, LOGS / "dry-ativo.log", estado["parada"],
                                                [], [], ["?"])
            except Exception as erro:  # noqa: BLE001
                corpo = f"O relatório parcial também falhou: {type(erro).__name__}."
            avisar("Ensaio do DRY: o pod morreu no meio",
                   f"Lendo {estado.get('lendo')} quando parou. kubectl -n ocr get jobs -l "
                   f"app.kubernetes.io/name=unlimited-ocr-ensaio-dry; kubectl describe do pod.\n{corpo}", "FALHOU")
        return 0

    ok, texto = condicoes()
    print(f"condições: {texto} -> {'valem' if ok else 'não valem'}", flush=True)
    if not ok:
        if agora().time() >= PARTIR_ATE:
            gravar_estado(estado="desistiu", condicoes=texto)
            avisar("Ensaio do DRY: não partiu hoje",
                   f"As condições não valeram em nenhum tique das 08:00 às 17:45. Último: {texto}.\n{LEMBRETE}",
                   "ATENÇÃO")
        elif not AVISO_CONDICOES.exists():
            AVISO_CONDICOES.write_text(texto)
            avisar("Ensaio do DRY: esperando as condições",
                   f"{texto}. Tento de novo a cada 15 min até 17:45.", "INFO")
        return 0

    gravar_estado(estado="iniciado", inicio=agora().isoformat(timespec="seconds"), condicoes=texto)
    avisar("Ensaio do DRY: começou",
           f"{texto}. Três braços (controle, dry-a, dry-b) em 14 páginas em laço, no diário de 47 páginas e no "
           f"tcero; 1ª passada sem overlap. Previsão: 2 a 3 h.", "INFO")
    try:
        nivel, corpo = ensaio()
        if json.loads(ESTADO.read_text()).get("estado") == "iniciado":
            gravar_estado(estado="terminado" if nivel == "OK" else "parcial")
        titulo = {"OK": "terminou", "ATENÇÃO": "terminou em parte", "FALHOU": "FALHOU"}[nivel]
        avisar(f"Ensaio do DRY: {titulo}", corpo, nivel)
    except Exception as erro:  # noqa: BLE001
        traceback.print_exc()
        gravar_estado(estado="falhou", erro=repr(erro)[:500])
        avisar("Ensaio do DRY: FALHOU",
               f"{type(erro).__name__}: {str(erro)[:300]}. Log: kubectl -n ocr logs job/<job>; "
               f"servidor: /srv/unlimited-ocr/log/ensaio-dry-20261213/sglang.log.\n{LEMBRETE}", "FALHOU")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
