"""Conferência do ensaio sem GPU, dentro da imagem: roda na véspera, por aplicar.sh verificar.

1. Os testes do processador (torch e sglang da imagem).
2. O SGLang da imagem aceita --disable-overlap-schedule.
3. O runner carrega e o comando do servidor sai como o ensaio espera.
4. As condições de partida leem Prometheus, /proc/meminfo e a pressão do kubepods.slice.
5. O relatório importa (score, grounding_to_markdown, loop_guard, repetition_guard).
"""
import inspect
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

falhas = []


def etapa(nome, fn):
    try:
        r = fn()
        print(f"ok    {nome}" + (f": {r}" if r else ""), flush=True)
    except Exception as erro:  # noqa: BLE001
        traceback.print_exc()
        falhas.append(nome)
        print(f"FALHA {nome}: {erro!r}", flush=True)


def testes_do_processador():
    import test_dry_proc as t
    n = 0
    for nome, fn in inspect.getmembers(t, inspect.isfunction):
        if not nome.startswith("test_"):
            continue
        if "tmp_path" in inspect.signature(fn).parameters:
            with tempfile.TemporaryDirectory() as d:
                fn(Path(d))
        else:
            fn()
        n += 1
    return f"{n} testes"


def flag_overlap():
    r = subprocess.run([sys.executable, "-m", "sglang.launch_server", "--help"], capture_output=True, text=True,
                       timeout=600)
    assert "--disable-overlap-schedule" in r.stdout, r.stderr[-1500:]
    return "--disable-overlap-schedule existe"


def runner():
    import ensaio_dry
    g = ensaio_dry.carregar_runner()
    args = g.parse_args(["--image_dir", "/data/medicao-teto-20261212", "--retry_mode", "off"])
    cmd = g.server_command(args, "/x")
    assert "--enable-custom-logit-processor" in cmd
    assert callable(g.parse_pdf) and callable(g.stream_request) and callable(g.split_pages)
    linhas = [l for l in (ensaio_dry.DADOS / "paginas_laco.txt").read_text().split() if l.strip()]
    faltam = [l for l in linhas if not (ensaio_dry.DADOS / l).exists()]
    assert not faltam, faltam
    assert all(p.exists() for p in ensaio_dry.PDFS.values())
    return f"{len(linhas)} páginas em laço, 2 PDFs, servidor: {' '.join(cmd[2:4])} ..."


def condicoes():
    import ensaio_dry
    assert ensaio_dry.psi_kubepods() is not None, "pressão do kubepods.slice ilegível"
    assert ensaio_dry.mem_disponivel_gib() is not None
    assert ensaio_dry.ollama_gib() is not None, "Prometheus não respondeu"
    return ensaio_dry.condicoes()[1]


def relatorio():
    import relatorio_dry  # noqa: F401
    return "importa"


etapa("testes do processador", testes_do_processador)
etapa("flag do overlap", flag_overlap)
etapa("runner", runner)
etapa("condições de partida", condicoes)
etapa("relatório", relatorio)
print("RESULTADO: " + ("tudo ok" if not falhas else f"falhas: {falhas}"), flush=True)
sys.exit(1 if falhas else 0)
