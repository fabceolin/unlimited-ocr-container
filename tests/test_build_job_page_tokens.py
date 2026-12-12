"""The API passes the per-page token cap and the page window to the GPU Job.

With the old cap of 5000 tokens, a dense gazette page (about 9300 tokens) stopped in the middle of a word.
The cap and the window go together: 2 pages of 12000 tokens fit the KV pool of an RTX 3060 (31264 tokens),
3 pages do not.
"""

from test_build_job_priority import GPU_ENV, _recarregar


def _valor(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def _args(monkeypatch, **env) -> list[str]:
    for key in ("OCR_MAX_PAGE_TOKENS", "OCR_PAGE_WINDOW"):
        monkeypatch.delenv(key, raising=False)
    app = _recarregar(monkeypatch, **env)
    job, _ = app.build_job("r1", "gundam", 1)
    return job.spec.template.spec.containers[0].args


def test_job_gpu_passa_teto_de_12000_e_janela_de_2(monkeypatch):
    args = _args(monkeypatch, **GPU_ENV)
    assert _valor(args, "--max_page_tokens") == "12000"
    assert _valor(args, "--page_window") == "2"


def test_job_gpu_passa_o_teto_e_a_janela_do_ambiente(monkeypatch):
    args = _args(monkeypatch, OCR_MAX_PAGE_TOKENS="9000", OCR_PAGE_WINDOW="1", **GPU_ENV)
    assert _valor(args, "--max_page_tokens") == "9000"
    assert _valor(args, "--page_window") == "1"


def test_job_cpu_nao_passa_argumento_so_da_gpu(monkeypatch):
    args = _args(monkeypatch)
    assert "--max_page_tokens" not in args
    assert "--page_window" not in args



def test_job_gpu_passa_o_prazo_do_job_ao_runner(monkeypatch):
    # O runner não começa uma releitura que passaria do prazo: o Job morto perde o documento inteiro.
    for key in ("OCR_MAX_PAGE_TOKENS", "OCR_PAGE_WINDOW"):
        monkeypatch.delenv(key, raising=False)
    app = _recarregar(monkeypatch, **GPU_ENV)
    job, _ = app.build_job("r1", "gundam", 1, pages=90)
    args = job.spec.template.spec.containers[0].args
    assert _valor(args, "--deadline_s") == str(job.spec.active_deadline_seconds)
    assert job.spec.active_deadline_seconds == app.job_deadline(90)
