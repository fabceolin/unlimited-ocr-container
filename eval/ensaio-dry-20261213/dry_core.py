"""DRY ("Don't Repeat Yourself") para a saída v2 do Unlimited-OCR-2, sem torch e sem sglang.

Semântica do llama.cpp (PR 6839): o token que continuaria uma cópia de comprimento L >= permitido
leva punição de multiplicador x base^(L - permitido) no logit. Diferenças, para a saída v2:

- PAGE, BLOCK, FORK e CHILD são sempre quebras: o casamento não atravessa a marca, e a marca nunca é punida;
- o cabeçalho do bloco (de BLOCK até FORK) fica de fora: a coordenada repete por coluna e não é texto;
- nenhum token de quebra é punido (fim de linha, de célula ou de bloco nunca atrasa);
- o casamento para em TETO_CASAMENTO tokens e o expoente em TETO_EXPOENTE, para o custo e o float.

Só a cópia exata é punida. Um laço que conta ("de 4231, de 4232, ...") escapa: a próxima unidade é nova.
"""
from __future__ import annotations

PAGE, BLOCK, FORK, CHILD = 128827, 128828, 128829, 128830
ESTRUTURA = frozenset({PAGE, BLOCK, FORK, CHILD})
TETO_CASAMENTO = 64
TETO_EXPOENTE = 30


def no_cabecalho(seq) -> bool:
    """True quando o último BLOCK vem depois do último FORK (dentro de BLOCK label[...])."""
    for t in reversed(seq):
        if t == FORK:
            return False
        if t == BLOCK:
            return True
    return False


def penalidades(seq, *, multiplicador: float, base: float, permitido: int, janela: int,
                quebras: frozenset) -> dict[int, float]:
    """Punição de cada token candidato a seguir `seq` (ids da saída, sem o prompt)."""
    n = len(seq)
    if multiplicador <= 0 or n < 2:
        return {}
    quebras = quebras | ESTRUTURA
    ultimo = seq[-1]
    if ultimo in quebras or no_cabecalho(seq):
        return {}
    inicio = max(0, n - janela)
    melhor: dict[int, int] = {}
    for i in range(n - 2, inicio - 1, -1):
        if seq[i] != ultimo:
            continue
        candidato = seq[i + 1]
        if candidato in quebras:
            continue
        k = 0
        while (k < TETO_CASAMENTO and i - k >= inicio and seq[i - k] == seq[n - 1 - k]
               and seq[i - k] not in quebras):
            k += 1
        if k >= permitido and k > melhor.get(candidato, 0):
            melhor[candidato] = k
    return {t: multiplicador * base ** min(k - permitido, TETO_EXPOENTE) for t, k in melhor.items()}
