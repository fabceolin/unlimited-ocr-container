"""Testes do cálculo do DRY (dry_core.penalidades). Rodam sem torch e sem sglang."""
import math

import pytest

from dry_core import BLOCK, FORK, penalidades

P = dict(multiplicador=0.8, base=1.75, permitido=2, janela=256, quebras=frozenset())


def test_sem_repeticao_nao_pune():
    assert penalidades([10, 11, 12, 13, 14], **P) == {}


def test_lacoo_exato_pune_o_token_que_continua_a_copia():
    # a b c a b c a b: o sufixo "c a b" já apareceu seguido de "c".
    seq = [1, 2, 3, 1, 2, 3, 1, 2]
    pen = penalidades(seq, **P)
    assert set(pen) == {3}
    # A cópia mais longa casa 5 tokens (2 3 1 2 contra o começo): 0,8 x 1,75^(5-2).
    assert pen[3] == pytest.approx(0.8 * 1.75 ** 3)


def test_casamento_menor_que_o_permitido_nao_pune():
    # "x 2" casa só 1 token com "1 2"; o permitido é 2.
    assert penalidades([1, 2, 9, 7, 2], **P) == {}


def test_quebra_corta_o_casamento():
    # Com 5 como quebra, a cópia "5 1 2" casa só "1 2" (2 tokens).
    seq = [5, 1, 2, 3, 5, 1, 2]
    sem = penalidades(seq, **P)
    com = penalidades(seq, **{**P, "quebras": frozenset({5})})
    assert sem[3] == pytest.approx(0.8 * 1.75 ** 1)
    assert com[3] == pytest.approx(0.8 * 1.75 ** 0)


def test_token_de_quebra_nunca_e_punido():
    # Linha repetida "1 2 NL": o NL que fecharia a linha não leva punição.
    nl = 99
    seq = [1, 2, nl, 1, 2]
    assert penalidades(seq, **{**P, "quebras": frozenset({nl})}) == {}


def test_ultimo_token_de_quebra_nao_pune():
    nl = 99
    seq = [1, 2, nl, 1, 2, nl]
    assert penalidades(seq, **{**P, "quebras": frozenset({nl})}) == {}


def test_cabecalho_do_bloco_fica_de_fora():
    # Dentro de <BLOCK>label[...]: a coordenada repete por coluna e não é texto.
    seq = [BLOCK, 7, 61, 499, 14, FORK, 40, 41, BLOCK, 7, 61, 499, 14]
    assert penalidades(seq, **P) == {}
    # Depois do <FORK>, o texto volta a contar.
    seq = [FORK, 40, 41, 42, 40, 41]
    assert set(penalidades(seq, **P)) == {42}


def test_janela_ignora_a_copia_antiga():
    seq = [1, 2, 3] + list(range(100, 300)) + [1, 2]
    assert set(penalidades(seq, **P)) == {3}
    assert penalidades(seq, **{**P, "janela": 150}) == {}


def test_expoente_tem_teto():
    seq = [1, 2] * 200
    pen = penalidades(seq, **P)
    assert set(pen) == {1}
    assert math.isfinite(pen[1])
    assert pen[1] == pytest.approx(0.8 * 1.75 ** 30)


def test_multiplicador_zero_desliga():
    assert penalidades([1, 2, 3, 1, 2, 3, 1, 2], **{**P, "multiplicador": 0}) == {}


def test_contagem_nao_e_punida_so_a_copia_exata():
    # "de 4231, de 4232," → a próxima unidade "3" é nova; só as já vistas (1, 2) levam punição.
    de, esp, n423, v = 392, 223, 22307, 14
    seq = [de, esp, n423, 19, v, de, esp, n423, 20, v, de, esp, n423]
    assert set(penalidades(seq, **P)) == {19, 20}
