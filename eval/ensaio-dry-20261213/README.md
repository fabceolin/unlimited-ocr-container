# Ensaio do DRY no processador do servidor (13/12/2026)

O ensaio mede se o DRY evita o laço de repetição do Unlimited-OCR-2 sem estragar as páginas normais. Ele roda
num CronJob do namespace `ocr` e avisa no Telegram e no ntfy. O resultado ainda não existe: este diretório
guarda o código como ele roda.

## O que o ensaio mede

O DRY vem do llama.cpp e da amostragem do fork `guoqing1988/Unlimited-OCR-Server`. O token que continuaria
uma cópia de L tokens leva punição de `multiplicador x base^(L - permitido)` no logit.

O ensaio lê a 1ª passada, sem releitura, em três braços:

| Braço | Configuração |
|---|---|
| controle | o processador do servidor, sem mudança |
| dry-a | multiplicador 0,8, base 1,75, permitido 2, janela 256; o fim de linha corta a cópia |
| dry-b | igual ao dry-a com permitido 4; as tags de tabela também cortam a cópia |

As entradas são as 14 páginas em laço de 12/12, o diário de 47 páginas e o edital tcero (86 páginas).

O relatório compara, por braço:

- páginas em laço, pelo `loop_guard` e pelo detector do PR #118;
- recall contra a referência, nas páginas em laço com texto de referência;
- tempo, páginas a mais e páginas vazias da 1ª passada;
- páginas que mudaram contra o controle. Uma mudança numa página que o controle leu sem laço é suspeita.

## Por que o servidor roda sem overlap

Com o overlap schedule ligado, o processador lê `req.output_ids` um token atrasado. O DRY então pune o token
que acabou de sair, não o próximo. O mesmo atraso força o `<PAGE>` duas vezes (a brecha do duplo `<PAGE>`).
Por isso os três braços rodam com `--disable-overlap-schedule`. O controle também mede o efeito do overlap
desligado contra a produção de 12/12 (overlap ligado).

## Arquivos

| Arquivo | Papel |
|---|---|
| `dry_core.py` | cálculo da punição, sem torch nem sglang |
| `dry_proc.py` | `DryNGramProcessor`: o DRY por cima de `DeepseekOCRNoRepeatNGramLogitProcessor` |
| `ensaio_dry.py` | o roteiro de cada tique: condições, braços, guarda, relatório e aviso |
| `relatorio_dry.py` | o relatório curto (celular) e o `relatorio.md` |
| `avisar.py` | o aviso no Telegram e no ntfy |
| `verificar.py` | a conferência sem GPU, dentro da imagem |
| `quebras.json` | os ids de fim de linha (852) e de tag de tabela (9) do tokenizer do modelo |
| `repetition_guard.py` | o detector do PR #118, sem mudança (ver "Código de terceiros") |
| `cronjob.yaml`, `aplicar.sh` | o CronJob `ocr/ensaio-dry` e o script de aplicar, verificar, testar e remover |

O servidor importa `dry_proc` pelo nome: o `dill` guarda a classe por referência. O roteiro põe o diretório
no `PYTHONPATH` antes de subir o servidor.

## Montagem

O pod monta `/srv/unlimited-ocr/data` em `/data`, só leitura. O roteiro lê o código de
`/srv/unlimited-ocr/data/ensaio-dry-20261213/codigo/` e as referências de `.../ref/`.

1. Copie os arquivos deste diretório (menos `cronjob.yaml`, `aplicar.sh` e `conftest.py`) para `codigo/`.
2. Copie `scripts/loop_guard.py`, `scripts/grounding_to_markdown.py` e `eval/score.py` para `codigo/`.
3. Copie as referências de texto das páginas em laço para `ref/`.
4. Rode `aplicar.sh aplicar`, depois `aplicar.sh verificar` e `aplicar.sh teste`.

Em 12/12 às 23:00, as cópias de `codigo/` eram idênticas a este commit, e o `verificar` passou na imagem
`unlimited-ocr-gpu:e5ecab9`.

## Testes

- `test_dry_core.py` e `test_ensaio_tiques.py` rodam em qualquer Python 3.10 com pytest.
- `test_dry_proc.py` precisa de torch e sglang: rode-o na imagem (`aplicar.sh verificar`). Fora dela, o
  `conftest.py` tira o arquivo da coleta.

## Código de terceiros

`repetition_guard.py` vem do PR #118 de `baidu/Unlimited-OCR`, ramo `fix/uocr55-bounded-structured-repetition`
de `AIwork4me/Unlimited-OCR`, commit `486f07e2884df5c396e017aff417253aef341044`. Licença MIT, a do repositório
de origem. O ensaio o usa só como segundo detector de laço no relatório.

## Limites

- O DRY pune só a cópia exata. Um laço que conta ("de 4231, de 4232, ...") escapa por desenho.
- O ensaio não mede o DRY com o overlap ligado.
- Condições de partida: Ollama abaixo de 2 GiB, MemAvailable de 40 GiB ou mais e pressão de memória do
  `kubepods.slice` abaixo de 5. Sem elas, o ensaio espera até 17:45 e desiste.
