# Name That LLM

Dado um texto, qual de 18 LLMs o escreveu? Solução própria para a competição [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) do Kaggle, sem partir de notebooks públicos.

[Testar no navegador](https://huggingface.co/spaces/juan1211/name-that-llm): o modelo roda inteiro na máquina de quem visita, sem servidor.

## Resultado

| | Balanced accuracy |
|---|---:|
| Validação cruzada (5 dobras por prompt) | 0,413 |
| Leaderboard público | 0,415 |

A validação e o leaderboard ficaram a 0,002 um do outro. A diferença pequena mostra que a validação por prompt (GroupKFold) reproduz o teste, que só tem prompts que não aparecem no treino.

## Como funciona

Cada modelo tem marcas de estilo: pontuação, conectivos, aberturas, fechamentos, o jeito de montar listas. A solução junta classificadores lineares que olham para essas marcas por ângulos diferentes:

- TF-IDF de n-gramas de caracteres (2 a 5) e de palavras (1 a 2);
- a forma das palavras (`Xxxx`, `xx`, `99`), que pega o ritmo sem o assunto;
- o esqueleto de palavras funcionais, em que o conteúdo é trocado por `CONTENT` e sobram só os conectivos;
- hashing de n-gramas com SGD, treinado também no [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool), um conjunto público de textos dos mesmos 18 modelos.

As probabilidades são combinadas por média geométrica, com pesos escolhidos nas previsões fora da dobra. No fim, a saída é empurrada 30% em direção a uma distribuição equilibrada entre os 18 modelos (Sinkhorn), porque a métrica dá o mesmo peso a cada classe.

| Experimento | CV |
|---|---:|
| Caracteres, regressão logística | 0,307 |
| + palavras | 0,322 |
| + forma e esqueleto funcional | 0,342 |
| Hashing SGD + Open Pool | 0,366 |
| Blend geométrico + Sinkhorn | 0,413 |

O registro dos experimentos está em [`runs/experimentos.jsonl`](runs/experimentos.jsonl).

## Demo no navegador

A [demo](demo/) reimplementa em JavaScript o TF-IDF e a regressão logística do scikit-learn, com vocabulário de 30 mil termos por visão e pesos quantizados em int8 (3,7 MB no total, CV 0,345). Um teste de paridade ([`tests/demo_paridade.test.mjs`](tests/demo_paridade.test.mjs)) compara as probabilidades do navegador com as do Python em 300 textos: a diferença máxima fica abaixo de 0,0001 e as classes previstas batem em todos.

O treino da competição é todo em inglês, então a demo avisa quando o texto colado parece estar em outra língua.

## Próximo passo

Ajuste fino de um LLM (Qwen3-4B com QLoRA) como classificador das 18 classes, treinado no Kaggle e avaliado na mesma dobra 0 dos modelos lineares. Notebook: [`kaggle/llm_rodada_a.ipynb`](kaggle/llm_rodada_a.ipynb).

## Reproduzir

Com os dados da competição em `data/`:

```bash
pip install -e .
python scripts/run_cv.py char_word_shape_function_logreg
python scripts/blend_oof.py
pytest
```

`blend_oof.py` imprime os membros e pesos do blend, que vão para `python scripts/build_notebook.py membro=peso ...`.

O notebook de submissão é gerado a partir de `src/ntl` por [`scripts/build_notebook.py`](scripts/build_notebook.py), então o código enviado ao Kaggle é o mesmo que passa nos testes.
