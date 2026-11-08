# Name That LLM: Qwen3-4B com LoRA, n-gramas e um modelo por texto em cada prompt

No treino, cada prompt foi respondido uma vez por cada um dos 18 modelos. Este notebook usa essa estrutura no teste.

1. O Qwen3-4B-Base em 4 bits, ajustado com LoRA como classificador dos 18 modelos, dá uma probabilidade por modelo.
2. Um classificador de n-gramas com hashing e SGD, treinado no train e no Open Pool, dá outra.
3. As duas são combinadas por média geométrica, com pesos 0,8 (n-gramas) e 1,0 (Qwen).
4. Os textos do teste são agrupados por assunto (TF-IDF de palavras e agrupamento hierárquico), em grupos de cerca de 18, um por prompt.
5. Dentro de cada grupo, cada modelo vai para um texto só, pela atribuição de custo mínimo (algoritmo húngaro) sobre o log das probabilidades.

Na dobra 0 da validação por prompt: n-gramas 0,369, Qwen 0,522, combinação 0,533 e, com os grupos estimados pelo assunto, 0,678. O código e os testes estão em github.com/juan-barross/name-that-llm.
