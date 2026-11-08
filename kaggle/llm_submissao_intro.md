# Name That LLM: Qwen3-4B com LoRA e n-gramas

1. O Qwen3-4B-Base em 4 bits, ajustado com LoRA como classificador dos 18 modelos, dá uma probabilidade por modelo.
2. Um classificador de n-gramas com hashing e SGD, treinado no train e no Open Pool, dá outra.
3. As duas são combinadas por média geométrica, com pesos 0,8 (n-gramas) e 1,0 (Qwen).

Na dobra 0 da validação por prompt: n-gramas 0,369, Qwen 0,522 e combinação 0,533. Forçar um texto por modelo em cada prompt, com os prompts estimados pelo assunto, chegava a 0,674 na validação, mas baixou o LB de 0,485 para 0,469, por isso está desligado (`SIBLINGS = False`). O código e os testes estão em github.com/juan-barross/name-that-llm.
