# Embeddings e similaridade por cosseno

Fase 2 do plano de estudos: o lado "representação".

Implementação do zero, sem bibliotecas, de três peças:

| Peça | O que faz | Onde |
|---|---|---|
| Similaridade por cosseno | Mede o ângulo entre dois vetores: 1 = mesma direção, 0 = sem relação | `Vetor.cs` |
| Embeddings TF-IDF | Transforma um texto em vetor: cada palavra do vocabulário é uma dimensão | `TfIdf.cs` |
| Mini busca semântica | Pergunta → vetor → cosseno contra todos os documentos → top 3 | `Program.cs` |

```
texto → tokens (fase 1) → vetor (embedding) → cosseno → ranking
```

## Como rodar

```bash
dotnet run
```

Requer .NET 9 ou 10.

## O que observar

- **Parte 1:** multiplicar um vetor por 10 não muda o cosseno. Só a direção importa, não o tamanho.
- **Parte 2:** palavras raras no corpus têm IDF maior ("gato" > "carro"), então pesam mais. O vetor tem uma dimensão por palavra do vocabulário e quase tudo é zero (vetor *esparso*).
- **Parte 3:** a matriz de similaridade só tem valores onde os textos compartilham palavras exatas. "gato" e "gatos", "cachorro" e "cachorros" não se conectam.
- **Parte 4:** a busca funciona bem quando a pergunta usa as mesmas palavras do documento, e falha totalmente com sinônimos ("felino").

## Por que o TF-IDF não basta

O TF-IDF compara **palavras**, não **significados**. Embeddings aprendidos por um modelo (BERT, MiniLM, modelos de embedding via API) colocam textos com significado parecido em vetores próximos, mesmo sem nenhuma palavra em comum. Também são **densos**: poucas centenas de dimensões, quase todas diferentes de zero.

A conta do cosseno continua a mesma. Só muda de onde vem o vetor.

## Ligação com a atenção

O produto escalar de `Vetor.ProdutoEscalar` é a mesma conta de `Q · Kᵀ` na self-attention. Lá, cada token compara a sua Query com a Key de todos os outros tokens, do mesmo jeito que aqui a pergunta é comparada com todos os documentos.

## Experimentos

- [ ] Trocar `removerStopWords: true` para `false` e ver a matriz de similaridade se encher de ligações por "de", "o" e "a"
- [ ] Adicionar documentos ao corpus e ver o IDF das palavras mudar
- [ ] Tokenizar com o BPE da fase 1 em vez de palavras e ver se "gato" e "gatos" passam a se conectar
- [ ] Trocar o TF-IDF por embeddings de um modelo real (ONNX Runtime com um modelo MiniLM, ou Ollama) e repetir a busca por "Um felino descansando"
