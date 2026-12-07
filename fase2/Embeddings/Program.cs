using System.Globalization;
using System.Text;
using Embeddings;

Console.OutputEncoding = Encoding.UTF8;
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

// ─────────────────────────────────────────────────────────────────────────────
// Parte 1: similaridade por cosseno com vetores de brinquedo
// ─────────────────────────────────────────────────────────────────────────────
Titulo("Parte 1 · Cosseno com vetores de brinquedo (3 dimensões)");

// Imagine que as dimensões significam: [é animal, é doméstico, tem motor]
var gato     = new[] { 0.9, 0.8, 0.1 };
var cachorro = new[] { 0.8, 0.9, 0.2 };
var carro    = new[] { 0.1, 0.2, 0.9 };

Console.WriteLine($"cos(gato, cachorro) = {Vetor.Cosseno(gato, cachorro):F3}   → muito parecidos");
Console.WriteLine($"cos(gato, carro)    = {Vetor.Cosseno(gato, carro):F3}   → pouco parecidos");
Console.WriteLine($"cos(gato, gato×10)  = {Vetor.Cosseno(gato, gato.Select(x => x * 10).ToArray()):F3}   → o tamanho não importa, só a direção");

// ─────────────────────────────────────────────────────────────────────────────
// Parte 2: embeddings TF-IDF de um corpus pequeno
// ─────────────────────────────────────────────────────────────────────────────
Titulo("Parte 2 · Embeddings TF-IDF");

string[] corpus =
[
    "O gato dorme no sofá da sala",
    "O cachorro late para o carteiro",
    "Gatos e cachorros são animais de estimação",
    "Aprendi a programar em C# com .NET",
    "O compilador do C# encontrou um erro no código",
    "Python é uma linguagem de programação popular",
    "A pizza de queijo saiu do forno",
    "Fiz um bolo de chocolate para a sobremesa",
    "O carro elétrico precisa recarregar a bateria",
    "Troquei o pneu do carro na estrada",
];

var tfidf = new TfIdf(removerStopWords: true);
tfidf.Treinar(corpus);

Console.WriteLine($"Documentos: {corpus.Length}");
Console.WriteLine($"Vocabulário (= dimensões de cada vetor): {tfidf.Dimensoes}");
Console.WriteLine();
Console.WriteLine("IDF de algumas palavras (quanto mais rara no corpus, maior):");
foreach (var palavra in new[] { "carro", "c#", "gato", "pizza" })
    Console.WriteLine($"  {palavra,-8} {tfidf.Idf(palavra):F3}");

Console.WriteLine();
Console.WriteLine($"Vetor de \"{corpus[0]}\" (só as posições diferentes de zero):");
Console.WriteLine($"  tokens: [{string.Join(", ", tfidf.Tokenizar(corpus[0]))}]");
var vetor0 = tfidf.Embed(corpus[0]);
var vocab = tfidf.Vocabulario;
for (int i = 0; i < vetor0.Length; i++)
    if (vetor0[i] != 0)
        Console.WriteLine($"  [{i,2}] {vocab[i],-8} {vetor0[i]:F3}");
Console.WriteLine($"  ... e mais {vetor0.Count(v => v == 0)} posições com 0 (vetor esparso)");

// ─────────────────────────────────────────────────────────────────────────────
// Parte 3: matriz de similaridade entre os documentos
// ─────────────────────────────────────────────────────────────────────────────
Titulo("Parte 3 · Matriz de similaridade (cosseno entre todos os pares)");

var embeddings = corpus.Select(tfidf.Embed).ToArray();

for (int i = 0; i < corpus.Length; i++)
    Console.WriteLine($"  D{i} = {corpus[i]}");
Console.WriteLine();

Console.Write("      ");
for (int j = 0; j < corpus.Length; j++)
    Console.Write($"  D{j}  ");
Console.WriteLine();

for (int i = 0; i < corpus.Length; i++)
{
    Console.Write($"  D{i}  ");
    for (int j = 0; j < corpus.Length; j++)
    {
        double s = Vetor.Cosseno(embeddings[i], embeddings[j]);
        Console.Write(s == 0 ? "   .  " : $" {s:F2} ");
    }
    Console.WriteLine();
}
Console.WriteLine();
Console.WriteLine("  Só há similaridade quando os textos compartilham palavras (ex.: D3×D4 por \"c#\", D8×D9 por \"carro\").");
Console.WriteLine("  D0 (\"gato\") e D2 (\"gatos\") não se conectam: para o TF-IDF são palavras diferentes.");

// ─────────────────────────────────────────────────────────────────────────────
// Parte 4: mini busca semântica
// ─────────────────────────────────────────────────────────────────────────────
Titulo("Parte 4 · Mini busca: pergunta → documentos mais parecidos");

string[] perguntas =
[
    "Meu gato dorme o dia todo",
    "Erro de compilação no código C#",
    "Receita de bolo",
    "Preciso trocar a bateria do carro",
    "Um felino descansando",          // nenhuma palavra em comum com o corpus
];

foreach (var pergunta in perguntas)
{
    var q = tfidf.Embed(pergunta);
    var top = embeddings
        .Select((e, i) => (Indice: i, Score: Vetor.Cosseno(q, e)))
        .OrderByDescending(r => r.Score)
        .Take(3)
        .ToList();

    Console.WriteLine($"\n  ? \"{pergunta}\"");
    if (top[0].Score == 0)
    {
        Console.WriteLine("    (nenhum resultado: nenhuma palavra da pergunta está no vocabulário)");
        continue;
    }
    foreach (var (indice, score) in top.Where(r => r.Score > 0))
        Console.WriteLine($"    {score:F3}  D{indice}  {corpus[indice]}");
}

Console.WriteLine();
Console.WriteLine("  \"felino\" deveria achar D0 (\"gato\"), mas o TF-IDF não sabe que são sinônimos.");
Console.WriteLine("  Embeddings aprendidos por um modelo (próximo passo) resolvem isso: palavras com");
Console.WriteLine("  significado parecido ficam com vetores parecidos, mesmo sem nenhuma letra em comum.");

static void Titulo(string texto)
{
    Console.WriteLine();
    Console.WriteLine(new string('═', 78));
    Console.WriteLine(texto);
    Console.WriteLine(new string('═', 78));
}
