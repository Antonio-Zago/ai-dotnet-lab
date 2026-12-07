using System.Text.RegularExpressions;

namespace Embeddings;

/// <summary>
/// Embeddings "feitos à mão" com TF-IDF.
///
/// Cada palavra do vocabulário vira uma dimensão do vetor. O valor de cada dimensão é:
///   TF  (term frequency)          = quantas vezes a palavra aparece no texto / total de palavras do texto
///   IDF (inverse doc. frequency)  = o quanto a palavra é rara no corpus (palavras raras pesam mais)
///
/// Não aprende significado: "gato" e "felino" são dimensões diferentes e sem relação.
/// Serve para ver o mecanismo inteiro (texto → vetor → cosseno) sem nenhuma biblioteca.
/// </summary>
public partial class TfIdf
{
    // Palavras muito comuns que não ajudam a diferenciar textos.
    private static readonly HashSet<string> StopWords =
    [
        "a", "o", "as", "os", "um", "uma", "de", "da", "do", "das", "dos",
        "e", "é", "em", "no", "na", "nos", "nas", "para", "por", "com",
        "que", "se", "meu", "minha", "seu", "sua", "são", "ao", "à"
    ];

    private readonly bool _removerStopWords;
    private readonly Dictionary<string, int> _indice = new();   // palavra → posição no vetor
    private double[] _idf = [];

    public TfIdf(bool removerStopWords = true) => _removerStopWords = removerStopWords;

    /// <summary>Palavras do vocabulário, na ordem das dimensões do vetor.</summary>
    public IReadOnlyList<string> Vocabulario => _indice.OrderBy(p => p.Value).Select(p => p.Key).ToList();

    public int Dimensoes => _indice.Count;

    /// <summary>Monta o vocabulário e calcula o IDF a partir do corpus.</summary>
    public void Treinar(IReadOnlyList<string> documentos)
    {
        var tokenizados = documentos.Select(Tokenizar).ToList();

        foreach (var palavra in tokenizados.SelectMany(t => t))
            _indice.TryAdd(palavra, _indice.Count);

        // df = em quantos documentos cada palavra aparece
        var df = new int[_indice.Count];
        foreach (var doc in tokenizados)
            foreach (var palavra in doc.Distinct())
                df[_indice[palavra]]++;

        // IDF suavizado: ln((1 + N) / (1 + df)) + 1. O "+1" evita divisão por zero e IDF negativo.
        int n = documentos.Count;
        _idf = df.Select(d => Math.Log((1.0 + n) / (1.0 + d)) + 1).ToArray();
    }

    /// <summary>Transforma um texto em vetor. Palavras fora do vocabulário são ignoradas.</summary>
    public double[] Embed(string texto)
    {
        var vetor = new double[_indice.Count];
        var palavras = Tokenizar(texto);
        if (palavras.Count == 0)
            return vetor;

        foreach (var palavra in palavras)
            if (_indice.TryGetValue(palavra, out int i))
                vetor[i] += 1.0 / palavras.Count;   // TF

        for (int i = 0; i < vetor.Length; i++)
            vetor[i] *= _idf[i];                     // TF × IDF

        return vetor;
    }

    public double Idf(string palavra) => _indice.TryGetValue(palavra, out int i) ? _idf[i] : 0;

    /// <summary>Tokenização por palavra (como o tokenizador de palavras da fase 1), em minúsculas.</summary>
    public List<string> Tokenizar(string texto) =>
        Palavra().Matches(texto.ToLowerInvariant())
            .Select(m => m.Value)
            .Where(p => !_removerStopWords || !StopWords.Contains(p))
            .ToList();

    // Letras, números, '#' e '+' (para "c#" e "c++" continuarem sendo uma palavra só).
    [GeneratedRegex(@"[\p{L}\p{N}#+]+")]
    private static partial Regex Palavra();
}
