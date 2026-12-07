namespace Embeddings;

/// <summary>Operações básicas com vetores, escritas à mão para ficar visível o que cada uma faz.</summary>
public static class Vetor
{
    /// <summary>Produto escalar: soma dos produtos posição a posição. É a mesma conta do Q·Kᵀ na atenção.</summary>
    public static double ProdutoEscalar(double[] a, double[] b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException("Os vetores precisam ter o mesmo tamanho.");

        double soma = 0;
        for (int i = 0; i < a.Length; i++)
            soma += a[i] * b[i];
        return soma;
    }

    /// <summary>Norma (comprimento) do vetor: raiz da soma dos quadrados.</summary>
    public static double Norma(double[] v) => Math.Sqrt(ProdutoEscalar(v, v));

    /// <summary>
    /// Similaridade por cosseno: (a·b) / (|a|·|b|).
    /// 1 = mesma direção, 0 = sem relação, −1 = direções opostas.
    /// </summary>
    public static double Cosseno(double[] a, double[] b)
    {
        double normas = Norma(a) * Norma(b);

        // Vetor zerado não tem direção: tratamos como "sem relação".
        if (normas == 0)
            return 0;

        return ProdutoEscalar(a, b) / normas;
    }
}
