using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace bpe
{
    public class BasicTokenizer
    {

        private readonly Dictionary<(int, int), int> _merges = new();

        public void train(string texto, int vocab_size, bool verbose=false)
        {
            var ids = Encoding.UTF8.GetBytes(texto).Select(a => (int)a).ToList();

            //Quantidade máxima de merges
            for (var novoId = 256; novoId < vocab_size; novoId++)
            {
                Dictionary<(int, int), int> contagem = new Dictionary<(int, int), int>();

                for (var index = 0; index < ids.Count - 1; index++)
                {
                    var par = (ids[index], ids[index + 1]);

                    contagem[par] = contagem.GetValueOrDefault(par) + 1;
                }

                if (contagem.Count == 0)
                {
                    break;
                }

                //Preciso verificar qual o par de bytes com maior frequencia
                var parComMaiorFrequencia = contagem.MaxBy(a => a.Value);

                //Guardar na lista de merges
                _merges[parComMaiorFrequencia.Key] = novoId;

                //Substituir no texto original
                ids = Mergear(ids, parComMaiorFrequencia.Key, novoId);
            }


        }

        private static List<int> Mergear(List<int> ids, (int, int) par, int novoId)
        {
            var nova = new List<int>(ids.Count);
            var i = 0;
            while (i < ids.Count)
            {
                if (i < ids.Count - 1 && ids[i] == par.Item1 && ids[i + 1] == par.Item2)
                {
                    nova.Add(novoId);
                    i += 2; // pula os dois elementos do par
                }
                else
                {
                    nova.Add(ids[i]);
                    i++;
                }
            }
            return nova;
        }

    }
}
