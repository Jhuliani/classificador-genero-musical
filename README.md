# Classificador de gênero musical pela letra

Modelo que lê a letra de uma música e diz se ela é **Bossa Nova, Funk, Gospel ou Sertanejo**. Começou como trabalho de grupo da disciplina de Engenharia de Software + Inteligência Artificial da UNISAGRADO (2025). Esta versão revisa a avaliação, corrige problemas de método e investiga os erros do modelo.

**Resultado no teste:** F1-macro de **0,855** e acurácia de **0,854**, com 951 letras nunca vistas no treino. Um modelo que chutasse sempre o mesmo gênero teria F1-macro de 0,10.

## O que mudou em relação ao trabalho original

| Problema no original | O que foi feito | Por que importa |
| --- | --- | --- |
| 31 letras repetidas no dataset | Removidas antes de separar treino e teste | Uma cópia no treino e outra no teste deixa o modelo "colar" e infla o resultado |
| O melhor de 24 modelos foi escolhido pelo próprio conjunto de teste | Escolha por validação cruzada (5 partes) só no treino; o teste é usado uma única vez | Escolher pelo teste deixa o número otimista |
| Faltava uma base de comparação | Modelo que chuta sempre o mesmo gênero | Mostra quanto o modelo realmente aprende |
| O empate entre BoW e TF-IDF foi explicado como vantagem do TF-IDF | Demonstrado que, com o Bernoulli, os dois geram **exatamente as mesmas previsões** | O Bernoulli só olha se a palavra aparece, então contagem e peso não mudam nada |

O resultado ficou próximo do original (0,863), um pouco abaixo. A diferença é pequena, mas agora o número é confiável.

## Método

1. **Limpeza:** minúsculas, remoção de símbolos e de palavras muito comuns (stopwords do NLTK em português).
2. **Separação:** 70% treino e 30% teste, mantendo a proporção de gêneros.
3. **Representação do texto:** contagem de palavras (BoW) e TF-IDF, com palavras isoladas e sequências de 2 e 3 palavras.
4. **Modelos comparados:** Naive Bayes Multinomial, Naive Bayes Bernoulli, regressão logística e SVM linear. São 24 combinações.
5. **Escolha:** maior F1-macro médio na validação cruzada. O F1-macro dá o mesmo peso a todos os gêneros.

**Modelo escolhido:** contagem de palavras e pares de palavras com Naive Bayes Bernoulli (F1 na validação: 0,867 ± 0,016). A tabela completa está em [`resultados/comparacao_validacao_cruzada.csv`](resultados/comparacao_validacao_cruzada.csv).

## Resultados no teste

| Gênero | Precisão | Recall | F1 |
| --- | --- | --- | --- |
| Bossa Nova | 0,876 | 0,809 | 0,841 |
| Funk | 0,929 | 0,831 | 0,877 |
| Gospel | 0,896 | 0,937 | 0,916 |
| Sertanejo | 0,739 | 0,838 | 0,785 |

![Matriz de confusão](resultados/matriz_confusao.png)

**Onde o modelo erra:** quase todos os erros caem em **Sertanejo**. Foram 32 letras de Bossa Nova e 27 de Funk classificadas como Sertanejo. Faz sentido: o sertanejo fala de amor, saudade e relacionamento, temas que aparecem em todos os gêneros.

**Palavras que mais pesam em cada gênero:**

| Gênero | Palavras |
| --- | --- |
| Funk | baile, mc, funk, bonde, mina, novinha, favela |
| Gospel | adorar, vitória, glória, espírito, louvor, jesus |
| Sertanejo | outra pessoa, celular, liguei, tô ligando, ligar, desculpe |
| Bossa Nova | samba, all, on, that, just, it, of, and |

## Um atalho encontrado nos dados

As palavras da Bossa Nova chamaram atenção: são quase todas **em inglês**. Investigando, o dataset tem 48 letras de Bossa Nova em inglês, contra uma de Funk, cinco de Gospel e nenhuma de Sertanejo.

O modelo aprendeu um atalho: **letra em inglês vira Bossa Nova**. No teste, todas as 11 letras em inglês foram classificadas como Bossa Nova, inclusive as duas que eram de outro gênero. A amostra é pequena, mas o padrão é claro.

Isso não aparece na acurácia geral, porque o atalho acerta na maior parte das vezes neste dataset. Em produção, uma música em inglês de qualquer gênero seria classificada errado. A correção seria tratar o idioma explicitamente: separar ou balancear as letras em inglês, ou treinar só com letras em português.

## Como rodar

```bash
pip install -r requirements.txt
python treinar.py data/dataset_genero_musical.xlsx
```

Os resultados vão para a pasta `resultados/`.

**Dataset:** [`data/dataset_genero_musical.xlsx`](data/dataset_genero_musical.xlsx), com 3.200 letras (800 por gênero) nas colunas `musica` e `genero`. Foi fornecido na disciplina e está aqui só para que os resultados possam ser reproduzidos. As letras pertencem aos seus autores e detentores de direitos; não use este arquivo para fins comerciais.

**Usar o modelo treinado:**

```python
import joblib
from treinar import limpar

modelo = joblib.load("resultados/modelo.joblib")
letra = "liguei pra você de madrugada, tô ligando e você com outra pessoa, desculpa mas eu bebi e liguei de novo no seu celular"
print(modelo.predict([limpar(letra)])[0])  # SERTANEJO
```

## Limitações

- **Textos curtos:** com poucas palavras, o modelo erra mais. A frase "te liguei a noite inteira e você não atendeu o celular" sai como Bossa Nova.
- **Confiança exagerada:** o Naive Bayes costuma dar probabilidades muito perto de 0% ou 100%. Para usar a probabilidade como chance real, seria preciso calibrar o modelo, por exemplo com `CalibratedClassifierCV`.
- **Atalho de idioma:** descrito acima.

## Próximos passos

- Tratar o idioma das letras, como descrito acima.
- Calibrar as probabilidades.
- Ajustar os hiperparâmetros do melhor modelo, como a suavização do Naive Bayes e o tamanho do vocabulário.
- Testar representações que captam sentido, como embeddings de frases, para separar melhor o Sertanejo.

## Créditos

Trabalho original em grupo, na turma D da disciplina de Engenharia de Software + Inteligência Artificial da UNISAGRADO (2025), por **Guilherme Jardim**, **Jhuliani Cristina** e **Tauani Vitória**, a partir de uma base de comparação proposta pelo professor. O trabalho original incluiu a comparação dos 24 modelos, a exportação do modelo e os diagramas de engenharia de software.

A revisão desta versão foi feita por Jhuliani Cristina: deduplicação, validação cruzada, base de comparação, análise do empate, análise de erros e investigação do atalho de idioma.
