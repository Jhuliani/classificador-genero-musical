"""Classificador de gênero musical pela letra (Bossa Nova, Funk, Gospel e Sertanejo).

Revisão do trabalho de grupo da UNISAGRADO (2025). Mudanças em relação ao original:
  1. Remove letras repetidas antes de separar treino e teste, para evitar vazamento.
  2. Escolhe o modelo por validação cruzada no treino; o teste é usado uma única vez.
  3. Compara com um modelo que chuta sempre a mesma classe.
  4. Mostra por que BoW e TF-IDF empatam com o Bernoulli.
  5. Analisa os erros e as palavras que mais pesam em cada gênero.
  6. Mede um atalho: letras em inglês aparecem quase só na Bossa Nova.

Uso: python treinar.py data/dataset_genero_musical.xlsx
"""
import json
import re
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
SEMENTE = 42
SAIDA = Path("resultados")

# Mesma lista de stopwords do NLTK usada no trabalho original, embutida para não depender de download.
STOPWORDS = set("""a à ao aos aquela aquelas aquele aqueles aquilo as às até com como da das de dela delas dele deles depois
do dos e é ela elas ele eles em entre era eram éramos essa essas esse esses esta está estamos estão estar estas estava
estavam estávamos este esteja estejam estejamos estes esteve estive estivemos estiver estivera estiveram estivéramos
estiverem estivermos estivesse estivessem estivéssemos estou eu foi fomos for fora foram fôramos forem formos fosse
fossem fôssemos fui há haja hajam hajamos hão havemos haver hei houve houvemos houver houvera houverá houveram
houvéramos houverão houverei houverem houveremos houveria houveriam houveríamos houvermos houvesse houvessem
houvéssemos isso isto já lhe lhes mais mas me mesmo meu meus minha minhas muito na não nas nem no nos nós nossa
nossas nosso nossos num numa o os ou para pela pelas pelo pelos por qual quando que quem são se seja sejam sejamos
sem ser será serão serei seremos seria seriam seríamos seu seus só somos sou sua suas também te tem tém temos tenha
tenham tenhamos tenho terá terão terei teremos teria teriam teríamos teu teus teve tinha tinham tínhamos tive tivemos
tiver tivera tiveram tivéramos tiverem tivermos tivesse tivessem tivéssemos tu tua tuas um uma você vocês vos""".split())

EN = set("the you and to my it of that me in your is all on just love be i don so for with what this know like no oh".split())
PT = set("que de não eu você o a e me meu é um uma do da pra amor te se em".split())


def limpar(texto: str) -> str:
    texto = re.sub(r"[^a-zà-ú\s]", " ", str(texto).lower())
    return " ".join(p for p in texto.split() if p not in STOPWORDS)


def em_ingles(texto: str) -> bool:
    """Heurística simples: a letra tem bem mais palavras comuns do inglês que do português."""
    palavras = re.findall(r"[a-zà-ú']+", str(texto).lower())
    en, pt = sum(p in EN for p in palavras), sum(p in PT for p in palavras)
    return en >= 5 and en > 1.5 * pt


def carregar(caminho):
    df = pd.read_excel(caminho)[["musica", "genero"]].dropna()
    chave = df.musica.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    repetidas = int(chave.duplicated().sum())
    df = df[~chave.duplicated()].copy()
    df["texto"] = df.musica.map(limpar)
    curtas = int((df.texto.str.split().str.len() < 5).sum())
    df = df[df.texto.str.split().str.len() >= 5]
    return df, repetidas, curtas


def pipeline(vetorizador, ngramas, classificador):
    vet = CountVectorizer if vetorizador == "bow" else TfidfVectorizer
    return Pipeline([("vect", vet(ngram_range=ngramas, min_df=3)), ("clf", classificador)])


CLASSIFICADORES = {
    "multinomial": lambda: MultinomialNB(),
    "bernoulli": lambda: BernoulliNB(),
    "logistica": lambda: LogisticRegression(max_iter=3000),
    "svm": lambda: LinearSVC(max_iter=10000),
}


def palavras_por_genero(modelo, n=8):
    vocab = np.array(modelo["vect"].get_feature_names_out())
    clf = modelo["clf"]
    if hasattr(clf, "feature_log_prob_"):  # Naive Bayes: quanto a palavra é mais provável neste gênero que nos outros
        lp = clf.feature_log_prob_
        peso = lp - (lp.sum(axis=0) - lp) / (len(lp) - 1)
    else:  # modelos lineares: coeficientes
        peso = clf.coef_
    return {g: vocab[np.argsort(peso[i])[::-1][:n]].tolist() for i, g in enumerate(clf.classes_)}


def main(caminho):
    SAIDA.mkdir(exist_ok=True)
    df, repetidas, curtas = carregar(caminho)
    print(f"Letras: {len(df)} (removidas {repetidas} repetidas e {curtas} com menos de 5 palavras úteis)")
    print(df.genero.value_counts().to_string())

    X_tr, X_te, y_tr, y_te = train_test_split(df.texto, df.genero, test_size=0.3, random_state=SEMENTE, stratify=df.genero)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMENTE)

    # 1. Escolha do modelo só com o treino (validação cruzada)
    linhas = []
    for vet in ("bow", "tfidf"):
        for ng in ((1, 1), (1, 2), (1, 3)):
            for nome, fabrica in CLASSIFICADORES.items():
                notas = cross_val_score(pipeline(vet, ng, fabrica()), X_tr, y_tr, cv=cv, scoring="f1_macro")
                linhas.append(dict(vetorizador=vet, ngramas=f"{ng[0]}-{ng[1]}", classificador=nome,
                                   f1_cv=notas.mean(), desvio_cv=notas.std()))
                print(f"  {vet:5s} {ng} {nome:11s} F1 validação {notas.mean():.3f} ± {notas.std():.3f}")
    tabela = pd.DataFrame(linhas).sort_values("f1_cv", ascending=False).reset_index(drop=True)
    tabela.round(4).to_csv(SAIDA / "comparacao_validacao_cruzada.csv", index=False)
    melhor = tabela.iloc[0]
    ng = tuple(int(x) for x in melhor.ngramas.split("-"))

    # 2. Base de comparação: chutar sempre a classe mais comum
    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    f1_base = f1_score(y_te, base.predict(X_te), average="macro")

    # 3. Teste usado uma única vez, no modelo escolhido
    modelo = pipeline(melhor.vetorizador, ng, CLASSIFICADORES[melhor.classificador]()).fit(X_tr, y_tr)
    pred = modelo.predict(X_te)
    acc, f1 = accuracy_score(y_te, pred), f1_score(y_te, pred, average="macro")
    print(f"\nEscolhido: {melhor.vetorizador} {melhor.ngramas} {melhor.classificador} "
          f"(F1 validação {melhor.f1_cv:.3f})\nTeste: acurácia {acc:.3f}, F1-macro {f1:.3f} | base {f1_base:.3f}")
    relatorio = classification_report(y_te, pred, digits=3)
    print(relatorio)

    # 4. Por que BoW e TF-IDF empatam no Bernoulli: ele binariza (palavra presente ou não)
    p_bow = pipeline("bow", (1, 1), BernoulliNB()).fit(X_tr, y_tr).predict(X_te)
    p_tfidf = pipeline("tfidf", (1, 1), BernoulliNB()).fit(X_tr, y_tr).predict(X_te)
    iguais = bool((p_bow == p_tfidf).all())
    print(f"Bernoulli com BoW e com TF-IDF dão previsões idênticas: {iguais}")

    # 5. Erros e palavras mais marcantes
    confusoes = pd.crosstab(y_te, pred, rownames=["real"], colnames=["previsto"])
    pares = [(r, p, int(confusoes.loc[r, p])) for r in confusoes.index for p in confusoes.columns if r != p]
    pares.sort(key=lambda x: -x[2])
    palavras = palavras_por_genero(modelo)
    for g, ps in palavras.items():
        print(f"  {g:10s} {', '.join(ps)}")

    # 6. Atalho: letras em inglês quase só existem na Bossa Nova
    lingua = df.musica.map(em_ingles)
    por_genero = pd.crosstab(df.genero, lingua).reindex(columns=[False, True], fill_value=0)
    por_genero.columns = ["portugues", "ingles"]
    teste_en = lingua.loc[X_te.index].values
    vira_bossa = float((pred[teste_en] == "BOSSA NOVA").mean()) if teste_en.any() else None
    acerto_en = float((pred[teste_en] == y_te.values[teste_en]).mean()) if teste_en.any() else None
    print(f"\nLetras em inglês por gênero:\n{por_genero.to_string()}")
    if teste_en.any():
        print(f"No teste: {int(teste_en.sum())} letras em inglês; {vira_bossa:.0%} previstas como Bossa Nova; acerto {acerto_en:.0%}")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Matriz de confusão no teste")
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(SAIDA / "matriz_confusao.png", dpi=130)

    joblib.dump(modelo, SAIDA / "modelo.joblib")
    (SAIDA / "relatorio_teste.txt").write_text(relatorio, encoding="utf-8")
    resumo = dict(
        letras=len(df), repetidas_removidas=repetidas, curtas_removidas=curtas,
        escolhido=dict(vetorizador=melhor.vetorizador, ngramas=melhor.ngramas, classificador=melhor.classificador,
                       f1_validacao=round(float(melhor.f1_cv), 4), desvio=round(float(melhor.desvio_cv), 4)),
        teste=dict(acuracia=round(acc, 4), f1_macro=round(f1, 4)), f1_base=round(f1_base, 4),
        bernoulli_bow_igual_tfidf=iguais, maiores_confusoes=pares[:3], palavras_por_genero=palavras,
        ingles_por_genero={k: int(v) for k, v in por_genero.ingles.items()}, ingles_no_teste=int(teste_en.sum()),
        ingles_previsto_bossa=vira_bossa, ingles_acerto=acerto_en,
    )
    with open(SAIDA / "resumo.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/dataset_genero_musical.xlsx")
