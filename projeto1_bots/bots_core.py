"""
Núcleo de ML — Projeto 1: Detecção de Bots em Redes Sociais
============================================================
Tudo o que é "IA" fica aqui; o app.py só desenha a tela.

Fluxo:  carregar dados -> engenharia de atributos -> divisão treino/teste
        -> Random Forest e Gradient Boosting -> métricas -> explicação
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

ARQUIVO = Path(__file__).parent / "dados" / "contas_cresci2017.csv"
SEMENTE = 42

# Atributos usados pelos modelos (nome interno -> rótulo amigável para a tela)
ATRIBUTOS = {
    "seguidores": "Seguidores",
    "seguindo": "Seguindo",
    "tweets": "Nº de tweets",
    "curtidas": "Curtidas dadas",
    "listas": "Aparece em listas",
    "razao_seguidores": "Seguidores ÷ seguindo",
    "tem_descricao": "Tem bio",
    "tam_descricao": "Tamanho da bio",
    "tem_url": "Tem link no perfil",
    "tem_localizacao": "Tem localização",
    "geo_ativado": "Geolocalização ativa",
    "perfil_padrao": "Perfil sem personalizar",
    "foto_padrao": "Foto padrão (ovo)",
    "digitos_usuario": "Dígitos no @usuário",
    "tam_usuario": "Tamanho do @usuário",
}


def carregar_dados() -> pd.DataFrame:
    """Lê o CSV preparado (ver preparar_dados.py) e devolve contas + atributos."""
    bruto = pd.read_csv(ARQUIVO)
    return pd.concat([bruto, criar_atributos(bruto)], axis=1)


def criar_atributos(df: pd.DataFrame) -> pd.DataFrame:
    """Engenharia de atributos: transforma o perfil bruto em números que o modelo entende.

    Escolhemos só metadados de perfil (nada de idioma, fuso ou data de criação),
    porque essas colunas mudam conforme o subconjunto coletado e "vazariam" o rótulo.
    """
    usuario = df["screen_name"].fillna("").astype(str)
    descricao = df["description"].fillna("").astype(str)
    a = pd.DataFrame(index=df.index)
    a["seguidores"] = df["followers_count"].fillna(0)
    a["seguindo"] = df["friends_count"].fillna(0)
    a["tweets"] = df["statuses_count"].fillna(0)
    a["curtidas"] = df["favourites_count"].fillna(0)
    a["listas"] = df["listed_count"].fillna(0)
    a["razao_seguidores"] = a["seguidores"] / (a["seguindo"] + 1)
    a["tem_descricao"] = (descricao.str.len() > 0).astype(int)
    a["tam_descricao"] = descricao.str.len()
    a["tem_url"] = df["url"].notna().astype(int)
    a["tem_localizacao"] = df["location"].notna().astype(int)
    a["geo_ativado"] = df["geo_enabled"].fillna(0).astype(int)
    a["perfil_padrao"] = df["default_profile"].fillna(0).astype(int)
    a["foto_padrao"] = df["default_profile_image"].fillna(0).astype(int)
    a["digitos_usuario"] = usuario.str.count(r"\d")
    a["tam_usuario"] = usuario.str.len()
    return a[list(ATRIBUTOS)]


def dividir(df: pd.DataFrame, teste=0.25):
    """Divisão estratificada: mantém a mesma proporção humano/bot no treino e no teste."""
    X, y = df[list(ATRIBUTOS)], df["bot"]
    return train_test_split(X, y, test_size=teste, stratify=y, random_state=SEMENTE)


def criar_modelos(n_arvores=200, profundidade=None, taxa_aprendizado=0.1):
    """Os dois modelos pedidos no enunciado.

    - Random Forest: muitas árvores independentes, cada uma vê uma amostra diferente
      dos dados; o voto da maioria decide (bagging). Robusto e difícil de sobreajustar.
    - Gradient Boosting: árvores pequenas em sequência; cada nova árvore corrige
      os erros da anterior (boosting). Costuma ser mais preciso, porém mais sensível.
    class_weight='balanced' compensa o desbalanceamento (há ~3x mais bots que humanos).
    """
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=n_arvores, max_depth=profundidade, class_weight="balanced",
            n_jobs=-1, random_state=SEMENTE),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=n_arvores, learning_rate=taxa_aprendizado,
            max_depth=3 if profundidade is None else min(profundidade, 6),
            random_state=SEMENTE),
    }


def avaliar(modelo, X_teste, y_teste) -> dict:
    """Métricas de classificação no conjunto de TESTE (dados que o modelo nunca viu)."""
    prob = modelo.predict_proba(X_teste)[:, 1]
    pred = (prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_teste, prob)
    return {
        "Acurácia": accuracy_score(y_teste, pred),
        "Precisão": precision_score(y_teste, pred),
        "Recall": recall_score(y_teste, pred),
        "F1": f1_score(y_teste, pred),
        "ROC-AUC": roc_auc_score(y_teste, prob),
        "matriz": confusion_matrix(y_teste, pred),
        "roc": (fpr, tpr),
        "prob": prob,
        "pred": pred,
    }


def validacao_cruzada(modelo, X, y, k=5) -> np.ndarray:
    """F1 em validação cruzada k-fold: mostra se o resultado é estável ou foi sorte."""
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEMENTE)
    return cross_val_score(modelo, X, y, cv=cv, scoring="f1", n_jobs=-1)


def importancias(modelo) -> pd.Series:
    """Importância de cada atributo (redução média de impureza nas árvores)."""
    return (pd.Series(modelo.feature_importances_, index=list(ATRIBUTOS))
              .rename(index=ATRIBUTOS).sort_values())


def explicar(modelo, conta: pd.DataFrame, referencia: pd.Series, top=5) -> pd.DataFrame:
    """Explicação local simples ("e se?"): troca um atributo por vez pelo valor
    típico de um humano e mede quanto a probabilidade de bot cai ou sobe.
    Quanto maior a queda, mais aquele atributo "denunciou" a conta."""
    base = modelo.predict_proba(conta)[0, 1]
    linhas = []
    for col in ATRIBUTOS:
        alterada = conta.copy()
        alterada[col] = referencia[col]
        nova = modelo.predict_proba(alterada)[0, 1]
        linhas.append({"atributo": ATRIBUTOS[col], "impacto": base - nova})
    exp = pd.DataFrame(linhas)
    exp = exp.reindex(exp["impacto"].abs().sort_values(ascending=False).index)
    return exp.head(top)


# Perfis prontos para a demonstração ao vivo (valores próximos das medianas reais
# de cada tipo no Cresci-2017; o último é um bot "disfarçado" para mostrar a limitação)
PERFIS = {
    "🙂 Humano típico": dict(
        seguidores=340, seguindo=320, tweets=6600, curtidas=1300, listas=2,
        tam_descricao=51, tem_url=0, tem_localizacao=1, geo_ativado=1,
        perfil_padrao=0, foto_padrao=0, digitos_usuario=0, tam_usuario=11),
    "👻 Seguidor falso": dict(
        seguidores=12, seguindo=305, tweets=23, curtidas=0, listas=0,
        tam_descricao=37, tem_url=0, tem_localizacao=1, geo_ativado=0,
        perfil_padrao=1, foto_padrao=0, digitos_usuario=0, tam_usuario=12),
    "📢 Spambot tradicional": dict(
        seguidores=279, seguindo=383, tweets=900, curtidas=0, listas=4,
        tam_descricao=103, tem_url=1, tem_localizacao=1, geo_ativado=0,
        perfil_padrao=0, foto_padrao=0, digitos_usuario=1, tam_usuario=12),
    "🎭 Social spambot": dict(
        seguidores=6, seguindo=40, tweets=63, curtidas=0, listas=0,
        tam_descricao=0, tem_url=0, tem_localizacao=0, geo_ativado=0,
        perfil_padrao=0, foto_padrao=0, digitos_usuario=0, tam_usuario=12),
    "🥸 Bot disfarçado": dict(
        seguidores=279, seguindo=383, tweets=900, curtidas=1500, listas=4,
        tam_descricao=103, tem_url=1, tem_localizacao=1, geo_ativado=1,
        perfil_padrao=0, foto_padrao=0, digitos_usuario=1, tam_usuario=12),
}


def montar_conta(v: dict) -> pd.DataFrame:
    """Converte os valores da tela em uma linha no formato que o modelo espera."""
    linha = dict(v)
    linha["razao_seguidores"] = linha["seguidores"] / (linha["seguindo"] + 1)
    linha["tem_descricao"] = int(linha["tam_descricao"] > 0)
    return pd.DataFrame([linha])[list(ATRIBUTOS)]
