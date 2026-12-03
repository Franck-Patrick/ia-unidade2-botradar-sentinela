"""
Núcleo de ML — Projeto 2: Predição de Consumo de Recursos em Cloud (Problema 5)
================================================================================
Tudo o que é "IA" fica aqui; o app.py só desenha a tela.

Pergunta: olhando a última hora de uso de uma VM, quanto de CPU e de memória
ela vai usar daqui a 5, 15, 30 ou 60 minutos?

Fluxo:  carregar séries -> janelas deslizantes (atributos de defasagem)
        -> divisão por JOB (treino ≠ teste) -> Regressão Linear, Random Forest
        e o HÍBRIDO (comitê das duas) -> métricas -> autoscaler preditivo
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARQUIVO = Path(__file__).parent / "dados" / "gcd_vms.csv.gz"
SEMENTE = 42
PASSO_MIN = 5            # cada medição = 5 minutos
JANELA = 12              # usamos a última hora (12 medições) como histórico
HORIZONTES = {1: "5 min", 3: "15 min", 6: "30 min", 12: "1 hora"}
RECURSOS = {"cpu": "CPU", "mem": "Memória"}

# Atributos (nome interno -> rótulo amigável)
ATRIBUTOS = {
    "agora": "Uso agora",
    "lag_1": "Uso há 5 min",
    "lag_2": "Uso há 10 min",
    "lag_3": "Uso há 15 min",
    "lag_6": "Uso há 30 min",
    "lag_12": "Uso há 1 h",
    "media_30min": "Média dos últimos 30 min",
    "media_1h": "Média da última hora",
    "desvio_30min": "Variação nos últimos 30 min",
    "min_1h": "Mínimo da última hora",
    "max_1h": "Máximo da última hora",
    "outro_agora": "Outro recurso agora",
    "outro_media_30min": "Outro recurso (média 30 min)",
    "hora_sen": "Hora do dia (seno)",
    "hora_cos": "Hora do dia (cosseno)",
}


# =============================================================== dados
def carregar_dados():
    """Devolve (A, meta): A tem forma (n_vms, 288, 2) com [cpu, mem] em %;
    meta tem vm, job e dia de cada linha de A."""
    df = pd.read_csv(ARQUIVO)
    df = df.sort_values(["vm", "passo"])
    meta = df.groupby("vm", sort=True)[["job", "dia"]].first().reset_index()
    cpu = df.pivot(index="vm", columns="passo", values="cpu").loc[meta.vm].to_numpy()
    mem = df.pivot(index="vm", columns="passo", values="mem").loc[meta.vm].to_numpy()
    return np.stack([cpu, mem], axis=2), meta


def dividir_vms(meta: pd.DataFrame, teste=0.25):
    """Separa VMs de treino e de teste POR JOB: o mesmo job (em dias diferentes)
    nunca aparece dos dois lados. Assim o teste mede a previsão em cargas novas."""
    gss = GroupShuffleSplit(n_splits=1, test_size=teste, random_state=SEMENTE)
    treino, teste_idx = next(gss.split(meta, groups=meta["job"]))
    return np.sort(treino), np.sort(teste_idx)


# =============================================================== atributos
def montar_atributos(A: np.ndarray, h: int, alvo="cpu"):
    """Janela deslizante: para cada VM e cada instante t, descreve a última hora
    e define o alvo como o uso em t + h. Devolve X (DataFrame), y, vm e t de cada linha."""
    k = 0 if alvo == "cpu" else 1
    serie, outro = A[:, :, k], A[:, :, 1 - k]
    n, T = serie.shape
    blocos, alvos, vms, tempos = [], [], [], []
    for t in range(JANELA, T - h):
        ultima_hora = serie[:, t - JANELA + 1:t + 1]
        ult_30 = serie[:, t - 5:t + 1]
        blocos.append(np.column_stack([
            serie[:, t], serie[:, t - 1], serie[:, t - 2], serie[:, t - 3], serie[:, t - 6], serie[:, t - 12],
            ult_30.mean(1), ultima_hora.mean(1), ult_30.std(1), ultima_hora.min(1), ultima_hora.max(1),
            outro[:, t], outro[:, t - 5:t + 1].mean(1),
            np.full(n, np.sin(2 * np.pi * t / T)), np.full(n, np.cos(2 * np.pi * t / T)),
        ]))
        alvos.append(serie[:, t + h])
        vms.append(np.arange(n))
        tempos.append(np.full(n, t))
    X = pd.DataFrame(np.vstack(blocos), columns=list(ATRIBUTOS))
    return X, np.concatenate(alvos), np.concatenate(vms), np.concatenate(tempos)


# =============================================================== modelos
def criar_modelos():
    """Os dois modelos do enunciado.

    - Regressão Linear: o uso futuro é uma soma ponderada do histórico.
      Simples, rápida, explicável pelos coeficientes, e consegue EXTRAPOLAR tendências.
    - Random Forest: média de muitas árvores de regressão; captura relações
      não lineares (picos, mudanças de patamar), mas NÃO extrapola além do que viu no treino.
    """
    return {
        "Regressão Linear": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=60, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=SEMENTE),
    }


def treinar(A, meta, h: int, alvo="cpu", max_treino=60_000):
    """Treina os modelos para um horizonte e um recurso e devolve as previsões no teste.

    O HÍBRIDO é um comitê: a média da Regressão Linear com a Random Forest.
    Uma cobre o ponto fraco da outra (tendência linear × padrões não lineares)."""
    X, y, vm, t = montar_atributos(A, h, alvo)
    vms_treino, vms_teste = dividir_vms(meta)
    no_treino = np.isin(vm, vms_treino)
    idx_tr = np.flatnonzero(no_treino)
    idx_te = np.flatnonzero(~no_treino)
    # amostra do treino para o app treinar em segundos em qualquer notebook
    rng = np.random.default_rng(SEMENTE)
    idx_tr = rng.choice(idx_tr, min(max_treino, len(idx_tr)), replace=False)

    modelos = criar_modelos()
    previsoes = {"Ingênuo (repete o atual)": X["agora"].to_numpy()[idx_te]}
    for nome, modelo in modelos.items():
        modelo.fit(X.iloc[idx_tr], y[idx_tr])
        previsoes[nome] = modelo.predict(X.iloc[idx_te])
    previsoes["Híbrido (RL + RF)"] = (previsoes["Regressão Linear"] + previsoes["Random Forest"]) / 2
    return {
        "modelos": modelos, "previsoes": previsoes, "y": y[idx_te],
        "vm": vm[idx_te], "t": t[idx_te], "n_treino": len(idx_tr), "n_teste": len(idx_te),
    }


def metricas(y, p) -> dict:
    """MAE: erro médio em pontos percentuais · RMSE: penaliza erros grandes ·
    R²: quanto da variação o modelo explica (1 = perfeito)."""
    return {"MAE (p.p.)": mean_absolute_error(y, p),
            "RMSE (p.p.)": float(np.sqrt(mean_squared_error(y, p))),
            "R²": r2_score(y, p)}


def importancias(rf) -> pd.Series:
    return pd.Series(rf.feature_importances_, index=list(ATRIBUTOS)).rename(index=ATRIBUTOS).sort_values()


def coeficientes(rl) -> pd.Series:
    """Coeficientes da Regressão Linear com atributos padronizados (comparáveis entre si)."""
    coef = rl.named_steps["linearregression"].coef_
    return pd.Series(coef, index=list(ATRIBUTOS)).rename(index=ATRIBUTOS).sort_values()


# =============================================================== autoscaler
def provisionar(estimativa, margem=0.2, degrau=10.0):
    """Regra de escala: capacidade = estimativa + margem, arredondada para cima
    em degraus (cada degrau = uma réplica/instância de 10% de CPU)."""
    return np.maximum(degrau, np.ceil(estimativa * (1 + margem) / degrau) * degrau)


def simular_autoscaler(res: dict, margem=0.2, degrau=10.0, modelo="Híbrido (RL + RF)"):
    """Compara duas políticas que só conseguem mudar a capacidade com h passos de atraso:
      - Reativa  : escala olhando o uso ATUAL (como um HPA clássico);
      - Preditiva: escala olhando a PREVISÃO para quando a capacidade ficar pronta.
    Devolve, para cada política, % do tempo sobrecarregado e capacidade média."""
    demanda = res["y"]
    reativa = provisionar(res["previsoes"]["Ingênuo (repete o atual)"], margem, degrau)
    preditiva = provisionar(res["previsoes"][modelo], margem, degrau)
    saida = {}
    for nome, cap in {"Reativa": reativa, "Preditiva": preditiva}.items():
        saida[nome] = {"Sobrecarga (% do tempo)": float((demanda > cap).mean() * 100),
                       "Capacidade média (%)": float(cap.mean()),
                       "Ociosidade média (p.p.)": float(np.clip(cap - demanda, 0, None).mean())}
    return saida, reativa, preditiva
