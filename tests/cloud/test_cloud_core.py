"""CloudCast — testes do núcleo de ML (cloud_core.py)."""
import numpy as np
import pytest

import cloud_core as c


@pytest.fixture(scope="module")
def dados():
    return c.carregar_dados()


def test_dados(dados):
    A, meta = dados
    assert A.shape == (1600, 288, 2) and len(meta) == 1600
    assert not np.isnan(A).any()


def test_divisao_por_job(dados):
    _, meta = dados
    tr, te = c.dividir_vms(meta)
    assert not set(meta.job[tr]) & set(meta.job[te])
    assert not set(tr) & set(te)
    assert 0.2 < len(te) / len(meta) < 0.3


def test_sem_vazamento_do_futuro(dados):
    """O alvo é o uso em t+h; nenhum atributo pode olhar além de t."""
    A, _ = dados
    X, y, vm, t = c.montar_atributos(A, 3, "cpu")
    i = 1234
    assert y[i] == A[vm[i], t[i] + 3, 0]
    assert X["agora"][i] == A[vm[i], t[i], 0]
    assert X["lag_6"][i] == A[vm[i], t[i] - 6, 0]
    assert X["max_1h"][i] == A[vm[i], t[i] - 11:t[i] + 1, 0].max()
    assert len(X.columns) == 15 and not X.isna().any().any()


@pytest.mark.parametrize("alvo", ["cpu", "mem"])
@pytest.mark.parametrize("h", list(c.HORIZONTES))
def test_modelos(dados, h, alvo):
    r = c.treinar(*dados, h=h, alvo=alvo)
    m = {k: c.metricas(r["y"], p) for k, p in r["previsoes"].items()}
    assert all(np.isfinite(v["R²"]) and v["R²"] > 0.85 for v in m.values())
    ingenuo = m["Ingênuo (repete o atual)"]["MAE (p.p.)"]
    hibrido = m["Híbrido (RL + RF)"]["MAE (p.p.)"]
    if alvo == "cpu":
        assert hibrido < ingenuo           # CPU varia: o modelo precisa ganhar do ingênuo
    else:
        # memória é quase constante: repetir o valor atual é muito difícil de bater (conhecido)
        assert hibrido < 2 * ingenuo


def test_autoscaler_preditivo_reduz_sobrecarga(dados):
    r = c.treinar(*dados, h=3, alvo="cpu")
    s, reativa, preditiva = c.simular_autoscaler(r, margem=0.2)
    assert s["Preditiva"]["Sobrecarga (% do tempo)"] < 0.7 * s["Reativa"]["Sobrecarga (% do tempo)"]
    assert (reativa >= 10).all() and (reativa % 10 == 0).all()


def test_provisionar():
    assert c.provisionar(0) == 10 and c.provisionar(45) == 60 and c.provisionar(100) == 120


def test_explicacao(dados):
    r = c.treinar(*dados, h=1)
    assert len(c.importancias(r["modelos"]["Random Forest"])) == 15
    assert len(c.coeficientes(r["modelos"]["Regressão Linear"])) == 15


def test_reprodutivel(dados):
    a = c.treinar(*dados, h=1)["previsoes"]["Random Forest"]
    b = c.treinar(*dados, h=1)["previsoes"]["Random Forest"]
    assert np.allclose(a, b)
