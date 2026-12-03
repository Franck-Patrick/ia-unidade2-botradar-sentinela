"""BotRadar — testes do núcleo de ML (bots_core.py)."""
import numpy as np
import pytest

import bots_core as c


@pytest.fixture(scope="module")
def ctx():
    df = c.carregar_dados()
    X_tr, X_te, y_tr, y_te = c.dividir(df)
    modelos = {k: m.fit(X_tr, y_tr) for k, m in c.criar_modelos(n_arvores=100).items()}
    return df, X_tr, X_te, y_tr, y_te, modelos


def test_dados(ctx):
    df = ctx[0]
    assert len(df) == 14368 and df.bot.sum() == 10894
    assert list(df[list(c.ATRIBUTOS)].columns) == list(c.ATRIBUTOS)
    assert not df[list(c.ATRIBUTOS)].isna().any().any()


def test_divisao_estratificada_sem_sobreposicao(ctx):
    _, X_tr, X_te, y_tr, y_te, _ = ctx
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
    assert not set(X_tr.index) & set(X_te.index)


@pytest.mark.parametrize("modelo", ["Random Forest", "Gradient Boosting"])
def test_metricas_minimas(ctx, modelo):
    _, _, X_te, _, y_te, modelos = ctx
    r = c.avaliar(modelos[modelo], X_te, y_te)
    assert r["Acurácia"] > 0.95 and r["F1"] > 0.95 and r["ROC-AUC"] > 0.98


def test_validacao_cruzada(ctx):
    _, X_tr, _, y_tr, _, modelos = ctx
    s = c.validacao_cruzada(modelos["Random Forest"], X_tr, y_tr, k=3)
    assert len(s) == 3 and s.min() > 0.95


def test_importancias(ctx):
    imp = c.importancias(ctx[-1]["Random Forest"])
    assert len(imp) == 15 and abs(imp.sum() - 1) < 1e-6


def test_perfis_da_demonstracao(ctx):
    """Garante o roteiro do README: humano ~0%, seguidor falso ~100%, disfarçado cai."""
    rf = ctx[-1]["Random Forest"]
    p = {n: rf.predict_proba(c.montar_conta(v))[0, 1] for n, v in c.PERFIS.items()}
    assert p["🙂 Humano típico"] < 0.1
    assert p["👻 Seguidor falso"] > 0.9
    assert p["🥸 Bot disfarçado"] < 0.2


def test_explicar(ctx):
    df, *_, modelos = ctx
    ref = df[df.bot == 0][list(c.ATRIBUTOS)].median()
    e = c.explicar(modelos["Random Forest"], c.montar_conta(c.PERFIS["👻 Seguidor falso"]), ref)
    assert len(e) == 5 and {"atributo", "impacto"} <= set(e.columns)


def test_seguindo_zero_nao_divide_por_zero():
    conta = c.montar_conta(dict(c.PERFIS["🙂 Humano típico"], seguindo=0))
    assert np.isfinite(conta.iloc[0]["razao_seguidores"])
