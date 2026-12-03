"""
BotRadar — Detecção de Bots em Redes Sociais (Problema 7)
==========================================================
App visual em Streamlit. Para rodar:   streamlit run app.py

Abas:
  1. Os dados       -> análise exploratória do Cresci-2017
  2. Os modelos     -> Random Forest x Gradient Boosting, métricas e gráficos
  3. Detector       -> monte uma conta e veja a probabilidade de ser bot
  4. Caça aos bots  -> jogo com a turma: humano ou bot?
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import bots_core as core

st.set_page_config(page_title="BotRadar", page_icon="🤖", layout="wide")

CORES = {"Humano": "#2EC4B6", "Bot": "#FF5A5F"}
CORES_TIPO = {"Humano": "#2EC4B6", "Seguidor falso": "#FFB627",
              "Social spambot": "#FF5A5F", "Spambot tradicional": "#9B5DE5"}
CORES_MODELO = {"Random Forest": "#3A86FF", "Gradient Boosting": "#FF8C42"}

st.markdown("""
<style>
  .block-container {padding-top: 3.2rem;}
  .cartao {border: 1px solid #2b3240; border-radius: 14px; padding: 14px 16px;
           background: #151a23; margin-bottom: 10px; min-height: 230px;}
  .cartao h4 {margin: 0 0 6px 0;}
  .big {font-size: 1.6rem; font-weight: 800;}
  div[data-testid="stMetricValue"] {font-size: 1.9rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- dados e treino
@st.cache_data
def dados():
    return core.carregar_dados()


@st.cache_resource(show_spinner="Treinando Random Forest e Gradient Boosting…")
def treinar(n_arvores, profundidade, taxa):
    df = dados()
    X_tr, X_te, y_tr, y_te = core.dividir(df)
    modelos, resultados = core.criar_modelos(n_arvores, profundidade, taxa), {}
    for nome, modelo in modelos.items():
        modelo.fit(X_tr, y_tr)
        resultados[nome] = core.avaliar(modelo, X_te, y_te)
    return modelos, resultados, X_te, y_te


df = dados()

with st.sidebar:
    st.header("⚙️ Hiperparâmetros")
    n_arvores = st.slider("Nº de árvores", 20, 400, 200, 20)
    prof_txt = st.select_slider("Profundidade máx. (RF)", ["2", "4", "6", "10", "sem limite"], "sem limite")
    profundidade = None if prof_txt == "sem limite" else int(prof_txt)
    taxa = st.select_slider("Taxa de aprendizado (GB)", [0.01, 0.05, 0.1, 0.2, 0.5], 0.1)
    st.caption("Mude e veja as métricas mudarem na aba **Os modelos**.")
    st.divider()
    st.caption("Dataset: **Cresci-2017** — Bot Repository (Botometer / OSoMe, Indiana University).")

modelos, resultados, X_te, y_te = treinar(n_arvores, profundidade, taxa)

st.title("🤖 BotRadar")
st.caption("Detecção de contas automatizadas no Twitter com Random Forest e Gradient Boosting")

aba1, aba2, aba3, aba4 = st.tabs(["📊 Os dados", "🧠 Os modelos", "🕵️ Detector", "🎯 Caça aos bots"])

# ---------------------------------------------------------------- 1. dados
with aba1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Contas", f"{len(df):,}".replace(",", "."))
    c2.metric("Humanos", f"{(df.bot == 0).sum():,}".replace(",", "."))
    c3.metric("Bots", f"{(df.bot == 1).sum():,}".replace(",", "."))
    c4.metric("Atributos usados", len(core.ATRIBUTOS))

    e, d = st.columns([1, 1.4])
    with e:
        cont = df["tipo"].value_counts().reset_index()
        fig = px.pie(cont, names="tipo", values="count", hole=0.55, color="tipo",
                     color_discrete_map=CORES_TIPO, title="Quem está no dataset")
        fig.update_layout(legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig, use_container_width=True)
    with d:
        amostra = df.sample(3000, random_state=1)
        fig = px.scatter(amostra, x=amostra["seguindo"] + 1, y=amostra["seguidores"] + 1, color="tipo",
                         log_x=True, log_y=True, opacity=0.6, color_discrete_map=CORES_TIPO,
                         labels={"x": "Seguindo (escala log)", "y": "Seguidores (escala log)"},
                         title="Seguidores × Seguindo — cada ponto é uma conta")
        fig.update_traces(marker=dict(size=5))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Como cada tipo de conta se comporta (mediana)")
    escolha = st.selectbox("Atributo", ["curtidas", "tweets", "seguidores", "seguindo", "razao_seguidores",
                                        "tam_descricao", "listas"], format_func=core.ATRIBUTOS.get)
    med = df.groupby("tipo")[escolha].median().reset_index()
    fig = px.bar(med, x="tipo", y=escolha, color="tipo", color_discrete_map=CORES_TIPO, text_auto=".3s",
                 labels={escolha: core.ATRIBUTOS[escolha], "tipo": ""})
    fig.update_layout(showlegend=False, height=360)
    st.plotly_chart(fig, use_container_width=True)
    st.info("💡 Repare em **Curtidas dadas**: humanos curtem muito, quase nenhum bot curte nada. "
            "Os modelos vão descobrir isso sozinhos.")

# ---------------------------------------------------------------- 2. modelos
with aba2:
    st.subheader("Placar no conjunto de teste (25% das contas, nunca vistas no treino)")
    tabela = pd.DataFrame({n: {k: r[k] for k in ["Acurácia", "Precisão", "Recall", "F1", "ROC-AUC"]}
                           for n, r in resultados.items()}).T
    st.dataframe(tabela.style.format("{:.2%}").highlight_max(axis=0, color="#1f6f5c"),
                 use_container_width=True)

    cols = st.columns(2)
    for col, (nome, r) in zip(cols, resultados.items()):
        with col:
            m = r["matriz"]
            fig = px.imshow(m, text_auto=True, color_continuous_scale="Blues",
                            x=["Previsto humano", "Previsto bot"], y=["Real humano", "Real bot"],
                            title=f"Matriz de confusão — {nome}")
            fig.update_layout(coloraxis_showscale=False, height=330)
            fig.update_traces(textfont_size=20)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"❌ {m[0, 1]} humanos acusados de bot · ❌ {m[1, 0]} bots que escaparam")

    e, d = st.columns(2)
    with e:
        fig = go.Figure()
        for nome, r in resultados.items():
            fpr, tpr = r["roc"]
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{nome} (AUC {r['ROC-AUC']:.3f})",
                                     line=dict(color=CORES_MODELO[nome], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Chute aleatório",
                                 line=dict(dash="dash", color="gray")))
        fig.update_layout(title="Curva ROC", xaxis_title="Taxa de falsos positivos",
                          yaxis_title="Taxa de verdadeiros positivos", height=420,
                          legend=dict(x=0.35, y=0.1))
        st.plotly_chart(fig, use_container_width=True)
    with d:
        imp = pd.concat({n: core.importancias(m) for n, m in modelos.items()}, axis=1).reset_index()
        imp = imp.melt(id_vars="index", var_name="Modelo", value_name="Importância")
        ordem = core.importancias(modelos["Random Forest"]).index.tolist()
        fig = px.bar(imp, y="index", x="Importância", color="Modelo", barmode="group", orientation="h",
                     color_discrete_map=CORES_MODELO, category_orders={"index": ordem[::-1]},
                     title="O que cada modelo mais olha", labels={"index": ""})
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Acerto por tipo de conta")
    teste = df.loc[X_te.index]
    linhas = []
    for nome, r in resultados.items():
        acerto = (r["pred"] == y_te.values)
        for tipo, grupo in pd.Series(acerto, index=teste["tipo"].values).groupby(level=0):
            linhas.append({"Modelo": nome, "Tipo": tipo, "Acerto": grupo.mean()})
    fig = px.bar(pd.DataFrame(linhas), x="Tipo", y="Acerto", color="Modelo", barmode="group",
                 color_discrete_map=CORES_MODELO, text_auto=".1%", range_y=[0.9, 1.0])
    fig.update_layout(height=360)
    st.plotly_chart(fig, use_container_width=True)

    if st.button("🔁 Rodar validação cruzada (5 folds)"):
        X_all, y_all = df[list(core.ATRIBUTOS)], df["bot"]
        with st.spinner("Treinando 10 modelos…"):
            cv = {n: core.validacao_cruzada(m, X_all, y_all) for n, m in
                  core.criar_modelos(n_arvores, profundidade, taxa).items()}
        for nome, notas in cv.items():
            st.write(f"**{nome}** — F1 médio **{notas.mean():.2%}** (± {notas.std():.2%}) · folds: "
                     + ", ".join(f"{x:.2%}" for x in notas))

# ---------------------------------------------------------------- 3. detector
with aba3:
    st.subheader("Monte uma conta e pergunte aos modelos")
    if "perfil" not in st.session_state:
        st.session_state.perfil = "🙂 Humano típico"
    botoes = st.columns(len(core.PERFIS))
    for b, nome in zip(botoes, core.PERFIS):
        if b.button(nome, use_container_width=True):
            st.session_state.perfil = nome
            for k, v in core.PERFIS[nome].items():
                st.session_state[f"in_{k}"] = v
    base = core.PERFIS[st.session_state.perfil]

    def campo(col, chave, rotulo, maximo, passo=1):
        st.session_state.setdefault(f"in_{chave}", base[chave])
        return col.number_input(rotulo, 0, maximo, step=passo, key=f"in_{chave}")

    def chave_bool(col, chave, rotulo):
        st.session_state.setdefault(f"in_{chave}", base[chave])
        return int(col.toggle(rotulo, key=f"in_{chave}"))

    e, d = st.columns([1.1, 1])
    with e:
        a, b, c = st.columns(3)
        v = {}
        v["seguidores"] = campo(a, "seguidores", "Seguidores", 5_000_000, 10)
        v["seguindo"] = campo(b, "seguindo", "Seguindo", 5_000_000, 10)
        v["tweets"] = campo(c, "tweets", "Nº de tweets", 5_000_000, 50)
        v["curtidas"] = campo(a, "curtidas", "Curtidas dadas", 5_000_000, 50)
        v["listas"] = campo(b, "listas", "Aparece em listas", 100_000)
        v["tam_descricao"] = campo(c, "tam_descricao", "Tamanho da bio", 160, 5)
        v["digitos_usuario"] = campo(a, "digitos_usuario", "Dígitos no @", 15)
        v["tam_usuario"] = campo(b, "tam_usuario", "Tamanho do @", 15)
        t1, t2, t3 = st.columns(3)
        v["tem_url"] = chave_bool(t1, "tem_url", "Link no perfil")
        v["tem_localizacao"] = chave_bool(t2, "tem_localizacao", "Localização")
        v["geo_ativado"] = chave_bool(t3, "geo_ativado", "Geolocalização")
        v["perfil_padrao"] = chave_bool(t1, "perfil_padrao", "Perfil padrão")
        v["foto_padrao"] = chave_bool(t2, "foto_padrao", "Foto padrão")

    conta = core.montar_conta(v)
    referencia_humana = df[df.bot == 0][list(core.ATRIBUTOS)].median()
    with d:
        g1, g2 = st.columns(2)
        for g, (nome, modelo) in zip([g1, g2], modelos.items()):
            p = modelo.predict_proba(conta)[0, 1]
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 40}},
                title={"text": f"<b>{nome}</b><br><span style='font-size:0.75em;color:#9aa4b2'>chance de ser bot</span>",
                       "font": {"size": 20}},
                gauge={"axis": {"range": [0, 100]},
                       "bar": {"color": CORES["Bot"] if p >= 0.5 else CORES["Humano"]},
                       "steps": [{"range": [0, 50], "color": "#16302d"}, {"range": [50, 100], "color": "#3a1d22"}],
                       "threshold": {"line": {"color": "white", "width": 3}, "value": 50}}))
            fig.update_layout(height=260, margin=dict(t=70, b=10, l=25, r=25))
            g.plotly_chart(fig, use_container_width=True)
        p_rf = modelos["Random Forest"].predict_proba(conta)[0, 1]
        if p_rf >= 0.5:
            st.error(f"### 🤖 Veredito: **BOT** ({p_rf:.0%})")
        else:
            st.success(f"### 🙂 Veredito: **HUMANO** ({1 - p_rf:.0%})")

        exp = core.explicar(modelos["Random Forest"], conta, referencia_humana)
        exp = exp[exp["impacto"].abs() > 0.005]
        if len(exp):
            fig = px.bar(exp[::-1], x="impacto", y="atributo", orientation="h",
                         color=np.where(exp[::-1]["impacto"] > 0, "Empurra para BOT", "Empurra para HUMANO"),
                         color_discrete_map={"Empurra para BOT": CORES["Bot"], "Empurra para HUMANO": CORES["Humano"]},
                         title="Por quê? (o que mais pesou no Random Forest)",
                         labels={"impacto": "", "atributo": "", "color": ""})
            fig.update_layout(height=260, margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.2))
            fig.update_xaxes(showticklabels=False)
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- 4. jogo
with aba4:
    st.subheader("Humano ou bot? A turma vota, o modelo responde")
    st.caption("Contas reais do conjunto de teste (o @ foi mascarado por privacidade).")
    teste = df.loc[X_te.index]
    if "rodada" not in st.session_state:
        st.session_state.rodada, st.session_state.revelar = 0, False
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("🎲 Sortear 6 contas", use_container_width=True):
        st.session_state.rodada += 1
        st.session_state.revelar = False
    if c2.button("👀 Revelar", use_container_width=True, type="primary"):
        st.session_state.revelar = True

    # amostra equilibrada: 3 humanos e 3 bots, embaralhados
    sem = 100 + st.session_state.rodada
    amostra = pd.concat([teste[teste.bot == 0].sample(3, random_state=sem),
                         teste[teste.bot == 1].sample(3, random_state=sem)]).sample(frac=1, random_state=sem)
    probs = modelos["Random Forest"].predict_proba(amostra[list(core.ATRIBUTOS)])[:, 1]

    def mascarar(nome):
        nome = str(nome)
        return "@" + nome[:2] + "•" * max(len(nome) - 4, 2) + nome[-2:]

    cols = st.columns(3)
    for i, ((_, linha), p) in enumerate(zip(amostra.iterrows(), probs)):
        with cols[i % 3]:
            corpo = (f"<div class='cartao'><h4>#{i + 1} &nbsp; {mascarar(linha.screen_name)}</h4>"
                     f"👥 <b>{int(linha.seguidores):,}</b> seguidores · ➡️ <b>{int(linha.seguindo):,}</b> seguindo<br>"
                     f"📝 <b>{int(linha.tweets):,}</b> tweets · ❤️ <b>{int(linha.curtidas):,}</b> curtidas<br>"
                     f"🗒️ bio: {'sim' if linha.tem_descricao else 'não'} · 📍 local: {'sim' if linha.tem_localizacao else 'não'}"
                     f" · 🔗 link: {'sim' if linha.tem_url else 'não'}<br>").replace(",", ".")
            if st.session_state.revelar:
                real = "🤖 BOT" if linha.bot else "🙂 HUMANO"
                previsto = "🤖 BOT" if p >= 0.5 else "🙂 HUMANO"
                ok = "✅ acertou" if (p >= 0.5) == bool(linha.bot) else "❌ errou"
                corpo += (f"<hr style='margin:8px 0'>Modelo: <b>{previsto}</b> ({p:.0%})<br>"
                          f"Verdade: <span class='big'>{real}</span><br><i>{linha.tipo}</i> — {ok}")
            st.markdown(corpo + "</div>", unsafe_allow_html=True)
