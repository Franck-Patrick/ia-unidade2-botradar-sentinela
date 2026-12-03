"""
CloudCast — Predição de Consumo de Recursos em Cloud (Problema 5)
==================================================================
App visual em Streamlit. Para rodar:   streamlit run app.py

Abas:
  1. Os dados        -> análise exploratória do Google cluster-data
  2. Os modelos      -> Regressão Linear × Random Forest × Híbrido, métricas e gráficos
  3. Previsão        -> escolha uma VM e veja os modelos prevendo o dia dela
  4. Autoscaler      -> escalar pela previsão × escalar pelo uso atual
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import cloud_core as core

st.set_page_config(page_title="CloudCast", page_icon="☁️", layout="wide")

COR = {"Ingênuo (repete o atual)": "#8A93A6", "Regressão Linear": "#3A86FF",
       "Random Forest": "#FF8C42", "Híbrido (RL + RF)": "#2EC4B6", "Real": "#EDEAE2"}
st.markdown("""
<style>
  .block-container {padding-top: 3.2rem;}
  div[data-testid="stMetricValue"] {font-size: 1.9rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- dados e treino
@st.cache_data
def dados():
    return core.carregar_dados()


@st.cache_resource(show_spinner="Treinando Regressão Linear e Random Forest (≈15 s na 1ª vez)…")
def treinar(h, alvo):
    A, meta = dados()
    return core.treinar(A, meta, h, alvo)


A, meta = dados()
_, vms_teste = core.dividir_vms(meta)

with st.sidebar:
    st.header("⚙️ Configuração")
    h = st.select_slider("Prever com quanto tempo de antecedência?", options=list(core.HORIZONTES),
                         value=3, format_func=core.HORIZONTES.get)
    alvo = st.radio("Recurso", list(core.RECURSOS), format_func=core.RECURSOS.get, horizontal=True)
    st.caption("Cada combinação treina uma vez e fica em cache.")
    st.divider()
    st.caption("Dataset: **Google cluster-data 2011** — CPU e memória de 1.600 VMs (job × dia), "
               "a cada 5 min, nos 10 primeiros dias de maio/2011.")

res = treinar(h, alvo)
nome_h, nome_r = core.HORIZONTES[h], core.RECURSOS[alvo]

st.title("☁️ CloudCast")
st.caption("Previsão de uso de CPU e memória em cloud com Regressão Linear, Random Forest e um modelo híbrido")

aba1, aba2, aba3, aba4 = st.tabs(["📊 Os dados", "🧠 Os modelos", "🔮 Previsão ao vivo", "⚖️ Autoscaler"])

# ---------------------------------------------------------------- 1. dados
with aba1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("VMs (job × dia)", f"{A.shape[0]:,}".replace(",", "."))
    c2.metric("Jobs do Google", meta.job.nunique())
    c3.metric("Medições", f"{A.shape[0] * A.shape[1]:,}".replace(",", "."))
    c4.metric("Intervalo", "5 min · 24 h")

    e, d = st.columns(2)
    with e:
        horas = np.arange(288) * 5 / 60
        k = 0 if alvo == "cpu" else 1
        serie = A[:, :, k]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=horas, y=np.percentile(serie, 75, axis=0), line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=horas, y=np.percentile(serie, 25, axis=0), fill="tonexty", line=dict(width=0),
                                 fillcolor="rgba(46,196,182,0.2)", name="25%–75% das VMs"))
        fig.add_trace(go.Scatter(x=horas, y=serie.mean(0), line=dict(color="#2EC4B6", width=3), name="Média"))
        fig.update_layout(title=f"{nome_r} ao longo do dia (todas as VMs)", height=380,
                          xaxis_title="Horas desde o início do trace", yaxis_title=f"{nome_r} (%)",
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
    with d:
        passos = np.arange(1, 37)
        corr = [np.corrcoef(serie[:, s:].ravel(), serie[:, :-s].ravel())[0, 1] for s in passos]
        fig = px.line(x=passos * 5, y=corr, markers=True,
                      labels={"x": "Distância no tempo (minutos)", "y": "Correlação"},
                      title=f"O passado prevê o futuro? Autocorrelação da {nome_r}")
        fig.update_traces(line_color="#FF8C42")
        fig.update_layout(height=380, yaxis_range=[min(corr) - 0.02, 1])
        st.plotly_chart(fig, width="stretch")

    st.subheader("Seis VMs sorteadas")
    if st.button("🎲 Sortear outras"):
        st.session_state["sorteio"] = st.session_state.get("sorteio", 0) + 1
    rng = np.random.default_rng(st.session_state.get("sorteio", 0))
    escolhidas = rng.choice(A.shape[0], 6, replace=False)
    cols = st.columns(3)
    for i, v in enumerate(escolhidas):
        f = go.Figure()
        f.add_trace(go.Scatter(x=horas, y=A[v, :, 0], name="CPU", line=dict(color="#FF8C42")))
        f.add_trace(go.Scatter(x=horas, y=A[v, :, 1], name="Memória", line=dict(color="#3A86FF")))
        f.update_layout(title=f"job {meta.job[v]} · dia {meta.dia[v]}", height=230, margin=dict(t=40, b=10),
                        showlegend=(i == 0), legend=dict(orientation="h", y=1.25, x=0.5))
        cols[i % 3].plotly_chart(f, width="stretch")
    st.info("💡 A CPU oscila bastante; a memória quase não muda. E o uso de agora é muito parecido com o de "
            "daqui a pouco (autocorrelação alta) — é isso que os modelos vão explorar.")

# ---------------------------------------------------------------- 2. modelos
with aba2:
    st.subheader(f"Prevendo {nome_r} daqui a {nome_h} — {res['n_teste']:,} previsões em VMs de jobs nunca vistos"
                 .replace(",", "."))
    tabela = pd.DataFrame({n: core.metricas(res["y"], p) for n, p in res["previsoes"].items()}).T
    st.dataframe(tabela.style.format({"MAE (p.p.)": "{:.3f}", "RMSE (p.p.)": "{:.3f}", "R²": "{:.4f}"})
                 .highlight_min(subset=["MAE (p.p.)", "RMSE (p.p.)"], color="#1f6f5c")
                 .highlight_max(subset=["R²"], color="#1f6f5c"), width="stretch")
    st.caption("MAE = erro médio em pontos percentuais · RMSE = pune mais os erros grandes · "
               "R² = quanto da variação o modelo explica (1 = perfeito). "
               "O ‘Ingênuo’ é a régua mínima: só repete o valor atual.")

    e, d = st.columns(2)
    with e:
        mae = tabela["MAE (p.p.)"].reset_index()
        fig = px.bar(mae, x="index", y="MAE (p.p.)", color="index", color_discrete_map=COR, text_auto=".3f",
                     title="Erro médio (menor é melhor)", labels={"index": ""})
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, width="stretch")
    with d:
        amostra = np.random.default_rng(1).choice(len(res["y"]), 3000, replace=False)
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=res["y"][amostra], y=res["previsoes"]["Híbrido (RL + RF)"][amostra],
                                   mode="markers", marker=dict(size=4, color="#2EC4B6", opacity=0.5),
                                   name="Híbrido"))
        lim = [0, float(res["y"].max())]
        fig.add_trace(go.Scatter(x=lim, y=lim, line=dict(dash="dash", color="gray"), name="Previsão perfeita"))
        fig.update_layout(title="Real × previsto (Híbrido)", xaxis_title=f"{nome_r} real (%)",
                          yaxis_title=f"{nome_r} prevista (%)", height=400, legend=dict(x=0.02, y=0.98))
        st.plotly_chart(fig, width="stretch")

    e, d = st.columns(2)
    with e:
        imp = core.importancias(res["modelos"]["Random Forest"]).tail(8)
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", title="Random Forest: o que mais pesa",
                     labels={"x": "Importância", "y": ""}, color_discrete_sequence=[COR["Random Forest"]])
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")
    with d:
        coef = core.coeficientes(res["modelos"]["Regressão Linear"])
        coef = coef.reindex(coef.abs().sort_values().index).tail(8)
        fig = px.bar(x=coef.values, y=coef.index, orientation="h",
                     title="Regressão Linear: coeficientes (atributos padronizados)",
                     labels={"x": "Peso", "y": ""}, color_discrete_sequence=[COR["Regressão Linear"]])
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")

    if st.button("📈 Comparar todos os horizontes (treina os que faltam)"):
        linhas = []
        for hh in core.HORIZONTES:
            r = treinar(hh, alvo)
            for n, p in r["previsoes"].items():
                linhas.append({"Horizonte": core.HORIZONTES[hh], "Modelo": n,
                               "MAE (p.p.)": core.metricas(r["y"], p)["MAE (p.p.)"]})
        fig = px.line(pd.DataFrame(linhas), x="Horizonte", y="MAE (p.p.)", color="Modelo", markers=True,
                      color_discrete_map=COR, title=f"Quanto mais longe, maior o erro — {nome_r}")
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 3. previsão
with aba3:
    st.subheader(f"Uma VM do conjunto de teste, prevista {nome_h} antes")
    if "vm_escolhida" not in st.session_state:          # começa pela VM de teste com CPU mais variável
        st.session_state.vm_escolhida = int(vms_teste[A[vms_teste, :, 0].std(1).argmax()])
    c1, c2 = st.columns([1, 3])
    if c1.button("🎲 Sortear VM", width="stretch"):
        st.session_state.vm_escolhida = int(np.random.default_rng().choice(vms_teste))
    v = st.session_state.vm_escolhida
    c2.markdown(f"**job {meta.job[v]} · dia {meta.dia[v]}** — esse job não foi usado no treino.")

    sel = res["vm"] == v
    alvo_t = res["t"][sel] + h                       # instante que está sendo previsto
    horas_alvo = alvo_t * 5 / 60
    k = 0 if alvo == "cpu" else 1
    mostrar = st.multiselect("Modelos no gráfico", list(res["previsoes"]),
                             default=["Regressão Linear", "Random Forest", "Híbrido (RL + RF)"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(288) * 5 / 60, y=A[v, :, k], name="Real",
                             line=dict(color=COR["Real"], width=4)))
    for n in mostrar:
        fig.add_trace(go.Scatter(x=horas_alvo, y=res["previsoes"][n][sel], name=n,
                                 line=dict(color=COR[n], width=2, dash="dot" if "Ingênuo" in n else "solid")))
    momento = st.slider("Momento do dia (horas)", 1.0, 23.0 - h * 5 / 60, 12.0, 0.25)
    fig.add_vline(x=momento, line_color="#FF5A5F", line_width=2)
    fig.update_layout(height=460, xaxis_title="Horas", yaxis_title=f"{nome_r} (%)",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")

    t_agora = int(round(momento * 60 / 5))
    i = np.flatnonzero(res["t"][sel] == t_agora)
    if len(i):
        i = i[0]
        a, b, c, d = st.columns(4)
        a.metric(f"{nome_r} agora", f"{A[v, t_agora, k]:.1f}%")
        b.metric(f"Híbrido prevê em {nome_h}", f"{res['previsoes']['Híbrido (RL + RF)'][sel][i]:.1f}%")
        c.metric("O que aconteceu", f"{A[v, t_agora + h, k]:.1f}%")
        erro = abs(res["previsoes"]["Híbrido (RL + RF)"][sel][i] - A[v, t_agora + h, k])
        d.metric("Erro", f"{erro:.2f} p.p.")

# ---------------------------------------------------------------- 4. autoscaler
with aba4:
    st.subheader("Autoscaler: escalar pelo uso atual ou pela previsão?")
    if alvo != "cpu":
        st.info("O autoscaler usa a CPU. Troque o recurso para **CPU** na barra lateral.")
    else:
        st.markdown(f"Ligar uma nova instância demora **{nome_h}**. Cada instância = **10% de CPU**. "
                    "A regra é a mesma para as duas políticas: *capacidade = estimativa + margem, arredondada "
                    "para cima*. Só muda **qual estimativa** cada uma usa.")
        margem = st.slider("Margem de segurança", 0.0, 0.5, 0.2, 0.05, format="%.2f")
        resumo, cap_r, cap_p = core.simular_autoscaler(res, margem)
        a, b, c = st.columns(3)
        r_, p_ = resumo["Reativa"], resumo["Preditiva"]
        a.metric("Sobrecarga — reativa", f"{r_['Sobrecarga (% do tempo)']:.2f}% do tempo")
        b.metric("Sobrecarga — preditiva", f"{p_['Sobrecarga (% do tempo)']:.2f}% do tempo",
                 f"{p_['Sobrecarga (% do tempo)'] - r_['Sobrecarga (% do tempo)']:+.2f} p.p.", delta_color="inverse")
        c.metric("Capacidade média (reativa → preditiva)",
                 f"{r_['Capacidade média (%)']:.1f}% → {p_['Capacidade média (%)']:.1f}%")

        v = st.session_state.get("vm_escolhida", int(vms_teste[A[vms_teste, :, 0].std(1).argmax()]))
        sel = res["vm"] == v
        x = (res["t"][sel] + h) * 5 / 60
        dem = res["y"][sel]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=dem, name="Demanda real", line=dict(color=COR["Real"], width=3)))
        fig.add_trace(go.Scatter(x=x, y=cap_r[sel], name="Capacidade — reativa", line=dict(color="#FF5A5F", shape="hv")))
        fig.add_trace(go.Scatter(x=x, y=cap_p[sel], name="Capacidade — preditiva", line=dict(color="#2EC4B6", shape="hv")))
        estouro_r = dem > cap_r[sel]
        fig.add_trace(go.Scatter(x=x[estouro_r], y=dem[estouro_r], mode="markers", name="Sobrecarga (reativa)",
                                 marker=dict(color="#FF5A5F", size=10, symbol="x")))
        estouro_p = dem > cap_p[sel]
        fig.add_trace(go.Scatter(x=x[estouro_p], y=dem[estouro_p], mode="markers", name="Sobrecarga (preditiva)",
                                 marker=dict(color="#2EC4B6", size=10, symbol="circle-open", line=dict(width=2))))
        fig.update_layout(height=460, title=f"job {meta.job[v]} · dia {meta.dia[v]} (sorteie outra VM na aba Previsão)",
                          xaxis_title="Horas", yaxis_title="CPU (%)", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Resultados agregados em todas as {len(vms_teste)} VMs de teste. "
                   "Reativa = olha o uso atual (como um HPA tradicional); Preditiva = olha a previsão do Híbrido.")
