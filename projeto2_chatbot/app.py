"""
Sentinela — Chatbot híbrido anti-spam/golpe por SMS (Problema 15)
==================================================================
Para rodar:   streamlit run app.py
(Para ligar a camada DistilBERT, rode antes:  python treinar_distilbert.py)

Abas:
  1. Conversa            -> chat com o bot + raio-X das 3 camadas
  2. Placar das camadas  -> métricas de cada camada e do híbrido no conjunto de teste
  3. Os dados            -> análise exploratória do SMS Spam Collection
  4. Como funciona       -> arquitetura híbrida
"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import chatbot_core as core

st.set_page_config(page_title="Sentinela", page_icon="🛡️", layout="wide")

COR = {"Regras": "#FFB627", "Naive Bayes": "#3A86FF", "DistilBERT": "#9B5DE5", "Híbrido": "#2EC4B6"}
st.markdown("""
<style>
  .block-container {padding-top: 3.2rem;}
  .chip {display: inline-block; padding: 3px 10px; margin: 3px 4px 3px 0; border-radius: 999px;
         font-size: 0.9rem; border: 1px solid #3a4254; background: #1b2130;}
  .chip.r {border-color: #FFB627; color: #FFD27a;}
  .chip.n {border-color: #3A86FF; color: #9cc2ff;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- carregamento
@st.cache_data
def dados():
    return core.carregar_dados()


@st.cache_resource(show_spinner="Treinando o Naive Bayes…")
def naive_bayes():
    X_tr, _, y_tr, _ = core.dividir(dados())
    return core.treinar_naive_bayes(X_tr, y_tr)


@st.cache_resource(show_spinner="Carregando o DistilBERT…")
def distilbert():
    return core.CamadaDistilBERT()


@st.cache_data(show_spinner="Avaliando as camadas no conjunto de teste…")
def placar(_bert_ok: bool):
    df = dados()
    _, X_te, _, y_te = core.dividir(df)
    p = {"Regras": np.array([core.camada_regras(t)["prob"] for t in X_te]),
         "Naive Bayes": naive_bayes().predict_proba(X_te)[:, 1]}
    arq = core.PASTA_BERT / "predicoes_teste.csv"
    if _bert_ok and arq.exists():
        pb = pd.read_csv(arq).set_index("indice")["prob_spam"]
        p["DistilBERT"] = pb.reindex(X_te.index).values
    p["Híbrido"] = np.array([core.fundir({"regras": r, "naive_bayes": n,
                                          "distilbert": p["DistilBERT"][i] if "DistilBERT" in p else None})
                             for i, (r, n) in enumerate(zip(p["Regras"], p["Naive Bayes"]))])
    return X_te, y_te, p


df = dados()
nb = naive_bayes()
bert = distilbert()

# ---------------------------------------------------------------- conversa: estado
if "msgs" not in st.session_state:
    st.session_state.msgs = [{"role": "assistant", "content":
                              "Olá! 👋 Eu sou o **Sentinela**. Cole uma SMS suspeita (em inglês funciona melhor) "
                              "e eu digo se é spam/golpe — e por quê. Digite **ajuda** para saber como eu penso."}]
    st.session_state.ultima = None


def processar(texto: str):
    st.session_state.msgs.append({"role": "user", "content": texto})
    intencao = core.detectar_intencao(texto)
    if intencao == "analisar":
        a = core.analisar(texto, nb, bert)
        st.session_state.ultima = {"texto": texto, **a}
        resposta = core.resposta_analise(a)
    else:
        resposta = core.responder_intencao(intencao, df)
    st.session_state.msgs.append({"role": "assistant", "content": resposta})


with st.sidebar:
    st.header("🧠 Camadas")
    st.markdown("✅ **Regras** (IA simbólica)")
    st.markdown("✅ **Naive Bayes** (ML clássico)")
    if bert.ok:
        st.markdown("✅ **DistilBERT** (Deep Learning)")
    else:
        st.markdown("⚠️ **DistilBERT** desligado")
        st.caption(bert.erro)
    st.caption("Pesos da fusão: Regras 20% · Naive Bayes 30% · DistilBERT 50%")
    st.divider()
    st.header("🎬 Mensagens de exemplo")
    for nome, texto in core.EXEMPLOS.items():
        if st.button(nome, use_container_width=True):
            processar(texto)
    st.divider()
    if st.button("🧹 Limpar conversa", use_container_width=True):
        st.session_state.clear()
        st.rerun()

st.title("🛡️ Sentinela")
st.caption("Chatbot híbrido que detecta SMS de spam e golpe — Regras + Naive Bayes + DistilBERT")

aba1, aba2, aba3, aba4 = st.tabs(["💬 Conversa", "🏆 Placar das camadas", "📊 Os dados", "🧩 Como funciona"])

# ---------------------------------------------------------------- 1. conversa
with aba1:
    esq, dir_ = st.columns([1.25, 1], gap="large")
    with esq:
        caixa = st.container(height=560)
        entrada = st.chat_input("Cole uma SMS ou converse com o Sentinela…")
        if entrada:
            processar(entrada)
        for m in st.session_state.msgs:
            with caixa.chat_message(m["role"], avatar="🛡️" if m["role"] == "assistant" else "🙋"):
                st.markdown(m["content"])

    with dir_:
        st.subheader("🔬 Raio-X da última análise")
        u = st.session_state.ultima
        if not u:
            st.info("Assim que você mandar uma SMS, as três camadas aparecem aqui votando.")
        else:
            st.caption(f"“{u['texto'][:140]}{'…' if len(u['texto']) > 140 else ''}”")
            nomes = ["Regras", "Naive Bayes", "DistilBERT"]
            valores = [u["regras"]["prob"], u["naive_bayes"]["prob"], u["distilbert"]]
            fig = go.Figure()
            for nome, v in zip(nomes, valores):
                fig.add_trace(go.Bar(y=[nome], x=[0 if v is None else v * 100], orientation="h",
                                     marker_color=COR[nome], text="desligado" if v is None else f"{v:.0%}",
                                     textposition="outside", showlegend=False))
            fig.add_vline(x=50, line_dash="dash", line_color="#888")
            fig.update_layout(height=200, margin=dict(l=0, r=40, t=10, b=10),
                              xaxis=dict(range=[0, 115], title="chance de spam (%)"),
                              yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

            p = u["final"]
            cor = "#FF5A5F" if p >= 0.5 else "#2EC4B6"
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 44, "color": cor}},
                title={"text": "<b>Veredito híbrido</b>", "font": {"size": 18}},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": cor},
                       "steps": [{"range": [0, 50], "color": "#16302d"}, {"range": [50, 100], "color": "#3a1d22"}],
                       "threshold": {"line": {"color": "white", "width": 3}, "value": 50}}))
            gauge.update_layout(height=250, margin=dict(t=50, b=15, l=30, r=30))
            st.plotly_chart(gauge, use_container_width=True)
            if u["regras"]["prob"] >= core.VETO_REGRAS:
                st.caption("🛑 Regra de segurança ativada: evidência simbólica forte garante no mínimo 60%.")

            regras = u["regras"]["disparadas"]
            st.markdown("**📏 Regras disparadas**")
            st.markdown("".join(f"<span class='chip r'>{n}</span>" for n, _ in regras) or "_nenhuma_",
                        unsafe_allow_html=True)
            st.markdown("**📊 Palavras que mais pesaram no Naive Bayes**")
            st.markdown("".join(f"<span class='chip n'>{w} {'↑' if r > 0 else '↓'}</span>"
                                for w, r in u["naive_bayes"]["palavras"]) or "_nenhuma conhecida_",
                        unsafe_allow_html=True)
            st.caption("↑ puxa para spam · ↓ puxa para normal")

# ---------------------------------------------------------------- 2. placar
with aba2:
    X_te, y_te, probs = placar(bert.ok)
    st.subheader(f"Desempenho no conjunto de teste ({len(y_te)} SMS nunca vistas no treino)")
    if not bert.ok:
        st.warning("DistilBERT ainda não treinado — o híbrido abaixo usa só Regras + Naive Bayes.")
    res = {n: core.metricas(y_te.values, p) for n, p in probs.items()}
    tabela = pd.DataFrame({n: {k: v for k, v in r.items() if k != "matriz"} for n, r in res.items()}).T
    st.dataframe(tabela.style.format("{:.2%}").highlight_max(axis=0, color="#1f6f5c"), use_container_width=True)
    if bert.ok and (core.PASTA_BERT / "metricas.json").exists():
        info = json.loads((core.PASTA_BERT / "metricas.json").read_text(encoding="utf-8"))
        st.caption(f"DistilBERT: {info.get('epocas')} época(s) de fine-tuning em {info.get('minutos')} min.")

    longo = tabela.reset_index().melt(id_vars="index", var_name="Métrica", value_name="Valor")
    fig = px.bar(longo, x="Métrica", y="Valor", color="index", barmode="group", color_discrete_map=COR,
                 text_auto=".1%", range_y=[0.8, 1.0], labels={"index": "Camada"})
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(len(res))
    for c, (nome, r) in zip(cols, res.items()):
        f = px.imshow(r["matriz"], text_auto=True, color_continuous_scale="Blues",
                      x=["Prev. normal", "Prev. spam"], y=["Normal", "Spam"], title=nome)
        f.update_layout(coloraxis_showscale=False, height=280, margin=dict(t=40, b=10))
        f.update_traces(textfont_size=18)
        c.plotly_chart(f, use_container_width=True)
        c.caption(f"🚫 {r['matriz'][0, 1]} alarmes falsos · 🕳️ {r['matriz'][1, 0]} spams que passaram")

    st.subheader("Onde as camadas discordam")
    tab = pd.DataFrame({"SMS": X_te.values, "Real": np.where(y_te.values == 1, "spam", "normal")})
    for n, p in probs.items():
        tab[n] = p
    disc = tab[(tab["Regras"] >= 0.5) != (tab["Naive Bayes"] >= 0.5)].head(8)
    st.dataframe(disc.style.format({n: "{:.0%}" for n in probs}), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- 3. dados
with aba3:
    c1, c2, c3 = st.columns(3)
    c1.metric("SMS únicas", f"{len(df):,}".replace(",", "."))
    c2.metric("Spam", f"{df.spam.sum():,}".replace(",", "."), f"{df.spam.mean():.1%} do total", delta_color="off")
    c3.metric("Normais (ham)", f"{(1 - df.spam).sum():,}".replace(",", "."))

    e, d = st.columns(2)
    with e:
        tam = df.assign(tamanho=df.texto.str.len(), classe=np.where(df.spam == 1, "spam", "normal"))
        fig = px.histogram(tam, x="tamanho", color="classe", nbins=60, barmode="overlay", opacity=0.75,
                           color_discrete_map={"spam": "#FF5A5F", "normal": "#2EC4B6"}, range_x=[0, 400],
                           title="Tamanho da mensagem (caracteres)")
        st.plotly_chart(fig, use_container_width=True)
    with d:
        tf, mnb = nb.named_steps["tfidfvectorizer"], nb.named_steps["multinomialnb"]
        razao = mnb.feature_log_prob_[1] - mnb.feature_log_prob_[0]
        termos = np.array(tf.get_feature_names_out())
        top = np.argsort(razao)[::-1][:15]
        fig = px.bar(x=razao[top][::-1], y=termos[top][::-1], orientation="h",
                     title="As 15 palavras mais 'spammy' (segundo o Naive Bayes)",
                     labels={"x": "força (log-razão)", "y": ""}, color_discrete_sequence=["#FF5A5F"])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Quanto cada regra dispara em spam × normal")
    linhas = []
    for nome, rx, _, _ in core.REGRAS:
        hit = df.texto.str.lower().str.contains(rx, regex=True)
        linhas += [{"Regra": nome, "Classe": "spam", "Dispara em": hit[df.spam == 1].mean()},
                   {"Regra": nome, "Classe": "normal", "Dispara em": hit[df.spam == 0].mean()}]
    fig = px.bar(pd.DataFrame(linhas), x="Regra", y="Dispara em", color="Classe", barmode="group",
                 text_auto=".0%", color_discrete_map={"spam": "#FF5A5F", "normal": "#2EC4B6"})
    fig.update_layout(height=360, yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- 4. como funciona
with aba4:
    st.graphviz_chart("""
    digraph {
      rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fontname="Helvetica", fontcolor="white", color="#333a4a", penwidth=1.5];
      edge [color="#9aa4b2"];
      u [label="🙋 Usuário", fillcolor="#2b3240"];
      i [label="Roteador de intenção\\n(regras de conversa)", fillcolor="#3d4a63"];
      c [label="Resposta de conversa\\n(oi, ajuda, exemplo…)", fillcolor="#3d4a63"];
      r [label="📏 Regras\\nIA simbólica", fillcolor="#b07a00"];
      n [label="📊 TF-IDF + Naive Bayes\\nML clássico", fillcolor="#1f5fbf"];
      b [label="🧠 DistilBERT\\nDeep Learning", fillcolor="#6a3bb0"];
      f [label="⚖️ Fusão ponderada\\n+ regra de segurança", fillcolor="#1f7f74"];
      o [label="💬 Veredito explicado", fillcolor="#2b3240"];
      u -> i; i -> c [label="conversa"]; i -> r [label="SMS"]; i -> n; i -> b;
      r -> f [label="20%"]; n -> f [label="30%"]; b -> f [label="50%"]; f -> o; c -> o;
    }""", use_container_width=True)
    a, b, c = st.columns(3)
    a.markdown("### 📏 Regras\nExpressões regulares escritas por nós: links, números longos, prêmios, urgência, "
               "pedido de ação, dados bancários (em inglês **e português**).\n\n**+** explicável, não precisa de dados  \n"
               "**–** rígida, fácil de burlar")
    b.markdown("### 📊 Naive Bayes\nTF-IDF transforma a SMS em um vetor de palavras; o Naive Bayes calcula "
               "P(spam | palavras).\n\n**+** rápido, treina em 1 s, bom baseline  \n"
               "**–** ignora a ordem e o contexto das palavras")
    c.markdown("### 🧠 DistilBERT\nTransformer pré-treinado (66 M parâmetros) com *fine-tuning* nas SMS. "
               "Usa atenção para ler a frase inteira.\n\n**+** entende contexto  \n"
               "**–** pesado, caixa-preta, precisa de GPU/tempo")
