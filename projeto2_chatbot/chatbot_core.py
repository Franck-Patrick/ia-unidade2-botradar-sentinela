"""
Núcleo do chatbot híbrido — Projeto 2: Chatbot Inteligente (Problema 15)
=========================================================================
"Sentinela" é um chatbot que conversa com o usuário e analisa mensagens SMS
suspeitas. A inteligência é HÍBRIDA: três "cérebros" diferentes votam.

  Camada 1 — Regras (IA simbólica)      : padrões escritos por humanos (links, prêmios, urgência…)
  Camada 2 — TF-IDF + Naive Bayes (ML)  : estatística de palavras aprendida dos dados
  Camada 3 — DistilBERT (Deep Learning) : Transformer que entende o contexto da frase

  Fusão: média ponderada das três probabilidades -> veredito final + explicação.

Dataset: SMS Spam Collection (UCI / Kaggle) — 5.572 SMS em inglês rotulados ham/spam.
"""
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

AQUI = Path(__file__).parent
ARQUIVO = AQUI / "dados" / "sms_spam_collection.tsv"
PASTA_BERT = AQUI / "modelo_distilbert"
SEMENTE = 42

# Pesos da fusão (somam 1). Sem o DistilBERT treinado, o peso dele é redistribuído.
PESOS = {"regras": 0.2, "naive_bayes": 0.3, "distilbert": 0.5}


# =============================================================== dados
def carregar_dados() -> pd.DataFrame:
    df = pd.read_csv(ARQUIVO, sep="\t", header=None, names=["rotulo", "texto"])
    df = df.drop_duplicates(subset="texto").reset_index(drop=True)  # evita a mesma SMS no treino e no teste
    df["spam"] = (df["rotulo"] == "spam").astype(int)
    return df


def dividir(df: pd.DataFrame):
    """80% treino / 20% teste, estratificado. A MESMA divisão é usada pelo DistilBERT."""
    return train_test_split(df["texto"], df["spam"], test_size=0.2,
                            stratify=df["spam"], random_state=SEMENTE)


# =============================================================== camada 1: regras
# (nome, expressão regular, peso, explicação para o usuário)
REGRAS = [
    ("Link", r"(https?://|www\.|\b[\w-]+\.(com|net|org|co\.uk|ly|br|info)\b)", 0.35,
     "tem um link — golpistas querem que você clique"),
    ("Número de telefone", r"\b\d{5,}\b", 0.30,
     "tem um número longo (telefone/código premium)"),
    ("Prêmio / grátis", r"\b(free|win|won|winner|prize|award|claim|reward|bonus|guaranteed|cash|"
                        r"gr[aá]tis|ganhou|ganhe|pr[eê]mio|sorteado|brinde)\b", 0.35,
     "promete prêmio ou algo grátis"),
    ("Dinheiro", r"(£|\$|€|r\$|\b\d+p\b|\b\d{3,}\s?(pounds|reais)\b)", 0.25,
     "fala de dinheiro ou valores"),
    ("Urgência", r"\b(urgent|now|today|expires?|immediately|act fast|last chance|"
                 r"urgente|agora|hoje|imediatamente|expira|[uú]ltima chance)\b", 0.20,
     "cria senso de urgência"),
    ("Pedido de ação", r"\b(txt|text|reply|call|send|click|verify|stop to|"
                       r"responda|ligue|envie|clique|confirme|acesse)\b", 0.20,
     "pede para você responder, ligar ou clicar"),
    ("Dados sensíveis", r"\b(password|account|bank|pin|card|senha|conta|banco|cart[aã]o|cpf)\b", 0.30,
     "menciona conta, senha ou dados bancários"),
]


def camada_regras(texto: str) -> dict:
    """Soma o peso de cada regra disparada (máx. 1). Também conta CAIXA ALTA e '!!!'."""
    baixo = texto.lower()
    disparadas = [(nome, expl) for nome, rx, _, expl in REGRAS if re.search(rx, baixo)]
    pontos = sum(peso for nome, _, peso, _ in REGRAS if any(nome == d[0] for d in disparadas))
    letras = [c for c in texto if c.isalpha()]
    if len(letras) > 15 and sum(c.isupper() for c in letras) / len(letras) > 0.35:
        disparadas.append(("CAIXA ALTA", "usa muitas letras maiúsculas (grito)"))
        pontos += 0.15
    if texto.count("!") >= 3:
        disparadas.append(("Exclamações", "tem muitas exclamações!!!"))
        pontos += 0.10
    return {"prob": min(pontos, 1.0), "disparadas": disparadas}


# =============================================================== camada 2: naive bayes
def treinar_naive_bayes(X_treino, y_treino):
    """TF-IDF transforma texto em vetor de pesos de palavras (unigramas e bigramas);
    o Naive Bayes Multinomial calcula P(spam | palavras) assumindo palavras independentes."""
    modelo = make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        MultinomialNB(alpha=0.1),
    )
    return modelo.fit(X_treino, y_treino)


def camada_naive_bayes(modelo, texto: str, top=5) -> dict:
    """Probabilidade + as palavras da mensagem que mais puxam para spam."""
    prob = float(modelo.predict_proba([texto])[0, 1])
    tfidf, nb = modelo.named_steps["tfidfvectorizer"], modelo.named_steps["multinomialnb"]
    vetor = tfidf.transform([texto])
    termos = np.array(tfidf.get_feature_names_out())[vetor.indices]
    # log P(palavra|spam) - log P(palavra|ham): positivo = palavra "de spam"
    razao = nb.feature_log_prob_[1, vetor.indices] - nb.feature_log_prob_[0, vetor.indices]
    ordem = np.argsort(razao)[::-1][:top]
    palavras = [(termos[i], float(razao[i])) for i in ordem]
    return {"prob": prob, "palavras": palavras}


# =============================================================== camada 3: distilbert
class CamadaDistilBERT:
    """Carrega o DistilBERT ajustado (fine-tuned) por treinar_distilbert.py.
    Se a pasta não existir, o chatbot segue funcionando só com regras + Naive Bayes."""

    def __init__(self, pasta=PASTA_BERT):
        self.ok, self.erro = False, None
        if not (Path(pasta) / "config.json").exists():
            self.erro = "modelo não encontrado — rode: python treinar_distilbert.py"
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(pasta)
            self.modelo = AutoModelForSequenceClassification.from_pretrained(pasta).eval()
            self.ok = True
        except Exception as e:  # torch/transformers ausentes ou modelo corrompido
            self.erro = f"não foi possível carregar: {e}"

    def prever(self, textos: list) -> np.ndarray:
        enc = self.tokenizer(textos, truncation=True, padding=True, max_length=64, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.modelo(**enc).logits
        return self.torch.softmax(logits, dim=-1)[:, 1].numpy()


# =============================================================== fusão
VETO_REGRAS = 0.9  # evidência simbólica forte o bastante para "acender o alerta" sozinha


def fundir(probs: dict) -> float:
    """Média ponderada das camadas disponíveis (pesos renormalizados).

    Regra de segurança (o "híbrido" de verdade): se as regras encontram evidência
    muito forte (>= 0.9), o veredito é no mínimo 60% — mesmo que os modelos
    estatísticos não reconheçam a mensagem (ex.: golpe em português, que não está
    no dataset em inglês)."""
    usados = {k: PESOS[k] for k, v in probs.items() if v is not None}
    total = sum(usados.values())
    media = sum(probs[k] * w for k, w in usados.items()) / total
    if probs["regras"] >= VETO_REGRAS:
        media = max(media, 0.6)
    return media


def analisar(texto: str, nb_modelo, bert: CamadaDistilBERT) -> dict:
    r = camada_regras(texto)
    n = camada_naive_bayes(nb_modelo, texto)
    b = float(bert.prever([texto])[0]) if bert.ok else None
    final = fundir({"regras": r["prob"], "naive_bayes": n["prob"], "distilbert": b})
    return {"regras": r, "naive_bayes": n, "distilbert": b, "final": final}


def metricas(y_true, prob, limiar=0.5) -> dict:
    pred = (np.asarray(prob) >= limiar).astype(int)
    return {"Acurácia": accuracy_score(y_true, pred), "Precisão": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred), "F1": f1_score(y_true, pred),
            "matriz": confusion_matrix(y_true, pred)}


# =============================================================== conversa (intenções)
def normalizar(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^\w\s]", " ", t).strip()


INTENCOES = {
    "saudacao": r"^(oi|ola|ei|eae|e ai|bom dia|boa tarde|boa noite|hello|hi|hey)\b",
    "ajuda": r"\b(ajuda|como (voce )?funciona|o que (voce )?faz|quem e voce|help)\b",
    "dados": r"\b(dataset|dados|estatistica|quantas mensagens|base)\b",
    "exemplo": r"\b(exemplo|sorteia|sortear|me mostra uma)\b",
    "agradecimento": r"\b(obrigad[oa]|valeu|vlw|thanks|brigad[oa])\b",
}


def detectar_intencao(texto: str):
    """Roteador simbólico: frases curtas de conversa viram intenções; o resto é analisado."""
    t = normalizar(texto)
    if len(t.split()) <= 8:
        for nome, rx in INTENCOES.items():
            if re.search(rx, t):
                return nome
    return "analisar"


def responder_intencao(intencao: str, df: pd.DataFrame) -> str:
    if intencao == "saudacao":
        return random.choice([
            "Olá! 👋 Eu sou o **Sentinela**. Cole aqui uma mensagem SMS suspeita e eu digo se é golpe/spam — e por quê.",
            "Oi! 🛡️ Manda uma SMS que você recebeu e eu analiso com meus três cérebros: regras, Naive Bayes e DistilBERT.",
        ])
    if intencao == "ajuda":
        return ("Funciono em **3 camadas** que votam juntas:\n\n"
                "1. 📏 **Regras** — procuro links, números longos, prêmios, urgência…\n"
                "2. 📊 **Naive Bayes** — comparo as palavras com 5 mil SMS que já vi\n"
                "3. 🧠 **DistilBERT** — um Transformer que entende o contexto da frase\n\n"
                "Depois faço uma média ponderada e explico o veredito. Experimente colar uma SMS!")
    if intencao == "dados":
        n, s = len(df), int(df["spam"].sum())
        return (f"Aprendi com o **SMS Spam Collection** (UCI/Kaggle): **{n:,}** mensagens únicas, "
                f"**{s}** spam ({s / n:.0%}) e **{n - s:,}** normais. As SMS são em inglês.").replace(",", ".")
    if intencao == "exemplo":
        linha = df.sample(1).iloc[0]
        return f"Sorteei uma SMS real do dataset — consegue adivinhar se é spam? 👇\n\n> {linha.texto}\n\n_(cole ela aqui que eu analiso)_"
    if intencao == "agradecimento":
        return "Por nada! 😉 Na dúvida, **não clique em links** e não responda SMS de prêmio."
    return ""


def resposta_analise(a: dict) -> str:
    """Transforma o resultado numérico em uma resposta conversacional."""
    p = a["final"]
    if p >= 0.7:
        cab = f"🚨 **Cuidado! Isso parece SPAM/golpe** — {p:.0%} de certeza."
    elif p >= 0.5:
        cab = f"⚠️ **Suspeito.** Inclino para spam ({p:.0%}), mas não é certeza."
    elif p >= 0.3:
        cab = f"🤔 **Provavelmente normal**, mas fique de olho ({p:.0%} de chance de spam)."
    else:
        cab = f"✅ **Mensagem normal.** Só {p:.0%} de chance de ser spam."
    motivos = [f"- {expl}" for _, expl in a["regras"]["disparadas"][:3]]
    palavras = [w for w, r in a["naive_bayes"]["palavras"] if r > 1][:4]
    if palavras:
        motivos.append("- palavras típicas de spam: " + ", ".join(f"`{w}`" for w in palavras))
    if a["distilbert"] is not None:
        motivos.append(f"- o DistilBERT, lendo o contexto, deu **{a['distilbert']:.0%}**")
    corpo = "\n".join(motivos) if motivos else "- nenhum sinal clássico de golpe encontrado"
    return f"{cab}\n\n**Por quê?**\n{corpo}"


# Mensagens prontas para a demonstração
EXEMPLOS = {
    "🎁 Prêmio clássico": "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461. Valid 12 hours only.",
    "🍕 Conversa normal": "Hey, are we still on for pizza tonight? I'll bring the drinks, see you at 8",
    "🏆 Normal com cara de spam": "We WON the match today!! Call me now, the coach said drinks are free tonight haha",
    "🏦 Phishing moderno": "Your bank account has been suspended. Verify your details at secure-login-bank.com to avoid closure.",
    "🇧🇷 Golpe em português": "Parabéns! Você ganhou um iPhone 15. Clique no link bit.ly/premio-agora e confirme seus dados hoje!",
}
