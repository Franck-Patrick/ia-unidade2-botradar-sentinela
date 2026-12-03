# Projeto Avaliativo II Unidade — Inteligência Artificial (UNIT 2026.2)

**Grupo:** Carlos Audre Santos · Diego Barbosa de Oliveira Pereira · Franck Patrick Hora Vasconcelos · Rafael Menezes Gonçalves

| Pasta | Problema | Modelos | App |
|---|---|---|---|
| `projeto1_bots/` | **7 — Detecção de Bots em Redes Sociais** (IA Simples) | Random Forest, Gradient Boosting | 🤖 **BotRadar** |
| `projeto2_chatbot/` | **15 — Chatbot Inteligente** (IA Diversa → Híbrida) | Regras + TF-IDF/Naive Bayes + DistilBERT | 🛡️ **Sentinela** |

---

## ▶️ Como rodar (Windows)

Pré-requisito: **Python 3.10 a 3.13** instalado (marque "Add to PATH" no instalador).

1. Dê dois cliques em `projeto1_bots\iniciar.bat` → o navegador abre o BotRadar.
2. Dê dois cliques em `projeto2_chatbot\iniciar.bat` → na 1ª vez ele treina o DistilBERT (~10 min, precisa de internet), depois abre o Sentinela.

Mac/Linux: `./iniciar.sh` dentro de cada pasta.

Manual (qualquer sistema):
```bash
cd projeto1_bots            # ou projeto2_chatbot
python -m venv .venv
.venv\Scripts\activate      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python treinar_distilbert.py   # só no projeto 2, só uma vez
streamlit run app.py
```

> ⚠️ **Rodem tudo pelo menos 1 dia antes** em um notebook só (o que vai para o projetor).
> Depois do primeiro treino, os dois apps abrem **sem internet** em segundos.
> Para rodar os dois ao mesmo tempo: o segundo abre sozinho na porta 8502.

### Treinar o DistilBERT no Google Colab (alternativa, se o notebook for lento)
```python
!pip -q install transformers
# faça upload de chatbot_core.py, treinar_distilbert.py e da pasta dados/
!python treinar_distilbert.py
!zip -r modelo_distilbert.zip modelo_distilbert
```
Baixe o zip e descompacte dentro de `projeto2_chatbot/`. (Ative GPU em *Ambiente de execução → Alterar tipo*.)

---

## 🎬 Roteiro da demonstração ao vivo

**BotRadar** (≈ 3 min)
1. Aba **Os dados** → donut e gráfico de dispersão; troque o atributo para *Curtidas dadas*.
2. Aba **Os modelos** → placar, matrizes de confusão, importância dos atributos.
3. Aba **Detector** → clique 🙂 *Humano típico* (0%), 👻 *Seguidor falso* (100%), e por fim 🥸 *Bot disfarçado* (cai para ~3%) — *"basta o bot curtir posts para enganar o modelo"*.
4. Aba **Caça aos bots** → 🎲 sorteie, **a turma vota**, clique 👀 Revelar.

**Sentinela** (≈ 3 min)
1. Digite `oi` e depois `como você funciona?` → mostra que ele conversa.
2. Botões da barra lateral, nesta ordem: 🎁 Prêmio clássico → 🍕 Conversa normal → 🏆 Normal com cara de spam (as regras se enganam, o ML corrige) → 🇧🇷 Golpe em português (o ML não conhece português, as regras salvam).
3. Peça para alguém da turma ditar uma mensagem e cole no chat.
4. Aba **Placar das camadas** → o híbrido vence as camadas isoladas.

## Fontes dos dados
- Cresci-2017 — Bot Repository (Botometer/OSoMe, Indiana University): https://botometer.osome.iu.edu/bot-repository
- SMS Spam Collection — Almeida & Hidalgo (UCI / Kaggle): https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
