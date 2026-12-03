# 🛡️ Sentinela — Chatbot Inteligente Híbrido (Problema 15)

| Arquivo | O que faz |
|---|---|
| `chatbot_core.py` | Regras, TF-IDF + Naive Bayes, carga do DistilBERT, fusão híbrida e roteador de conversa |
| `treinar_distilbert.py` | Fine-tuning do `distilbert-base-uncased` (PyTorch puro) → pasta `modelo_distilbert/` |
| `app.py` | Interface visual (Streamlit): chat + raio-X das camadas + placar + dados |
| `dados/sms_spam_collection.tsv` | 5.572 SMS (5.169 únicas após remover duplicatas) |

Rodar: `iniciar.bat` (Windows) ou:
```bash
pip install -r requirements.txt
python treinar_distilbert.py      # 1x; ~10 min CPU, ~2 min GPU. Use --epocas 1 para ir mais rápido
streamlit run app.py
```
Sem o DistilBERT treinado o app funciona com Regras + Naive Bayes e avisa na barra lateral.

**Fusão:** 20% Regras + 30% Naive Bayes + 50% DistilBERT, com *regra de segurança*: se as regras
somam ≥ 0,9 de evidência, o veredito é no mínimo 60% (cobre golpes que os modelos não conhecem, ex.: em português).
