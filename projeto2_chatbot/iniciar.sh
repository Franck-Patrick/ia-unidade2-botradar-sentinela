#!/usr/bin/env bash
# Sentinela - instala dependências, treina o DistilBERT (só na 1ª vez, ~10 min) e abre o app
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
[ -f modelo_distilbert/config.json ] || python treinar_distilbert.py
streamlit run app.py
