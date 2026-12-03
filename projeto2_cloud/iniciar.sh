#!/usr/bin/env bash
# CloudCast - instala as dependências (só na 1ª vez) e abre o app no navegador
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
streamlit run app.py
