@echo off
REM Sentinela - instala dependencias, treina o DistilBERT (so na 1a vez, ~10 min) e abre o app
cd /d "%~dp0"
if not exist .venv (
  echo Criando ambiente virtual...
  python -m venv .venv
)
call .venv\Scripts\activate
pip install -q -r requirements.txt
if not exist modelo_distilbert\config.json (
  echo Treinando o DistilBERT pela primeira vez - pode levar uns 10 minutos...
  python treinar_distilbert.py
)
streamlit run app.py
