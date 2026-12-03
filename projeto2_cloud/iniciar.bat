@echo off
REM CloudCast - instala as dependencias (so na 1a vez) e abre o app no navegador
cd /d "%~dp0"
if not exist .venv (
  echo Criando ambiente virtual...
  python -m venv .venv
)
call .venv\Scripts\activate
pip install -q -r requirements.txt
streamlit run app.py
