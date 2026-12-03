#!/usr/bin/env bash
# Roda TODOS os testes dos dois projetos (BotRadar e CloudCast).
# Uso:  ./tests/rodar.sh            -> tudo
#       ./tests/rodar.sh bots       -> só o BotRadar
#       ./tests/rodar.sh cloud      -> só o CloudCast
# Na 1ª vez cria o ambiente virtual (tests/.venv) e instala as dependências.
set -euo pipefail
cd "$(dirname "$0")/.."

# Python 3.10–3.13 (o 3.14 ainda não é suportado por todas as dependências)
PY=""
for v in 3.13 3.12 3.11 3.10; do
  if command -v "python$v" >/dev/null 2>&1; then PY="python$v"; break; fi
done
if [ -z "$PY" ]; then
  PY=python3
  echo "⚠️  Não achei Python 3.10–3.13; usando $($PY --version). Se falhar, instale o 3.12."
fi

if [ ! -d tests/.venv ]; then
  echo "▶ Criando ambiente virtual com $($PY --version)..."
  "$PY" -m venv tests/.venv
fi
# shellcheck disable=SC1091
source tests/.venv/bin/activate
echo "▶ Instalando dependências (só demora na 1ª vez)..."
pip install -q -r projeto1_bots/requirements.txt -r projeto2_cloud/requirements.txt pytest

alvo="${1:-tudo}"
status=0
# Um processo por projeto: os dois apps Streamlit colidem no cache se rodarem juntos.
if [ "$alvo" = "tudo" ] || [ "$alvo" = "bots" ]; then
  echo; echo "════════ 🤖 BotRadar ════════"
  python -m pytest tests/bots -q -p no:cacheprovider -W ignore || status=1
fi
if [ "$alvo" = "tudo" ] || [ "$alvo" = "cloud" ]; then
  echo; echo "════════ ☁️  CloudCast ════════"
  python -m pytest tests/cloud -q -p no:cacheprovider -W ignore || status=1
fi

echo
[ $status -eq 0 ] && echo "✅ Todos os testes passaram." || echo "❌ Há testes falhando (veja acima)."
exit $status
