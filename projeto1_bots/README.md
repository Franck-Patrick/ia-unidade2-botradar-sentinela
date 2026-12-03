# 🤖 BotRadar — Detecção de Bots em Redes Sociais (Problema 7)

| Arquivo | O que faz |
|---|---|
| `bots_core.py` | Toda a parte de ML: atributos, Random Forest, Gradient Boosting, métricas, explicação |
| `app.py` | Interface visual (Streamlit) com 4 abas |
| `preparar_dados.py` | Gera `dados/contas_cresci2017.csv` a partir do Cresci-2017 (já vem pronto) |
| `dados/contas_cresci2017.csv` | 14.368 contas: 3.474 humanas e 10.894 bots |

Rodar: `iniciar.bat` (Windows) ou `pip install -r requirements.txt && streamlit run app.py`.

**Atributos (15):** seguidores, seguindo, tweets, curtidas, listas, razão seguidores/seguindo, bio (tem/tamanho),
link, localização, geolocalização, perfil padrão, foto padrão, dígitos e tamanho do @.
Data de criação, idioma e fuso foram **excluídos** de propósito: variam por subconjunto de coleta e vazariam o rótulo.
