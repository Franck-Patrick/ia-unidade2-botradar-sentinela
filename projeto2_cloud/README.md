# ☁️ CloudCast — Predição de Consumo de Recursos em Cloud (Problema 5)

| Arquivo | O que faz |
|---|---|
| `cloud_core.py` | Toda a parte de ML: janelas deslizantes, Regressão Linear, Random Forest, híbrido, métricas e autoscaler |
| `app.py` | Interface visual (Streamlit) com 4 abas |
| `preparar_dados.py` | Gera `dados/gcd_vms.csv.gz` a partir do Google cluster-data (já vem pronto) |
| `dados/gcd_vms.csv.gz` | 1.600 VMs × 288 medições (5 min, 24 h) de CPU e memória — 460.800 linhas |

Rodar: `iniciar.bat` (Windows) ou `pip install -r requirements.txt && streamlit run app.py`.
Na 1ª vez cada horizonte treina em ~15 s e fica em cache.

**Tarefa:** com a última hora de uso de uma VM, prever CPU e memória daqui a 5, 15, 30 ou 60 min.

**Atributos (15):** uso agora e há 5/10/15/30/60 min, médias de 30 min e 1 h, variação, mínimo e máximo da
última hora, o outro recurso (CPU↔memória) e a hora do dia (seno/cosseno).

**Divisão:** por *job* (75% treino / 25% teste) — o mesmo job, em dias diferentes, nunca está nos dois lados.

**Modelos:** Ingênuo (repete o valor atual, régua mínima) · Regressão Linear · Random Forest ·
**Híbrido** = média da RL com a RF. Por cima, um **autoscaler** por regras usa a previsão para decidir a capacidade.

**Fonte:** Google cluster-data 2011 (github.com/google/cluster-data), na agregação por job a cada 5 min publicada por
HiPro-IT (github.com/HiPro-IT/CPU-and-Memory-resource-usage-from-Google-Cluster-Data).
