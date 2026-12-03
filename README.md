# Projeto Avaliativo II Unidade — Inteligência Artificial (UNIT 2026.2)

**Grupo:** Carlos Audre Santos · Diego Barbosa de Oliveira Pereira · Franck Patrick Hora Vasconcelos · Rafael Menezes Gonçalves

| Pasta | Problema | Modelos | App |
|---|---|---|---|
| `projeto1_bots/` | **7 — Detecção de Bots em Redes Sociais** (IA Simples) | Random Forest, Gradient Boosting | 🤖 **BotRadar** |
| `projeto2_cloud/` | **5 — Predição de Consumo de Recursos em Cloud** (IA Diversa → Híbrida) | Regressão Linear, Random Forest e Híbrido (RL + RF) + autoscaler | ☁️ **CloudCast** |

---

## ▶️ Como rodar (Windows)

Pré-requisito: **Python 3.10 a 3.13** instalado (marque "Add to PATH" no instalador).

1. Dê dois cliques em `projeto1_bots\iniciar.bat` → o navegador abre o BotRadar.
2. Dê dois cliques em `projeto2_cloud\iniciar.bat` → o navegador abre o CloudCast.

## ▶️ Como rodar (Mac / Linux)

Pré-requisito: **Python 3.10 a 3.13** (`python3 --version`).

```bash
./projeto1_bots/iniciar.sh     # abre o BotRadar no navegador
./projeto2_cloud/iniciar.sh    # abre o CloudCast no navegador
```
Na 1ª vez o script cria o ambiente (`.venv`) e instala as dependências; nas seguintes abre em segundos.
Se der "permission denied": `chmod +x projeto1_bots/iniciar.sh projeto2_cloud/iniciar.sh`.

Manual (qualquer sistema):
```bash
cd projeto1_bots            # ou projeto2_cloud
python -m venv .venv
.venv\Scripts\activate      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

> ⚠️ **Rodem tudo pelo menos 1 dia antes** em um notebook só (o que vai para o projetor).
> Depois de instalados, os dois apps rodam **sem internet**.
> Para rodar os dois ao mesmo tempo: o segundo abre sozinho na porta 8502.

---

## 🧪 Testes automatizados

```bash
./tests/rodar.sh          # tudo (≈ 3 min na 1ª vez, já com instalação)
./tests/rodar.sh bots     # só o BotRadar
./tests/rodar.sh cloud    # só o CloudCast
```
Cria o ambiente sozinho (`tests/.venv`), testa o núcleo de ML (métricas, divisão treino/teste, ausência de vazamento,
perfis do roteiro, autoscaler) e abre cada app em modo headless clicando em todos os botões e controles.

## 🎬 Roteiro da demonstração ao vivo

**BotRadar** (≈ 3 min)
1. Aba **Os dados** → donut e gráfico de dispersão; troque o atributo para *Curtidas dadas*.
2. Aba **Os modelos** → placar, matrizes de confusão, importância dos atributos.
3. Aba **Detector** → clique 🙂 *Humano típico* (0%), 👻 *Seguidor falso* (100%), e por fim 🥸 *Bot disfarçado* (cai para ~2%) — *"basta o bot curtir posts para enganar o modelo"*.
4. Aba **Caça aos bots** → 🎲 sorteie, **a turma vota**, clique 👀 Revelar.

**CloudCast** (≈ 3 min)
1. Aba **Os dados** → curva da CPU ao longo do dia e autocorrelação (“o passado prevê o futuro”).
2. Aba **Os modelos** → placar (Ingênuo × RL × RF × Híbrido); clique em *Comparar todos os horizontes*.
3. Aba **Previsão ao vivo** → arraste o *Momento do dia* e leia “agora / previsto / aconteceu”; 🎲 sorteie outra VM.
4. Aba **Autoscaler** → reativa × preditiva: com margem de 20% a sobrecarga cai ~40–50% (ex.: 1,5% → 0,75% em 5 min) com a mesma capacidade; mexa na margem.

## Fontes dos dados
- Cresci-2017 — Bot Repository (Botometer/OSoMe, Indiana University): https://botometer.osome.iu.edu/bot-repository
- Google cluster-data 2011: https://github.com/google/cluster-data — agregação por job a cada 5 min: https://github.com/HiPro-IT/CPU-and-Memory-resource-usage-from-Google-Cluster-Data
