"""
Preparação do dataset — Projeto 1: Detecção de Bots em Redes Sociais
=====================================================================
Fonte oficial: Bot Repository do Botometer (OSoMe / Indiana University)
  https://botometer.osome.iu.edu/bot-repository/datasets.html  ->  cresci-2017

O que este script faz:
  1. Lê o users.csv consolidado do Cresci (baixa de um espelho público se não existir);
  2. Mantém apenas os subconjuntos do Cresci-2017;
  3. Gera o rótulo binário (0 = humano, 1 = bot) e o tipo de conta;
  4. Salva um CSV enxuto em dados/contas_cresci2017.csv (o app usa este arquivo).

Uso:  python preparar_dados.py
Obs.: o CSV pronto já vem na pasta dados/, então só é preciso rodar se quiser refazer.
"""
from pathlib import Path
import urllib.request

import pandas as pd

AQUI = Path(__file__).parent
BRUTO = AQUI / "dados" / "users_cresci.csv"
SAIDA = AQUI / "dados" / "contas_cresci2017.csv"
ESPELHO = "https://raw.githubusercontent.com/dblop/bot_detector_project/HEAD/users_cresci.csv"

# Subconjuntos do Cresci-2017 e o "tipo" legível de cada um
TIPOS = {
    "genuine_accounts.csv": "Humano",
    "social_spambots_1.csv": "Social spambot",
    "social_spambots_2.csv": "Social spambot",
    "social_spambots_3.csv": "Social spambot",
    "traditional_spambots_1.csv": "Spambot tradicional",
    "traditional_spambots_2.csv": "Spambot tradicional",
    "traditional_spambots_3.csv": "Spambot tradicional",
    "traditional_spambots_4.csv": "Spambot tradicional",
    "fake_followers.csv": "Seguidor falso",
}

COLUNAS = [
    "screen_name", "description", "url", "location",
    "followers_count", "friends_count", "statuses_count", "favourites_count", "listed_count",
    "geo_enabled", "default_profile", "default_profile_image",
]


def main():
    if not BRUTO.exists():
        BRUTO.parent.mkdir(exist_ok=True)
        print(f"Baixando {ESPELHO} ...")
        urllib.request.urlretrieve(ESPELHO, BRUTO)

    df = pd.read_csv(BRUTO, low_memory=False)
    df = df[df["dataset"].isin(TIPOS)].copy()
    df["tipo"] = df["dataset"].map(TIPOS)
    df["bot"] = (df["tipo"] != "Humano").astype(int)

    # Nos CSVs do Twitter, flags booleanas vêm como 1.0 ou vazio -> vazio significa "não"
    for c in ["geo_enabled", "default_profile", "default_profile_image"]:
        df[c] = df[c].fillna(0).astype(int)

    df = df[COLUNAS + ["tipo", "bot"]].drop_duplicates(subset="screen_name")
    df.to_csv(SAIDA, index=False)
    print(f"OK: {len(df):,} contas salvas em {SAIDA}")
    print(df["tipo"].value_counts().to_string())


if __name__ == "__main__":
    main()
