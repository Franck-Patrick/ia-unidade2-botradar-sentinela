"""
Preparação do dataset — Projeto 2: Predição de Consumo de Recursos em Cloud
============================================================================
Fonte oficial: Google cluster-data (https://github.com/google/cluster-data),
trace clusterdata-2011-2 (29 dias de um cluster Borg com ~12,5 mil máquinas).

O trace bruto tem centenas de GB. Usamos a derivação pública de HiPro-IT
(github.com/HiPro-IT/CPU-and-Memory-resource-usage-from-Google-Cluster-Data):
as tarefas de cada job do Google foram somadas a cada 5 minutos, nos 10 primeiros
dias de maio/2011, gerando 1.600 "VMs" (job × dia), cada uma com 288 medições
(24 h) de CPU (%) e memória (%).

O que este script faz:
  1. Baixa o GCD_VMs.tar.gz (3 MB) se não existir;
  2. Junta os 1.600 arquivos .txt em um único CSV "longo":
     vm, job, dia, passo (0–287, 5 min cada), cpu, mem
  3. Salva em dados/gcd_vms.csv.gz (o app usa este arquivo; ele já vem pronto).

Uso:  python preparar_dados.py
"""
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
PACOTE = AQUI / "dados" / "GCD_VMs.tar.gz"
SAIDA = AQUI / "dados" / "gcd_vms.csv.gz"
URL = ("https://raw.githubusercontent.com/HiPro-IT/"
       "CPU-and-Memory-resource-usage-from-Google-Cluster-Data/master/GCD_VMs.tar.gz")


def main():
    PACOTE.parent.mkdir(exist_ok=True)
    if not PACOTE.exists():
        print(f"Baixando {URL} ...")
        urllib.request.urlretrieve(URL, PACOTE)

    partes = []
    with tarfile.open(PACOTE) as tar:
        for membro in tar.getmembers():
            if not membro.isfile():
                continue
            nome = Path(membro.name).name              # ex.: vm_5544436380_8
            _, job, dia = nome.split("_")              # job do Google + dia (1–10)
            valores = np.loadtxt(tar.extractfile(membro))
            partes.append(pd.DataFrame({
                "vm": nome, "job": job, "dia": int(dia), "passo": np.arange(len(valores)),
                "cpu": valores[:, 0].round(3), "mem": valores[:, 1].round(3)}))

    df = pd.concat(partes).sort_values(["vm", "passo"])
    df.to_csv(SAIDA, index=False, compression="gzip")
    print(f"OK: {df.vm.nunique()} VMs × {df.passo.nunique()} medições = {len(df):,} linhas -> {SAIDA}")


if __name__ == "__main__":
    main()
