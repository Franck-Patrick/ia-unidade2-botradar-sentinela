"""
Fine-tuning do DistilBERT — camada de Deep Learning do chatbot (Problema 15)
=============================================================================
Pega o DistilBERT pré-treinado (Hugging Face, 66 M de parâmetros, treinado em
inglês com a Wikipedia + livros) e ajusta a última parte para classificar SMS
em ham (0) ou spam (1). Isso é TRANSFER LEARNING: reaproveita o que o modelo já
sabe de linguagem e só ensina a tarefa nova.

Uso:
    python treinar_distilbert.py              # ~10 min em CPU, ~2 min em GPU (Colab)
    python treinar_distilbert.py --epocas 1   # versão mais rápida

Saída: pasta modelo_distilbert/ (pesos + tokenizer + métricas + previsões do teste).
Precisa de internet só na 1ª vez, para baixar o modelo base (~260 MB).
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import chatbot_core as core


def escolher_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")  # Mac com chip Apple
    return torch.device("cpu")


def tokenizar(tokenizer, textos, max_len):
    enc = tokenizer(list(textos), truncation=True, padding="max_length",
                    max_length=max_len, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo-base", default="distilbert-base-uncased")
    ap.add_argument("--epocas", type=int, default=2)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=64)  # 64 tokens cobrem ~95% das SMS
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--saida", default=str(core.PASTA_BERT))
    args = ap.parse_args()

    torch.manual_seed(core.SEMENTE)
    disp = escolher_dispositivo()
    print(f"Dispositivo: {disp}")

    # 1) mesmos dados e mesma divisão das outras camadas
    df = core.carregar_dados()
    X_tr, X_te, y_tr, y_te = core.dividir(df)
    print(f"Treino: {len(X_tr)} SMS | Teste: {len(X_te)} SMS")

    # 2) tokenizer + modelo pré-treinado com uma "cabeça" de classificação nova (2 classes)
    tokenizer = AutoTokenizer.from_pretrained(args.modelo_base)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        args.modelo_base, num_labels=2, id2label={0: "ham", 1: "spam"}, label2id={"ham": 0, "spam": 1})
    modelo.to(disp)

    ids_tr, mask_tr = tokenizar(tokenizer, X_tr, args.max_len)
    ids_te, mask_te = tokenizar(tokenizer, X_te, args.max_len)
    treino = DataLoader(TensorDataset(ids_tr, mask_tr, torch.tensor(y_tr.values)),
                        batch_size=args.lote, shuffle=True)
    teste = DataLoader(TensorDataset(ids_te, mask_te), batch_size=64)

    # 3) otimizador AdamW + taxa de aprendizado que decai linearmente até zero
    otim = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=0.01)
    passos = args.epocas * len(treino)
    agenda = torch.optim.lr_scheduler.LambdaLR(otim, lambda s: max(0.0, 1 - s / passos))

    # 4) laço de treino
    inicio, passo = time.time(), 0
    for ep in range(1, args.epocas + 1):
        modelo.train()
        perda_total = 0.0
        for ids, mask, y in treino:
            ids, mask, y = ids.to(disp), mask.to(disp), y.to(disp)
            saida = modelo(input_ids=ids, attention_mask=mask, labels=y)
            saida.loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            otim.step(); agenda.step(); otim.zero_grad()
            perda_total += saida.loss.item(); passo += 1
            if passo % 20 == 0 or passo == passos:
                dec = time.time() - inicio
                print(f"  época {ep}/{args.epocas} · passo {passo}/{passos} · perda {saida.loss.item():.4f}"
                      f" · faltam ~{dec / passo * (passos - passo) / 60:.1f} min", flush=True)
        print(f"Época {ep}: perda média {perda_total / len(treino):.4f}")

    # 5) avaliação no conjunto de teste
    modelo.eval()
    probs = []
    with torch.no_grad():
        for ids, mask in teste:
            logits = modelo(input_ids=ids.to(disp), attention_mask=mask.to(disp)).logits
            probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    probs = np.concatenate(probs)
    m = core.metricas(y_te.values, probs)
    print("\nResultado no teste:", {k: round(v, 4) for k, v in m.items() if k != "matriz"})
    print("Matriz de confusão:\n", m["matriz"])

    # 6) salvar tudo para o app
    modelo.save_pretrained(args.saida)
    tokenizer.save_pretrained(args.saida)
    pd.DataFrame({"indice": X_te.index, "prob_spam": probs}).to_csv(f"{args.saida}/predicoes_teste.csv", index=False)
    resumo = {k: float(v) for k, v in m.items() if k != "matriz"}
    resumo.update(epocas=args.epocas, minutos=round((time.time() - inicio) / 60, 1), modelo_base=args.modelo_base)
    with open(f"{args.saida}/metricas.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)
    print(f"\nModelo salvo em {args.saida}/  — agora rode: streamlit run app.py")


if __name__ == "__main__":
    main()
