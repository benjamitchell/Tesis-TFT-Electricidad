#!/usr/bin/env python3
"""
importancia_pc_1h_vs_24h.py - Importancia de variables (Variable Selection Network) del TFT
de precios de P+C (LN) a 1 hora y a 24 horas, en las 8 barras, con el mismo metodo que la
Seccion de importancia de variables de S+C (Scripts Cluster/analisis_features_tft.py):
interpret_output(reduction="mean") sobre el conjunto de prueba, en porcentaje del total del
encoder y del decoder.

Hipotesis a contrastar: a 1 hora el decoder de P+C se apoya sobre todo en el componente
diario de Prophet (el momento del dia), mientras que a 24 horas gana peso el componente
semanal (que dia es), informacion que S+C no tiene.

Guarda cada modelo apenas termina (se puede interrumpir y retomar).

Salida: Scripts/resultado_importancia_pc_1h_24h.csv
Uso:
    python Scripts/importancia_pc_1h_vs_24h.py
"""
import gc
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Modulos.TFT_Model import cargar_modelo_entrenado

SALIDA = "Scripts/resultado_importancia_pc_1h_24h.csv"
EXP = "Multi-TFT_Precios"
TODAS = ["ATACAMA", "CARDONES", "CHARRUA", "CRUCERO", "P.AZUCAR", "P.MONTT", "QUILLOTA", "TARAPACA"]
# (horizonte, carpeta, barras)
TANDAS = [
    ("1h", "Multi-Modelos_TFT/h/LN/pred_prophet_clima", TODAS),
    ("24h", "Multi-Modelos_TFT/h/LN/pred_prophet_clima_h24", ["ATACAMA", "CHARRUA", "P.AZUCAR", "P.MONTT", "TARAPACA"]),
    ("24h", "Multi-Modelos_TFT/h/LN/pred_prophet_clima_h24_resto", ["CARDONES", "CRUCERO", "QUILLOTA"]),
]


def importancia(modelo, dataloader):
    with torch.inference_mode():
        raw = modelo.predict(dataloader, mode="raw", return_x=True)
    interp = modelo.interpret_output(raw.output, reduction="mean")
    filas = []
    for tipo, clave, nombres in (("encoder", "encoder_variables", "time_varying_reals_encoder"),
                                 ("decoder", "decoder_variables", "time_varying_reals_decoder")):
        v = interp[clave]
        v = v.mean(0) if v.dim() > 1 else v
        nombres = list(modelo.hparams.get(nombres, []))[:len(v)]
        total = v.sum().item()
        filas += [{"tipo": tipo, "variable": n, "importancia_pct": 100 * x / total} for n, x in zip(nombres, v.tolist())]
    return filas


def main():
    previo = pd.read_csv(SALIDA) if os.path.exists(SALIDA) else pd.DataFrame(columns=["horizonte", "Barra"])
    hechos = set(zip(previo["horizonte"], previo["Barra"]))
    for horizonte, carpeta, barras in TANDAS:
        pendientes = [b for b in barras if (horizonte, b) not in hechos]
        if not pendientes:
            continue
        with open(os.path.join(carpeta, "dataloaders_precios.pkl"), "rb") as f:
            dls = pickle.load(f)
        for barra in pendientes:
            modelo, _ = cargar_modelo_entrenado(barra, EXP, carpeta, verbose=False)
            filas = [{"horizonte": horizonte, "Barra": barra, **r} for r in importancia(modelo, dls[barra]["test"])]
            previo = pd.concat([previo, pd.DataFrame(filas)], ignore_index=True)
            previo.to_csv(SALIDA, index=False)
            print(f"[{horizonte}] {barra} listo", flush=True)
            del modelo
            gc.collect()
        del dls
        gc.collect()

    df = previo
    dec = df[df.tipo == "decoder"].pivot_table(index=["Barra"], columns=["horizonte", "variable"], values="importancia_pct")
    pd.set_option("display.width", 220)
    print("\n=== Decoder de P+C (TFT de precios), % del total ===")
    print(dec.round(1).to_string())
    print("\nPromedio 8 barras:")
    print(df[df.tipo == "decoder"].groupby(["horizonte", "variable"])["importancia_pct"].mean().unstack(0).round(1).to_string())


if __name__ == "__main__":
    main()
