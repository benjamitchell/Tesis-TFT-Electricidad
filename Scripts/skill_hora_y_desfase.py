#!/usr/bin/env python3
"""
skill_hora_y_desfase.py - Analisis complementarios de S+C-LN a h=1, sin reentrenar:

1. Skill frente a la persistencia (y(t-1)) por tramo horario, en prueba.
2. Control del criterio de desfase de fase (errores_extremos_h1.py) aplicado a y(t-1), en validacion.
3. Fraccion de horas de validacion y prueba cuyas entradas quedan sobre el umbral de recorte (3 sigma).

Todo contra la serie cruda. "recortadas" son las predicciones del modelo principal y "crudas" las de los
mismos checkpoints con entradas crudas (inferencia_entradas_crudas.py). El modelo lineal esta en
modelo_lineal_comparacion.py.

Genera Scripts/resultado_skill_por_hora.csv y Scripts/resultado_desfase_persistencia.csv
Uso:
    python Scripts/skill_hora_y_desfase.py
"""
import os
import sys
import pickle
import warnings

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from Modulos.Evaluacion_TFT import VENTANA_PRECIO_FALLA
from cp_metricas_completas import RUTA_EVAL, BARRAS, marco
from errores_extremos_h1 import clasificar, UMBRAL
from inferencia_entradas_crudas import RUTA_BARRA, ORIGEN_BARRA

TRAMOS = {"7-8": [7, 8], "19-21": [19, 20, 21], "10-16": list(range(10, 17)),
          "resto": [h for h in range(24) if h not in (7, 8, 19, 20, 21) and not 10 <= h <= 16]}


def main():
    with open(RUTA_EVAL, "rb") as f:
        datos, _ = pickle.load(f)
    with open(RUTA_BARRA, "rb") as f:
        crudas = pickle.load(f)
    with open(os.path.join(ORIGEN_BARRA, "datasets_norm.pkl"), "rb") as f:
        dsn = pickle.load(f)
    crudo = pd.read_csv("Datos/h/2020-2026.csv", sep=";")
    crudo["Fecha"] = pd.to_datetime(crudo["Fecha"])
    ini, fin = VENTANA_PRECIO_FALLA

    skill, control = [], []
    for barra in BARRAS:
        s = crudo.loc[crudo["Barra"] == barra].groupby("Fecha")["Valor"].mean().asfreq("h")
        fechas = {k: pd.DatetimeIndex(pd.to_datetime(dsn[barra][k]["ds"])) for k in ("train", "val", "test")}
        mt = marco(datos, barra, "test", s)
        f = pd.DatetimeIndex(mt["fecha"])
        E = pd.DataFrame({"recortadas": mt["y_pred"].values,
                          "crudas": pd.Series(crudas[barra]["test"][1], index=crudas[barra]["test"][0]).reindex(f).values,
                          "persistencia": s.shift(1).reindex(f).values}, index=f).sub(s.reindex(f).values, axis=0).abs()
        assert not E.isna().any().any(), barra
        for c in ("recortadas", "crudas"):
            fs = {"Barra": barra, "Entradas": c, "total": 1 - E[c].mean() / E["persistencia"].mean()}
            for t, hs in TRAMOS.items():
                m = E.index.hour.isin(hs)
                fs[t] = 1 - E.loc[m, c].mean() / E.loc[m, "persistencia"].mean()
                fs[f"MAE_{t}"] = E.loc[m, c].mean()
            skill.append(fs)

        sv = s.copy()
        sv.loc[(sv.index >= ini) & (sv.index <= fin)] = np.nan
        fv = pd.DatetimeIndex(crudas[barra]["val"][0])
        yv, lv = sv.reindex(fv).values, sv.shift(1).reindex(fv).values
        ok = ~np.isnan(yv) & ~np.isnan(lv)
        base = s.reindex(fechas["train"])
        lim = base.mean() + 3 * base.std()
        control.append({"Barra": barra,
                        "desfase_persistencia": int((clasificar(fv[ok], lv[ok], yv[ok])[0]["reduccion"] > UMBRAL).sum()),
                        **{f"recorte_{c}_%": 100 * (s.reindex(fechas[c]) >= lim).mean() for c in ("val", "test")}})

    S, C = pd.DataFrame(skill), pd.DataFrame(control)
    S.to_csv("Scripts/resultado_skill_por_hora.csv", index=False)
    C.to_csv("Scripts/resultado_desfase_persistencia.csv", index=False)
    print(S.groupby("Entradas").mean(numeric_only=True).round(3).T.to_string())
    print(C.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
