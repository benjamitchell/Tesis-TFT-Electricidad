#!/usr/bin/env python3
"""
inferencia_crudas_todos.py - Predicciones a una hora con entradas crudas en validacion y prueba para
los modelos que inferencia_entradas_crudas.py no cubre: S+C con DyT, P+C (TFT de precios y de
residuos) con LN y DyT, las cinco semillas de S+C y la ablacion solo con precios. Mismos checkpoints,
sin reentrenar.

En val/test se reemplaza y_real por la serie cruda normalizada con el mismo scaler. En P+C el residuo
se recalcula como serie cruda menos yhat de Prophet, que no cambia. Train queda igual.

Cada modelo se guarda en su propio archivo, de modo que si se interrumpe retoma donde quedo.

Uso:
    python Scripts/inferencia_crudas_todos.py --validar   # compara contra predicciones ya guardadas
    python Scripts/inferencia_crudas_todos.py             # todos los modelos pendientes
"""
import os
import sys
import gc
import pickle
import time
import warnings

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TimeSeriesDataSet

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Modulos.TFT_Model import cargar_modelo_entrenado
from Modulos.Evaluacion_TFT import inferir_raw_modelo

BARRAS = ["ATACAMA", "CARDONES", "CHARRUA", "CRUCERO", "P.AZUCAR", "P.MONTT", "QUILLOTA", "TARAPACA"]
PILOTO = ["ATACAMA", "CHARRUA", "P.MONTT"]
ABLACION = ["ATACAMA", "CRUCERO", "P.MONTT", "TARAPACA"]
BASE = "Multi-Modelos_TFT/h"
SALIDA = f"{BASE}/entradas_crudas_1h"
CLIMA = ["temperatura", "humedad", "velocidad_viento", "precipitacion", "nubosidad"]
KNOWN = {"SC": ["es_horario_verano", "elevacion_solar", "cos_elevacion"],
         "PC": ["trend", "yearly", "weekly", "daily", "is_holiday"], "SOLO": []}
ENC = 168


def trabajos():
    """(nombre, carpeta de datos, carpeta de modelos, experimento, rama, target, dyt, barra)"""
    t = []
    for arq in ("LN", "DyT"):
        pre = "Multi-TFT_" if arq == "LN" else ""
        pc, sc = f"{BASE}/{arq}/pred_prophet_clima", f"{BASE}/{arq}/pred_sol_clima"
        for b in BARRAS:
            t.append((f"PCprecios_{arq}_{b}", pc, pc, pre + "Precios", "PC", "y_real", arq == "DyT", b))
            t.append((f"PCresiduos_{arq}_{b}", pc, pc, pre + "Residuos", "PC", "residuo", arq == "DyT", b))
            t.append((f"SC_{arq}_{b}", sc, sc, pre + "Precios", "SC", "y_real", arq == "DyT", b))
        for s in range(1, 6):
            for b in PILOTO:
                t.append((f"SCseed{s}_{arq}_{b}", sc, f"{BASE}/{arq}/pred_sol_clima_seeds/seed{s}",
                          pre + "Precios", "SC", "y_real", arq == "DyT", b))
    abl = f"{BASE}/LN/pred_precios_ablacion"
    for b in ABLACION:
        t.append((f"SOLO_LN_{b}", abl, abl, "Multi-TFT_Precios", "SOLO", "y_real", False, b))
    # primero lo que decide P+C contra S+C, despues semillas y ablacion
    return sorted(t, key=lambda x: (x[0].startswith("SCseed"), x[0].startswith("SOLO")))


_cache = {}


def datos(carpeta):
    if _cache.get("carpeta") != carpeta:
        _cache.clear()
        gc.collect()
        with open(f"{carpeta}/datasets_norm.pkl", "rb") as f:
            d = pickle.load(f)
        with open(f"{carpeta}/scalers.pkl", "rb") as f:
            s = pickle.load(f)
        _cache.update(carpeta=carpeta, d=d, s=s)
    return _cache["d"], _cache["s"]


def serie_cruda(barra):
    c = pd.read_csv("Datos/h/2020-2026.csv", sep=";")
    c = c[c["Barra"] == barra]
    return c.groupby(pd.to_datetime(c["Fecha"]))["Valor"].mean()


def inferir(tr, crudas=True):
    nombre, c_datos, c_modelos, exp, rama, target, dyt, barra = tr
    d, scl = datos(c_datos)
    train = d[barra]["train"].copy()
    partes = [d[barra][c].copy() for c in ("val", "test")]
    esc = scl[barra]["scalers_target"]
    if crudas:
        serie = serie_cruda(barra)
        for df in partes:
            raw = serie.reindex(pd.to_datetime(df["ds"])).values
            assert not np.isnan(raw).any(), nombre
            if target == "residuo":
                y = esc["y_real"].inverse_transform(df[["y_real"]].values).ravel()
                r = esc["residuo"].inverse_transform(df[["residuo"]].values).ravel()
                df["residuo"] = esc["residuo"].transform((raw - (y - r)).reshape(-1, 1)).ravel()
            df["y_real"] = esc["y_real"].transform(raw.reshape(-1, 1)).ravel()
    base = TimeSeriesDataSet(
        train, time_idx="time_idx", target=target, group_ids=["serie_id"],
        min_encoder_length=ENC // 2, max_encoder_length=ENC, min_prediction_length=1, max_prediction_length=1,
        static_categoricals=["serie_id"], time_varying_known_reals=KNOWN[rama],
        time_varying_unknown_reals=[target] + ([] if rama == "SOLO" else CLIMA),
        target_normalizer=None, add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True)
    todo = pd.concat([train.tail(ENC)] + partes, ignore_index=True)
    dl = TimeSeriesDataSet.from_dataset(base, todo, stop_randomization=True).to_dataloader(
        train=False, batch_size=512, shuffle=False, num_workers=0)
    modelo, _ = cargar_modelo_entrenado(barra, exp, c_modelos, dyt=dyt, verbose=False)
    assert modelo is not None, nombre
    raw = inferir_raw_modelo(modelo, dl)
    p = raw.output.prediction
    p = (p[:, :, 3] if p.shape[-1] == 7 else p[:, :, 0])[:, 0].cpu().numpy()
    yhat = esc[target].inverse_transform(p.reshape(-1, 1)).ravel()
    s = pd.Series(yhat, index=np.asarray(raw.index["time_idx"]))
    fechas = todo.set_index("time_idx")["ds"]
    val0 = partes[0]["time_idx"].iloc[0]
    s = s[s.index >= val0]
    # la ultima hora aparece varias veces, con encoders mas cortos; se queda la ultima, igual que
    # extraer_todas_predicciones_modelo
    s = s[~s.index.duplicated(keep="last")]
    assert len(s) == sum(map(len, partes)), (nombre, len(s))
    return pd.Series(s.values, index=pd.to_datetime(fechas.reindex(s.index).values))


def guardar(nombre, s):
    tmp = f"{SALIDA}/{nombre}.tmp.npz"
    np.savez_compressed(tmp, fechas=s.index.values, pred=s.values)
    os.replace(tmp, f"{SALIDA}/{nombre}.npz")


def validar():
    """1) S+C-LN crudas contra preds_entradas_crudas.pkl. 2) P+C con entradas recortadas contra lo guardado."""
    t = {x[0]: x for x in trabajos()}
    ref = pickle.load(open(f"{BASE}/LN/pred_sol_clima/Resultados/preds_entradas_crudas.pkl", "rb"))
    t0 = time.time()
    s = inferir(t["SC_LN_ATACAMA"])
    r = pd.concat([pd.Series(p, index=f) for f, p in (ref["ATACAMA"]["val"], ref["ATACAMA"]["test"])])
    print(f"S+C-LN crudas: n={len(s.index.intersection(r.index))}, dif. max {np.abs(s - r[s.index]).max():.2e}, {time.time() - t0:.0f} s", flush=True)
    for arq, nom in (("LN", "PCresiduos_LN_CRUCERO"), ("DyT", "PCprecios_DyT_CRUCERO")):
        t0 = time.time()
        s = inferir(t[nom], crudas=False)
        x = pickle.load(open(f"{BASE}/{arq}/pred_prophet_clima/Resultados/estrategias_prophet_{arq}_raw.pkl", "rb"))["CRUCERO"]
        k = "TFT_Residuos_Solo" if "residuos" in nom else "TFT_Precios_Solo"
        r = pd.concat([pd.Series(np.asarray(x[k][f"prediccion_{c}"]), index=pd.to_datetime(x["_datos_split"][f"fechas_{c}"])) for c in ("val", "test")])
        i = s.index.intersection(r.index)
        print(f"{nom} recortadas: n={len(i)}, dif. max {np.abs(s[i] - r[i]).max():.2e}, {time.time() - t0:.0f} s", flush=True)


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    if "--validar" in sys.argv:
        return validar()
    os.makedirs(SALIDA, exist_ok=True)
    lista = trabajos()
    pend = [x for x in lista if not os.path.exists(f"{SALIDA}/{x[0]}.npz")]
    print(f"{len(lista)} modelos, {len(pend)} pendientes", flush=True)
    errores = 0
    for k, tr in enumerate(pend, 1):
        t0 = time.time()
        try:
            guardar(tr[0], inferir(tr))
            print(f"[{k}/{len(pend)}] {tr[0]} {time.time() - t0:.0f} s", flush=True)
        except Exception as e:
            errores += 1
            print(f"[{k}/{len(pend)}] {tr[0]} ERROR {type(e).__name__}: {e}", flush=True)
        gc.collect()
    print(f"Fin, {errores} errores", flush=True)
    sys.exit(errores > 0)


if __name__ == "__main__":
    main()
