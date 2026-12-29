#!/usr/bin/env python3
"""
modelo_lineal_comparacion.py - Modelo lineal (ARX, una regresion por hora del dia) frente a S+C-LN, a 1 y
24 horas, en prueba y contra la serie cruda, sin reentrenar el TFT. Sirve para ver que conclusiones
dependen de la arquitectura.

Ambos modelos usan la misma informacion: costo marginal y clima hasta la emision (t-h) y posicion solar de
la hora objetivo. Rezagos del costo marginal: h, h+1, h+2, 24 y 168. Dos estimaciones:
  LASSO: error cuadratico, penalizacion elegida por MAE en validacion (en el espiritu del LEAR).
  LAD:   error absoluto, la perdida del TFT (minimos cuadrados reponderados iterativamente).
"sin sol" quita la elevacion solar y su coseno. A 24 horas hay un modelo por paso del horizonte.

Genera Scripts/resultado_modelo_lineal_{h1,h24,tests,cp}.csv
Uso:
    python Scripts/modelo_lineal_comparacion.py
"""
import os
import sys
import pickle
import warnings

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from Modulos.Evaluacion_TFT import VENTANA_PRECIO_FALLA
from cache_h24 import cargar_preds_sc
from cp_metricas_completas import RUTA_EVAL, BARRAS, marco, winkler, evaluar_metodo
from dm_sensibilidad_rezagos import evaluar, holm
from inferencia_entradas_crudas import RUTA_BARRA, ORIGEN_BARRA
from piloto_lw_escala_robusta import lw_acp

SOL = ["es_horario_verano", "elevacion_solar", "cos_elevacion"]
CLIMA = ["temperatura", "humedad", "velocidad_viento", "precipitacion", "nubosidad"]
LAMBDAS = [0.01, 0.03, 0.1, 0.3, 1, 3]
TRAMOS = {"7-8": [7, 8], "10-16": list(range(10, 17)), "19-21": [19, 20, 21]}
ALPHA, CUANTIL, PISO = 0.10, 0.9, 15  # LW-ACP robusto al 90%, elegidos en validacion para S+C-LN


def con_intercepto(X):
    return np.c_[np.ones(len(X)), X]


def ajustar_lad(X, y, iteraciones=40):
    X = con_intercepto(X)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iteraciones):
        Xw = X.T / np.maximum(np.abs(y - X @ b), 1e-2)
        b = np.linalg.solve(Xw @ X + 1e-8 * np.eye(X.shape[1]), Xw @ y)
    return b


def lineal(partes, s, h, con_sol=True):
    """Predicciones de LASSO y LAD con anticipacion h, en validacion y prueba."""
    ini, fin = VENTANA_PRECIO_FALLA
    X = pd.concat(partes.values())[SOL + CLIMA]
    X = X[~X.index.duplicated()].asfreq("h")
    A = X[SOL if con_sol else SOL[:1]].copy()
    for c in CLIMA:
        A[c] = X[c].shift(h)
    for l in sorted({h, h + 1, h + 2, 24, 168}):
        A[f"l{l}"] = s.shift(l).reindex(A.index)
    cols = list(A.columns)
    A["y"] = s.reindex(A.index)
    A = A.dropna()
    tr, va = (A[A.index.isin(partes[k].index)] for k in ("train", "val"))
    va = va[~((va.index >= ini) & (va.index <= fin))]
    resto = A[~A.index.isin(tr.index)]
    pred = {"LASSO": [], "LAD": []}
    for i in range(24):
        a, b, c = (d[d.index.hour == i] for d in (tr, va, resto))
        z = StandardScaler().fit(a[cols])
        Xa, Xb, Xc = (z.transform(d[cols]) for d in (a, b, c))
        ms = [Lasso(lam, max_iter=5000).fit(Xa, a["y"]) for lam in LAMBDAS]
        m = min(ms, key=lambda m: np.abs(np.maximum(m.predict(Xb), 0) - b["y"]).mean())
        pred["LASSO"].append(pd.Series(np.maximum(m.predict(Xc), 0), index=c.index))
        pred["LAD"].append(pd.Series(np.maximum(con_intercepto(Xc) @ ajustar_lad(Xa, a["y"].values), 0), index=c.index))
    return {k: pd.concat(v).sort_index() for k, v in pred.items()}


def serie(fechas, y):
    q = pd.Series(np.asarray(y), index=pd.DatetimeIndex(fechas))
    return q[~q.index.duplicated()]


def por_barra(barra, ds, s, mv, mt, crudas, p24):
    partes = {k: ds[k].set_index(pd.to_datetime(ds[k]["ds"])) for k in ("train", "val", "test")}
    f = pd.DatetimeIndex(mt["fecha"])
    y = s.reindex(f)
    P = lineal(partes, s, 1)
    P.update({f"{k} sin sol": v for k, v in lineal(partes, s, 1, con_sol=False).items()})
    P["Persistencia"] = s.shift(1)
    P["TFT"] = pd.concat([serie(m["fecha"], m["y_pred"]) for m in (mv, mt)])
    P["TFT crudas"] = pd.concat([serie(*crudas[k][:2]) for k in ("val", "test")])
    P["TFT crudas"] = P["TFT crudas"][~P["TFT crudas"].index.duplicated()]
    E1 = pd.DataFrame({k: (v.reindex(f) - y).abs() for k, v in P.items()})
    assert not E1.isna().any().any(), barra

    cp = []
    for k in ("LASSO", "LAD", "TFT", "TFT crudas"):
        v, t = mv.copy(), mt.copy()
        v["y_pred"], t["y_pred"] = P[k].reindex(v["fecha"]).values, P[k].reindex(t["fecha"]).values
        v = v.dropna().reset_index(drop=True)
        for metodo in ("ACI", "LW-ACP", "LW-ACP robusto"):
            r = (lw_acp(v, t, ALPHA, PISO, cuantil=CUANTIL) if metodo == "LW-ACP robusto"
                 else evaluar_metodo(metodo, v, t, ALPHA))
            lo, up = r["lower"], r["upper"]
            cp.append({"Barra": barra, "Modelo": k, "Metodo": metodo,
                       "Cobertura": np.mean((r["y_test"] >= lo) & (r["y_test"] <= up)),
                       "Ancho": np.mean(up - lo), "Winkler": winkler(r["y_test"], lo, up, ALPHA)})

    E24 = []
    for h in range(1, 25):
        q = serie(p24[h]["test"]["fechas"], p24[h]["test"]["y_pred"])
        Q = {**lineal(partes, s, h), "Persistencia 24 h": s.shift(24), "TFT": q}
        e = pd.DataFrame({k: (v.reindex(q.index) - s.reindex(q.index)).abs() for k, v in Q.items()}).dropna()
        E24.append(e.assign(paso=h, emision=e.index - pd.Timedelta(hours=h)))
    return barra, E1, cp, pd.concat(E24)


def comparar(errores, a, b):
    """DM horario y diario de a contra b en cada barra; cuenta diferencias significativas tras Holm."""
    r = [evaluar(e[a].values, e[b].values, e.index) for e in errores]
    fila = {"A": a, "B": b, "A_menor_error": sum(e[a].mean() < e[b].mean() for e in errores)}
    for v, d, p in (("horario", "DM_24", "p_24"), ("diario", "DM_diario", "p_diario")):
        sig = np.array(holm(np.array([x[p] for x in r])))
        dm = np.array([x[d] for x in r])
        fila[f"gana_{v}"], fila[f"pierde_{v}"] = int((sig & (dm < 0)).sum()), int((sig & (dm > 0)).sum())
    return fila


def main():
    with open(RUTA_EVAL, "rb") as f:
        datos, _ = pickle.load(f)
    with open(RUTA_BARRA, "rb") as f:
        crudas = pickle.load(f)
    with open(os.path.join(ORIGEN_BARRA, "datasets_norm.pkl"), "rb") as f:
        ds = pickle.load(f)
    p24 = cargar_preds_sc("LN")
    crudo = pd.read_csv("Datos/h/2020-2026.csv", sep=";")
    crudo["Fecha"] = pd.to_datetime(crudo["Fecha"])
    tareas = []
    for b in BARRAS:
        s = crudo.loc[crudo["Barra"] == b].groupby("Fecha")["Valor"].mean().asfreq("h")
        tareas.append(delayed(por_barra)(b, ds[b], s, marco(datos, b, "val", s), marco(datos, b, "test", s),
                                         crudas[b], p24[b]))
    res = Parallel(2)(tareas)

    h1 = [{"Barra": b, "Metrica": m, "Tramo": t, **v} for b, E, _, _ in res for t, hs in {"total": range(24), **TRAMOS}.items()
          for m, v in (("MAE", E[E.index.hour.isin(list(hs))].mean()),
                       ("RMSE", np.sqrt((E[E.index.hour.isin(list(hs))] ** 2).mean())))]
    h1 = pd.DataFrame(h1)
    cols = ["LASSO", "LAD", "Persistencia 24 h", "TFT"]
    h24 = pd.concat([d.groupby("paso")[cols].agg(["mean", lambda x: np.sqrt((x ** 2).mean())]).pipe(
        lambda t: t.set_axis([f"{'MAE' if j == 'mean' else 'RMSE'}_{c}" for c, j in t.columns], axis=1)
    ).reset_index().assign(Barra=b) for b, _, _, d in res])
    e1 = [E for _, E, _, _ in res]
    e24 = [d.groupby("emision")[cols].mean() for *_, d in res]
    tests = []
    for caso, errores, pares in (
            ("h1 MAE", e1, [(a, b) for a in ("TFT", "TFT crudas") for b in ("LASSO", "LAD")]
             + [("LASSO", "LASSO sin sol"), ("LAD", "LAD sin sol"), ("LAD", "Persistencia")]),
            ("h1 cuadratico", [e ** 2 for e in e1], [(a, b) for a in ("TFT", "TFT crudas") for b in ("LASSO", "LAD")]),
            *[(f"h1 MAE {t}", [e[e.index.hour.isin(hs)] for e in e1], [("TFT", "LAD"), ("TFT crudas", "LAD")])
              for t, hs in TRAMOS.items()],
            ("h24 MAE", e24, [("TFT", "LASSO"), ("TFT", "LAD"), ("LAD", "Persistencia 24 h")])):
        tests += [{"Caso": caso, **comparar(errores, a, b)} for a, b in pares]
    cp = pd.DataFrame([x for _, _, c, _ in res for x in c])
    for nombre, d in (("h1", h1), ("h24", h24), ("tests", pd.DataFrame(tests)), ("cp", cp)):
        d.to_csv(f"Scripts/resultado_modelo_lineal_{nombre}.csv", index=False)

    pd.set_option("display.width", 220)
    print(h1[h1.Tramo == "total"].drop(columns="Tramo").round(2).to_string(index=False))
    print(h1.groupby(["Metrica", "Tramo"]).mean(numeric_only=True).round(3).to_string())
    print(h24.groupby("Barra").mean(numeric_only=True).drop(columns="paso").round(2).to_string())
    print(h24.groupby("Barra").mean(numeric_only=True).mean().round(3).to_string())
    print(h24[h24.paso.isin([1, 6, 12, 24])].groupby("paso").mean(numeric_only=True).round(2).to_string())
    print(pd.DataFrame(tests).to_string(index=False))
    print(cp.groupby(["Modelo", "Metodo"]).mean(numeric_only=True).round(3).to_string())
    w = cp.pivot_table(index="Barra", columns=["Modelo", "Metodo"], values="Winkler")
    for k in ("LASSO", "LAD", "TFT"):
        print(k, "robusto mejor que ACI en", int((w[k]["LW-ACP robusto"] < w[k]["ACI"]).sum()), "de 8 barras")


if __name__ == "__main__":
    main()
