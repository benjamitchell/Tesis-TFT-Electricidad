#!/usr/bin/env python3
"""
comparar_crudas_vs_recortadas.py - Repite los resultados centrales a una hora con las predicciones de
entradas crudas (inferencia_crudas_todos.py) y los compara con los de la tesis, que usan entradas
recortadas en validacion y prueba. Las dos versiones pasan por las mismas funciones; la recortada
sirve de control, porque debe reproducir las cifras publicadas.

  dm    LN contra DyT y P+C contra S+C (Diebold-Mariano horario y diario, Holm), con los pesos del
        Stacking y la estrategia reelegidos en validacion para cada version.
  sem   Cinco semillas de S+C (test de Welch) y ablacion de features.
  cp    Los cinco metodos de Conformal Prediction y la variante robusta sobre S+C-LN.

Con entradas crudas, el ajuste de pesos usa la serie cruda de validacion; con recortadas, la
recortada, como en la tesis. Todos los errores de prueba se calculan contra la serie cruda.

Uso:
    python Scripts/comparar_crudas_vs_recortadas.py dm|sem|cp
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
from Modulos.Stacking_Optimization_TFT import grid_search_modelos
from dm_sensibilidad_rezagos import evaluar, holm
from stacking_validacion_tablas import ARQS, ESTRATEGIAS, NOMBRES, ORDEN, RUTA_CRUDA, mae, predicciones

CRUDAS = "Multi-Modelos_TFT/h/entradas_crudas_1h"
INI, FIN = VENTANA_PRECIO_FALLA
PILOTO = ["ATACAMA", "CHARRUA", "P.MONTT"]
ABLACION = ["ATACAMA", "CRUCERO", "P.MONTT", "TARAPACA"]
VERSIONES = ("recortadas", "crudas")


def series():
    c = pd.read_csv(RUTA_CRUDA, sep=";")
    c["Fecha"] = pd.to_datetime(c["Fecha"])
    s = {b: c.loc[c["Barra"] == b].groupby("Fecha")["Valor"].mean() for b in ORDEN}
    return {b: x.mask((x.index >= INI) & (x.index <= FIN)) for b, x in s.items()}


def cruda(nombre):
    z = np.load(f"{CRUDAS}/{nombre}.npz")
    return pd.Series(z["pred"], index=pd.to_datetime(z["fechas"]))


def guardada(d, conjunto):
    x = d[conjunto]["Precios"]["datos"]
    s = pd.Series(np.asarray(x["y_pred"], dtype=float), index=pd.to_datetime(x["fechas"]))
    return s[~s.index.duplicated()]


def tabla_dm():
    y, filas, sel = series(), [], []
    for version in VERSIONES:
        err = {}
        for arq, (ruta_pc, ruta_sc) in ARQS.items():
            pc = pickle.load(open(ruta_pc, "rb"))
            sc = pickle.load(open(ruta_sc, "rb"))[0]
            for b in ORDEN:
                sp = pc[b]["_datos_split"]
                f = {c: pd.to_datetime(sp[f"fechas_{c}"]) for c in ("val", "test")}
                P = {c: np.asarray(pc[b]["Prophet_Solo"][f"prediccion_{c}"], dtype=float) for c in f}
                if version == "crudas":
                    T, R, S = (cruda(f"{k}_{arq}_{b}") for k in ("PCprecios", "PCresiduos", "SC"))
                    T, R, S = ({c: x.reindex(f[c]).values for c in f} for x in (T, R, S))
                    yv = y[b].reindex(f["val"]).values
                else:
                    T = {c: np.asarray(pc[b]["TFT_Precios_Solo"][f"prediccion_{c}"], dtype=float) for c in f}
                    R = {c: np.asarray(pc[b]["TFT_Residuos_Solo"][f"prediccion_{c}"], dtype=float) for c in f}
                    S = {c: guardada(sc[b], c).reindex(f[c]).values for c in f}
                    yv = np.asarray(sp["y_real_val"], dtype=float)
                m = len(yv) // 2
                w = [grid_search_modelos(yv[:m], a[:m], q[:m], resolution=41)["w1"] for a, q in
                     ((P["val"], T["val"]), (P["val"], R["val"]), (P["val"] + R["val"], T["val"]))]
                pv, pt = (predicciones(P[c], T[c], R[c], w) for c in ("val", "test"))
                mejor = min(ESTRATEGIAS, key=lambda e: mae(yv[m:], pv[e][m:]))
                yt, yv2 = y[b].reindex(f["test"]).values, y[b].reindex(f["val"]).values[m:]
                err[(arq, b)] = {"f": f["test"], "SC": np.abs(yt - S["test"]), "PC": np.abs(yt - pt[mejor]),
                                 "TFT_PC": np.abs(yt - T["test"]), "fv": f["val"][m:],
                                 "SCv": np.abs(yv2 - S["val"][m:]), "PCv": np.abs(yv2 - pv[mejor][m:])}
                sel.append({"Version": version, "Arq": arq, "Barra": b, "Estrategia": mejor, "w_pt": w[0], "w_pr": w[1], "w_prt": w[2]})
        for b in ORDEN:
            a, c = err[("LN", b)], err[("DyT", b)]
            for rama, k in (("S+C", "SC"), ("P+C", "TFT_PC")):
                i = a["f"].intersection(c["f"])
                filas.append({"Version": version, "Tabla": "LN_vs_DyT", "Barra": NOMBRES[b], "Grupo": rama,
                              **evaluar(pd.Series(a[k], a["f"])[i].values, pd.Series(c[k], c["f"])[i].values, i)})
            for arq in ("LN", "DyT"):
                e = err[(arq, b)]
                filas.append({"Version": version, "Tabla": "PC_vs_SC", "Barra": NOMBRES[b], "Grupo": arq, **evaluar(e["PC"], e["SC"], e["f"])})
                filas.append({"Version": version, "Tabla": "PC_vs_SC_val", "Barra": NOMBRES[b], "Grupo": arq, **evaluar(e["PCv"], e["SCv"], e["fv"])})
    df = pd.DataFrame(filas)
    for p in ("24", "diario"):
        df[f"holm_{p}"] = df.groupby(["Version", "Tabla"])[f"p_{p}"].transform(lambda x: holm(x.values))
    # control: la version recortada debe reproducir la tesis
    ref = pd.read_csv("Scripts/resultado_dm_sensibilidad_rezagos.csv")
    j = df[df.Version == "recortadas"].merge(ref, on=["Tabla", "Barra", "Grupo"], suffixes=("", "_r"))
    print(f"Control: {len(j)} filas, dif. max de MAE con la tesis {max((j.MAE_a - j.MAE_a_r).abs().max(), (j.MAE_b - j.MAE_b_r).abs().max()):.2e}\n")
    df.to_csv("Scripts/resultado_crudas_dm.csv", index=False)
    pd.DataFrame(sel).to_csv("Scripts/resultado_crudas_seleccion.csv", index=False)
    for t, (na, nb) in {"PC_vs_SC": ("P+C", "S+C"), "PC_vs_SC_val": ("P+C", "S+C"), "LN_vs_DyT": ("LN", "DyT")}.items():
        print(f"=== {t} ===")
        for v in VERSIONES:
            x = df[(df.Tabla == t) & (df.Version == v)]
            g = x.MAE_b < x.MAE_a
            txt = [f"{v:10s} MAE {na} {x.MAE_a.mean():.3f}, {nb} {x.MAE_b.mean():.3f}; menor MAE {nb} en {g.sum()}/16"]
            for p in ("24", "diario"):
                h = x[f"holm_{p}"].astype(bool)
                txt.append(f"Holm {p}: {nb} {(h & g).sum()}, {na} {(h & ~g).sum()}")
            print("; ".join(txt))
        a, c = (df[(df.Tabla == t) & (df.Version == v)].set_index(["Barra", "Grupo"]) for v in VERSIONES)
        q = pd.DataFrame({f"{na}_rec": a.MAE_a, f"{nb}_rec": a.MAE_b, "holm_rec": a.holm_24, f"{na}_cru": c.MAE_a, f"{nb}_cru": c.MAE_b,
                          "p_cru": c.p_24, "holm_cru": c.holm_24, "holm_d_cru": c.holm_diario})
        q["cambia_signo"] = np.sign(a.MAE_a - a.MAE_b) != np.sign(c.MAE_a - c.MAE_b)
        print(q.round(3).to_string(), "\n")
    s = pd.DataFrame(sel).pivot(index=["Arq", "Barra"], columns="Version", values="Estrategia")
    print("Estrategias de P+C que cambian:\n", s[s.crudas != s.recortadas].to_string())


def tabla_semillas():
    from scipy.stats import ttest_ind
    y = series()
    ref = pd.read_csv("Scripts/resultado_5seeds.csv").assign(Version="recortadas")
    filas = []
    for b in PILOTO:
        for arq in ("LN", "DyT"):
            for s in range(1, 6):
                p = cruda(f"SCseed{s}_{arq}_{b}")
                p = p[p.index >= pd.Timestamp(_inicio_test(b))]
                filas.append({"Barra": b, "Variante": arq, "Seed": s, "MAE": float((y[b].reindex(p.index) - p).abs().mean()), "Version": "crudas"})
    df = pd.concat([ref, pd.DataFrame(filas)])
    df.to_csv("Scripts/resultado_crudas_5seeds.csv", index=False)
    r = df.groupby(["Version", "Barra", "Variante"])["MAE"].agg(["mean", "std"]).unstack("Variante")
    dm = pd.read_csv("Scripts/resultado_crudas_dm.csv")
    dm = dm[dm.Tabla == "PC_vs_SC"]
    inv = {v: k for k, v in NOMBRES.items()}
    print("=== Semillas de S+C y su cruce con P+C (z = desviaciones estandar bajo P+C) ===")
    for v in ("recortadas", "crudas"):
        ps = [ttest_ind(*(df[(df.Version == v) & (df.Barra == b) & (df.Variante == a)].MAE for a in ("LN", "DyT")), equal_var=False).pvalue for b in PILOTO]
        for b, p, h in zip(PILOTO, ps, holm(ps)):
            t = f"{v:10s} {b:8s} Welch LN-DyT p={p:.3f} Holm={h}"
            for a in ("LN", "DyT"):
                m, sd = r.loc[(v, b), ("mean", a)], r.loc[(v, b), ("std", a)]
                pc = dm[(dm.Version == v) & (dm.Barra == NOMBRES[b]) & (dm.Grupo == a)].MAE_a.iloc[0]
                t += f" | {a} {m:.2f}+-{sd:.2f}, P+C {pc:.2f}, z={(pc - m) / sd:.1f}"
            print(t)

    print("\n=== Ablacion (TFT de precios LN) ===")
    base = "Multi-Modelos_TFT/h/LN/pred_{}/Resultados/eval_TFT_LN.pkl"
    ev = {k: pickle.load(open(base.format(c), "rb"))[0] for k, c in (("SOLO", "precios_ablacion"), ("PCprecios", "prophet_clima"), ("SC", "sol_clima"))}
    fil = []
    for v in VERSIONES:
        for b in ABLACION:
            p = {k: (cruda(f"{k}_LN_{b}") if v == "crudas" else guardada(ev[k][b], "test")) for k in ev}
            i = guardada(ev["SOLO"][b], "test").index
            for k in p:
                i = i.intersection(p[k].index)
            e = {k: (y[b].reindex(i) - p[k].reindex(i)).abs().values for k in p}
            f = {"Version": v, "Barra": b, **{k: np.nanmean(e[k]) for k in e}}
            for a, c in (("SOLO", "PCprecios"), ("SOLO", "SC"), ("PCprecios", "SC")):
                f[f"p {a}-{c}"] = evaluar(e[a], e[c], i)["p_24"]
            fil.append(f)
    ab = pd.DataFrame(fil)
    ab.to_csv("Scripts/resultado_crudas_ablacion.csv", index=False)
    print(ab.round(3).to_string(index=False))


def _inicio_test(b):
    d = pickle.load(open(ARQS["LN"][0], "rb")) if not hasattr(_inicio_test, "d") else _inicio_test.d
    _inicio_test.d = d
    return pd.to_datetime(d[b]["_datos_split"]["fechas_test"])[0]


def tabla_cp():
    from cp_metricas_completas import marco, evaluar_metodo, winkler
    from cqr_niveles import cqr
    from piloto_lw_escala_robusta import lw_acp, elegir_piso, HORAS_TRANSICION
    y = series()
    ev = pickle.load(open(ARQS["LN"][1], "rb"))[0]
    filas, dmf = [], []
    for v in VERSIONES:
        datos = ev
        if v == "crudas":
            datos = {}
            for b in ORDEN:
                p = cruda(f"SC_LN_{b}")
                datos[b] = {c: {"Precios": {"datos": (lambda q: {"fechas": q.index, "y_pred": q.values})(p.reindex(guardada(ev[b], c).index))}} for c in ("val", "test")}
        marcos = {b: (marco(datos, b, "val", y[b]), marco(datos, b, "test", y[b])) for b in ORDEN}
        for alpha, nivel in ((0.10, "90%"), (0.05, "95%")):
            (cu, piso), _ = elegir_piso(marcos, alpha)
            print(f"[{v} {nivel}] robusto: cuantil {cu}, piso {piso}", flush=True)
            for b, (mv, mt) in marcos.items():
                res = {m: evaluar_metodo(m, mv, mt, alpha) for m in ("Split CP", "ACI", "LW Split CP", "LW-ACP")}
                res["LW-ACP robusto"] = lw_acp(mv, mt, alpha, piso, cuantil=cu)
                lo, up = cqr(mv, mt, alpha)
                res["CQR"] = {"y_test": mt["y_real"].values, "lower": lo, "upper": up}
                tr = mt["fecha"].dt.hour.isin(HORAS_TRANSICION).values
                W = {}
                for m, r in res.items():
                    yy, lo, up = r["y_test"], r["lower"], r["upper"]
                    d = (yy >= lo) & (yy <= up)
                    W[m] = (up - lo) + 2 / alpha * (np.maximum(lo - yy, 0) + np.maximum(yy - up, 0))
                    filas.append({"Version": v, "Nivel": nivel, "Barra": b, "Metodo": m, "Cobertura": d.mean(), "Desv": abs(d.mean() - 1 + alpha),
                                  "Ancho": (up - lo).mean(), "Winkler": W[m].mean(), "Cob_transicion": d[tr].mean()})
                for m in ("LW-ACP", "LW-ACP robusto"):
                    r = evaluar(W[m], W["ACI"], pd.DatetimeIndex(mt["fecha"]))
                    dmf.append({"Version": v, "Nivel": nivel, "Metodo": m, "Barra": b, "dW": r["MAE_a"] - r["MAE_b"], "p_24": r["p_24"]})
    df, dm = pd.DataFrame(filas), pd.DataFrame(dmf)
    dm["holm"] = dm.groupby(["Version", "Nivel", "Metodo"])["p_24"].transform(lambda p: holm(p.values))
    df.to_csv("Scripts/resultado_crudas_cp.csv", index=False)
    dm.to_csv("Scripts/resultado_crudas_cp_dm.csv", index=False)
    print(df.groupby(["Nivel", "Metodo", "Version"])[["Cobertura", "Desv", "Ancho", "Winkler", "Cob_transicion"]].mean().round(4).to_string())
    dm["mejor"], dm["mejor_sig"], dm["peor_sig"] = dm.dW < 0, (dm.dW < 0) & (dm.holm > 0), (dm.dW > 0) & (dm.holm > 0)
    print("\nContra ACI (barras, Winkler):\n", dm.groupby(["Nivel", "Metodo", "Version"])[["mejor", "mejor_sig", "peor_sig"]].sum().to_string())


if __name__ == "__main__":
    {"dm": tabla_dm, "sem": tabla_semillas, "cp": tabla_cp}[sys.argv[1]]()
