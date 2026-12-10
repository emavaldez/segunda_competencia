"""La estrategia 2 del aula, "medio": el orden del chico con los puestos `desde`-`hasta` reordenados por la mezcla 50/50
de puestos con el grande. Los primeros `desde` y lo que viene después de `hasta` se mandan como los dejó el chico (arriba
ya acierta; abajo la densidad de BAJA+2 es menor al 1 %).

    from medio import medio, lista
    puntaje = medio(puntaje_chico, puntaje_grande)   # Series por cliente, mayor = antes
    ids = lista(puntaje, k)                          # los k de arriba
"""
import numpy as np
import pandas as pd


def _puesto(p):
    """De 0 a 1, 1 = el de más probabilidad (empates por posición, como lista.puesto)."""
    return (np.argsort(np.argsort(p, kind="stable"), kind="stable") + 1) / len(p)


def medio(puntaje_chico, puntaje_grande, desde=1500, hasta=10000, peso=0.5):
    """Puntaje por cliente (Series con el índice del chico; mayor = antes) que ordena como el 'medio'.
    El grande tiene que haber puntuado a todos los clientes de los puestos desde-hasta del chico: si falta alguno se
    para (mejor sin la mezcla que con la mitad de los puestos en NaN; el que llama entrega el chico solo)."""
    chico = pd.Series(puntaje_chico)
    grande = pd.Series(puntaje_grande)
    p1 = chico.to_numpy(np.float64)
    idx = np.argsort(-p1, kind="stable")
    z = idx[desde:hasta]
    p2 = grande.reindex(chico.index[z]).to_numpy(np.float64)
    if not np.isfinite(p2).all():
        raise ValueError(f"el grande no puntuó a {int((~np.isfinite(p2)).sum())} de los clientes de los puestos "
                         f"{desde}-{hasta} del chico")
    mezcla = (1 - peso) * _puesto(p1[z]) + peso * _puesto(p2)
    orden = np.concatenate([idx[:desde], z[np.argsort(-mezcla, kind="stable")], idx[hasta:]])
    out = np.empty(len(p1))
    out[orden] = np.arange(len(p1), 0, -1)
    return pd.Series(out, index=chico.index, name="medio")


