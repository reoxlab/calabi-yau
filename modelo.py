"""Modelo medido de la rebanada de Calabi-Yau para Reox Lab.

La quintica z1^5+z2^5+z3^5+z4^5+z5^5=0 en CP^4 tiene 3 dimensiones
complejas (6 reales). En la carta afin z5=1, fijando z3=1 y
z4=-3^(1/5), queda la rebanada real 2D z1^5+z2^5=1 en C^2, que
vive en 4D real y es lo que el video proyecta, diciendolo.
"""
import numpy as np

GRADO = 5  # grado de la quintica


def raices_quintas(w):
    """Las 5 raices quintas de cada complejo w (array).

    Parametro: w (array complejo). Devuelve array (5, *w.shape)
    con |raiz|^5=|w| y argumentos separados por 2*pi/5.
    """
    r = np.abs(w) ** (1.0 / GRADO)
    base = np.angle(w) / GRADO
    return np.stack([r * np.exp(1j * (base + 2 * np.pi * k / GRADO))
                     for k in range(GRADO)])


def nube(n=90, radio=0.78):
    """Puntos de la rebanada z1^5+z2^5=1, con sus 25 parches.

    Parametros: n (malla n x n en el plano u=z1^5), radio (disco
    |u-0,5|<=radio que se muestrea; acota la ventana, la superficie
    sigue fuera). Devuelve dict con z1, z2 (arrays complejos de
    todos los parches), parche (0-24 por punto) y u de origen.
    """
    eje = np.linspace(0.5 - radio, 0.5 + radio, n)
    uu, vv = np.meshgrid(eje, eje)
    u = (uu + 1j * vv)[np.abs(uu + 1j * vv - 0.5) <= radio]
    z1s, z2s = raices_quintas(u), raices_quintas(1.0 - u)
    z1 = np.repeat(z1s, GRADO, axis=0).ravel()
    z2 = np.tile(z2s, (GRADO, 1)).ravel()
    parche = np.repeat(np.arange(GRADO * GRADO), len(u))
    return {"z1": z1, "z2": z2, "parche": parche, "u": np.tile(u, GRADO * GRADO)}


def mediciones():
    """Cifras medidas sobre la nube para mostrar en pantalla.

    Sin parametros. Devuelve dict: residuo maximo |z1^5+z2^5-1|,
    numero de parches, puntos totales, radio maximo |z1| y |z2| en
    la ventana, y la fraccion de puntos de un solo parche (1/25).
    """
    d = nube()
    residuo = float(np.max(np.abs(d["z1"] ** 5 + d["z2"] ** 5 - 1.0)))
    return {"residuo": residuo,
            "parches": int(len(np.unique(d["parche"]))),
            "puntos": int(len(d["z1"])),
            "r1_max": float(np.max(np.abs(d["z1"]))),
            "r2_max": float(np.max(np.abs(d["z2"]))),
            "fraccion_un_parche": float(np.mean(d["parche"] == 0))}
