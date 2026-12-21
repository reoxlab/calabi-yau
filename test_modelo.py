"""Pruebas del modelo de la rebanada de Calabi-Yau."""
import numpy as np

from modelo import GRADO, mediciones, nube, raices_quintas


def test_raices():
    """Cada raiz quinta, elevada a 5, devuelve el complejo original."""
    w = np.array([1 + 2j, -3 + 0j, 0.5 - 0.25j])
    for k in range(GRADO):
        assert np.allclose(raices_quintas(w)[k] ** 5, w, atol=1e-12)


def test_rebanada_cumple_la_ecuacion():
    """Todo punto de la nube cumple z1^5+z2^5=1 a precision de maquina."""
    d = nube(n=40)
    assert np.max(np.abs(d["z1"] ** 5 + d["z2"] ** 5 - 1.0)) < 1e-12


def test_veinticinco_parches():
    """Hay 25 parches (5 ramas x 5 ramas), todos con puntos."""
    d = nube(n=40)
    conteos = np.bincount(d["parche"], minlength=25)
    assert len(conteos) == 25 and np.all(conteos > 0)
    assert np.allclose(conteos, conteos[0])


def test_mediciones():
    """Las cifras de pantalla: residuo ~0 y un parche es el 4 %."""
    m = mediciones()
    assert m["residuo"] < 1e-12 and m["parches"] == 25
    assert abs(m["fraccion_un_parche"] - 0.04) < 1e-9
