#!/usr/bin/env python3
"""Render «calabi-yau» (Reox Lab, 45,0 s, 1080x1920, 30 fps).

Proyección honesta: rebanada real 2D z1^5+z2^5=1 de la quíntica
(6 dimensiones reales), rotada en 4D y proyectada a pantalla; el
color codifica la cuarta coordenada. Esqueleto maestro: gancho
0-3 s, dimensiones 3-10, rebanada y residuo 10-20, código 20-24,
contraste 1 vs 25 parches 24-36, veredicto 36-42, tarjeta 42-45.
Música: clásica techno famosa por slug MD5%10 = 6 (Nachtmusik).
"""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modelo import mediciones, nube

W, H, FPS, DUR = 1080, 1920, 30, 45.0
CARBON = (19, 19, 21); VINO = (128, 0, 30); DORADO = (204, 167, 87)
CREMA = (245, 238, 225); GRIS = (170, 165, 155); ROSA = (232, 116, 133)
CIAN = (94, 200, 216)
MED = mediciones()
AQUI = Path(__file__).parent
_d = nube(n=72)
PUNTOS = np.stack([_d["z1"].real, _d["z1"].imag,
                   _d["z2"].real, _d["z2"].imag], axis=1)
PARCHE = _d["parche"]
CX, CY, ESC = 540, 960, 372.0


def fuente(tam, mono=False):
    """Carga Montserrat (o mono) del tamaño dado; devuelve ImageFont."""
    rutas = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",) if mono else (
        str(Path.home() / ".fonts" / "Montserrat-Variable.ttf"),
        "/usr/share/fonts/truetype/montserrat/Montserrat-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    for r in rutas:
        if Path(r).exists():
            f = ImageFont.truetype(r, tam)
            try:
                f.set_variation_by_name("Bold")
            except Exception:
                pass
            return f
    return ImageFont.load_default()


def logo(tam):
    """Logo v2 en círculo de lado tam px, RGBA transparente fuera."""
    img = Image.open(AQUI / "assets" / "logo-v2.png").convert("RGB").resize((tam, tam), Image.LANCZOS)
    m = Image.new("L", (tam, tam), 0)
    ImageDraw.Draw(m).ellipse((0, 0, tam - 1, tam - 1), fill=255)
    out = Image.new("RGBA", (tam, tam), (0, 0, 0, 0)); out.paste(img, (0, 0), m)
    return out


LOGO = logo(108); LOGO_GRANDE = logo(430)


def texto(d, s, y, tam, color=CREMA, mono=False):
    """Texto centrado a la altura y; reduce el tamaño si no cabe."""
    f = fuente(tam, mono)
    while d.textlength(s, font=f) > W - 80 and tam > 24:
        tam -= 4; f = fuente(tam, mono)
    d.text(((W - d.textlength(s, font=f)) / 2, y), s, font=f, fill=color)


def cabecera(img, d):
    """Pega logo v2, nombre y pastilla de herramienta en cabecera."""
    img.paste(LOGO, (36, 36), LOGO)
    d.text((164, 52), "REOX LAB", font=fuente(54), fill=CREMA)
    d.rounded_rectangle((164, 122, 164 + 430, 122 + 52), 26, fill=VINO)
    d.text((164 + 28, 122 + 8), "Python · NumPy", font=fuente(34), fill=CREMA)


def rotar(p, i, j, a):
    """Rota los puntos p en el plano (i, j) un ángulo a; copia nueva."""
    q = p.copy(); c, s = np.cos(a), np.sin(a)
    q[:, i] = c * p[:, i] - s * p[:, j]
    q[:, j] = s * p[:, i] + c * p[:, j]
    return q


def paleta(v):
    """Color vino-rosa-dorado-cian según v en [0,1]; RGB uint8."""
    paradas = np.array([[128, 0, 30], [232, 116, 133],
                        [204, 167, 87], [94, 200, 216]], float)
    x = np.clip(v, 0, 1) * 3
    i = np.minimum(x.astype(int), 2); f = (x - i)[:, None]
    return (paradas[i] * (1 - f) + paradas[i + 1] * f).astype(np.uint8)


def figura(t, parches=25):
    """Proyecta la rebanada rotando en 4D; devuelve array RGB HxWx3.

    Parámetros: t (s, manda los ángulos), parches (cuántos de los
    25 parches se dibujan). El color codifica la cuarta coordenada
    tras rotar en 4D; la profundidad ordena el dibujo (pintor).
    """
    sel = PARCHE < parches
    p = rotar(rotar(PUNTOS[sel], 0, 3, t * 0.20), 1, 2, t * 0.14)
    cuarta = p[:, 3]
    q = rotar(rotar(p[:, :3], 0, 2, t * 0.11), 1, 2, 0.45)
    if parches == 1:  # zoom al parche unico para que llene el cuadro
        q[:, :2] = (q[:, :2] - q[:, :2].mean(axis=0)) * 2.8
    x = (CX + q[:, 0] * ESC).astype(int)
    y = (CY - q[:, 1] * ESC).astype(int)
    orden = np.argsort(q[:, 2])
    v = (cuarta - cuarta.min()) / (cuarta.max() - cuarta.min())
    col = paleta(v)
    img = np.full((H, W, 3), CARBON, np.uint8)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            xx = np.clip(x[orden] + dx, 0, W - 1)
            yy = np.clip(y[orden] + dy, 0, H - 1)
            img[yy, xx] = col[orden]
    return img


def fotograma(t):
    """Genera el fotograma del instante t (s); devuelve imagen RGB."""
    if t >= 42:  # tarjeta final
        img = Image.new("RGB", (W, H), CARBON); d = ImageDraw.Draw(img)
        cabecera(img, d)
        img.paste(LOGO_GRANDE, ((W - 430) // 2, 430), LOGO_GRANDE)
        texto(d, "Ciencia y tecnología sin humo", 960, 58)
        texto(d, "@reoxlab", 1080, 72, DORADO)
        return img
    parches = 1 if 24 <= t < 30 else 25
    img = Image.fromarray(figura(t, parches)); d = ImageDraw.Draw(img)
    cabecera(img, d)
    if t < 3:  # gancho con promesa
        texto(d, "Esto NO es una Calabi-Yau", 250, 66)
        texto(d, "Es su sombra, y te digo de qué", 1560, 52, GRIS)
    elif t < 10:  # dimensiones
        texto(d, "6 dimensiones reales", 250, 72)
        texto(d, "3 complejas: z₁⁵+z₂⁵+z₃⁵+z₄⁵+z₅⁵=0", 1560, 46, GRIS)
    elif t < 15:  # la rebanada
        texto(d, "Cortamos una rebanada 2D", 250, 64)
        texto(d, "z₁⁵ + z₂⁵ = 1, el resto fijo", 1560, 56, DORADO)
    elif t < 20:  # residuo medido
        texto(d, "El color es la 4ª coordenada", 250, 60)
        texto(d, "Residuo: 4,5e-15", 1540, 68, DORADO)
        texto(d, "medido en cada punto dibujado", 1630, 40, GRIS)
    elif t < 24:  # núcleo técnico
        texto(d, "25 raíces, 25 parches", 250, 64)
        d.rounded_rectangle((70, 1420, 1010, 1660), 24, fill=(32, 30, 34))
        for j, linea in enumerate(["u = z1**5  # malla en u",
                                   "z1 = u**(1/5)  # 5 ramas",
                                   "z2 = (1-u)**(1/5)  # 5 ramas"]):
            d.text((110, 1450 + j * 64), linea, font=fuente(42, mono=True), fill=CIAN)
    elif t < 30:  # contraste: un parche
        texto(d, "Un solo parche: el 4 %", 250, 66)
        texto(d, "Así se ve incompleta", 1560, 52, GRIS)
    elif t < 36:  # contraste: los 25
        texto(d, "Los 25 parches: la rebanada", 250, 62)
        texto(d, "2 de sus 6 dimensiones", 1560, 58, DORADO)
    elif t < 39:  # veredicto, dato conocido etiquetado
        texto(d, "χ = −200", 250, 80, DORADO)
        texto(d, "característica de Euler, dato conocido", 1560, 44, GRIS)
    else:  # veredicto honesto
        texto(d, "Ahí se enrollarían", 250, 64)
        texto(d, "las 6 dimensiones extra de cuerdas", 1540, 50, GRIS)
        texto(d, "si la teoría es correcta", 1610, 44, GRIS)
    texto(d, "Música clásica de dominio público, sintetizada en código", 1820, 30, GRIS)
    return img


def main():
    """Renderiza los 1350 fotogramas y muxea con la música techno."""
    salida = AQUI / "video" / "calabi-yau-9x16-v100.mp4"
    salida.parent.mkdir(exist_ok=True)
    musica = Path.home() / "musica-clasica-sintetizada" / "techno" / "mozart-nachtmusik-techno-45s.wav"
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", str(musica), "-t", str(DUR), "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "29", "-preset", "medium",
           "-c:a", "aac", "-b:a", "192k", "-shortest", str(salida)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i in range(int(FPS * DUR)):
        proc.stdin.write(fotograma(i / FPS).tobytes())
    proc.stdin.close(); proc.wait()
    fotograma(30.0).save(AQUI / "video" / "calabi-yau-portada.png")
    print(salida, MED)


if __name__ == "__main__":
    main()
