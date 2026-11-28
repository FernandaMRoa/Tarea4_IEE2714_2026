################################## Pregunta 2 ######################################
# Compresion HDR y recuperacion de color
#
# Las imagenes (memorial.hdr y belgium.hdr) deben estar en 'imagenes/'
# Las figuras generadas se guardan en 'figuras/p2/' y los datos en 'resultados/p2_resultados.json'

import os
import json
import cv2                                  
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from scipy.fft import fft2, ifft2, fftshift, ifftshift

CARPETA_IMG = 'imagenes'
CARPETA_FIG = os.path.join('figuras', 'p2')
CARPETA_RES = 'resultados'
os.makedirs(CARPETA_FIG, exist_ok=True)
os.makedirs(CARPETA_RES, exist_ok=True)

MOSTRAR = False
EPS = 1e-6  # evita la division por cero en C / (Y + eps)
GAMMA = 2.2 # correccion gamma para desplegar

# Imagenes y recortes ampliados (fila, col, lado):
# uno con colores intensos y otro con una transicion fuerte de iluminacion
IMAGENES = {'memorial': {'archivo': 'memorial.hdr',
                         'recortes': {'color': (440, 250, 180), 'transicion': (40, 95, 180)}},
            'belgium': {'archivo': 'belgium.hdr',
                        'recortes': {'color': (420, 470, 260), 'transicion': (150, 0, 260)}}}

# Parametros fijos de los metodos HDR
HOMOMORFICO = dict(gamma_H=1.5, gamma_L=0.25, D0=40, c=1.0)
PERCENTILES_HOMO = (0.5, 99) # reescalado de la salida del homomorfico
DURAND = dict(sigma_s_rel=0.02, sigma_r=0.4, contraste=30)

BETAS = [0.5, 0.75, 1.0, 1.5] # beta = 1 conserva los cocientes entre canales
METODOS = ['homomorfico', 'durand']
NOMBRES = {'homomorfico': 'Homomórfico', 'durand': 'Durand'}

resultados = {'eps': EPS, 'gamma_despliegue': GAMMA, 'homomorfico': {**HOMOMORFICO, 'percentiles': PERCENTILES_HOMO},
              'durand': DURAND, 'betas': BETAS}


def guardar(fig, nombre):
    ruta = os.path.join(CARPETA_FIG, nombre)
    fig.savefig(ruta, dpi=150, bbox_inches='tight')
    if MOSTRAR:
        plt.show()
    plt.close(fig)
    print('  figura guardada ->', ruta)


def recorte(imagen, zona):
    f, c, l = zona
    return imagen[f:f + l, c:c + l]


def mostrar(a, imagen, titulo, zonas=None, gris=False):
    "Muestra una imagen ya lista para desplegar (en [0, 1])"
    a.imshow(np.clip(imagen, 0, 1), cmap='gray' if gris else None, vmin=0, vmax=1, interpolation='nearest')
    a.set_title(titulo, fontsize=9)
    a.axis('off')
    if zonas:
        for (f, c, l), col in zip(zonas.values(), ['tab:red', 'tab:cyan']):
            a.add_patch(Rectangle((c, f), l, l, fill=False, ec=col, lw=1.3))


# Funciones (luminancia, despliegue y metodos HDR) 

def luminancia(E):
    "Fila Y de la matriz RGB -> XYZ"
    return 0.177 * E[..., 0] + 0.813 * E[..., 1] + 0.011 * E[..., 2]


def a_pantalla(x, gamma=GAMMA):
    "Correccion gamma para desplegar una imagen lineal en [0, 1]"
    return np.clip(x, 0.0, 1.0) ** (1.0 / gamma)


def reescalar(g, p_bajo, p_alto):
    "Lleva los percentiles p_bajo y p_alto a 0 y 1, recortando los extremos"
    lo, hi = np.percentile(g, [p_bajo, p_alto])
    return np.clip((g - lo) / (hi - lo), 0.0, 1.0)


def compresion_log(Y):
    lnY = np.log(Y + 1e-12)
    return (lnY - lnY.min()) / (lnY.max() - lnY.min())


def H_homomorfico(forma, gamma_H, gamma_L, D0, c):
    P, Q = forma
    v, u = np.mgrid[0:P, 0:Q]
    D2 = (u - Q / 2) ** 2 + (v - P / 2) ** 2 # distancia al centro del espectro
    return (gamma_H - gamma_L) * (1 - np.exp(-c * D2 / D0 ** 2)) + gamma_L


def filtro_homomorfico(f, gamma_H, gamma_L, D0, c, eps=1e-6):
    "ln -> DFT -> H(u,v) -> DFT inversa -> exp, con relleno por reflexion (P = 2N, Q = 2M)"
    N, M = f.shape
    z = np.log(f + eps)
    z_pad = np.pad(z, ((0, N), (0, M)), mode='symmetric')
    H = H_homomorfico(z_pad.shape, gamma_H, gamma_L, D0, c)
    S = H * fftshift(fft2(z_pad))
    s = ifft2(ifftshift(S)).real[:N, :M]
    return np.exp(s)


def comprimir_homomorfico(Y):
    "Luminancia comprimida Y' en [0, 1] (lineal): homomorfico + reescalado por percentiles"
    return reescalar(filtro_homomorfico(Y, **HOMOMORFICO), *PERCENTILES_HOMO)


def comprimir_durand(Y, devolver_k=False):
    "Luminancia comprimida Y' (lineal, puede superar 1): base bilateral comprimida + detalle"
    logY = np.log10(Y + 1e-12).astype(np.float32)
    sigma_s = DURAND['sigma_s_rel'] * max(Y.shape)
    base = cv2.bilateralFilter(logY, d=-1, sigmaColor=DURAND['sigma_r'], sigmaSpace=sigma_s).astype(np.float64)
    detalle = logY - base
    k = np.log10(DURAND['contraste']) / (base.max() - base.min()) # factor de compresion de la base
    Y_out = 10 ** (k * (base - base.max()) + detalle)
    return (Y_out, float(k)) if devolver_k else Y_out


COMPRIMIR = {'homomorfico': comprimir_homomorfico, 'durand': comprimir_durand}


# Reconstruccion de color 
#
# C' = Y' (C / (Y + eps))^beta. El resultado se recorta a [0, 1] (clipping) y se despliega con
# correccion gamma. Con beta = 1 se conservan los cocientes entre canales.

def recolorear(E, Y, Y_out, beta):
    "Devuelve el resultado lineal recortado a [0, 1] y el porcentaje de pixeles recortados"
    C = Y_out[..., None] * (E / (Y[..., None] + EPS)) ** beta
    recortados = 100 * np.mean((C > 1).any(axis=-1))
    return np.clip(C, 0.0, 1.0), float(recortados)


# Imagenes, luminancia comprimida e imagen de comparacion (RGB por separado) 

datos = {}
for nombre, info in IMAGENES.items():
    E = cv2.imread(os.path.join(CARPETA_IMG, info['archivo']), cv2.IMREAD_UNCHANGED)
    if E is None:
        raise FileNotFoundError(f'No se encontro {info["archivo"]} en {CARPETA_IMG}/')
    E = np.maximum(E[:, :, ::-1].astype(np.float64), 0.0)          # OpenCV lee en BGR
    Y = luminancia(E)
    datos[nombre] = {'E': E, 'Y': Y, 'recortes': info['recortes'], 'Y_out': {}, 'rgb_indep': {}}
    p = np.percentile(Y, [0.1, 99.9])
    resultados[nombre] = {'forma': list(Y.shape), 'Y_min': float(Y.min()), 'Y_max': float(Y.max()),
                          'rango_dinamico': float(Y.max() / Y.min()), 'decadas_p0.1_p99.9': float(np.log10(p[1] / p[0])),
                          'recortes': info['recortes']}
    print(f'{nombre}: {Y.shape[0]}x{Y.shape[1]}, rango dinamico {Y.max() / Y.min():,.0f} : 1')

fig, ax = plt.subplots(len(datos), 4, figsize=(18, 5.2 * len(datos)), gridspec_kw={'width_ratios': [1, 1, 1.1, 1.2]})
for i, (nombre, d) in enumerate(datos.items()):
    E, Y = d['E'], d['Y']
    mostrar(ax[i, 0], a_pantalla(E / np.percentile(Y, 99)), f'{nombre}: E / percentil 99 de Y (lineal + γ)',
            zonas=d['recortes'])
    mostrar(ax[i, 1], recolorear(E, Y, compresion_log(Y), 1.0)[0], 'Compresión logarítmica global (β = 1)')
    im = ax[i, 2].imshow(np.log10(Y), cmap='magma')
    ax[i, 2].set_title('log10(Y)', fontsize=9)
    ax[i, 2].axis('off')
    plt.colorbar(im, ax=ax[i, 2], fraction=0.046, pad=0.03)
    ax[i, 3].hist(np.log10(Y).ravel(), bins=200, color='gray')
    ax[i, 3].set_xlabel('log10(Y)')
    ax[i, 3].set_title(f'Histograma de log10(Y)  (rango {Y.max() / Y.min():,.0f} : 1)', fontsize=9)
    ax[i, 3].grid(alpha=0.3)
plt.tight_layout()
guardar(fig, '00.png')

# Luminancia comprimida con cada metodo y version con R, G y B procesados por separado
for nombre, d in datos.items():
    E, Y = d['E'], d['Y']
    for met in METODOS:
        Y_out = COMPRIMIR[met](Y)
        d['Y_out'][met] = Y_out
        d['rgb_indep'][met] = np.clip(np.stack([COMPRIMIR[met](E[..., c]) for c in range(3)], axis=-1), 0, 1)
        # exponente de compresion: pendiente de log Y' respecto de log Y
        validos = (Y_out > 1e-3) & (Y_out < 1)
        pend = np.polyfit(np.log10(Y[validos]), np.log10(Y_out[validos]), 1)[0]
        p = np.percentile(Y_out, [0.1, 99.9])
        resultados[nombre][met] = {'pendiente_logY': float(pend), 'Y_out_max': float(Y_out.max()),
                                   'pct_Y_out_mayor_1': float(100 * np.mean(Y_out > 1)),
                                   'pct_Y_out_cero': float(100 * np.mean(Y_out <= 0)),
                                   'decadas_salida_p0.1_p99.9': float(np.log10(p[1] / max(p[0], 1e-6))),
                                   'Y_out_media': float(np.clip(Y_out, 0, 1).mean())}
        if met == 'durand':       # factor k de la base para Y y para cada canal por separado
            resultados[nombre][met]['k_base'] = {c: comprimir_durand(X, True)[1] for c, X in
                                                 zip(['Y', 'R', 'G', 'B'], [Y, E[..., 0], E[..., 1], E[..., 2]])}
            print(f'  {nombre}: k de Durand (Y, R, G, B) =', resultados[nombre][met]['k_base'])
        print(f'  {nombre} / {met}: pendiente log Y\' vs log Y = {pend:.3f}, max Y\' = {Y_out.max():.2f}, '
              f'{resultados[nombre][met]["pct_Y_out_mayor_1"]:.2f} % con Y\' > 1')

fig, ax = plt.subplots(len(datos), 4, figsize=(18, 5.2 * len(datos)), gridspec_kw={'width_ratios': [1, 1, 1.1, 1.1]})
for i, (nombre, d) in enumerate(datos.items()):
    for j, met in enumerate(METODOS):
        mostrar(ax[i, j], a_pantalla(d['Y_out'][met]), f'{nombre}: luminancia comprimida Y\' ({NOMBRES[met]})',
                zonas=d['recortes'], gris=True)
        a = ax[i, 2 + j]
        a.hist2d(np.log10(d['Y']).ravel(), np.log10(np.clip(d['Y_out'][met], 1e-4, None)).ravel(), bins=150,
                 cmap='Greys', norm='log')
        a.set_xlabel('log10(Y) de entrada')
        a.set_ylabel("log10(Y') de salida")
        a.set_title(f'{NOMBRES[met]}: pendiente media = {resultados[nombre][met]["pendiente_logY"]:.2f}', fontsize=9)
        a.grid(alpha=0.3)
plt.tight_layout()
guardar(fig, '01.png')


# Reconstruccion de color con beta 

casos = {}# casos[(nombre, metodo)]['beta=...'] = RGB lineal en [0, 1]
print('imagen   | metodo      | % de pixeles recortados para beta =', BETAS)
for nombre, d in datos.items():
    E, Y = d['E'], d['Y']
    for met in METODOS:
        c = {}
        resultados[nombre][met]['pct_recortados'] = {}
        for beta in BETAS:
            c[f'beta={beta}'], rec = recolorear(E, Y, d['Y_out'][met], beta)
            resultados[nombre][met]['pct_recortados'][str(beta)] = rec
        casos[(nombre, met)] = c
        print(f'{nombre:8s} | {met:11s} | ' +
              '  '.join(f'{v:.2f}' for v in resultados[nombre][met]['pct_recortados'].values()))

# imagen completa con cada beta (una figura por imagen)
for nombre, d in datos.items():
    fig, ax = plt.subplots(2, 2 + len(BETAS), figsize=(3.5 * (2 + len(BETAS)), 11.2 if nombre == 'memorial' else 6.8))
    for i, met in enumerate(METODOS):
        mostrar(ax[i, 0], a_pantalla(d['Y_out'][met]), f"{NOMBRES[met]}: Y' comprimida", gris=True)
        mostrar(ax[i, 1], a_pantalla(d['rgb_indep'][met]), f'{NOMBRES[met]}: R, G, B por separado', zonas=d['recortes'])
        for j, beta in enumerate(BETAS):
            rec = resultados[nombre][met]['pct_recortados'][str(beta)]
            mostrar(ax[i, 2 + j], a_pantalla(casos[(nombre, met)][f'beta={beta}']),
                    f'{NOMBRES[met]}: β = {beta}\n{rec:.2f} % de píxeles recortados')
    fig.suptitle(f'{nombre}: C\' = Y\'·(C/(Y+ε))^β  (ε = {EPS:g}, recorte a [0, 1], γ = {GAMMA})', fontsize=12,
                 y=1.02)
    plt.tight_layout(h_pad=2.5)
    guardar(fig, f'02_beta_{nombre}.png')

    # Recortes: colores intensos y transicion de iluminacion
    columnas = [('R, G, B por separado', 'rgb')] + [(f'β = {b}', f'beta={b}') for b in BETAS]
    fig, ax = plt.subplots(4, len(columnas), figsize=(2.6 * len(columnas), 10.8))
    for i, (met, zona) in enumerate([(m_, z_) for z_ in ['color', 'transicion'] for m_ in METODOS]):
        for j, (tit, clave) in enumerate(columnas):
            img = d['rgb_indep'][met] if clave == 'rgb' else casos[(nombre, met)][clave]
            mostrar(ax[i, j], recorte(a_pantalla(img), d['recortes'][zona]), f'{NOMBRES[met]}, {tit}')
        ax[i, 0].text(-0.08, 0.5, f'recorte "{zona}"', transform=ax[i, 0].transAxes, rotation=90, va='center',
                      ha='right', fontsize=9)
    fig.suptitle(f'{nombre}: recortes ampliados (colores intensos y transición de iluminación)', fontsize=12)
    plt.tight_layout()
    guardar(fig, f'03_recortes_{nombre}.png')

# R, G, B por separado frente a separar luminancia y color (beta = 1)
fig, ax = plt.subplots(2, 4, figsize=(17, 9.4), gridspec_kw={'width_ratios': [1, 1, 1.5, 1.5]})
for i, met in enumerate(METODOS):
    for j0, nombre in [(0, 'memorial'), (2, 'belgium')]:
        d = datos[nombre]
        mostrar(ax[i, j0], a_pantalla(d['rgb_indep'][met]), f'{nombre}, {NOMBRES[met]}: R, G, B por separado')
        mostrar(ax[i, j0 + 1], a_pantalla(casos[(nombre, met)]['beta=1.0']), f'{nombre}, {NOMBRES[met]}: luminancia + β = 1')
plt.tight_layout()
guardar(fig, '04.png')


with open(os.path.join(CARPETA_RES, 'p2_resultados.json'), 'w', encoding='utf-8') as f:
    json.dump(resultados, f, indent=2, ensure_ascii=False)
print('Fin.')
