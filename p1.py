################################## Pregunta 1 ######################################
# Piramide Laplaciana y transformada starlet 
#
# La imagen (memorial.hdr) debe estar en 'imagenes/'
# Las figuras generadas se guardan en 'figuras/p1/' y los datos en 'resultados/p1_resultados.json'

import os
import json
import cv2                                  
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi

RUTA_IMG = os.path.join('imagenes', 'memorial.hdr')
CARPETA_FIG = os.path.join('figuras', 'p1')
CARPETA_RES = 'resultados'
os.makedirs(CARPETA_FIG, exist_ok=True)
os.makedirs(CARPETA_RES, exist_ok=True)

MOSTRAR = False
NIVELES = 5 # capas de detalle (mas el residual)
B3 = np.array([1, 4, 6, 4, 1]) / 16 # filtro B3-spline
BORDE = 'mirror' # extension de bordes de todas las convoluciones

ALFAS = [0.02, 0.05, 0.15] # umbral duro relativo: T_j = alfa * max|d_j|
GANANCIAS = {'finas': [3.0, 2.0, 1.0, 1.0, 1.0], # enfatiza las capas 1 y 2
             'gruesas': [1.0, 1.0, 1.0, 2.0, 3.0]} # enfatiza las capas 4 y 5

RECORTES = {'roseton': (40, 95, 180), # recortes ampliados (fila, col, lado)
            'vitrales': (440, 250, 180)}

resultados = {'niveles': NIVELES, 'filtro': 'B3 = [1, 4, 6, 4, 1]/16', 'borde': BORDE}


def guardar(fig, nombre):
    ruta = os.path.join(CARPETA_FIG, nombre)
    fig.savefig(ruta, dpi=150, bbox_inches='tight')
    if MOSTRAR:
        plt.show()
    plt.close(fig)
    print('  figura guardada ->', ruta)


def rmse(referencia, estimada):
    return float(np.sqrt(np.mean((estimada - referencia) ** 2)))


def recorte(imagen, nombre):
    f, c, l = RECORTES[nombre]
    return imagen[f:f + l, c:c + l]


def mostrar(a, imagen, titulo, marcos=()):
    "Imagen en escala de grises [0, 1] (se recorta a [0, 1] solo para mostrarla)"
    a.imshow(np.clip(imagen, 0, 1), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    a.set_title(titulo, fontsize=9)
    a.axis('off')
    for nombre, color in marcos:
        f, c, l = RECORTES[nombre]
        a.add_patch(Rectangle((c, f), l, l, fill=False, ec=color, lw=1.3))


# Imagen: luminancia comprimida y normalizada 

def luminancia(E):
    "Fila Y de la matriz RGB -> XYZ"
    return 0.177 * E[..., 0] + 0.813 * E[..., 1] + 0.011 * E[..., 2]


def compresion_log(Y):
    "Algoritmo global: ln(Y) llevado a [0, 1] con su minimo y su maximo"
    lnY = np.log(Y + 1e-12)
    return (lnY - lnY.min()) / (lnY.max() - lnY.min())


E = cv2.imread(RUTA_IMG, cv2.IMREAD_UNCHANGED)
if E is None:
    raise FileNotFoundError(f'No se encontro {RUTA_IMG}')
E = E[:, :, ::-1].astype(np.float64)        
Y = luminancia(E)
x = compresion_log(Y)
N, M = x.shape

print(f'Imagen {N}x{M}, luminancia entre {Y.min():.2e} y {Y.max():.2e} '
      f'(rango dinamico {Y.max() / Y.min():,.0f} : 1)')
resultados['imagen'] = {'archivo': RUTA_IMG, 'forma': [N, M], 'Y_min': float(Y.min()), 'Y_max': float(Y.max()),
                        'rango_dinamico': float(Y.max() / Y.min()), 'compresion': 'logaritmica (min-max)',
                        'x_media': float(x.mean()), 'recortes': RECORTES}

fig, ax = plt.subplots(1, 4, figsize=(17, 5.6), gridspec_kw={'width_ratios': [1, 1, 1, 1.25]})
mostrar(ax[0], Y / Y.max(), 'Luminancia Y / max(Y)\n(escala lineal)')
mostrar(ax[1], x, f'x = compresión logarítmica de Y\n({N}×{M}, en [0, 1])',
        marcos=[('roseton', 'tab:red'), ('vitrales', 'tab:cyan')])
mostrar(ax[2], recorte(x, 'roseton'), 'Recorte "rosetón" (rojo)')
ax[3].hist(x.ravel(), bins=200, color='gray')
ax[3].set_xlabel('x')
ax[3].set_ylabel('número de píxeles')
ax[3].set_title('Histograma de x', fontsize=9)
ax[3].grid(alpha=0.3)
plt.tight_layout()
guardar(fig, '00.png')


# Operadores: suavizado, reduccion, expansion y filtro con ceros
#
#   reducir  R: suavizar con h y quedarse con las filas y columnas pares
#   expandir U: insertar ceros entre las muestras y suavizar con 2h por eje (el factor 2 compensa
#               los ceros insertados). Es una interpolacion, en las posiciones pares los pesos son
#               [1, 6, 1]/8 y en las impares [4, 4]/8.
# U usa el mismo filtro que R y se usa igual en la descomposicion y en la reconstruccion.

def suavizar(c, h, modo=BORDE):
    return ndi.convolve1d(ndi.convolve1d(c, h, axis=0, mode=modo), h, axis=1, mode=modo)


def reducir(c, modo=BORDE):
    "R: suavizado B3 y decimacion por 2 en cada eje"
    return suavizar(c, B3, modo)[::2, ::2]


def expandir(c, forma, modo=BORDE):
    "U: lleva c al tamaño 'forma' (el doble) insertando ceros y suavizando con 2*B3 por eje"
    arriba = np.zeros(forma, dtype=c.dtype)
    arriba[::2, ::2] = c
    return suavizar(arriba, (2 * B3).astype(c.dtype), modo)


def filtro_con_ceros(j):
    "B3 con 2^j - 1 ceros entre coeficientes (j = 0 es el filtro original)"
    h = np.zeros(4 * 2 ** j + 1)
    h[::2 ** j] = B3
    return h


# Descomposicion y reconstruccion

def piramide_laplaciana(img, niveles=NIVELES, modo=BORDE):
    "Devuelve las capas [d_1,..., d_J] (cada una de la mitad de tamaño) y el residual c_J"
    capas = []
    c = img
    for j in range(niveles):
        c_sig = reducir(c, modo) # c_j = R(c_{j-1})
        capas.append(c - expandir(c_sig, c.shape, modo)) # d_j = c_{j-1} - U(c_j)
        c = c_sig
    return capas, c


def reconstruir_piramide(capas, residual, modo=BORDE):
    "Desde el nivel mas grueso: c_{j-1} = d_j + U(c_j)"
    c = residual
    for d in capas[::-1]:
        c = d + expandir(c, d.shape, modo)
    return c


def starlet(img, niveles=NIVELES, modo=BORDE):
    "Devuelve las capas [w_1, ..., w_J] (del tamaño de la imagen) y c_J"
    capas = []
    c = img
    for j in range(niveles):
        c_sig = suavizar(c, filtro_con_ceros(j).astype(img.dtype), modo) # c_j = h_j * c_{j-1}
        capas.append(c - c_sig) # w_j = c_{j-1} - c_j
        c = c_sig
    return capas, c


def reconstruir_starlet(capas, residual):
    "x = c_J + suma de las capas (se suma desde la mas gruesa)"
    c = residual
    for w in capas[::-1]:
        c = c + w
    return c


pir, pir_res = piramide_laplaciana(x)
sta, sta_res = starlet(x)
x_pir = reconstruir_piramide(pir, pir_res)
x_sta = reconstruir_starlet(sta, sta_res)

# Verificacion de la reconstruccion

x32 = x.astype(np.float32)
p32, pr32 = piramide_laplaciana(x32)
s32, sr32 = starlet(x32)
resultados['reconstruccion'] = {
    'piramide': {'rmse_float64': rmse(x, x_pir), 'max_abs_float64': float(np.abs(x_pir - x).max()),
                 'rmse_float32': rmse(x32, reconstruir_piramide(p32, pr32)),
                 'pixeles_exactos_float64': float(np.mean(x_pir == x))},
    'starlet': {'rmse_float64': rmse(x, x_sta), 'max_abs_float64': float(np.abs(x_sta - x).max()),
                'rmse_float32': rmse(x32, reconstruir_starlet(s32, sr32)),
                'pixeles_exactos_float64': float(np.mean(x_sta == x))},
    'eps_float64': float(np.finfo(np.float64).eps), 'eps_float32': float(np.finfo(np.float32).eps)}
print('Reconstruccion sin modificar coeficientes:')
print('representacion | RMSE float64 | max|error| | RMSE float32 | pixeles exactos')
for nom in ['piramide', 'starlet']:
    r = resultados['reconstruccion'][nom]
    print(f'{nom:14s} | {r["rmse_float64"]:.2e}     | {r["max_abs_float64"]:.2e}    | {r["rmse_float32"]:.2e}     | '
          f'{100 * r["pixeles_exactos_float64"]:.1f} %')


resultados['capas'] = {'piramide': [], 'starlet': []}
for nom, capas, res in [('piramide', pir, pir_res), ('starlet', sta, sta_res)]:
    for j, d in enumerate(capas + [res]):
        resultados['capas'][nom].append({'capa': f'{j + 1}' if j < NIVELES else 'residual', 'forma': list(d.shape),
                                         'coeficientes': int(d.size), 'max_abs': float(np.abs(d).max()),
                                         'desv_est': float(d.std()), 'energia': float(np.sum(d ** 2))})
    total = sum(c['coeficientes'] for c in resultados['capas'][nom])
    resultados['capas'][nom + '_total'] = total
    resultados['capas'][nom + '_redundancia'] = total / x.size
print('capa     | piramide: forma, max|d|, desv.    | starlet: forma, max|w|, desv.')
for cp, cs in zip(resultados['capas']['piramide'], resultados['capas']['starlet']):
    print(f'{cp["capa"]:8s} | {str(tuple(cp["forma"])):10s} {cp["max_abs"]:.4f} {cp["desv_est"]:.4f}       | '
          f'{str(tuple(cs["forma"])):10s} {cs["max_abs"]:.4f} {cs["desv_est"]:.4f}')
print(f'Coeficientes / pixeles: piramide {resultados["capas"]["piramide_redundancia"]:.3f}, '
      f'starlet {resultados["capas"]["starlet_redundancia"]:.3f}')

# Filtros con ceros y funciones equivalentes de cada escala (respuesta a un impulso centrado)
delta = np.zeros((257, 257))
delta[128, 128] = 1.0
sta_d, _ = starlet(delta)
pir_d, _ = piramide_laplaciana(delta[:256, :256])
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
marcas = ['o', 's', '^', 'D', 'v']
lineas = ['-', '--', '-.', ':', (0, (5, 1))]
for j in range(NIVELES):
    h = filtro_con_ceros(j)
    pos = np.arange(h.size) - h.size // 2
    ml, sl, bl = ax[0].stem(pos, h + 0.42 * j, bottom=0.42 * j, linefmt=f'C{j}-', markerfmt=f'C{j}{marcas[j]}')
    plt.setp(ml, ms=3.5)
    plt.setp(bl, color=f'C{j}', lw=0.6)
    ax[0].text(34, 0.42 * j + 0.12, f'j = {j + 1}: {h.size} muestras,\n{2 ** j - 1} cero(s) entre coef.', fontsize=7.5,
               color=f'C{j}', ha='right')
    ax[1].plot(np.arange(257) - 128, sta_d[j][128] / np.abs(sta_d[j][128]).max(), color=f'C{j}', ls=lineas[j],
               lw=1.6, label=f'w{j + 1}')
    paso = 2 ** j
    fila = pir_d[j][pir_d[j].shape[0] // 2]
    ax[2].plot(np.arange(fila.size) * paso - 128, fila / np.abs(pir_d[j]).max(), color=f'C{j}', ls=lineas[j],
               marker=marcas[j], ms=3.5, lw=1.2, label=f'd{j + 1} (1 coef. cada {paso} px)')
ax[0].set_yticks([])
ax[0].set_xlim(-34, 34)
ax[0].set_xlabel('posición (px)')
ax[0].set_title('Filtro B3 con ceros de cada escala (starlet)', fontsize=9)
for a, tit in zip(ax[1:], ['Starlet: respuesta de cada capa a un impulso (fila central)',
                           'Pirámide: respuesta de cada capa a un impulso (fila central)']):
    a.set_xlim(-70, 70)
    a.set_xlabel('posición en la imagen (px)')
    a.set_ylabel('coeficiente normalizado')
    a.set_title(tit, fontsize=9)
    a.grid(alpha=0.3)
    a.legend(fontsize=7.5)
plt.tight_layout()
guardar(fig, '01.png')


# Punto 1
#
# Para comparar, la capa j de las dos representaciones se muestra con la misma escala simetrica
# [-L_j, L_j], donde L_j es el percentil 99.5 de |coeficiente| de la capa j de la starlet. Los
# residuales se muestran en [0, 1]. Las capas de la piramide se muestran sin interpolar.

limites = [float(np.percentile(np.abs(w), 99.5)) for w in sta]
resultados['limites_visualizacion'] = limites
fig, ax = plt.subplots(2, NIVELES + 1, figsize=(19, 10.4), gridspec_kw={'hspace': 0.16, 'wspace': 0.05})
for fila, (nom, capas, res, letra) in enumerate([('Pirámide', pir, pir_res, 'd'), ('Starlet', sta, sta_res, 'w')]):
    for j in range(NIVELES):
        ax[fila, j].imshow(capas[j], cmap='gray', vmin=-limites[j], vmax=limites[j], interpolation='nearest')
        ax[fila, j].set_title(f'{nom}: {letra}{j + 1}  ({capas[j].shape[0]}×{capas[j].shape[1]})\n'
                              f'escala ±{limites[j]:.3f}', fontsize=9)
        ax[fila, j].axis('off')
    ax[fila, NIVELES].imshow(res, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ax[fila, NIVELES].set_title(f'{nom}: residual c{NIVELES}  ({res.shape[0]}×{res.shape[1]})\nescala [0, 1]',
                                fontsize=9)
    ax[fila, NIVELES].axis('off')
guardar(fig, '02.png')

# Las mismas capas en el recorte del roseton (la piramide se recorta en sus propias coordenadas)
f0, c0, l0 = RECORTES['roseton']
fig, ax = plt.subplots(2, NIVELES + 1, figsize=(19, 6.8))
for fila, (nom, capas, res, letra) in enumerate([('Pirámide', pir, pir_res, 'd'), ('Starlet', sta, sta_res, 'w')]):
    for j in range(NIVELES + 1):
        capa = capas[j] if j < NIVELES else res
        p = 2 ** j if (nom == 'Pirámide' and j < NIVELES) else (2 ** NIVELES if nom == 'Pirámide' else 1)
        zona = capa[f0 // p:(f0 + l0) // p, c0 // p:(c0 + l0) // p]
        if j < NIVELES:
            ax[fila, j].imshow(zona, cmap='gray', vmin=-limites[j], vmax=limites[j], interpolation='nearest')
            ax[fila, j].set_title(f'{nom}: {letra}{j + 1}  (recorte de {zona.shape[0]}×{zona.shape[1]} coef.)',
                                  fontsize=9)
        else:
            ax[fila, j].imshow(zona, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax[fila, j].set_title(f'{nom}: residual  ({zona.shape[0]}×{zona.shape[1]} coef.)', fontsize=9)
        ax[fila, j].axis('off')
plt.tight_layout()
guardar(fig, '03.png')



# Punto 2 
#
# En cada capa de detalle se anulan los coeficientes con |d_j| < T_j, con T_j = alfa * max|d_j|
# (el maximo es el de la propia capa). El residual no se modifica. Se reporta el porcentaje de
# coeficientes conservados por capa y el RMSE de la imagen reconstruida.

def umbral_duro(capas, alfa):
    nuevas, conservados = [], []
    for d in capas:
        T = alfa * np.abs(d).max()
        mascara = np.abs(d) >= T
        nuevas.append(d * mascara)
        conservados.append(float(100 * mascara.mean()))
    return nuevas, conservados


jj = np.arange(1, NIVELES + 1) # numero de cada capa de detalle (eje x de los graficos)
resultados['umbral'] = {}
rec_umbral = {}
print('Umbral duro: % de coeficientes conservados por capa')
print('alfa | representacion | capa 1 | capa 2 | capa 3 | capa 4 | capa 5 | total  | RMSE')
for alfa in ALFAS:
    pir_u, cons_p = umbral_duro(pir, alfa)
    sta_u, cons_s = umbral_duro(sta, alfa)
    rec_umbral[alfa] = {'piramide': reconstruir_piramide(pir_u, pir_res), 'starlet': reconstruir_starlet(sta_u, sta_res)}
    resultados['umbral'][str(alfa)] = {}
    for nom, capas_u, cons in [('piramide', pir_u, cons_p), ('starlet', sta_u, cons_s)]:
        n_cons = sum(int(np.count_nonzero(d)) for d in capas_u)
        n_tot = sum(d.size for d in capas_u)
        rec = rec_umbral[alfa][nom]
        info = {'conservados_por_capa': cons, 'conservados_total': 100 * n_cons / n_tot,
                'coeficientes_no_nulos': n_cons, 'rmse': rmse(x, rec), 'max_abs_error': float(np.abs(rec - x).max()),
                'rmse_roseton': rmse(recorte(x, 'roseton'), recorte(rec, 'roseton')),
                'fuera_de_rango': float(100 * np.mean((rec < 0) | (rec > 1)))}
        resultados['umbral'][str(alfa)][nom] = info
        print(f'{alfa:<4} | {nom:14s} | ' + ' | '.join(f'{v:6.2f}' for v in cons) +
              f' | {info["conservados_total"]:6.2f} | {info["rmse"]:.4f}')

fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
est_alfa = [dict(color='tab:green', marker='o'), dict(color='tab:purple', marker='s'), dict(color='tab:red', marker='^')]
for alfa, est in zip(ALFAS, est_alfa):
    r = resultados['umbral'][str(alfa)]
    ax[0].plot(jj, r['piramide']['conservados_por_capa'], ls='-', lw=1.8, label=f'Pirámide, α = {alfa}', **est)
    ax[0].plot(jj, r['starlet']['conservados_por_capa'], ls='--', lw=1.8, mfc='none', label=f'Starlet, α = {alfa}', **est)
ax[0].set_ylim(0, 100)
ax[0].set_xticks(jj)
ax[0].set_xlabel('capa de detalle j')
ax[0].set_ylabel('% de coeficientes conservados')
ax[0].set_title('Coeficientes conservados por capa (línea continua: pirámide; segmentada: starlet)', fontsize=9)
ax[0].grid(alpha=0.3, which='both')
ax[0].legend(fontsize=7.5, ncol=2)
ancho = 0.38
pos = np.arange(len(ALFAS))
ax[1].bar(pos - ancho / 2, [resultados['umbral'][str(a)]['piramide']['rmse'] for a in ALFAS], ancho,
          color='tab:blue', label='Pirámide Laplaciana')
ax[1].bar(pos + ancho / 2, [resultados['umbral'][str(a)]['starlet']['rmse'] for a in ALFAS], ancho,
          color='tab:orange', hatch='//', label='Starlet')
ax[1].set_xticks(pos)
ax[1].set_xticklabels([f'α = {a}' for a in ALFAS])
ax[1].set_ylabel('RMSE respecto de x')
ax[1].set_title('RMSE de la reconstrucción con umbral duro', fontsize=9)
ax[1].grid(alpha=0.3, axis='y')
ax[1].legend()
plt.tight_layout()
guardar(fig, '05.png')

fig, ax = plt.subplots(3, 1 + 2 * len(ALFAS), figsize=(22, 12.5), gridspec_kw={'height_ratios': [1.5, 1, 1]})
columnas = [('Original x', x)]
for alfa in ALFAS:
    for nom, tit in [('piramide', 'Pirámide'), ('starlet', 'Starlet')]:
        r = resultados['umbral'][str(alfa)][nom]
        columnas.append((f'{tit}, α = {alfa}\n{r["conservados_total"]:.1f} % coef., RMSE = {r["rmse"]:.4f}',
                         rec_umbral[alfa][nom]))
for j, (tit, img) in enumerate(columnas):
    mostrar(ax[0, j], img, tit, marcos=[('roseton', 'tab:red'), ('vitrales', 'tab:cyan')] if j == 0 else ())
    mostrar(ax[1, j], recorte(img, 'roseton'), 'recorte "rosetón"')
    mostrar(ax[2, j], recorte(img, 'vitrales'), 'recorte "vitrales"')
fig.suptitle('Reconstrucción con umbral duro T_j = α·max|d_j| en las 5 capas de detalle (escala [0, 1] común)',
             fontsize=12, y=0.93)
guardar(fig, '06.png')

# Mapa del error (reconstruida - original) en el recorte del roseton, con la misma escala
alfa = ALFAS[-1]
fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
mostrar(ax[0], recorte(rec_umbral[alfa]['piramide'], 'roseton'), f'Pirámide, α = {alfa} (recorte)')
mostrar(ax[1], recorte(rec_umbral[alfa]['starlet'], 'roseton'), f'Starlet, α = {alfa} (recorte)')
for a, nom, tit in [(ax[2], 'piramide', 'Pirámide'), (ax[3], 'starlet', 'Starlet')]:
    err = recorte(rec_umbral[alfa][nom] - x, 'roseton')
    im = a.imshow(err, cmap='coolwarm', vmin=-0.15, vmax=0.15, interpolation='nearest')
    a.set_title(f'{tit}: error (reconstruida − x), escala ±0.15', fontsize=9)
    a.axis('off')
    plt.colorbar(im, ax=a, fraction=0.046, pad=0.03)
plt.tight_layout()
guardar(fig, '07.png')


# Punto 3 
#
# Cada capa de detalle se multiplica por un factor g_j antes de reconstruir (el residual queda
# igual). Se usan las mismas ganancias en las dos representaciones:
#   'finas': realza las capas 1 y 2 (estructuras de 1 a 4 px)
#   'gruesas': realza las capas 4 y 5 (estructuras de 8 a 32 px)
# Si el resultado sale de [0, 1]: se reporta el porcentaje y se recorta solo para mostrar.

def aplicar_ganancias(capas, g):
    return [gj * d for gj, d in zip(g, capas)]


resultados['ganancias'] = {}
rec_gan = {}
print('Ganancias: configuracion | representacion | RMS del cambio | % fuera de [0, 1]')
for nom_g, g in GANANCIAS.items():
    rec_gan[nom_g] = {'piramide': reconstruir_piramide(aplicar_ganancias(pir, g), pir_res),
                      'starlet': reconstruir_starlet(aplicar_ganancias(sta, g), sta_res)}
    resultados['ganancias'][nom_g] = {'g': g}
    for nom in ['piramide', 'starlet']:
        rec = rec_gan[nom_g][nom]
        info = {'rms_cambio': rmse(x, rec), 'fuera_de_rango': float(100 * np.mean((rec < 0) | (rec > 1))),
                'min': float(rec.min()), 'max': float(rec.max()),
                'rms_cambio_roseton': rmse(recorte(x, 'roseton'), recorte(rec, 'roseton'))}
        resultados['ganancias'][nom_g][nom] = info
        print(f'{nom_g:8s} {g} | {nom:9s} | {info["rms_cambio"]:.4f} | {info["fuera_de_rango"]:.2f}')
    resultados['ganancias'][nom_g]['rms_diferencia_piramide_starlet'] = rmse(rec_gan[nom_g]['piramide'],
                                                                             rec_gan[nom_g]['starlet'])

fig, ax = plt.subplots(3, 5, figsize=(19, 14.5), gridspec_kw={'height_ratios': [1.5, 1, 1]})
columnas = [('Original x', x)]
for nom_g, g in GANANCIAS.items():
    for nom, tit in [('piramide', 'Pirámide'), ('starlet', 'Starlet')]:
        columnas.append((f'{tit}, escalas {nom_g}\ng = {g}', rec_gan[nom_g][nom]))
for j, (tit, img) in enumerate(columnas):
    mostrar(ax[0, j], img, tit, marcos=[('roseton', 'tab:red'), ('vitrales', 'tab:cyan')] if j == 0 else ())
    mostrar(ax[1, j], recorte(img, 'roseton'), 'recorte "rosetón"')
    mostrar(ax[2, j], recorte(img, 'vitrales'), 'recorte "vitrales"')
fig.suptitle('Reconstrucción con ganancias por capa (mismas ganancias en ambas representaciones)', fontsize=12, y=0.92)
guardar(fig, '08.png')

# Diferencia entre las dos representaciones con las mismas ganancias y un perfil a traves del roseton
fila_perfil = 135
cols = slice(60, 290)
fig, ax = plt.subplots(2, 3, figsize=(18, 8.6), gridspec_kw={'width_ratios': [1, 1, 1.5]})
for i, (nom_g, g) in enumerate(GANANCIAS.items()):
    dif = recorte(rec_gan[nom_g]['piramide'] - rec_gan[nom_g]['starlet'], 'roseton')
    cambio = recorte(rec_gan[nom_g]['starlet'] - x, 'roseton')
    im = ax[i, 0].imshow(cambio, cmap='coolwarm', vmin=-0.3, vmax=0.3, interpolation='nearest')
    ax[i, 0].set_title(f'Escalas {nom_g}: starlet − x (recorte "rosetón")', fontsize=9)
    plt.colorbar(im, ax=ax[i, 0], fraction=0.046, pad=0.03)
    im = ax[i, 1].imshow(dif, cmap='coolwarm', vmin=-0.3, vmax=0.3, interpolation='nearest')
    ax[i, 1].set_title(f'Escalas {nom_g}: pirámide − starlet (recorte "rosetón")', fontsize=9)
    plt.colorbar(im, ax=ax[i, 1], fraction=0.046, pad=0.03)
    ax[i, 0].axis('off')
    ax[i, 1].axis('off')
    ax[i, 2].plot(np.arange(cols.start, cols.stop), x[fila_perfil, cols], 'k-', lw=1.6, label='original x')
    ax[i, 2].plot(np.arange(cols.start, cols.stop), rec_gan[nom_g]['piramide'][fila_perfil, cols], '-',
                  color='tab:blue', lw=1.3, label='Pirámide')
    ax[i, 2].plot(np.arange(cols.start, cols.stop), rec_gan[nom_g]['starlet'][fila_perfil, cols], '--',
                  color='tab:orange', lw=1.3, label='Starlet')
    ax[i, 2].axhline(1, color='0.5', ls=':', lw=1)
    ax[i, 2].axhline(0, color='0.5', ls=':', lw=1)
    ax[i, 2].set_xlabel(f'columna (fila {fila_perfil})')
    ax[i, 2].set_ylabel('intensidad')
    ax[i, 2].set_title(f'Perfil horizontal a través del rosetón, escalas {nom_g} (g = {g})', fontsize=9)
    ax[i, 2].grid(alpha=0.3)
    ax[i, 2].legend(fontsize=8)
plt.tight_layout()
guardar(fig, '09.png')


# Desplazamiento de un pixel (pregunta guiada) 
#
# Se desplaza la imagen s pixeles en horizontal y se vuelve a descomponer. Para que el borde no
# influya, en este experimento el desplazamiento es circular (np.roll) y las convoluciones usan
# borde periodico ('wrap'). Si la representacion es invariante al desplazamiento, la capa de la
# imagen desplazada es la capa original desplazada y su energia no cambia.
#   - capa 1 (mismo tamaño en ambas): diferencia relativa entre d_1(S x) y S d_1(x)
#   - todas las capas: cambio relativo de la energia de la capa

DESPLAZAMIENTOS = [1, 2, 4, 8, 16, 32]
pir_w, _ = piramide_laplaciana(x, modo='wrap')
sta_w, _ = starlet(x, modo='wrap')
resultados['desplazamiento'] = {}
print('Desplazamiento s | piramide: dif. rel. capa 1 y cambio de energia por capa (%) | starlet: idem')
for s in DESPLAZAMIENTOS:
    xs = np.roll(x, s, axis=1)
    pir_s, _ = piramide_laplaciana(xs, modo='wrap')
    sta_s, _ = starlet(xs, modo='wrap')
    info = {}
    for nom, capas0, capas_s in [('piramide', pir_w, pir_s), ('starlet', sta_w, sta_s)]:
        dif1 = np.linalg.norm(capas_s[0] - np.roll(capas0[0], s, axis=1)) / np.linalg.norm(capas0[0])
        energia = [float(100 * abs(np.sum(a ** 2) - np.sum(b ** 2)) / np.sum(b ** 2)) for a, b in zip(capas_s, capas0)]
        # capas que coinciden exactamente con la original desplazada (solo si s es multiplo del paso de la capa)
        iguales = []

        for j, (a, b) in enumerate(zip(capas_s, capas0)):
            paso = 2 ** j if nom == 'piramide' else 1
            iguales.append(bool(s % paso == 0 and np.allclose(a, np.roll(b, s // paso, axis=1), atol=1e-12)))
        info[nom] = {'dif_rel_capa1': float(dif1), 'cambio_energia_pct': energia, 'capa_equivariante': iguales}
    # efecto sobre un procesamiento: umbral duro (alfa mayor) de la imagen desplazada vs. resultado desplazado

    for nom, capas0, capas_s in [('piramide', pir_w, pir_s), ('starlet', sta_w, sta_s)]:
        if nom == 'piramide':
            r0 = reconstruir_piramide(umbral_duro(capas0, ALFAS[-1])[0], piramide_laplaciana(x, modo='wrap')[1], 'wrap')
            rs = reconstruir_piramide(umbral_duro(capas_s, ALFAS[-1])[0], piramide_laplaciana(xs, modo='wrap')[1], 'wrap')
        else:
            r0 = reconstruir_starlet(umbral_duro(capas0, ALFAS[-1])[0], starlet(x, modo='wrap')[1])
            rs = reconstruir_starlet(umbral_duro(capas_s, ALFAS[-1])[0], starlet(xs, modo='wrap')[1])
        info[nom]['rms_umbral_desplazado'] = rmse(np.roll(r0, s, axis=1), rs)
    resultados['desplazamiento'][str(s)] = info
    print(f'{s:2d} | {info["piramide"]["dif_rel_capa1"]:.3f} ' +
          ' '.join(f'{v:6.2f}' for v in info['piramide']['cambio_energia_pct']) +
          f' | {info["starlet"]["dif_rel_capa1"]:.1e} ' +
          ' '.join(f'{v:.1e}' for v in info['starlet']['cambio_energia_pct']))
    print(f'     RMS entre umbral(S x) y S umbral(x), alfa = {ALFAS[-1]}: piramide '
          f'{info["piramide"]["rms_umbral_desplazado"]:.2e}, starlet {info["starlet"]["rms_umbral_desplazado"]:.2e}')

# Coeficientes de un impulso en dos posiciones vecinas (una fila de cada capa)
d0 = np.zeros((256, 256))
d0[128, 128] = 1.0
d1 = np.roll(d0, 1, axis=1)
pA, _ = piramide_laplaciana(d0, modo='wrap')
pB, _ = piramide_laplaciana(d1, modo='wrap')
sA, _ = starlet(d0, modo='wrap')
sB, _ = starlet(d1, modo='wrap')
fig, ax = plt.subplots(2, 4, figsize=(19, 7.6))
for k, j in enumerate([1, 2, 3, 4]):
    paso = 2 ** j
    pos = np.arange(256 // paso) * paso
    ax[0, k].plot(pos, pA[j][128 // paso], 'o-', color='tab:blue', lw=1.4, ms=4, label='impulso en la columna 128')
    ax[0, k].plot(pos, pB[j][128 // paso], 's--', color='tab:red', lw=1.4, ms=4, mfc='none',
                  label='impulso en la columna 129')
    ax[0, k].set_title(f'Pirámide: d{j + 1} (un coeficiente cada {paso} px)', fontsize=9)
    ax[1, k].plot(np.arange(256), sA[j][128], '-', color='tab:blue', lw=1.4, label='impulso en la columna 128')
    ax[1, k].plot(np.arange(256), sB[j][128], '--', color='tab:red', lw=1.4, label='impulso en la columna 129')
    ax[1, k].set_title(f'Starlet: w{j + 1} (un coeficiente por px)', fontsize=9)
    for a in ax[:, k]:
        a.set_xlim(128 - 5 * paso, 128 + 5 * paso + 1)
        a.set_xlabel('posición en la imagen (px)')
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
ax[0, 0].set_ylabel('coeficiente')
ax[1, 0].set_ylabel('coeficiente')
plt.tight_layout()
guardar(fig, '10.png')



with open(os.path.join(CARPETA_RES, 'p1_resultados.json'), 'w', encoding='utf-8') as f:
    json.dump(resultados, f, indent=2, ensure_ascii=False)
print('Fin')
