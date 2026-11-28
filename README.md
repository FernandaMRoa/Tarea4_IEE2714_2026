# Tarea 4 — IEE2714 Fundamentos de Procesamiento de Imágenes (2° 2026)

**Representaciones multiescala y compresión HDR con recuperación de color**

Este repositorio contiene el código completo de la Tarea 4. Cada pregunta está resuelta en un
script independiente de Python que genera todas las figuras y los valores numéricos usados en el
informe.

## Estructura

```
Tarea4_IEE2714_2026/
├── p1.py                  Pregunta 1: pirámide Laplaciana y transformada starlet
├── p2.py                  Pregunta 2: compresión HDR (homomórfico y Durand) y recuperación de color
├── requirements.txt       dependencias
├── imagenes/              imágenes HDR de entrada (formato Radiance .hdr)
│   ├── memorial.hdr       Memorial Church, 768x512 (Pregunta 1 y Pregunta 2)
│   └── belgium.hdr        hall con puertas hacia un patio al sol, 769x1025 (Pregunta 2)
├── figuras/               figuras generadas (p1/, p2/)
└── resultados/            métricas generadas (p1_resultados.json, p2_resultados.json)
```

## Instalación

Se probó con Python 3.10 o superior.

```bash
pip install -r requirements.txt
```

`opencv-python` se usa para leer los archivos `.hdr` y, en la Pregunta 2, para el filtro bilateral
del método de Durand. En la Pregunta 1 no se usan funciones externas que calculen una pirámide
Laplaciana, una transformada starlet o una transformada wavelet: la descomposición y la
reconstrucción están escritas en el código (solo se usa `scipy.ndimage.convolve1d` para convolucionar).

## Ejecución y reproducción de las figuras

Los scripts usan rutas relativas, así que deben ejecutarse **desde la carpeta raíz del repositorio**:

```bash
python p1.py
python p2.py
```

Cada script:
- guarda sus figuras en `figuras/p1/` o `figuras/p2/` (no se muestran en pantalla; para verlas,
  cambiar `MOSTRAR = True` al inicio del script),
- guarda todos los números citados en el informe en `resultados/*.json`,
- imprime en la consola las tablas principales.

Ningún experimento tiene componentes aleatorias, por lo que los resultados son reproducibles.
Tiempo aproximado: P1 ~10 s, P2 ~30 s.

## Pregunta 1 — Pirámide Laplaciana y starlet (`p1.py`)

Se usa la luminancia `Y = 0.177R + 0.813G + 0.011B` de `memorial.hdr`, comprimida con una
compresión logarítmica global y normalizada a [0, 1]. Sobre ella se calculan dos representaciones
de 5 capas de detalle más un residual, ambas con el filtro B3-spline `h = [1, 4, 6, 4, 1]/16` y
borde reflejado:

- **Pirámide Laplaciana** (decimada): `d_j = c_{j-1} − U(c_j)`, con `c_j = R(c_{j-1})`.
  `R` suaviza y toma una de cada dos filas y columnas; `U` inserta ceros y suaviza con `2h`.
- **Starlet** (algoritmo à trous, no decimada): `w_j = c_{j-1} − c_j`, con `c_j = h_j * c_{j-1}`,
  donde `h_j` es el filtro B3 con `2^(j-1) − 1` ceros entre coeficientes.

Parámetros configurables al inicio del script:

| Parámetro | Descripción | Valor |
|---|---|---|
| `NIVELES` | capas de detalle (más el residual) | `5` |
| `BORDE` | extensión de bordes de las convoluciones | `'mirror'` |
| `ALFAS` | umbral duro relativo `T_j = α·max\|d_j\|` | `[0.02, 0.05, 0.15]` |
| `GANANCIAS` | factores por capa: escalas finas y escalas gruesas | `[3, 2, 1, 1, 1]`, `[1, 1, 1, 2, 3]` |
| `RECORTES` | recortes ampliados (fila, columna, lado) | rosetón y vitrales |

| Figura | Contenido |
|---|---|
| `00.png` | luminancia, imagen de trabajo normalizada, recortes e histograma |
| `01.png` | filtros con ceros de la starlet y respuesta de cada capa a un impulso |
| `02.png`, `03.png` | capas de detalle y residual de ambas representaciones (punto 1) |
| `05.png`, `06.png`, `07.png` | umbral duro: coeficientes conservados, reconstrucciones y error (punto 2) |
| `08.png`, `09.png` | ganancias por capa: reconstrucciones, diferencias y perfil (punto 3) |
| `10.png` | pregunta guiada: respuesta a un impulso desplazado un píxel |

## Pregunta 2 — Compresión HDR y recuperación de color (`p2.py`)

A `memorial.hdr` y `belgium.hdr` se les comprime la luminancia con dos métodos, con parámetros fijos:

- **Filtro homomórfico**: `ln → DFT → H(u,v) → DFT inversa → exp`, con `γH = 1.5`, `γL = 0.25`,
  `D0 = 40`, `c = 1`, y reescalado por percentiles (0.5 y 99).
- **Método de Durand**: `log10 Y = base + detalle`, con la base obtenida con un filtro bilateral
  (`σs = 2 %` del lado mayor, `σr = 0.4`) y comprimida a un contraste de 30.

El color se reconstruye con la razón de luminancia `C' = Y'·(C / (Y + ε))^β` para cada canal
`C ∈ {R, G, B}`, con `ε = 10⁻⁶` y `β = 0.5, 0.75, 1, 1.5`. El resultado se recorta a [0, 1] y se
despliega con corrección gamma 2.2. Como imagen de comparación, los mismos métodos se aplican por
separado a R, G y B.

| Figura | Contenido |
|---|---|
| `00.png` | imágenes originales, compresión logarítmica global e histogramas de log10(Y) |
| `01.png` | luminancia comprimida con cada método |
| `02_beta_memorial.png`, `02_beta_belgium.png` | reconstrucción de color con cada β (punto 1) |
| `03_recortes_memorial.png`, `03_recortes_belgium.png` | recortes con colores intensos y con transición de iluminación (punto 3) |
| `04.png` | R, G y B procesados por separado frente a separar luminancia y color |
