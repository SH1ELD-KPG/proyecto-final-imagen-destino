# Comparación de opiniones: imagen proyectada e imagen percibida

`proyecto_final.py` compara textos de distintas fuentes: lo que una organización comunica y lo que las personas escriben en reseñas, comentarios o encuestas. A partir de archivos CSV con texto en español, identifica tópicos, calcula similitudes entre fuentes, detecta valores atípicos y genera un tablero HTML que abre sin conexión. También analiza sentimiento y menciones de precio.

Puede aplicarse al turismo, a productos, a servicios o a otros temas. Para estudiar la imagen proyectada y la percibida, etiqueta por separado los textos de la organización y los de los usuarios. El programa compara esas fuentes; no asigna automáticamente cuál cumple cada papel.

## Instalación

Se probó con Python 3.12. La instalación requiere internet una sola vez para descargar los paquetes y modelos; después todo el análisis se ejecuta completamente sin red.

En Spyder, selecciona como intérprete el Python del entorno donde instalaste los paquetes: **Preferencias → Intérprete de Python → Usar el siguiente intérprete** y elige `.venv/bin/python` dentro de esta carpeta. Para Spyder 6.1.8, instala también `spyder-kernels==3.1.6` e `ipython==9.17.1` en ese entorno; después abre una consola nueva. Si la consola muestra Python 3.14, sigue usando otro entorno y no encontrará `gensim` aunque ya esté instalado en `.venv`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install 'spyder-kernels==3.1.6' 'ipython==9.17.1'
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
python -c "from transformers import pipeline; pipeline('sentiment-analysis', model='nlptown/bert-base-multilingual-uncased-sentiment')"
```

El modelo de spaCy `es_core_news_md` se instala automáticamente con `requirements.txt`.

---

## Cómo usar tus propios textos

Puedes analizar textos en español de productos, servicios, instituciones o redes sociales. La entrada puede ser **un archivo CSV**, **varios CSV** o **una carpeta** con archivos `.csv`. Con una fuente obtienes sus tópicos y demás análisis; con varias también puedes compararlas.

### Estructura que deben tener los archivos CSV

1. **Formato del archivo**: texto separado por comas (`.csv`), codificado en **UTF-8** (con o sin BOM de Excel, y respaldo automático `latin-1`), **con o sin fila de encabezado** en la primera línea. Si una reseña contiene comas, comillas o saltos de línea, debe ir encerrada entre comillas dobles (`"..."`).
2. **Columna de texto (obligatoria, en cualquier posición)**:
   - Si el CSV **tiene encabezado**, el programa muestra todos los encabezados para que elijas cuál contiene las reseñas (por número o por nombre, ej. `comentario`, `resena`, `opinion`), o puedes indicarlo directo con `--texto`.
   - Si el CSV **no tiene encabezado**, el programa numera las columnas como **`Columna 1`**, **`Columna 2`**, **`Columna 3`**, … (conservando la primera fila como dato) y te permite elegir en cuál está el texto (`1`, `2`, `3` o `Columna 1`, `columna dos`, etc.).
3. **Columna de fuente, producto o categoría (opcional)**:
   - Puedes elegir qué columna indica la tienda, producto o plataforma, o elegir `0` (ninguna) para que el programa tome automáticamente el nombre del archivo (ej. `resenas_amazon`) como etiqueta de fuente.
4. **Columna opcional `id_documento`**:
   - Si tu CSV incluye `id_documento` sin valores vacíos ni repetidos, conserva esos identificadores en las tablas y en el tablero; de lo contrario los genera automáticamente (`Fuente-1`, `Fuente-2`, …).
   - Cualquier otra columna adicional (`fecha`, `estrellas`, `autor`, `sku`) puede permanecer en el CSV sin causar errores.
5. **Requisitos mínimos de cantidad y longitud**:
   - Cada reseña debe tener **al menos 3 palabras** tras limpiar repeticiones de caracteres.
   - El conjunto total debe reunir **al menos 10 documentos válidos** (y al menos 8 con palabras útiles para extraer tópicos).

#### Ejemplo 1: CSV de reseñas de un producto con una sola fuente (`resenas_amazon.csv`)

```csv
comentario,estrellas
"Excelente calidad de sonido, la batería dura todo el día y el precio vale cada peso.",5
"Llegó rápido pero el cable de carga falló a la segunda semana.",2
"Buen material por lo que cuesta, aunque el estuche es algo grande.",4
```

#### Ejemplo 2: CSV comparando varias tiendas, productos o canales (`comparativa_servicio.csv`)

| id_documento | tienda | texto | fecha |
| --- | --- | --- | --- |
| AMZ-01 | Amazon | El envío llegó al día siguiente y el empaque venía impecable. | 2026-05 |
| ML-01 | MercadoLibre | Muy buen precio con descuento, aunque tardaron en responder dudas. | 2026-06 |
| WEB-01 | Tienda_Oficial | La garantía cubrió el cambio sin costo adicional. | 2026-06 |

---

## Cómo ejecutar el programa y elegir la columna de texto

Tienes **tres maneras** de ejecutar el análisis: mediante el **menú interactivo** en consola/Spyder, desde la **terminal con banderas**, o cambiando las rutas por defecto en `proyecto_final.py`.

### Opción 1. Menú interactivo al ejecutar `proyecto_final.py` (Spyder, VS Code o terminal)

Al ejecutar `python proyecto_final.py` sin argumentos (o pulsar **Run** en Spyder), aparece un asistente en consola con dos opciones:

1. **`[1]` Prueba predeterminada**: ejecuta directamente los CSV de demostración incluidos en `data/` y guarda el tablero en `salidas_ejemplo/` (basta con presionar **Enter**).
2. **`[2]` Elegir CSV y columna de texto**:
   - Pegas o escribes la ruta de tu archivo `.csv` o carpeta.
   - El asistente muestra la primera fila y sugiere automáticamente si tiene encabezado o no (`s/n`).
   - **Si tiene encabezado**, lista cada encabezado con un ejemplo real (`[1] id`, `[2] comentario`, `[3] estrellas`) para que elijas cuál analizar.
   - **Si no tiene encabezado**, numera las columnas como **`[1] Columna 1`**, **`[2] Columna 2`**, **`[3] Columna 3`**, … sin perder la primera fila y te da a elegir en cuál está el texto.

### Opción 2. En el código de `proyecto_final.py` (líneas exactas)

Si deseas modificar la configuración predeterminada dentro del código (`asistente_inicio` y `argumentos`, **líneas 1986–2062**):

```python
# Líneas 1988-1992 de proyecto_final.py (prueba predeterminada [1])
    args_prueba = [
        '--csv', str(carpeta / 'data'), '--texto', 'texto', '--fuente', 'fuente',
        '--titulo', 'Comparación de opiniones: imagen proyectada y percibida (ejemplo)',
        '--salida', str(carpeta / 'salidas_ejemplo'),
    ]
```

| Líneas en `proyecto_final.py` | Qué controla | Cómo adaptarlo a tus datos |
| --- | --- | --- |
| **Líneas 1988–1992** (`args_prueba`) | Prueba predeterminada `[1]` | Cambia `str(carpeta / 'data')`, `'texto'`, `'fuente'`, `'--titulo'` o `'salidas_ejemplo'` si quieres fijar tus propios archivos como opción `[1]`. |
| **Líneas 2040–2059** (`argumentos`) | Banderas y valores por defecto de CLI | Define `--texto` (línea 2043), `--fuente` (línea 2047), `--con-encabezado` / `--sin-encabezado` (líneas 2051–2052), `--elegir-columna` (línea 2053), `--paleta` (línea 2055), `--contaminacion` (línea 2057), `--z-score` (línea 2058) y `--umbral-precio` (línea 2059). |
| **Líneas 38–51** *(opcional)* | Vocabulario de dominio | En la **línea 38** (`CONCEPTO`) está la frase ancla de precios/valor; en la **línea 39** (`VACIAS`) puedes añadir el nombre de tu marca o producto para que no domine todos los tópicos; en las **líneas 46–51** (`LEXICO_PRECIO`) puedes agregar monedas o términos específicos de costo. |
| **Líneas 1495–1498** *(opcional)* | Nombres visibles de fuentes | Diccionario `etiquetas_conocidas` para dar formato legible a claves cortas de fuentes. |

*(Si prefieres ejecutar con `./ejecutar_ejemplo.sh`, la ruta de entrada y las columnas también pueden editarse en la **línea 6** de `ejecutar_ejemplo.sh`).*

### Opción 3. Desde la terminal (con o sin encabezado)

```bash
# Menú interactivo (permite elegir [1] prueba predeterminada o [2] tu propio CSV y su columna)
python proyecto_final.py

# Corrida directa de demostración sin preguntas
./ejecutar_ejemplo.sh

# Elegir interactivamente la columna de cualquier CSV desde terminal
python proyecto_final.py --csv resenas_amazon.csv

# Indicando directamente el encabezado de la columna de texto
python proyecto_final.py --csv resenas_amazon.csv --texto comentario --titulo "Reseñas de audífonos inalámbricos" --paleta okabe_ito --salida salidas_producto

# CSV SIN encabezado (eligiendo por número de columna: 1, 2, 3... o "Columna 2")
python proyecto_final.py --csv resenas_sin_header.csv --sin-encabezado --texto 2 --salida salidas_sin_header

# Comparando varias tiendas o categorías en un CSV unificado
python proyecto_final.py --csv comparativa_servicio.csv --texto texto --fuente tienda --titulo "Evaluación por canal de venta" --salida salidas_canales
```

---

## Salidas y tablero interactivo

Abre `salidas/tablero.html` (o `salidas_ejemplo/tablero.html` tras la corrida de ejemplo) en cualquier navegador. El tablero funciona 100 % sin conexión e incluye cinco pestañas con guías sencillas de lectura en cada gráfica y nueve opciones de accesibilidad visual (paletas para daltonismo y tres modos de alto contraste WCAG AAA):

1. **Resumen**: fichas cuantitativas globales y por fuente de todo el corpus.
2. **Valores atípicos**: votación por consenso (Isolation Forest + z-score), mapa PCA / puntuaciones y nubes SVG interactivas de unigramas, bigramas y trigramas.
3. **Sentimiento y tópicos**: polaridad por fuente, tópicos descubiertos en el corpus con BERTopic, proyección LDA guiada, nubes o mapas por sentimiento y **las 10 reseñas más cercanas y las 10 más lejanas al centroide promedio de cada tópico**.
4. **Comparación de tópicos y fuentes**: comparación libre entre cualquier par de fuentes o frente al promedio general del corpus (pesos temáticos, diferencias, polaridad, similitud coseno, mapa PCA y **las 10 reseñas más cercanas y más lejanas al centroide de cada tópico**).
5. **Precio, valor y costo**: dispersión de similitud contra polaridad filtrable por fuente, las 10 reseñas más cercanas al concepto por fuente, frecuencia, tono y vocabulario monetario.

## Contacto

Axel Uriel Espitia Lara · axel.uriel.lara@outlook.com

Estudiante de Ingeniería en Datos e Inteligencia Artificial en la Universidad de Guanajuato.
