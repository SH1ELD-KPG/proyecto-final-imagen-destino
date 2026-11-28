#!/usr/bin/env python3
"""Análisis integral de reseñas y textos en español (atípicos, sentimiento, tópicos y precio/valor), sin servicios externos."""
import argparse
import base64
import json
import os
import re
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
import spacy
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from hdbscan import HDBSCAN
from PIL import ImageFont
from plotly.offline import get_plotlyjs
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from transformers import logging as avisos_transformers
from transformers import pipeline
from umap import UMAP
from wordcloud import WordCloud

CONCEPTO = 'El precio, el costo monetario, el valor por dinero, relación calidad-precio, si es caro o barato, tarifas, descuentos y presupuesto.'
VACIAS = set('foto post link seguir sub foro upvote http https www com resena opinion comentario usuario cliente'.split())
PATRONES = {('NOUN', 'ADJ'): 'Sustantivo + adjetivo', ('VERB', 'NOUN'): 'Verbo + sustantivo'}
TIPOS_NUBE = ('Unigrama', 'Sustantivo + adjetivo', 'Verbo + sustantivo', 'Trigrama')
PALETAS_DISPONIBLES = (
    'original', 'okabe_ito', 'cividis', 'viridis', 'plasma', 'paul_tol',
    'alto_oscuro', 'alto_claro', 'alto_monocromo',
)
LEXICO_PRECIO = {
    'entrada', 'entradas', 'tarifa', 'tarifas', 'costo', 'costos', 'precio', 'precios',
    'valor', 'barato', 'barata', 'caro', 'cara', 'gratis', 'cobro', 'pagar', 'pago',
    'pesos', 'dolares', 'euros', 'descuento', 'descuentos', 'oferta', 'ofertas',
    'economica', 'economicas', 'economico', 'economicos', 'accesible', 'reembolso',
}

REPETICION_LARGA = re.compile(r'(?i)\b[^\W_]*([a-záéíóúñ])\1{2,}[^\W_]*\b')
REPETICION_BREVE = re.compile(r'(?i)([a-záéíóúñ])\1+')

PLANTILLA_TABLERO = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title><!-- TITULO --></title>
<style>
@font-face{font-family:NubeMono;src:url(data:font/ttf;base64,<!-- FUENTE NUBE -->) format("truetype");}
*{box-sizing:border-box}
:root{
 color-scheme:var(--esquema,dark);
 --bg:#101923;--bg-nav:#15212e;--bg-hover:#263644;--bg-card:#192938;--bg-panel:#172634;--bg-cita:#1a2a3a;--bg-input:#202e3c;
 --fg:#f4f6f9;--fg-head:#e5f3f5;--fg-entradilla:#c8d5df;--fg-label:#cbd7e3;--fg-nota:#afbfcc;--fg-th:#b7d8e3;
 --acento:#89e6cd;--acento-borde:#71dabd;--borde:#445361;--borde-celda:#364657;--borde-input:#657b91;
 --c1:#72d8c2;--c2:#f3b85b;--c3:#68bdec;--c4:#bd9bff
}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 "Instrument Sans",system-ui,sans-serif}
main,header{max-width:1180px;margin:auto;padding:20px clamp(16px,4vw,54px)}
header{border-bottom:1px solid var(--borde);display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px 24px;color:var(--fg-head);font-weight:650}
.titulo-cabecera{display:grid;gap:2px}
header small{font-weight:450;color:var(--fg-nota)}
.control-accesibilidad{display:grid;gap:4px;font-weight:500;font-size:.92rem}
.fila-paleta{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.muestra-paleta{display:inline-flex;gap:4px;align-items:center;padding:4px 7px;border-radius:999px;background:var(--bg-panel);border:1px solid var(--borde)}
.muestra-paleta i{width:12px;height:12px;border-radius:50%;display:inline-block;border:1px solid var(--borde)}
.estado-paleta{font-size:.82rem;color:var(--fg-nota)}
h1,h2,h3{line-height:1.15}
h1{font-family:"Bricolage Grotesque",system-ui,sans-serif;font-size:clamp(2.15rem,4.8vw,3.7rem);letter-spacing:-.035em;max-width:25ch;line-height:1.08;margin:.2em 0}
h2{margin:0 0 16px}
section{margin:34px 0;padding-top:16px;border-top:1px solid var(--borde)}
p{max-width:85ch}
.metricas,.filtros{display:flex;gap:16px;flex-wrap:wrap}
.metricas{margin:24px 0}
.metricas div{flex:1 1 190px;background:var(--bg-panel);border-left:3px solid var(--acento-borde);padding:12px 16px}
.metricas b{display:block;font-size:1.9rem}
.filtros{margin:14px 0}
label{display:grid;gap:4px;color:var(--fg-label)}
select{max-width:100%;font:inherit;background:var(--bg-input);color:var(--fg);border:1px solid var(--borde-input);border-radius:5px;padding:5px 12px}
#mapa{width:100%;height:480px}
.cita{background:var(--bg-cita);padding:14px 18px;overflow-wrap:anywhere;border-radius:6px}
.tabla{overflow-x:auto}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:8px 10px;border-bottom:1px solid var(--borde-celda)}
td:first-child,th:first-child{text-align:left}
th{color:var(--fg-th);font-size:.92rem}
summary{cursor:pointer;color:var(--acento)}
small{color:var(--fg-nota)}
.listas{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:20px}
.listas ol{padding-left:22px}
.listas li{padding:3px}
.listas span{float:right;color:var(--acento)}
.navegacion{background:var(--bg-nav);border-bottom:1px solid var(--borde)}
.pestanas{max-width:1180px;margin:auto;padding:0 clamp(16px,4vw,54px);display:flex;overflow-x:auto;gap:5px;scrollbar-width:thin}
.pestanas a{color:var(--fg-label);text-decoration:none;white-space:nowrap;padding:13px 14px;border-bottom:3px solid transparent}
.pestanas a:hover,.pestanas a:focus-visible{color:var(--fg);background:var(--bg-hover)}
.pestanas a[aria-current]{color:var(--acento);border-color:var(--acento-borde);font-weight:650}
main{padding-top:32px;padding-bottom:65px}
.panel[hidden],[hidden]{display:none!important}
.entradilla{font-size:1.12rem;color:var(--fg-entradilla);max-width:73ch}
.hallazgos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}
.hallazgos article{padding:18px 20px;background:var(--bg-card);border-radius:8px;border-top:3px solid var(--c1)}
.hallazgos article:nth-child(2){border-color:var(--c2)}
.hallazgos article:nth-child(3){border-color:var(--c3)}
.hallazgos article:nth-child(4){border-color:var(--c4)}
.hallazgos h3{margin:0;font-size:1.13rem}
.hallazgos p{margin:.65em 0 0}
.ficha-datos{margin:.65em 0 0;padding:0;list-style:none;display:grid;gap:6px;font-size:.93rem;font-variant-numeric:tabular-nums}
.ficha-datos li{padding:5px 0;border-bottom:1px solid var(--borde-celda);line-height:1.42}
.ficha-datos li:last-child{border-bottom:none;padding-bottom:0}
.ficha-datos b{color:var(--fg-th)}
.sublista-fuentes{display:grid;gap:2px;margin-top:3px;padding-left:8px;border-left:2px solid var(--borde)}
.hallazgos .ir-seccion{display:inline-block;margin-top:.75em;font-size:.92rem;font-weight:650}
.metodo{max-width:86ch}
.metodo li{padding-left:.25em;margin:0 0 .6em}
.compacta{max-width:840px}
.compacta tbody tr:nth-child(odd){background:var(--bg-panel)}
.compacta th:first-child,.compacta td:first-child{min-width:140px}
.temas th,.temas td{text-align:left}
.nota{color:var(--fg-nota);font-size:.94rem}
.panel>details{margin-top:16px}
.panel:focus{outline:none}
a{color:var(--acento)}
#mapaSentimiento{width:100%;height:520px}
.nubes-sentimiento{display:grid;gap:24px}
.nube-panel{background:var(--bg-panel);border:1px solid var(--borde);border-radius:8px;padding:16px;min-width:0}
.nube-panel svg{width:100%;height:auto;display:block}
.nube-panel svg text{cursor:pointer;font-family:NubeMono,monospace}
.nube-panel svg text:hover,.nube-panel svg text:focus{fill:var(--fg)!important;outline:none;text-decoration:underline;font-weight:700}
.evidencia-nube{max-height:270px;overflow:auto;border-top:1px solid var(--borde);margin-top:12px}
.evidencia-nube li{padding:8px;overflow-wrap:anywhere}
.evidencia-nube p{margin:8px}
.cita-lda{max-height:280px;overflow:auto}
.guia-precio{background:var(--bg-panel);border:1px solid var(--borde);border-radius:8px;padding:16px 20px;margin:18px 0}
.guia-precio h2{font-size:1.18rem;margin:0 0 8px}
.guia-precio ul{margin:8px 0 14px;padding-left:20px;max-width:84ch}
.guia-precio li{margin:0 0 6px}
.cuadrantes-precio{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:10px}
.cuadrantes-precio div{background:var(--bg-card);padding:12px 14px;border-radius:6px;border-left:4px solid var(--c1)}
.cuadrantes-precio div:nth-child(2){border-left-color:var(--acento-borde)}
.cuadrantes-precio div:nth-child(3){border-left-color:var(--c2)}
.cuadrantes-precio div:nth-child(4){border-left-color:var(--borde-input)}
.cuadrantes-precio strong{display:block;margin-bottom:3px}
:root[data-contraste="alto"] header,:root[data-contraste="alto"] .navegacion,:root[data-contraste="alto"] section,:root[data-contraste="alto"] .evidencia-nube{border-width:2px}
:root[data-contraste="alto"] select,:root[data-contraste="alto"] .cita,:root[data-contraste="alto"] .nube-panel,:root[data-contraste="alto"] .muestra-paleta,:root[data-contraste="alto"] .guia-precio{border:2px solid var(--borde)}
:root[data-contraste="alto"] .cuadrantes-precio div{border:2px solid var(--borde);border-left-width:6px}
:root[data-contraste="alto"] .hallazgos article{border:2px solid var(--borde);border-top:6px solid var(--c1)}
:root[data-contraste="alto"] .hallazgos article:nth-child(2){border-top-color:var(--c2)}
:root[data-contraste="alto"] .hallazgos article:nth-child(3){border-top-color:var(--c3)}
:root[data-contraste="alto"] .hallazgos article:nth-child(4){border-top-color:var(--c4)}
:root[data-contraste="alto"] .metricas div{border:2px solid var(--borde);border-left:6px solid var(--acento-borde)}
:root[data-contraste="alto"] th{border-bottom:2px solid var(--borde);font-weight:700}
:root[data-contraste="alto"] .pestanas a[aria-current]{border-bottom-width:4px;text-decoration:underline;text-underline-offset:5px}
:root[data-contraste="alto"] a,:root[data-contraste="alto"] summary{text-decoration:underline;font-weight:650}
:root[data-contraste="alto"] *:focus-visible{outline:3px solid var(--acento)!important;outline-offset:2px}
@media(max-width:700px){.hallazgos,.cuadrantes-precio{grid-template-columns:1fr}main{padding-top:20px}.pestanas{flex-wrap:wrap;gap:0}.pestanas a{font-size:.9rem;padding:7px 8px}#mapa{height:400px}.metricas div{flex:1 1 125px}.control-accesibilidad{width:100%}}
</style><!-- PLOTLY --></head>
<body><header><div class="titulo-cabecera"><span id="tituloCabecera"><!-- TITULO --></span><small>Tópicos y similitudes entre fuentes</small></div>
<div class="control-accesibilidad"><label for="paletaColor">Accesibilidad visual (paleta y contraste)</label><div class="fila-paleta"><select id="paletaColor">
<optgroup label="Estándar y daltonismo">
<option value="original">Predeterminada (marina oscura)</option>
<option value="okabe_ito">Okabe-Ito (daltonismo universal)</option>
<option value="cividis">Cividis (daltonismo severo / monocromía)</option>
<option value="viridis">Viridis (perceptual uniforme)</option>
<option value="plasma">Plasma (cálida-violeta sin verde)</option>
<option value="paul_tol">Paul Tol (cualitativa accesible)</option>
</optgroup>
<optgroup label="Alto contraste (baja visión)">
<option value="alto_oscuro">Alto contraste oscuro (negro puro · AAA)</option>
<option value="alto_claro">Alto contraste claro (blanco puro · AAA)</option>
<option value="alto_monocromo">Alto contraste acromático (luminancia + tramas)</option>
</optgroup>
</select><span class="muestra-paleta" id="muestraPaleta" aria-hidden="true"></span></div><span class="estado-paleta" id="estadoPaleta" aria-live="polite"></span></div></header>
<nav class="navegacion" aria-label="Secciones del tablero"><div class="pestanas">
<a href="#resumen">Resumen</a><a href="#atipicos">Valores atípicos</a><a href="#sentimiento">Sentimiento y tópicos</a><a href="#imagenes">Comparación de tópicos y fuentes</a><a href="#precio">Precio, valor y costo</a>
</div></nav><main>
<article class="panel" id="resumen" tabindex="-1"><h1>Resumen cuantitativo del corpus</h1>
<p class="entradilla" id="resEntradilla"></p>
<div class="metricas" id="metricasGlobales"></div>
<div class="hallazgos">
<article><h3>1. Valores atípicos</h3><ul class="ficha-datos" id="resAtipicos"></ul><a class="ir-seccion" href="#atipicos">Explorar Valores atípicos →</a></article>
<article><h3>2. Sentimiento y tópicos</h3><ul class="ficha-datos" id="resSentimiento"></ul><a class="ir-seccion" href="#sentimiento">Explorar Sentimiento y tópicos →</a></article>
<article><h3>3. Comparación de tópicos y fuentes</h3><ul class="ficha-datos" id="resImagen"></ul><a class="ir-seccion" href="#imagenes">Explorar Comparación de tópicos y fuentes →</a></article>
<article><h3>4. Precio, valor y costo</h3><ul class="ficha-datos" id="resPrecio"></ul><a class="ir-seccion" href="#precio">Explorar Precio, valor y costo →</a></article>
</div>
</article>
<article class="panel" id="atipicos" tabindex="-1" hidden>
<h1>Detección y análisis de valores atípicos</h1><p class="entradilla">Identificamos reseñas o publicaciones cuyo contenido se aleja de lo habitual dentro de su propia fuente o categoría.</p>
<h2>Cómo se hizo</h2><ol class="metodo">
<li><strong>Limpieza previa a los embeddings.</strong> Se descartan tokens con tres o más letras iguales seguidas y se reducen pares duplicados a una letra, conservando los dígrafos españoles «ll», «rr» y «cc».</li>
<li><strong>Dos votos por documento.</strong> Isolation Forest marca textos que se aíslan con pocos cortes aleatorios dentro de su fuente. El z-score mide cuánto se aparta la distancia coseno al centroide de esa misma fuente.</li>
<li><strong>Votación por unanimidad (hard voting).</strong> Apartamos un documento cuando recibe los dos votos. Con cero o un voto continúa hacia el análisis de sentimiento, tópicos y precio.</li></ol>
<details><summary>Parámetros de los detectores</summary><p id="parametrosAtipicos"></p></details>
<section><h2>Cómo medimos los resultados</h2><div id="balance" class="tabla compacta"></div><p class="nota">El acuerdo cuenta coincidencias de etiqueta. El contraste mide qué tan lejos del centro global quedan los textos.</p>
<details><summary>Ver los votos por fuente</summary><div class="tabla" id="acuerdos"></div></details>
<details><summary>Comparar las distancias de cada grupo</summary><p>El centro global promedia todos los documentos evaluados. La primera columna promedia las distancias coseno individuales a ese centro; la segunda mide la distancia entre el centroide del grupo y el global.</p><div class="tabla" id="distancias"></div><p id="contraste"></p></details></section>
<section><h2>¿Dónde coinciden los dos métodos?</h2>
<div class="guia-precio"><h2>Cómo leer esta gráfica de forma sencilla</h2>
<p>Cada punto es una reseña o publicación. Puedes cambiar el menú <strong>Vista</strong> entre dos formas de acomodar los puntos:</p>
<ul>
<li><strong>Si eliges «Mapa de los embeddings»:</strong> los puntos que quedan <strong>juntos</strong> hablan de asuntos muy parecidos; los puntos que quedan <strong>aislados o hacia las orillas</strong> tratan temas poco comunes dentro de su fuente.</li>
<li><strong>Si eliges «Puntuaciones de los detectores»:</strong> entre más <strong>a la derecha</strong> esté un punto, más raro lo consideró el primer método (z-score); entre más <strong>arriba</strong> esté, más raro lo consideró el segundo método (Isolation Forest).</li>
</ul>
<div class="cuadrantes-precio">
<div><strong>Ambos métodos (cruz · arriba a la derecha en puntuaciones)</strong>Los dos detectores coincidieron en que es un texto poco habitual; estas reseñas se apartan para no distorsionar los temas generales.</div>
<div><strong>Sólo un método (rombo o cuadrado)</strong>Únicamente uno de los detectores señaló rareza y el otro no; se conservan dentro del estudio principal.</div>
<div><strong>Ningún método (círculo · abajo a la izquierda en puntuaciones)</strong>Reseñas cotidianas que hablan de los aspectos habituales del producto o servicio.</div>
<div><strong>Explorar un texto concreto</strong>Haz clic sobre cualquier punto del gráfico para leer abajo la reseña completa y comprobar de qué trata.</div>
</div></div>
<div class="filtros">
<label>Fuente<select id="fuente"></select></label><label>Mostrar<select id="filtro"><option value="todas">Todos los documentos</option><option value="3">Ambos métodos</option><option value="1">Sólo Isolation Forest</option><option value="2">Sólo z-score</option><option value="0">Ningún método</option></select></label>
<label>Vista<select id="vista"><option value="pca">Mapa de los embeddings</option><option value="votos">Puntuaciones de los detectores</option></select></label></div>
<div id="mapa"></div><p id="lectura"></p><p id="pasaje" class="cita" aria-live="polite">Selecciona un punto para leer el documento limpio.</p></section>
<section><h2>Vocabulario de los atípicos confirmados (nubes de n-gramas)</h2>
<div class="guia-precio"><h2>Cómo leer estas nubes de palabras</h2>
<ul>
<li><strong>Qué muestra cada recuadro:</strong> los <strong>Unigramas</strong> son palabras sueltas, los <strong>Bigramas</strong> son pares de palabras seguidas y los <strong>Trigramas</strong> son frases de tres palabras repetidas en los documentos apartados como atípicos.</li>
<li><strong>Qué significa el tamaño:</strong> entre <strong>más grande</strong> aparezca una palabra o frase, en <strong>más documentos atípicos distintos</strong> se mencionó.</li>
<li><strong>Cómo ver los textos originales:</strong> pasa el cursor o haz clic sobre cualquier palabra de la nube para leer debajo hasta cinco reseñas atípicas donde aparece.</li>
</ul></div>
<label>Fuente para los n-gramas<select id="fuenteLex"></select></label><p id="baseLex"></p>
<div id="nubesAtipicos" class="nubes-sentimiento"></div>
<details><summary>Ver listado numérico de frecuencias (top 12 por tipo)</summary><div class="listas" id="listas"></div></details></section>
</article>
<article class="panel" id="sentimiento" tabindex="-1" hidden><h1>Sentimiento y tópicos</h1><p class="entradilla">¿Qué polaridad tienen las reseñas y qué tópicos principales aparecen según el sentimiento y la fuente?</p>
<section><h2>Tono de los documentos</h2><div class="tabla compacta" id="tablaTono"></div><p class="nota">Cada porcentaje usa los documentos activos de su fuente después de apartar los atípicos por consenso.</p></section>
<section><h2>Tópicos identificados en el corpus</h2><p id="agendaOficial"></p><div class="tabla" id="proyeccion"></div><p class="nota">Cada columna corresponde a un LDA guiado ajustado con los documentos positivos y negativos de esa fuente que conservaron al menos un lema. Los pesos suman 100 % salvo redondeo.</p>
<details><summary>Ver las palabras semilla de cada tópico</summary><div class="tabla temas" id="semillas"></div></details>
<details><summary>Comprobar qué palabras sustentan los pesos por fuente</summary><div class="tabla temas" id="anclaje"></div></details></section>
<section><h2>Resultados por fuente y sentimiento</h2><p>Al separar cada fuente por tono positivo y negativo, los subcorpus que superan 200 documentos reciben un LDA guiado propio; los de hasta 200 documentos muestran nubes interactivas y tablas de unigramas, bigramas gramaticales y trigramas.</p>
<div class="guia-precio"><h2>Cómo leer la visualización de este grupo</h2>
<ul>
<li><strong>Si el grupo supera 200 reseñas (Mapa de puntos por tópico):</strong> cada punto es una reseña. Los puntos que están <strong>cerca entre sí</strong> hablan de ideas parecidas, y su <strong>color y figura</strong> muestran qué tópico predomina en ese texto. Haz clic en cualquier punto para leer la reseña completa abajo.</li>
<li><strong>Si el grupo tiene 200 reseñas o menos (Nubes de palabras y frases):</strong> cuando hay pocos textos se muestran directamente sus expresiones más repetidas. <strong>Entre más grande se vea una palabra o frase</strong>, más reseñas de ese grupo la usan; pasa el cursor o haz clic sobre ella para leer ejemplos reales.</li>
</ul></div>
<label>Subcorpus<select id="elegirSubcorpus"></select></label><p id="metodoSubcorpus" aria-live="polite"></p><div id="mapaSentimiento" hidden></div><p id="notaMapaSentimiento" class="nota" hidden></p><div id="resenaLDA" class="cita cita-lda" hidden></div><div id="nubesSentimiento" class="nubes-sentimiento" hidden></div><details><summary>Ver cifras del grupo</summary><div class="tabla temas" id="detalleSubcorpus"></div></details></section>
<section><h2>Reseñas más cercanas y más lejanas al centroide de cada tópico (por sentimiento)</h2>
<div class="guia-precio"><h2>Cómo leer estas dos tablas de reseñas por tópico</h2>
<ul>
<li><strong>Centroide promedio del tópico:</strong> es el punto central que resume el significado promedio de todas las reseñas asignadas a ese tópico dentro del grupo elegido.</li>
<li><strong>10 más cercanas al centroide (similitud alta, distancia baja):</strong> son las reseñas más representativas y prototípicas de ese tópico.</li>
<li><strong>10 más lejanas dentro del mismo tópico (similitud baja, distancia alta):</strong> son reseñas que siguen perteneciendo a ese tópico, pero abordan casos periféricos, mezclan varios temas o emplean vocabulario menos habitual.</li>
</ul></div>
<div class="filtros">
<label>Grupo de sentimiento<select id="grupoExtremosSent"></select></label>
<label>Tópico<select id="topicoExtremosSent"></select></label>
</div>
<p class="nota" id="notaExtremosSent"></p>
<h3>Diez reseñas más cercanas al centroide del tópico</h3><div class="tabla temas" id="cercanasSent"></div>
<h3 style="margin-top:20px">Diez reseñas más lejanas al centroide dentro del tópico</h3><div class="tabla temas" id="lejanasSent"></div>
</section>
<details><summary>Cómo se hizo</summary><ol class="metodo">
<li>El modelo multilingüe de sentimiento estima de una a cinco estrellas por pasaje. La polaridad suma cuatro y cinco estrellas y resta una y dos. Por encima de 0.2 el documento es positivo, por debajo de −0.2 es negativo y entre ambos cortes es neutro.</li>
<li>Con spaCy (<code>es_core_news_md</code>) se lematiza el texto y se excluyen términos vacíos generales.</li>
<li>BERTopic descubre los tópicos principales sobre los embeddings del corpus activo y extrae hasta diez palabras semilla por tópico, que guían la matriz previa de un LDA en cada fuente y subcorpus.</li>
<li>Dentro de cada tópico se calcula el centroide promedio normalizado de sus documentos asignados para obtener las 10 reseñas más cercanas (núcleo del tópico) y las 10 más lejanas (frontera del tópico).</li></ol></details>
</article>
<article class="panel" id="imagenes" tabindex="-1" hidden><h1>Comparación de tópicos y fuentes</h1><p class="entradilla">Contraste de temas, polaridad, cercanía semántica y reseñas representativas entre las fuentes o frente al promedio general del corpus.</p>
<div class="filtros">
<label>Fuente o grupo seleccionado<select id="compararA"></select></label>
<label>Comparar contra (referencia)<select id="compararB"></select></label>
</div>
<section><h2>Pesos temáticos y diferencias</h2>
<div class="guia-precio"><h2>Cómo leer estas dos gráficas de tópicos</h2>
<ul>
<li><strong>Primera gráfica (barras lado a lado):</strong> compara qué porcentaje de atención dedica el grupo seleccionado frente a la referencia en cada tópico. <strong>Entre más alta sea la barra</strong>, mayor presencia tiene ese tópico.</li>
<li><strong>Segunda gráfica (diferencias hacia arriba o hacia abajo):</strong> resta el peso de la referencia al del grupo seleccionado para detectar rápido en qué se diferencian:</li>
</ul>
<div class="cuadrantes-precio">
<div><strong>Barra hacia arriba (mayor que 0)</strong>El grupo seleccionado habla <strong>más</strong> de ese tópico que la referencia elegida.</div>
<div><strong>Barra hacia abajo (menor que 0)</strong>El grupo seleccionado habla <strong>menos</strong> de ese tópico que la referencia elegida.</div>
</div></div>
<p id="baseTemas"></p><div id="barrasTemas" style="height:380px"></div><div id="barrasBrechas" style="height:340px"></div><p class="nota">El peso es la probabilidad media del tópico por documento. El promedio general otorga el mismo peso a cada fuente del corpus.</p><p class="nota" id="interpretacionTemas"></p><details><summary>Palabras, cobertura de semillas y ejemplo por fuente y tópico</summary><div class="tabla temas" id="evidenciaTemas"></div></details></section>
<section><h2>Contraste de polaridad</h2>
<div class="guia-precio"><h2>Cómo leer estas dos gráficas de ánimo</h2>
<ul>
<li><strong>Gráfica de barras (arriba):</strong> muestra qué proporción de reseñas es <strong>positiva</strong>, <strong>neutra</strong> o <strong>negativa</strong> entre el grupo seleccionado y la referencia.</li>
<li><strong>Curva de distribución (abajo):</strong> enseña hacia qué extremo se inclinan las opiniones: si sube <strong>hacia la derecha (cerca de +1)</strong> abundan las reseñas entusiastas; si sube <strong>en el centro (alrededor de 0)</strong> predominan comentarios neutros o descriptivos; si sube <strong>hacia la izquierda (cerca de −1)</strong> se concentran las quejas.</li>
</ul></div>
<div id="compararTonos" style="height:350px"></div><div id="histPolaridad" style="height:330px"></div><p class="nota">Positivo por encima de 0.2, negativo por debajo de −0.2 y neutro entre ambos límites.</p></section>
<section><h2>Similitud semántica entre fuentes</h2>
<div class="guia-precio"><h2>Cómo leer esta barra de cercanía global</h2>
<ul>
<li>La escala va de <strong>0</strong> (temas y vocabulario completamente distintos) a <strong>1</strong> (contenido prácticamente idéntico).</li>
<li><strong>Entre más larga sea la barra hacia la derecha (más cerca de 1):</strong> esa fuente se parece más en conjunto a la referencia elegida.</li>
<li><strong>Entre más corta sea la barra (más a la izquierda):</strong> esa fuente aborda asuntos o matices más distintos.</li>
</ul></div>
<div id="alineacionGlobal" style="height:320px"></div><p id="lecturaAlineacion"></p><p class="nota">Similitud coseno entre centroides normalizados de embeddings documentales.</p></section>
<section><h2>Resumen por fuente</h2><div class="tabla temas" id="resumenFuentes"></div></section>
<section><h2>Distribución de los documentos</h2>
<div class="guia-precio"><h2>Cómo leer este mapa de documentos</h2>
<ul>
<li><strong>Cercanía entre puntos:</strong> cada punto es una reseña. Puntos cercanos tratan contenidos parecidos; puntos en extremos opuestos abordan asuntos muy distintos.</li>
<li><strong>Según lo que elijas en el menú:</strong> por <strong>Fuente</strong> verás cómo se distribuye cada origen o categoría; por <strong>Tópico dominante</strong> verás qué región del mapa pertenece a cada tema. Haz clic en un punto para leerlo.</li>
</ul></div>
<label>Color y forma según<select id="colorMapaImagen"><option value="fuente">Fuente</option><option value="topico">Tópico dominante</option></select></label><div id="mapaImagen" style="height:560px"></div><p class="nota" id="notaMapaImagen"></p><div id="documentoImagen" class="cita cita-lda">Selecciona un punto para leer el documento limpio.</div></section>
<section><h2>Reseñas más cercanas y más lejanas al centroide de cada tópico</h2>
<div class="guia-precio"><h2>Cómo leer estas reseñas centrales y periféricas</h2>
<ul>
<li><strong>10 más cercanas al centroide promedio:</strong> reseñas que mejor ejemplifican el núcleo semántico del tópico dentro del ámbito seleccionado.</li>
<li><strong>10 más lejanas dentro del tópico:</strong> reseñas clasificadas en ese mismo tópico pero situadas en su periferia (comentarios mixtos o casos borde dentro del tema).</li>
</ul></div>
<div class="filtros">
<label>Ámbito<select id="ambitoExtremosImagen"></select></label>
<label>Tópico<select id="topicoExtremosImagen"></select></label>
</div>
<p class="nota" id="notaExtremosImagen"></p>
<h3>Diez reseñas más cercanas al centroide del tópico</h3><div class="tabla temas" id="cercanasImagen"></div>
<h3 style="margin-top:20px">Diez reseñas más lejanas al centroide dentro del tópico</h3><div class="tabla temas" id="lejanasImagen"></div>
</section>
<details><summary>Cómo se hizo</summary><ol class="metodo"><li>Participan todos los documentos posteriores al filtro de atípicos por consenso (positivos, neutros y negativos).</li><li>BERTopic descubre los tópicos principales en el corpus activo y sus diez semillas por tópico orientan un LDA guiado en cada fuente.</li><li>Para la similitud semántica se normaliza el promedio de embeddings de cada fuente y se calcula el coseno entre centroides.</li><li>Dentro de cada tópico se calcula el centroide promedio normalizado de sus reseñas para extraer las 10 más cercanas y las 10 más lejanas.</li></ol></details>
</article>
<article class="panel" id="precio" tabindex="-1" hidden><h1>Precio, valor y costo</h1><p class="entradilla">¿Con qué frecuencia y con qué ánimo se mencionan el precio, el costo o la relación calidad-precio en las reseñas?</p>
<div class="guia-precio"><h2>Cómo leer esta gráfica de forma sencilla</h2>
<p>Cada punto es una reseña activa. Usa el selector de abajo para aislar una sola fuente y ver únicamente sus puntos y sus reseñas.</p>
<ul>
<li><strong>De izquierda a derecha (¿habla de dinero o valor?):</strong> entre más a la <strong>izquierda</strong> esté un punto, menos habla de precios (trata de uso, características, trato o funcionamiento sin tocar costos). Entre más a la <strong>derecha</strong> aparezca, más claramente habla de precios, costos, ofertas, descuentos o de si algo es caro o barato.</li>
<li><strong>La línea vertical punteada:</strong> marca la frontera. Todo punto que queda <strong>a la derecha de esa línea</strong> se cuenta como una reseña que sí trata sobre precios o valor monetario.</li>
<li><strong>De abajo hacia arriba (¿con qué ánimo lo dice?):</strong> más <strong>arriba</strong> significa opinión positiva; en la franja del <strong>centro</strong> es un comentario informativo o neutro; más <strong>abajo</strong> significa queja o molestia (separados por las dos líneas horizontales suaves).</li>
</ul>
<div class="cuadrantes-precio">
<div><strong>Arriba y a la derecha</strong>Habla de precios con buena opinión: buen valor por el dinero, descuentos, precios accesibles o satisfacción con lo pagado.</div>
<div><strong>En medio y a la derecha</strong>Menciona costos de forma descriptiva o neutra: datos de tarifas, precios pagados o comparaciones sin elogio ni queja.</div>
<div><strong>Abajo y a la derecha</strong>Habla de precios con queja o molestia: producto o servicio percibido como caro, sobrecostos o mala relación calidad-precio.</div>
<div><strong>A la izquierda (arriba o abajo)</strong>No habla de precios: elogia o critica otros aspectos del producto o servicio (calidad, entrega, atención, diseño).</div>
</div></div>
<p id="conceptoPrecio" class="nota"></p>
<div class="filtros">
<label>Fuente en gráfica y reseñas<select id="fuentePrecio"></select></label>
<label>Mostrar puntos<select id="filtroPrecio"><option value="todos">Todos los documentos</option><option value="relacionados">Sólo los que hablan de precio (derecha de la línea)</option><option value="otros">Sólo los que no hablan de precio (izquierda de la línea)</option></select></label>
</div>
<div id="mapaPrecio" style="height:500px"></div><p id="lecturaPrecio"></p>
<div id="documentoPrecio" class="cita" aria-live="polite">Haz clic en cualquier punto de la gráfica para leer aquí esa reseña completa.</div>
<section><h2 id="tituloCercanosPrecio">Diez reseñas más relacionadas con precio, valor y costo</h2><p class="nota" id="notaCercanosPrecio"></p><div class="tabla temas" id="cercanosPrecio"></div></section>
<section><h2>Comparación general entre fuentes</h2>
<div class="guia-precio"><h2>Cómo leer estas dos gráficas de barras</h2>
<ul>
<li><strong>Primera gráfica (Documentos relacionados %):</strong> entre <strong>más alta sea la barra</strong> de una fuente, mayor proporción de sus reseñas habla de precios, costos, descuentos o valor por el dinero.</li>
<li><strong>Segunda gráfica (Tono entre documentos relacionados %):</strong> toma sólo los textos que sí hablaron de precios en cada fuente y los reparte al 100 % según su ánimo: <strong>positivo</strong> (buena relación calidad-precio), <strong>neutro</strong> (mención descriptiva) y <strong>negativo</strong> (queja por costo elevado).</li>
</ul></div>
<div id="frecuenciaPrecio" style="height:340px"></div><div id="tonoPrecio" style="height:340px"></div><p id="promedioPrecio"></p><div class="tabla temas" id="contextoPrecio"></div></section>
<details><summary>Cómo se hizo</summary><p>Se comparó el embedding de cada documento activo con la frase sintética del concepto de precio/valor/costo. Se seleccionaron documentos que alcanzan el umbral de similitud coseno y tienen al menos cinco palabras. El promedio general otorga el mismo peso a cada fuente.</p></details></article>
</main><script type="application/json" id="corpus"><!-- CORPUS --></script>
<script>
const D=JSON.parse(document.getElementById('corpus').textContent), el=id=>document.getElementById(id);
const BASE_OSCURA={
 esquema:'dark',alto:false,patrones:false,
 bg:'#101923',bgNav:'#15212e',bgHover:'#263644',bgCard:'#192938',bgPanel:'#172634',bgCita:'#1a2a3a',bgInput:'#202e3c',
 fg:'#f4f6f9',fgHead:'#e5f3f5',fgEntradilla:'#c8d5df',fgLabel:'#cbd7e3',fgNota:'#afbfcc',fgTh:'#b7d8e3',
 borde:'#445361',bordeCelda:'#364657',bordeInput:'#657b91',fgGrafica:'#dce6ef',rejilla:'#334253',cero:'#d5e5ef',bordeBarra:'#101923',patronFg:'#101923'
};
const PALETAS={
 original:{...BASE_OSCURA,descripcion:'Paleta predeterminada sobre fondo marino oscuro.',acento:'#89e6cd',acentoBorde:'#71dabd',serie:['#72e6c2','#ffbc66','#bd9bff','#67cdff','#ff8cbd'],votos:['#8493a3','#68bdec','#f3b85b','#ff7197'],tonos:['#72e6c2','#91a8b8','#ff8c9c'],umbral:'#ffdc79'},
 okabe_ito:{...BASE_OSCURA,descripcion:'Apta para deuteranopía, protanopía y tritanopía (Okabe e Ito).',acento:'#56B4E9',acentoBorde:'#56B4E9',serie:['#56B4E9','#E69F00','#22C597','#E086B8','#F0E442'],votos:['#8596A8','#56B4E9','#E69F00','#F0E442'],tonos:['#56B4E9','#94A6B8','#E69F00'],umbral:'#F0E442'},
 cividis:{...BASE_OSCURA,descripcion:'Escala azul-oro uniforme para daltonismo severo y monocromía.',acento:'#FDEA45',acentoBorde:'#FDEA45',serie:['#FDEA45','#5C92C4','#C7B56D','#AAD0F0','#8FA089'],votos:['#7E8F9F','#5C92C4','#C7B56D','#FDEA45'],tonos:['#FDEA45','#8F9EAE','#5C92C4'],umbral:'#FFFFFF'},
 viridis:{...BASE_OSCURA,descripcion:'Escala perceptual uniforme (amarillo, lima, cerceta y azul).',acento:'#7AD151',acentoBorde:'#38B977',serie:['#FDE725','#2B9EB3','#7AD151','#78B9FF','#38B977'],votos:['#8493A3','#78B9FF','#7AD151','#FDE725'],tonos:['#7AD151','#91A8B8','#FDE725'],umbral:'#FFFFFF'},
 plasma:{...BASE_OSCURA,descripcion:'Escala cálida-violeta sin tonos verdes (deuteranopía y protanopía).',acento:'#FCA636',acentoBorde:'#FCA636',serie:['#F0F921','#A678FF','#FCA636','#ED6925','#E66CB8'],votos:['#8493A3','#A678FF','#FCA636','#F0F921'],tonos:['#FCA636','#96A5B5','#A678FF'],umbral:'#F0F921'},
 paul_tol:{...BASE_OSCURA,descripcion:'Esquema cualitativo de Paul Tol para categorías con daltonismo.',acento:'#66CCEE',acentoBorde:'#66CCEE',serie:['#66CCEE','#EE6677','#CCBB44','#B888EE','#44BB99'],votos:['#8595A6','#66CCEE','#CCBB44','#EE6677'],tonos:['#66CCEE','#95A5B5','#EE6677'],umbral:'#CCBB44'},
 alto_oscuro:{
  esquema:'dark',alto:true,patrones:false,descripcion:'Alto contraste WCAG AAA sobre negro puro y puntos ampliados.',
  bg:'#000000',bgNav:'#000000',bgHover:'#1f1f1f',bgCard:'#080808',bgPanel:'#0a0a0a',bgCita:'#0d0d0d',bgInput:'#000000',
  fg:'#FFFFFF',fgHead:'#FFFFFF',fgEntradilla:'#FFFFFF',fgLabel:'#FFFFFF',fgNota:'#EBEBEB',fgTh:'#FFFF00',
  acento:'#00FFFF',acentoBorde:'#FFFF00',borde:'#FFFFFF',bordeCelda:'#8C8C8C',bordeInput:'#FFFFFF',
  fgGrafica:'#FFFFFF',rejilla:'#525252',cero:'#FFFFFF',bordeBarra:'#FFFFFF',patronFg:'#000000',
  serie:['#00FFFF','#FFFF00','#FF77FF','#FF9900','#7CFC00'],votos:['#B5B5B5','#00FFFF','#FF9900','#FFFF00'],tonos:['#00FFFF','#D0D0D0','#FF9900'],umbral:'#FFFFFF'
 },
 alto_claro:{
  esquema:'light',alto:true,patrones:false,descripcion:'Alto contraste WCAG AAA sobre blanco puro con tintas intensas.',
  bg:'#FFFFFF',bgNav:'#F2F4F7',bgHover:'#E2E8F0',bgCard:'#FFFFFF',bgPanel:'#F4F6F9',bgCita:'#F2F5F8',bgInput:'#FFFFFF',
  fg:'#000000',fgHead:'#000000',fgEntradilla:'#111111',fgLabel:'#000000',fgNota:'#1F1F1F',fgTh:'#000000',
  acento:'#0038A8',acentoBorde:'#0038A8',borde:'#000000',bordeCelda:'#595959',bordeInput:'#000000',
  fgGrafica:'#000000',rejilla:'#B8B8B8',cero:'#000000',bordeBarra:'#000000',patronFg:'#FFFFFF',
  serie:['#004488','#943A00','#5C0099','#005A46','#8F004B'],votos:['#595959','#004488','#943A00','#8F004B'],tonos:['#004488','#595959','#943A00'],umbral:'#000000'
 },
 alto_monocromo:{
  esquema:'dark',alto:true,patrones:true,descripcion:'Acromático AAA: escalas de luminancia, símbolos y tramas sin color.',
  bg:'#000000',bgNav:'#000000',bgHover:'#222222',bgCard:'#080808',bgPanel:'#0c0c0c',bgCita:'#111111',bgInput:'#000000',
  fg:'#FFFFFF',fgHead:'#FFFFFF',fgEntradilla:'#FFFFFF',fgLabel:'#FFFFFF',fgNota:'#EAEAEA',fgTh:'#FFFFFF',
  acento:'#FFFFFF',acentoBorde:'#FFFFFF',borde:'#FFFFFF',bordeCelda:'#8C8C8C',bordeInput:'#FFFFFF',
  fgGrafica:'#FFFFFF',rejilla:'#4F4F4F',cero:'#FFFFFF',bordeBarra:'#FFFFFF',patronFg:'#000000',
  serie:['#FFFFFF','#94A6B8','#D6E0EA','#788898','#B6C4D2'],votos:['#788898','#B6C4D2','#D6E0EA','#FFFFFF'],tonos:['#FFFFFF','#B0BECB','#788898'],umbral:'#FFFFFF'
 }
};
const SIMBOLOS=['circle','diamond','square','cross','triangle-up','pentagon','hexagon','star'];
let paletaClave=D.paleta_inicial||'original';
const tema=()=>PALETAS[paletaClave]||PALETAS.original;
function marcadorBarra(T,idx,color){
 const c=color||T.serie[idx%T.serie.length], m={color:c};
 if(T.alto)m.line={color:T.bordeBarra,width:1.5};
 if(T.patrones)m.pattern={shape:['','/','x','.','-'][idx%5],fgcolor:T.patronFg,bgcolor:c,solidity:.32};
 return m;
}
function marcadorBarrasLista(T,colores,formas){
 const m={color:colores};
 if(T.alto)m.line={color:T.bordeBarra,width:1.5};
 if(T.patrones)m.pattern={shape:formas||colores.map((_,i)=>['','/','x','.','-'][i%5]),fgcolor:T.patronFg,bgcolor:colores,solidity:.32};
 return m;
}
let refrescarSentimiento=()=>{}, refrescarComparacion=()=>{}, refrescarPrecio=()=>{};
function aplicarVariablesTema(clave){
 paletaClave=PALETAS[clave]?clave:'original';
 const T=tema(), raiz=document.documentElement;
 raiz.dataset.contraste=T.alto?'alto':'normal';
 const vars={
  '--esquema':T.esquema,'--bg':T.bg,'--bg-nav':T.bgNav,'--bg-hover':T.bgHover,'--bg-card':T.bgCard,'--bg-panel':T.bgPanel,'--bg-cita':T.bgCita,'--bg-input':T.bgInput,
  '--fg':T.fg,'--fg-head':T.fgHead,'--fg-entradilla':T.fgEntradilla,'--fg-label':T.fgLabel,'--fg-nota':T.fgNota,'--fg-th':T.fgTh,
  '--acento':T.acento,'--acento-borde':T.acentoBorde,'--borde':T.borde,'--borde-celda':T.bordeCelda,'--borde-input':T.bordeInput,
  '--c1':T.serie[0],'--c2':T.serie[1],'--c3':T.serie[3]||T.serie[2],'--c4':T.serie[2]
 };
 for(const [prop,val] of Object.entries(vars))raiz.style.setProperty(prop,val);
 el('paletaColor').value=paletaClave;
 el('estadoPaleta').textContent=T.descripcion;
 el('muestraPaleta').innerHTML=T.serie.slice(0,5).map(c=>'<i style="background:'+c+'"></i>').join('');
}
function preferenciaInicial(){
 if(D.paleta_inicial&&D.paleta_inicial!=='original'&&PALETAS[D.paleta_inicial])return D.paleta_inicial;
 try{const g=localStorage.getItem('pf_paleta_tablero');if(g&&PALETAS[g])return g;}catch(_){}
 if(window.matchMedia&&window.matchMedia('(prefers-contrast: more)').matches){
  return window.matchMedia('(prefers-color-scheme: light)').matches?'alto_claro':'alto_oscuro';
 }
 return D.paleta_inicial||'original';
}
aplicarVariablesTema(preferenciaInicial());
el('paletaColor').addEventListener('change',e=>{
 aplicarVariablesTema(e.target.value);
 try{localStorage.setItem('pf_paleta_tablero',paletaClave);}catch(_){}
 refrescarSentimiento();
 refrescarComparacion();
 refrescarPrecio();
 lexico();
 if(el('mapa').data)dibujar();
});

const ORDEN=D.orden_fuentes;
const TODAS_CLAVE='__todas__', MEDIA_CLAVE='__promedio__';
const etqFuente=f=>f===TODAS_CLAVE?'Todas las fuentes':(f===MEDIA_CLAVE?'Promedio general':(D.nombres_fuentes[f]||f));
const nombresVoto=['Ningún método','Sólo Isolation Forest','Sólo z-score','Ambos métodos'];
const formato=n=>n.toLocaleString('es-MX'), pct=n=>n==null?'—':(100*n).toFixed(2)+' %', dec=n=>n==null?'—':n.toFixed(4);
const escapar=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const listaEs=arr=>new Intl.ListFormat('es-MX').format(arr);

for(const id of ['fuente','fuenteLex']){
 el(id).add(new Option('Todas las fuentes',TODAS_CLAVE));
 for(const f of ORDEN)el(id).add(new Option(etqFuente(f),f));
}
el('parametrosAtipicos').textContent='MiniLM representa cada pasaje con 384 coordenadas normalizadas. Por fuente, Isolation Forest utiliza 200 árboles, semilla 21 y contaminación esperada de '+pct(D.parametros.contaminacion)+'. El segundo voto marca documentos cuya distancia coseno al centroide de su fuente supera z = '+D.parametros.z_score.toFixed(2)+'.';

const total=D.acuerdos[TODAS_CLAVE];
el('resEntradilla').textContent='Indicadores cuantitativos del corpus en '+formato(ORDEN.length)+' '+(ORDEN.length===1?'fuente':'fuentes')+': '+listaEs(ORDEN.map(etqFuente))+'.';

function tabla(id,cab,filas){el(id).innerHTML='<table><thead><tr>'+cab.map(t=>'<th scope="col">'+escapar(t)+'</th>').join('')+'</tr></thead><tbody>'+filas.map(f=>'<tr>'+f.map(t=>'<td>'+escapar(t)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
tabla('acuerdos',['Fuente','Documentos','Ambos','Sólo bosque','Sólo z','Ninguno','Acuerdo total','Coincidencia entre alertas'],[TODAS_CLAVE,...ORDEN].map(f=>{const a=D.acuerdos[f];return [etqFuente(f),...[a.documentos,a.ambos,a.solo_bosque,a.solo_z,a.ninguno].map(formato),pct(a.acuerdo),pct(a.jaccard)];}));
tabla('distancias',['Grupo','Documentos','Media individual al centro global','Del centro del grupo al global'],D.contrastes.map(g=>[g.grupo,formato(g.documentos),dec(g.media_individual),dec(g.entre_centroides)]));
const confirmado=D.contrastes.find(g=>g.grupo==='Ambos métodos'), resto=D.contrastes.find(g=>g.grupo==='Resto');
el('contraste').textContent=confirmado&&confirmado.documentos?'Los confirmados tienen una distancia individual media de '+dec(confirmado.media_individual)+' y el resto, de '+dec(resto.media_individual)+'. La distancia se calcula en las 384 dimensiones.':'Los métodos no compartieron alertas en este conjunto.';
tabla('balance',['Medida','Resultado','Qué se contó'],[
 ['Apartados',formato(total.ambos)+' de '+formato(total.documentos),'Documentos marcados por ambos métodos'],
 ['Acuerdo total',pct(total.acuerdo),formato(total.ambos+total.ninguno)+' decisiones iguales de '+formato(total.documentos)],
 ['Coincidencia entre alertas',pct(total.jaccard),formato(total.ambos)+' coincidencias de '+formato(total.ambos+total.solo_bosque+total.solo_z)+' documentos señalados'],
 ['Contraste',dec(confirmado?confirmado.media_individual:null)+' / '+dec(resto?resto.media_individual:null),'Distancia coseno media al centro global: apartados / resto']
]);

const etiquetaTema=t=>t.codigo+' · '+t.semillas.slice(0,3).join(', ');
const porId=new Map(D.puntos.map(r=>[r[0],r]));

function mostrarSentimiento(p){
 const nombresTema=Object.fromEntries(p.topicos.map(t=>[t.codigo,etiquetaTema(t)]));
 const fuenteCompleta=p.pesos.filter(t=>t.ajuste==='por fuente');
 const celda=(n,tot)=>tot?formato(n)+' ('+pct(n/tot)+')':'0 (0.00 %)';
 tabla('tablaTono',['Fuente','Documentos','Positivos','Negativos','Neutros'],p.fuentes.map(f=>[etqFuente(f.fuente),formato(f.total),...['positivo','negativo','neutro'].map(s=>celda(f[s],f.total))]));
 el('agendaOficial').textContent='BERTopic identificó '+p.topicos.length+' tópicos sobre '+formato(p.base_bertopic)+' documentos del corpus activo ('+formato(p.sin_grupo)+' quedaron fuera de grupo denso).';
 tabla('proyeccion',['Tópico',...p.fuentes.map(f=>etqFuente(f.fuente)+' (n = '+formato(f.modelados)+')')],p.topicos.map(t=>[nombresTema[t.codigo],...p.fuentes.map(f=>{const r=fuenteCompleta.find(x=>x.fuente===f.fuente&&x.topico===t.codigo);return r&&r.documentos?pct(r.peso):'—';})]));
 tabla('semillas',['Tópico','Documentos del grupo base','Semillas por orden de peso'],p.topicos.map(t=>[nombresTema[t.codigo],formato(t.documentos_base),t.semillas.join(', ')]));
 const apoyo=r=>celda(r.documentos_con_semilla,r.documentos);
 tabla('anclaje',['Fuente','Tópico','Documentos con alguna semilla','Palabras principales del LDA local'],fuenteCompleta.map(r=>[etqFuente(r.fuente),nombresTema[r.topico],apoyo(r),r.palabras.join(', ')||'Sin vocabulario']));
 const selector=el('elegirSubcorpus'), selGrupoExt=el('grupoExtremosSent'), selTopExt=el('topicoExtremosSent');
 selector.replaceChildren();selGrupoExt.replaceChildren();selTopExt.replaceChildren();
 selGrupoExt.add(new Option('Todas las fuentes · positivo',TODAS_CLAVE+'::positivo'));
 selGrupoExt.add(new Option('Todas las fuentes · negativo',TODAS_CLAVE+'::negativo'));
 for(const [i,g] of p.subcorpus.entries()){
   const textoOp=etqFuente(g.fuente)+' · '+g.sentimiento+' (n = '+formato(g.total)+')';
   selector.add(new Option(textoOp,String(i)));
   selGrupoExt.add(new Option(textoOp,g.fuente+'::'+g.sentimiento));
 }
 for(const t of p.topicos)selTopExt.add(new Option(nombresTema[t.codigo],t.codigo));

 function actualizarExtremosSent(){
   const claveG=selGrupoExt.value, codT=selTopExt.value;
   const infoG=(p.extremos&&p.extremos[claveG])||{origen:'',topicos:{}};
   const datosT=(infoG.topicos&&infoG.topicos[codT])||{total:0,cercanas:[],lejanas:[]};
   el('notaExtremosSent').textContent='Tópico «'+nombresTema[codT]+'» en '+selGrupoExt.options[selGrupoExt.selectedIndex].text+': '+formato(datosT.total)+' documentos asignados ('+infoG.origen+').';
   const filasDe=lista=>lista.length?lista.map(([id,sim,peso],idx)=>{const doc=porId.get(id);return [String(idx+1),doc?etqFuente(doc[1]):'—',id,dec(sim),dec(1-sim),pct(peso),doc?doc[10]:''];}):[['—','—','—','—','—','—','Sin documentos asignados a este tópico en el grupo seleccionado.']];
   const cab=['#','Fuente','ID','Similitud al centroide','Distancia coseno','Peso LDA','Reseña / publicación'];
   tabla('cercanasSent',cab,filasDe(datosT.cercanas));
   tabla('lejanasSent',cab,filasDe(datosT.lejanas));
 }
 selGrupoExt.onchange=actualizarExtremosSent;selTopExt.onchange=actualizarExtremosSent;

 function mostrarGrupo(){
   const g=p.subcorpus[Number(selector.value)];
   graficarGrupo(p,g,nombresTema);
   selGrupoExt.value=g.fuente+'::'+g.sentimiento;
   actualizarExtremosSent();
   const introduccion=formato(g.total)+' documentos de tono '+g.sentimiento+' en '+etqFuente(g.fuente)+'. ';
   if(g.metodo==='LDA guiado'){
     el('metodoSubcorpus').textContent=introduccion+'LDA guiado sobre los '+formato(g.con_lemas)+' documentos que conservaron al menos un lema.';
     const filas=p.pesos.filter(r=>r.fuente===g.fuente&&r.ajuste===g.sentimiento);
     tabla('detalleSubcorpus',['Tópico','Peso medio','Documentos con alguna semilla','Principales palabras locales'],filas.map(r=>[nombresTema[r.topico],pct(r.peso),apoyo(r),r.palabras.slice(0,5).join(', ')]));
   }else{
     el('metodoSubcorpus').textContent=introduccion+'Hasta cinco expresiones por patrón gramatical, ordenadas por documentos donde aparecen.';
     const filas=p.ngramas.filter(r=>r.fuente===g.fuente&&r.sentimiento===g.sentimiento);
     tabla('detalleSubcorpus',['Tipo de expresión','Expresión lematizada','Documentos'],['Unigrama','Sustantivo + adjetivo','Verbo + sustantivo','Trigrama'].flatMap(patron=>{
       const grupo=filas.filter(r=>r.patron===patron);
       return grupo.length?grupo.map(r=>[patron,r.expresion,celda(r.documentos,g.total)]):[[patron,'Sin coincidencias','0']];
     }));
   }
 }
 selector.onchange=mostrarGrupo;
 refrescarSentimiento=()=>graficarGrupo(p,p.subcorpus[Number(selector.value)],nombresTema);
 mostrarGrupo();
}

function graficarGrupo(p,g,nombresTema){
 const lda=g.metodo==='LDA guiado',clave=g.fuente+'::'+g.sentimiento,T=tema(),colores=T.serie;
 for(const id of ['mapaSentimiento','notaMapaSentimiento','resenaLDA'])el(id).hidden=!lda;
 el('nubesSentimiento').hidden=lda;
 if(lda){
   const filas=p.graficas.mapas[clave]||[];
   const trazas=p.topicos.map((t,i)=>{
     const grupo=filas.filter(r=>r.slice(1).indexOf(Math.max(...r.slice(1)))===i);
     return {type:'scattergl',mode:'markers',name:nombresTema[t.codigo],
       x:grupo.map(r=>porId.get(r[0])[8]),y:grupo.map(r=>porId.get(r[0])[9]),
       customdata:grupo.map(r=>r[0]),text:grupo.map(r=>escapar(r[0])+'<br>'+escapar(nombresTema[t.codigo])+' · '+pct(r[i+1])+'<br>'+escapar(porId.get(r[0])[10].slice(0,180))),
       hovertemplate:'%{text}<extra></extra>',marker:{color:colores[i%colores.length],size:T.alto?8:6,opacity:T.alto?.88:.65,symbol:SIMBOLOS[i%SIMBOLOS.length],line:T.alto?{color:T.bg,width:.8}:{width:0}}};
   });
   el('notaMapaSentimiento').textContent=formato(filas.length)+' documentos. Posición PCA de los embeddings; color y forma según el tópico con mayor probabilidad LDA. Los dos ejes conservan '+pct(D.varianza[0]+D.varianza[1])+' de la variación.';
   if(!el('resenaLDA').textContent)el('resenaLDA').textContent='Selecciona un punto para consultar el documento completo.';
   const nodo=el('mapaSentimiento');
   if(nodo.removeAllListeners)nodo.removeAllListeners('plotly_click');
   Plotly.react(nodo,trazas,{paper_bgcolor:T.bg,plot_bgcolor:T.bg,font:{color:T.fgGrafica},margin:{t:18,l:55,r:16,b:110},legend:{orientation:'h',y:-.2},xaxis:{title:{text:'Componente principal 1'},gridcolor:T.rejilla,zerolinecolor:T.cero},yaxis:{title:{text:'Componente principal 2'},gridcolor:T.rejilla,zerolinecolor:T.cero}},{responsive:true,displaylogo:false}).then(()=>{
     nodo.on('plotly_click',e=>{
       const id=e.points[0].customdata, r=filas.find(f=>f[0]===id);
       el('resenaLDA').textContent=etqFuente(g.fuente)+' · texto limpio · '+id+' · '+p.topicos.map((t,i)=>nombresTema[t.codigo]+' '+pct(r[i+1])).join(' · ')+' — '+porId.get(id)[10];
     });
     if(!nodo.hidden && !el('sentimiento').hidden)Plotly.Plots.resize(nodo);
   });
 }else{
   el('nubesSentimiento').replaceChildren();
   const nubesGrupo=p.graficas.nubes[clave]||{};
   for(const tipo of ['Unigrama','Sustantivo + adjetivo','Verbo + sustantivo','Trigrama']){
     const palabras=nubesGrupo[tipo]||[];
     const panel=document.createElement('div');panel.className='nube-panel';
     const titulo=document.createElement('h3');titulo.textContent=tipo;
     const nota=document.createElement('p');nota.className='nota';nota.textContent='Hasta 35 expresiones. El tamaño representa cuántos documentos las contienen. Pasa el cursor o selecciona una expresión para leer hasta cinco textos lematizados.';
     const evidencia=document.createElement('div');evidencia.className='evidencia-nube';evidencia.setAttribute('aria-live','polite');
     if(palabras.length){
       const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 1000 470');svg.setAttribute('role','group');svg.setAttribute('aria-label','Nube de '+tipo);
       evidencia.textContent='Selecciona una expresión de la nube.';
       palabras.forEach((palabra,i)=>{
         const texto=document.createElementNS(svg.namespaceURI,'text');
         texto.setAttribute('x',palabra.x);texto.setAttribute('y',palabra.y);
         texto.setAttribute('font-size',palabra.tamano);texto.setAttribute('fill',colores[i%colores.length]);
         texto.setAttribute('tabindex','0');texto.setAttribute('role','button');texto.setAttribute('aria-label',palabra.expresion+', '+palabra.total+' documentos');
         texto.textContent=palabra.expresion;
         const mostrar=()=>{
           evidencia.replaceChildren();
           const cabecera=document.createElement('p');cabecera.textContent=palabra.expresion+' · '+palabra.total+' documentos ('+pct(g.total?palabra.total/g.total:0)+'). Mostrando '+palabra.ejemplos.length+'.';
           const lista=document.createElement('ol');
           palabra.ejemplos.forEach(id=>{const li=document.createElement('li');li.textContent=id+' — '+(p.graficas.textos_lematizados[id]||'');lista.append(li);});
           evidencia.append(cabecera,lista);
         };
         texto.addEventListener('mouseenter',mostrar);texto.addEventListener('focus',mostrar);texto.addEventListener('click',mostrar);texto.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();mostrar();}});
         svg.append(texto);
       });
       panel.append(titulo,nota,svg,evidencia);
     }else{
       evidencia.textContent='Sin expresiones registradas para este patrón en este subcorpus.';
       panel.append(titulo,nota,evidencia);
     }
     el('nubesSentimiento').append(panel);
   }
 }
}

function mostrarComparacion(){
 const p=D.posteriores.comparacion;
 const nombres=Object.fromEntries(p.topicos.map(t=>[t.codigo,etiquetaTema(t)]));
 const layout=(T,extra={})=>({
  paper_bgcolor:T.bg,plot_bgcolor:T.bg,font:{color:T.fgGrafica},margin:{t:15,l:65,r:25,b:75},legend:{orientation:'h',y:-.25},
  ...extra,
  xaxis:{gridcolor:T.rejilla,zerolinecolor:T.cero,...(extra.xaxis||{})},
  yaxis:{gridcolor:T.rejilla,zerolinecolor:T.cero,...(extra.yaxis||{})}
 });
 const dibuja=(id,T,trazas,opciones={})=>Plotly.react(id,trazas,layout(T,opciones),{responsive:true,displaylogo:false});
 const tonos=['positivo','neutro','negativo'];
 const selA=el('compararA'), selB=el('compararB'), selAmbImg=el('ambitoExtremosImagen'), selTopImg=el('topicoExtremosImagen');
 selA.replaceChildren();selB.replaceChildren();selAmbImg.replaceChildren();selTopImg.replaceChildren();
 for(const f of ORDEN)selA.add(new Option(etqFuente(f),f));
 selA.add(new Option('Promedio general',MEDIA_CLAVE));
 selB.add(new Option('Promedio general',MEDIA_CLAVE));
 for(const f of ORDEN)selB.add(new Option(etqFuente(f),f));
 selA.value=ORDEN[0];
 selB.value=MEDIA_CLAVE;
 selAmbImg.add(new Option('Todas las fuentes',TODAS_CLAVE));
 for(const f of ORDEN)selAmbImg.add(new Option(etqFuente(f),f));
 for(const t of p.topicos)selTopImg.add(new Option(nombres[t.codigo],t.codigo));

 function perfilDe(clave){
   if(clave===MEDIA_CLAVE){
     const nF=p.fuentes.length;
     return {
       pesos:p.topicos.map((_,i)=>p.fuentes.reduce((s,g)=>s+g.topicos[i].peso,0)/nF),
       tonos:Object.fromEntries(tonos.map(t=>[t,p.fuentes.reduce((s,g)=>s+(g.total?g.tono[t]/g.total:0),0)/nF])),
       centros_bins:p.fuentes[0].centros_bins,
       histograma:p.fuentes[0].histograma.map((_,i)=>p.fuentes.reduce((s,g)=>s+g.histograma[i],0)/nF)
     };
   }
   const f=p.fuentes.find(g=>g.fuente===clave);
   return {
     pesos:f.topicos.map(t=>t.peso),
     tonos:Object.fromEntries(tonos.map(t=>[t,f.total?f.tono[t]/f.total:0])),
     centros_bins:f.centros_bins,
     histograma:f.histograma
   };
 }

 const refMedia=perfilDe(MEDIA_CLAVE);
 el('baseTemas').textContent=formato(p.base_bertopic)+' documentos activos sirvieron para identificar '+p.topicos.length+' tópicos en el corpus ('+formato(p.sin_grupo)+' fuera de grupo denso).';
 tabla('resumenFuentes',['Fuente y base LDA','Tópico principal','Tono predominante','Mayor diferencia vs. promedio','Coseno con centroide global'],p.fuentes.map(f=>{
   const principal=f.topicos.reduce((a,b)=>a.peso>=b.peso?a:b);
   const tono=tonos.reduce((a,b)=>f.tono[a]>=f.tono[b]?a:b);
   const diffs=f.topicos.map((t,i)=>({codigo:t.codigo,d:t.peso-refMedia.pesos[i]})).sort((a,b)=>Math.abs(b.d)-Math.abs(a.d));
   const mayorD=diffs[0];
   return [etqFuente(f.fuente)+' · '+formato(f.modelados)+' de '+formato(f.total),nombres[principal.codigo]+' '+pct(principal.peso),tono+' '+pct(f.total?f.tono[tono]/f.total:0),mayorD?nombres[mayorD.codigo]+' '+(mayorD.d>=0?'+':'')+(100*mayorD.d).toFixed(1)+' pp':'0.0 pp',dec(p.matriz_cosenos[MEDIA_CLAVE][f.fuente])];
 }));
 tabla('evidenciaTemas',['Fuente','Tópico','Semillas del tópico','Palabras locales de LDA','Docs. con semilla','Reseña más probable'],p.fuentes.flatMap(f=>f.topicos.map((t,i)=>[etqFuente(f.fuente),nombres[t.codigo],p.topicos[i].semillas.join(', '),t.palabras.join(', ')||'—',formato(t.documentos_con_semilla)+' de '+formato(f.modelados),t.ejemplo||'—'])));

 function actualizarExtremosImagen(){
   const amb=selAmbImg.value, codT=selTopImg.value;
   const datosT=(p.extremos&&p.extremos[amb]&&p.extremos[amb][codT])||{total:0,cercanas:[],lejanas:[]};
   el('notaExtremosImagen').textContent='Tópico «'+nombres[codT]+'» en '+selAmbImg.options[selAmbImg.selectedIndex].text+': '+formato(datosT.total)+' documentos asignados como tópico dominante.';
   const filasDe=lista=>lista.length?lista.map(([id,sim,peso],idx)=>{const doc=porId.get(id);return [String(idx+1),doc?etqFuente(doc[1]):'—',id,dec(sim),dec(1-sim),pct(peso),doc?doc[10]:''];}):[['—','—','—','—','—','—','Sin documentos asignados a este tópico en el ámbito seleccionado.']];
   const cab=['#','Fuente','ID','Similitud al centroide','Distancia coseno','Peso LDA','Reseña / publicación'];
   tabla('cercanasImagen',cab,filasDe(datosT.cercanas));
   tabla('lejanasImagen',cab,filasDe(datosT.lejanas));
 }
 selAmbImg.onchange=actualizarExtremosImagen;selTopImg.onchange=actualizarExtremosImagen;
 actualizarExtremosImagen();

 function actualizar(){
   const T=tema(),colores=T.serie,cA=selA.value,cB=selB.value;
   const pA=perfilDe(cA), pB=perfilDe(cB);
   const etiquetas=p.topicos.map(t=>nombres[t.codigo]);
   const brechas=p.topicos.map((t,i)=>({topico:t.codigo,a:pA.pesos[i],b:pB.pesos[i],dif:pA.pesos[i]-pB.pesos[i]}));
   dibuja('barrasTemas',T,[{type:'bar',name:etqFuente(cA),x:etiquetas,y:brechas.map(x=>x.a*100),marker:marcadorBarra(T,0,colores[0])},{type:'bar',name:etqFuente(cB),x:etiquetas,y:brechas.map(x=>x.b*100),marker:marcadorBarra(T,1,colores[1])}],{barmode:'group',yaxis:{title:{text:'Peso temático (%)'},range:[0,100]}});
   dibuja('barrasBrechas',T,[{type:'bar',x:etiquetas,y:brechas.map(x=>100*x.dif),marker:marcadorBarrasLista(T,brechas.map(x=>x.dif>=0?colores[0]:colores[1]),brechas.map(x=>x.dif>=0?'/':'')),hovertemplate:'%{x}<br>%{y:.1f} puntos porcentuales<extra></extra>'}],{yaxis:{title:{text:etqFuente(cA)+' − '+etqFuente(cB)+' (pp)'},zerolinecolor:T.cero}});
   el('interpretacionTemas').textContent='Pesos y diferencias ('+etqFuente(cA)+' / '+etqFuente(cB)+' / diferencia): '+brechas.map(x=>nombres[x.topico]+': '+pct(x.a)+' / '+pct(x.b)+' ('+(x.dif>=0?'+':'')+(100*x.dif).toFixed(1)+' pp)').join(' · ')+'.';
   dibuja('compararTonos',T,[{type:'bar',name:etqFuente(cA),x:tonos,y:tonos.map(t=>100*pA.tonos[t]),marker:marcadorBarra(T,0,colores[0])},{type:'bar',name:etqFuente(cB),x:tonos,y:tonos.map(t=>100*pB.tonos[t]),marker:marcadorBarra(T,1,colores[1])}],{barmode:'group',yaxis:{title:{text:'Documentos (%)'},range:[0,100]}});
   dibuja('histPolaridad',T,[{type:'scatter',mode:'lines+markers',name:etqFuente(cA),x:pA.centros_bins,y:pA.histograma.map(v=>100*v),line:{color:colores[0],width:T.alto?3:2},marker:{color:colores[0],symbol:'circle',size:T.alto?8:6}},{type:'scatter',mode:'lines+markers',name:etqFuente(cB),x:pB.centros_bins,y:pB.histograma.map(v=>100*v),line:{color:colores[1],width:T.alto?3:2,dash:T.alto?'dash':'solid'},marker:{color:colores[1],symbol:'diamond',size:T.alto?8:6}}],{xaxis:{title:{text:'Polaridad'},range:[-1,1]},yaxis:{title:{text:'Documentos (%)'}}});
   const mapaCosRef=p.matriz_cosenos[cB]||{};
   const clavesCos=ORDEN.concat(cB===MEDIA_CLAVE?[]:[MEDIA_CLAVE]).filter(k=>k in mapaCosRef);
   dibuja('alineacionGlobal',T,[{type:'bar',orientation:'h',y:clavesCos.map(etqFuente),x:clavesCos.map(k=>mapaCosRef[k]),marker:marcadorBarrasLista(T,clavesCos.map((_,i)=>colores[i%colores.length])),hovertemplate:'%{y}<br>Coseno %{x:.4f}<extra></extra>'}],{margin:{l:210,r:25,t:15,b:45},xaxis:{range:[0,1],title:{text:'Similitud coseno frente a '+etqFuente(cB)}}});
   const cosPar=(p.matriz_cosenos[cB]&&p.matriz_cosenos[cB][cA]!=null)?p.matriz_cosenos[cB][cA]:1;
   el('lecturaAlineacion').textContent=etqFuente(cA)+' frente a '+etqFuente(cB)+': similitud coseno '+dec(cosPar)+', distancia coseno '+dec(1-cosPar)+'.';
   mapa();
 }
 function mapa(){
   const T=tema(),colores=T.serie,porFuente=el('colorMapaImagen').value==='fuente';
   const filas=p.puntos;
   const grupos=porFuente?ORDEN:p.topicos.map(t=>t.codigo);
   const dominante=r=>r.slice(2).indexOf(Math.max(...r.slice(2)));
   const trazas=grupos.map((grupo,i)=>{
     const subset=filas.filter(r=>(porFuente?r[1]:p.topicos[dominante(r)].codigo)===grupo);
     return {type:'scattergl',mode:'markers',name:porFuente?etqFuente(grupo):nombres[grupo],x:subset.map(r=>porId.get(r[0])[8]),y:subset.map(r=>porId.get(r[0])[9]),customdata:subset.map(r=>r[0]),
       text:subset.map(r=>escapar(etqFuente(r[1]))+' · '+escapar(nombres[p.topicos[dominante(r)].codigo])+'<br>'+escapar(porId.get(r[0])[10].slice(0,160))),hovertemplate:'%{text}<extra></extra>',
       marker:{color:colores[i%colores.length],symbol:SIMBOLOS[i%SIMBOLOS.length],size:T.alto?8:6.5,opacity:T.alto?.88:.65,line:T.alto?{color:T.bg,width:.8}:{width:0}}};
   });
   const nodo=el('mapaImagen');if(nodo.removeAllListeners)nodo.removeAllListeners('plotly_click');
   dibuja('mapaImagen',T,trazas,{xaxis:{title:{text:'Componente principal 1'}},yaxis:{title:{text:'Componente principal 2'}}}).then(()=>{
     nodo.on('plotly_click',e=>{const id=e.points[0].customdata,r=filas.find(g=>g[0]===id);el('documentoImagen').textContent=etqFuente(r[1])+' · texto limpio · '+id+' · '+p.topicos.map((t,i)=>nombres[t.codigo]+' '+pct(r[i+2])).join(' · ')+' — '+porId.get(id)[10];});
     if(!el('imagenes').hidden)Plotly.Plots.resize(nodo);
   });
   el('notaMapaImagen').textContent=formato(filas.length)+' documentos con lemas. Los ejes conservan '+pct(D.varianza[0]+D.varianza[1])+' de la variación de embeddings. Color y forma identifican '+(porFuente?'la fuente':'el tópico dominante')+'.';
   if(!el('documentoImagen').textContent)el('documentoImagen').textContent='Selecciona un punto para leer el documento limpio.';
 }
 selA.onchange=()=>{actualizar();if(selA.value!==MEDIA_CLAVE){selAmbImg.value=selA.value;actualizarExtremosImagen();}};
 selB.onchange=actualizar;el('colorMapaImagen').onchange=mapa;
 refrescarComparacion=actualizar;
 actualizar();
}

function mostrarPrecio(){
 const p=D.posteriores.precio;
 const tonoDe=pol=>pol==null?'sin texto':(pol>.2?'positivo':(pol<-.2?'negativo':'neutro'));
 const nPalabras=txt=>txt?txt.trim().split(/\s+/).filter(Boolean).length:0;
 const puntosPorId=new Map(p.puntos.map(r=>[r.id_documento,r]));
 let minX=0, maxX=p.umbral;
 for(const r of p.puntos){
   if(r.similitud_precio!=null){
     if(r.similitud_precio<minX)minX=r.similitud_precio;
     if(r.similitud_precio>maxX)maxX=r.similitud_precio;
   }
 }
 const rangoX=[Math.floor((minX-.03)*20)/20,Math.ceil((maxX+.03)*20)/20];
 const selFuente=el('fuentePrecio'), selFiltro=el('filtroPrecio');
 selFuente.replaceChildren();
 selFuente.add(new Option('Todas las fuentes',TODAS_CLAVE));
 for(const f of p.fuentes)selFuente.add(new Option(etqFuente(f.fuente),f.fuente));
 el('conceptoPrecio').textContent='Frase de referencia: «'+p.concepto+'» · Corte de la línea vertical punteada: '+p.umbral+'.';
 el('promedioPrecio').textContent='Frecuencia media entre fuentes: '+pct(p.frecuencia_media)+' (igual peso por fuente).';
 tabla('contextoPrecio',['Fuente','Documentos sobre precio','Palabras de costo/valor más frecuentes'],p.fuentes.map(f=>[etqFuente(f.fuente),formato(f.relacionados)+' de '+formato(f.total)+' ('+pct(f.frecuencia)+')',f.contexto.map(c=>c[0]+' ('+c[1]+')').join(', ')||'Sin términos del diccionario']));

 function actualizarResenasPrecio(){
   const fSel=selFuente.value;
   let elegidos, cruzaron;
   if(fSel===TODAS_CLAVE){
     elegidos=p.cercanos.map(r=>({id_documento:r.id_documento,fuente:r.fuente,similitud_precio:r.similitud_precio,sentimiento:r.sentimiento,relacionado:(puntosPorId.get(r.id_documento)||{}).relacionado??(r.similitud_precio>=p.umbral),texto:r.texto}));
     cruzaron=p.puntos.filter(r=>r.relacionado).length;
     el('tituloCercanosPrecio').textContent='Diez reseñas más relacionadas con precio, valor y costo (todas las fuentes)';
   }else{
     const candidatos=p.puntos.filter(r=>r.fuente===fSel&&r.similitud_precio!=null&&nPalabras(p.textos[r.id_documento])>=5);
     candidatos.sort((a,b)=>b.similitud_precio-a.similitud_precio);
     elegidos=candidatos.slice(0,10).map(r=>({id_documento:r.id_documento,fuente:r.fuente,similitud_precio:r.similitud_precio,sentimiento:tonoDe(r.polaridad),relacionado:Boolean(r.relacionado),texto:p.textos[r.id_documento]||''}));
     cruzaron=p.puntos.filter(r=>r.fuente===fSel&&r.relacionado).length;
     el('tituloCercanosPrecio').textContent='Diez reseñas más relacionadas con precio en '+etqFuente(fSel);
   }
   el('notaCercanosPrecio').textContent='Ordenadas de mayor a menor cercanía con el concepto de precio/valor (documentos de al menos cinco palabras). En '+(fSel===TODAS_CLAVE?'el conjunto completo':etqFuente(fSel))+', '+formato(cruzaron)+' reseñas cruzan la línea punteada de '+p.umbral+'.';
   tabla('cercanosPrecio',['Fuente','ID','Cercanía','¿Habla de precio?','Tono','Reseña / publicación'],elegidos.map(r=>[etqFuente(r.fuente),r.id_documento,dec(r.similitud_precio),r.relacionado?'Sí (derecha del corte)':'Debajo del corte',r.sentimiento,r.texto]));
 }

 function graficarMapaYResenasPrecio(){
   const T=tema(),fSel=selFuente.value,modo=selFiltro.value,unaFuente=fSel!==TODAS_CLAVE;
   let visibles=0, derecha=0;
   const trazas=[];
   p.fuentes.forEach((f,i)=>{
     if(unaFuente&&f.fuente!==fSel)return;
     const baseFuente=p.puntos.filter(r=>r.fuente===f.fuente&&r.polaridad!=null&&r.similitud_precio!=null);
     const filas=baseFuente.filter(r=>modo==='todos'?(true):(modo==='relacionados'?Boolean(r.relacionado):!r.relacionado));
     visibles+=filas.length;
     derecha+=filas.filter(r=>r.relacionado).length;
     trazas.push({type:'scattergl',mode:'markers',name:etqFuente(f.fuente),x:filas.map(r=>r.similitud_precio),y:filas.map(r=>r.polaridad),customdata:filas.map(r=>r.id_documento),text:filas.map(r=>escapar(etqFuente(f.fuente))+' · '+escapar(r.id_documento)+' · '+(r.relacionado?'Habla de precio':'No habla de precio')+' · '+tonoDe(r.polaridad)+'<br>'+escapar((p.textos[r.id_documento]||'').slice(0,240))),hovertemplate:'%{text}<br>Cercanía %{x:.3f} · polaridad %{y:.3f}<extra></extra>',marker:{color:T.serie[i%T.serie.length],symbol:SIMBOLOS[i%SIMBOLOS.length],opacity:unaFuente?(T.alto?.92:.78):(T.alto?.86:.58),size:unaFuente?(T.alto?8.5:7):(T.alto?7.5:6),line:T.alto?{color:T.bg,width:.7}:{width:0}}});
   });
   const estilo={paper_bgcolor:T.bg,plot_bgcolor:T.bg,font:{color:T.fgGrafica},margin:{t:20,l:68,r:20,b:85},legend:{orientation:'h',y:-.25}};
   const nodoPrecio=el('mapaPrecio');if(nodoPrecio.removeAllListeners)nodoPrecio.removeAllListeners('plotly_click');
   Plotly.react(nodoPrecio,trazas,{...estilo,xaxis:{title:{text:'Relación con precios y valor (← no habla de costos · habla de precios y valor →)'},range:rangoX,gridcolor:T.rejilla,zerolinecolor:T.cero},yaxis:{title:{text:'Ánimo del comentario (abajo: queja · arriba: positivo)'},range:[-1.05,1.05],gridcolor:T.rejilla,zerolinecolor:T.cero},shapes:[{type:'line',x0:p.umbral,x1:p.umbral,y0:-1.05,y1:1.05,line:{color:T.umbral,width:T.alto?3:2,dash:'dash'}},{type:'line',x0:rangoX[0],x1:rangoX[1],y0:.2,y1:.2,line:{color:T.rejilla,width:1,dash:'dot'}},{type:'line',x0:rangoX[0],x1:rangoX[1],y0:-.2,y1:-.2,line:{color:T.rejilla,width:1,dash:'dot'}}]},{responsive:true,displaylogo:false}).then(()=>{
     nodoPrecio.on('plotly_click',evento=>{
       const id=evento.points[0].customdata, r=puntosPorId.get(id);
       const estado=r&&r.relacionado?'habla de precios (derecha de la línea)':'debajo del corte de precio';
       el('documentoPrecio').textContent=(r?etqFuente(r.fuente)+' · ':'')+id+' · '+estado+(r?' · tono '+tonoDe(r.polaridad)+' ('+dec(r.polaridad)+')':'')+' — '+(p.textos[id]||'');
     });
   });
   const ambito=unaFuente?' en '+etqFuente(fSel):' en todas las fuentes';
   el('lecturaPrecio').textContent=formato(visibles)+' reseñas visibles'+ambito+' · '+formato(derecha)+' están a la derecha de la línea punteada ('+pct(visibles?derecha/visibles:0)+' hablan de precios o valor).';
   actualizarResenasPrecio();
 }

 function graficarBarrasPrecio(){
   const T=tema(),colores=p.fuentes.map((_,i)=>T.serie[i%T.serie.length]);
   const estilo={paper_bgcolor:T.bg,plot_bgcolor:T.bg,font:{color:T.fgGrafica},margin:{t:20,l:65,r:20,b:85},legend:{orientation:'h',y:-.25}};
   Plotly.react('frecuenciaPrecio',[{type:'bar',x:p.fuentes.map(f=>etqFuente(f.fuente)),y:p.fuentes.map(f=>f.frecuencia*100),marker:marcadorBarrasLista(T,colores),text:p.fuentes.map(f=>formato(f.relacionados)+' de '+formato(f.total)),hovertemplate:'%{x}<br>%{y:.2f}% · %{text}<extra></extra>'}],{...estilo,xaxis:{gridcolor:T.rejilla},yaxis:{title:'Documentos relacionados (%)',gridcolor:T.rejilla,zerolinecolor:T.cero}},{responsive:true,displaylogo:false});
   const tonos=['positivo','neutro','negativo'];
   Plotly.react('tonoPrecio',tonos.map((tono,i)=>({type:'bar',name:tono,x:p.fuentes.map(f=>etqFuente(f.fuente)),y:p.fuentes.map(f=>f.relacionados?100*(f.tono[tono]||0)/f.relacionados:0),marker:marcadorBarra(T,i,T.tonos[i])})),{...estilo,barmode:'stack',xaxis:{gridcolor:T.rejilla},yaxis:{title:'Tono entre documentos relacionados (%)',gridcolor:T.rejilla,zerolinecolor:T.cero}},{responsive:true,displaylogo:false});
 }

 selFuente.onchange=()=>{el('documentoPrecio').textContent='Haz clic en cualquier punto de la gráfica para leer aquí esa reseña completa.';graficarMapaYResenasPrecio();};
 selFiltro.onchange=graficarMapaYResenasPrecio;
 refrescarPrecio=()=>{graficarMapaYResenasPrecio();graficarBarrasPrecio();};
 refrescarPrecio();
}

function poblarListaHtml(id,lineas){
 el(id).innerHTML=lineas.map(l=>'<li>'+l+'</li>').join('');
}

function mostrarResumenYPosteriores(){
 const p=D.posteriores, comp=p.comparacion, sent=p.sentimiento, prec=p.precio;
 const nombres=Object.fromEntries(comp.topicos.map(t=>[t.codigo,etiquetaTema(t)]));
 const activosTotal=total.documentos-total.ambos;
 const cosGlobal=comp.matriz_cosenos[MEDIA_CLAVE]||{};
 const cosMediaFuentes=ORDEN.reduce((s,f)=>s+(cosGlobal[f]??1),0)/Math.max(1,ORDEN.length);

 el('metricasGlobales').innerHTML=[
   [formato(total.documentos),'Documentos evaluados ('+formato(ORDEN.length)+' '+(ORDEN.length===1?'fuente':'fuentes')+')'],
   [formato(total.ambos)+' ('+pct(total.documentos?total.ambos/total.documentos:0)+')','Atípicos apartados por consenso'],
   [formato(activosTotal),'Documentos activos analizados'],
   [formato(comp.topicos.length)+' tópicos','Coseno medio al centroide global: '+dec(cosMediaFuentes)]
 ].map(([valor,etq])=>'<div><b>'+escapar(valor)+'</b><span>'+etq+'</span></div>').join('');

 const fmtSeq=(arr,lim)=>arr.length?arr.slice(0,lim).map(r=>escapar(r[2])+' ('+formato(r[3])+')').join(', '):'Sin registros';
 const uniAtip=D.secuencias.filter(r=>r[0]===TODAS_CLAVE&&r[1]===1);
 const biAtip=D.secuencias.filter(r=>r[0]===TODAS_CLAVE&&r[1]===2);
 const triAtip=D.secuencias.filter(r=>r[0]===TODAS_CLAVE&&r[1]===3);
 const ngGlobal=D.ngramas_corpus||{};
 const fmtGlobal=(clave,lim)=>(ngGlobal[clave]&&ngGlobal[clave].length)?ngGlobal[clave].slice(0,lim).map(r=>escapar(r[0])+' ('+formato(r[1])+')').join(', '):'Sin registros';
 const desgloseAtipFuentes=ORDEN.map(f=>{const a=D.acuerdos[f];return '<span>'+escapar(etqFuente(f))+': '+formato(a.ambos)+' de '+formato(a.documentos)+' ('+pct(a.documentos?a.ambos/a.documentos:0)+')</span>';}).join('');
 poblarListaHtml('resAtipicos',[
   '<b>Consenso y detectores:</b> '+formato(total.ambos)+' apartados ('+pct(total.documentos?total.ambos/total.documentos:0)+') · Sólo Bosque: '+formato(total.solo_bosque)+' · Sólo z-score: '+formato(total.solo_z),
   '<b>Acuerdo y distancia media:</b> acuerdo '+pct(total.acuerdo)+' · Jaccard '+pct(total.jaccard)+' · distancia coseno (atípicos / resto): '+dec(confirmado?confirmado.media_individual:null)+' / '+dec(resto?resto.media_individual:null),
   '<b>Atípicos por fuente:</b><div class="sublista-fuentes">'+desgloseAtipFuentes+'</div>',
   '<b>Unigramas en atípicos (corpus):</b> '+fmtSeq(uniAtip,5),
   '<b>Bigramas en atípicos (corpus):</b> '+fmtSeq(biAtip,4),
   '<b>Trigramas en atípicos (corpus):</b> '+fmtSeq(triAtip,3),
   '<b>N-gramas de todo el corpus (1 / 2 / 3):</b> '+fmtGlobal('1',4)+' · '+fmtGlobal('2',3)+' · '+fmtGlobal('3',2)
 ]);

 const posG=sent.fuentes.reduce((s,f)=>s+f.positivo,0), negG=sent.fuentes.reduce((s,f)=>s+f.negativo,0), neuG=sent.fuentes.reduce((s,f)=>s+f.neutro,0), totSent=sent.fuentes.reduce((s,f)=>s+f.total,0);
 const filasSentFuente=sent.fuentes.map(f=>'<span>'+escapar(etqFuente(f.fuente))+' (n='+formato(f.total)+'): +'+formato(f.positivo)+' ('+pct(f.total?f.positivo/f.total:0)+') · −'+formato(f.negativo)+' ('+pct(f.total?f.negativo/f.total:0)+') · neu '+formato(f.neutro)+' ('+pct(f.total?f.neutro/f.total:0)+')</span>').join('');
 const resumenTopicos=sent.topicos.map(t=>escapar(t.codigo)+' ('+formato(t.documentos_base)+' docs): '+escapar(t.semillas.slice(0,4).join(', '))).join(' · ');
 poblarListaHtml('resSentimiento',[
   '<b>Balance global (n='+formato(totSent)+'):</b> +'+formato(posG)+' positivos ('+pct(totSent?posG/totSent:0)+') · −'+formato(negG)+' negativos ('+pct(totSent?negG/totSent:0)+') · '+formato(neuG)+' neutros ('+pct(totSent?neuG/totSent:0)+')',
   '<b>Diferencia global (Pos − Neg):</b> '+((posG-negG)>=0?'+':'')+formato(posG-negG)+' documentos ('+(totSent?(((posG-negG)/totSent)>=0?'+':'')+(100*(posG-negG)/totSent).toFixed(2)+' pp':'0.00 pp')+')',
   '<b>Balance por fuente (Pos / Neg / Neu):</b><div class="sublista-fuentes">'+filasSentFuente+'</div>',
   '<b>Tópicos del corpus (BERTopic):</b> '+formato(sent.topicos.length)+' tópicos ('+formato(sent.base_bertopic-sent.sin_grupo)+' agrupados, '+formato(sent.sin_grupo)+' sin grupo)',
   '<b>Semillas principales:</b> '+resumenTopicos
 ]);

 const cosenosFuentes=ORDEN.map(f=>escapar(etqFuente(f))+': '+dec(cosGlobal[f])).join(' · ');
 const polFuentes=comp.fuentes.map(f=>escapar(etqFuente(f.fuente))+': '+dec(f.polaridad_media)).join(' · ');
 const filasTopicosGlobal=comp.topicos.map((t,i)=>{
   const pesosF=comp.fuentes.map(f=>f.topicos[i].peso);
   const mediaP=pesosF.reduce((a,b)=>a+b,0)/pesosF.length;
   const rangoP=Math.max(...pesosF)-Math.min(...pesosF);
   return '<span>'+escapar(nombres[t.codigo])+': media '+pct(mediaP)+(comp.fuentes.length>1?' · rango entre fuentes '+(100*rangoP).toFixed(1)+' pp':'')+'</span>';
 }).join('');
 poblarListaHtml('resImagen',[
   '<b>Similitud coseno media al centroide global:</b> '+dec(cosMediaFuentes),
   '<b>Coseno por fuente:</b> '+cosenosFuentes,
   '<b>Polaridad media por fuente (−1 a +1):</b> '+polFuentes,
   '<b>Peso medio y dispersión por tópico:</b><div class="sublista-fuentes">'+filasTopicosGlobal+'</div>'
 ]);

 const relG=prec.fuentes.reduce((s,f)=>s+f.relacionados,0), totPrecG=prec.fuentes.reduce((s,f)=>s+f.total,0);
 const posP=prec.fuentes.reduce((s,f)=>s+(f.tono.positivo||0),0), neuP=prec.fuentes.reduce((s,f)=>s+(f.tono.neutro||0),0), negP=prec.fuentes.reduce((s,f)=>s+(f.tono.negativo||0),0);
 const filasPrecioFuente=prec.fuentes.map(f=>'<span>'+escapar(etqFuente(f.fuente))+': '+formato(f.relacionados)+'/'+formato(f.total)+' ('+pct(f.frecuencia)+') — +'+(f.tono.positivo||0)+' / neu '+(f.tono.neutro||0)+' / −'+(f.tono.negativo||0)+'</span>').join('');
 const conteoTerminos=new Map();
 for(const f of prec.fuentes)for(const [pal,cnt] of f.contexto)conteoTerminos.set(pal,(conteoTerminos.get(pal)||0)+cnt);
 const topTerminos=[...conteoTerminos.entries()].sort((a,b)=>b[1]-a[1]).slice(0,5).map(([pal,cnt])=>escapar(pal)+' ('+formato(cnt)+')').join(', ')||'Sin términos del léxico';
 const maxSim=prec.cercanos.length?prec.cercanos[0].similitud_precio:null;
 poblarListaHtml('resPrecio',[
   '<b>Cobertura (umbral ≥ '+prec.umbral+'):</b> '+formato(relG)+' de '+formato(totPrecG)+' ('+pct(totPrecG?relG/totPrecG:0)+') · Media equiponderada entre fuentes: '+pct(prec.frecuencia_media),
   '<b>Tono en documentos de precio (n='+formato(relG)+'):</b> +'+formato(posP)+' ('+pct(relG?posP/relG:0)+') · neu '+formato(neuP)+' ('+pct(relG?neuP/relG:0)+') · −'+formato(negP)+' ('+pct(relG?negP/relG:0)+')',
   '<b>Frecuencia y tono por fuente:</b><div class="sublista-fuentes">'+filasPrecioFuente+'</div>',
   '<b>Términos frecuentes y similitud máx.:</b> '+topTerminos+(maxSim!=null?' · máx. '+dec(maxSim):'')
 ]);
 mostrarSentimiento(sent);
 mostrarComparacion();
 mostrarPrecio();
}

mostrarResumenYPosteriores();

function lexico(){
 const f=el('fuenteLex').value, base=D.acuerdos[f].ambos, colores=tema().serie;
 el('baseLex').textContent='Base de '+formato(base)+' documentos atípicos confirmados en '+etqFuente(f)+'. Cada palabra o secuencia cuenta una sola vez por documento tras la lematización.';
 const contNubes=el('nubesAtipicos');
 contNubes.replaceChildren();
 const titulosNube=[['1','Unigramas (palabras sueltas)'],['2','Bigramas (frases de dos palabras)'],['3','Trigramas (frases de tres palabras)']];
 const nubesFuente=(D.nubes_atipicos&&D.nubes_atipicos[f])||{};
 for(const [claveN,tituloTxt] of titulosNube){
   const palabras=nubesFuente[claveN]||[];
   const panel=document.createElement('div');panel.className='nube-panel';
   const titulo=document.createElement('h3');titulo.textContent=tituloTxt;
   const nota=document.createElement('p');nota.className='nota';nota.textContent='Hasta 35 expresiones más frecuentes. Pasa el cursor o haz clic sobre una expresión para leer hasta cinco documentos atípicos donde aparece.';
   const evidencia=document.createElement('div');evidencia.className='evidencia-nube';evidencia.setAttribute('aria-live','polite');
   if(palabras.length){
     const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 1000 470');svg.setAttribute('role','group');svg.setAttribute('aria-label',tituloTxt);
     evidencia.textContent='Selecciona una expresión de la nube para consultar ejemplos.';
     palabras.forEach((palabra,i)=>{
       const texto=document.createElementNS(svg.namespaceURI,'text');
       texto.setAttribute('x',palabra.x);texto.setAttribute('y',palabra.y);
       texto.setAttribute('font-size',palabra.tamano);texto.setAttribute('fill',colores[i%colores.length]);
       texto.setAttribute('tabindex','0');texto.setAttribute('role','button');texto.setAttribute('aria-label',palabra.expresion+', '+palabra.total+' documentos');
       texto.textContent=palabra.expresion;
       const mostrar=()=>{
         evidencia.replaceChildren();
         const cabecera=document.createElement('p');cabecera.textContent='«'+palabra.expresion+'» · '+formato(palabra.total)+' documentos atípicos ('+pct(base?palabra.total/base:0)+'). Mostrando '+palabra.ejemplos.length+':';
         const lista=document.createElement('ol');
         palabra.ejemplos.forEach(id=>{const fila=porId.get(id);const li=document.createElement('li');li.textContent=(fila?etqFuente(fila[1])+' · ':'')+id+' — '+(fila?fila[10]:'');lista.append(li);});
         evidencia.append(cabecera,lista);
       };
       texto.addEventListener('mouseenter',mostrar);texto.addEventListener('focus',mostrar);texto.addEventListener('click',mostrar);texto.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();mostrar();}});
       svg.append(texto);
     });
     panel.append(titulo,nota,svg,evidencia);
   }else{
     evidencia.textContent='Sin expresiones atípicas registradas para este orden en esta fuente.';
     panel.append(titulo,nota,evidencia);
   }
   contNubes.append(panel);
 }
 el('listas').innerHTML=['Unigramas','Bigramas','Trigramas'].map((t,n)=>{
   const items=D.secuencias.filter(r=>r[0]===f&&r[1]===n+1);
   return '<div><h3>'+t+'</h3>'+(items.length?'<ol>'+items.map(r=>'<li>'+escapar(r[2])+' <span>'+r[3]+'</span></li>').join('')+'</ol>':'<p class="nota">Sin secuencias registradas.</p>')+'</div>';
 }).join('');
}
function dibujar(){
 const T=tema(),fuente=el('fuente').value,filtro=el('filtro').value,pca=el('vista').value==='pca',trazas=[];let cuenta=0;
 for(let voto=0;voto<4;voto++){
  if(filtro!=='todas'&&Number(filtro)!==voto)continue;
  const filas=D.puntos.filter(r=>(fuente===TODAS_CLAVE||r[1]===fuente)&&Number(r[2])+2*Number(r[3])===voto);cuenta+=filas.length;
  trazas.push({type:'scattergl',mode:'markers',name:nombresVoto[voto],x:filas.map(r=>r[pca?8:4]),y:filas.map(r=>r[pca?9:6]),customdata:filas.map(r=>r[0]),text:filas.map(r=>escapar(etqFuente(r[1]))+' · '+escapar(r[0])+'<br>'+nombresVoto[voto]+' · distancia global '+dec(r[7])+'<br>'+escapar(r[10].slice(0,120))),hovertemplate:'%{text}<extra></extra>',marker:{color:T.votos[voto],opacity:voto?(T.alto?.96:.86):(T.alto?.52:.34),size:voto?(T.alto?9:7.5):(T.alto?6:4.5),symbol:['circle','diamond','square','cross'][voto],line:T.alto&&voto?{color:T.bg,width:.8}:{width:0}}});
 }
 const eje=t=>({title:{text:t},gridcolor:T.rejilla,zeroline:false});
 Plotly.react('mapa',trazas,{paper_bgcolor:T.bg,plot_bgcolor:T.bg,font:{color:T.fgGrafica},margin:{t:12,l:62,b:80,r:10},legend:{orientation:'h',y:-.2},xaxis:eje(pca?'Primera componente principal':'Puntaje z de distancia al centroide de la fuente'),yaxis:eje(pca?'Segunda componente principal':'Puntuación de anomalía de Isolation Forest')},{responsive:true,displaylogo:false,scrollZoom:false});
 el('lectura').textContent=formato(cuenta)+' documentos visibles. '+(pca?'Estos dos ejes recogen '+pct(D.varianza[0]+D.varianza[1])+' de la variación de los embeddings.':'En ambos ejes, un valor más alto indica mayor rareza dentro de su fuente.');
 if(!el('pasaje').textContent)el('pasaje').textContent='Selecciona un punto para leer el documento limpio.';
}
for(const id of ['fuente','filtro','vista'])el(id).onchange=dibujar;
el('fuenteLex').onchange=lexico;lexico();

const enlaces=[...document.querySelectorAll('.pestanas a')];
function activar(){
 const elegido=enlaces.find(a=>a.hash===location.hash)||enlaces[0];
 for(const a of enlaces){const activo=a===elegido;el(a.hash.slice(1)).hidden=!activo;if(activo)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');}
 if(elegido.hash==='#precio')for(const id of ['mapaPrecio','frecuenciaPrecio','tonoPrecio'])if(el(id).data)Plotly.Plots.resize(el(id));
 if(elegido.hash==='#imagenes')for(const id of ['barrasTemas','barrasBrechas','compararTonos','histPolaridad','alineacionGlobal','mapaImagen'])if(el(id).data)Plotly.Plots.resize(el(id));
 if(elegido.hash==='#sentimiento' && el('mapaSentimiento').data && !el('mapaSentimiento').hidden)Plotly.Plots.resize(el('mapaSentimiento'));
 if(elegido.hash==='#atipicos'){
  if(el('mapa').data){Plotly.Plots.resize(el('mapa'));}
  else{dibujar();el('mapa').on('plotly_click',e=>{const r=porId.get(e.points[0].customdata);if(r)el('pasaje').textContent=etqFuente(r[1])+' · '+r[0]+' · '+nombresVoto[Number(r[2])+2*Number(r[3])]+' · texto limpio — '+r[10];});}
 }
}
for(const enlace of [...enlaces,...document.querySelectorAll('.ir-seccion')])enlace.addEventListener('click',evento=>{
 if(evento.ctrlKey||evento.metaKey||evento.shiftKey||evento.altKey)return;
 evento.preventDefault();if(location.hash!==enlace.hash)history.pushState(null,'',enlace.hash);
 activar();window.scrollTo(0,0);el(enlace.hash.slice(1)).focus({preventScroll:true});
});
window.addEventListener('popstate',activar);window.addEventListener('hashchange',activar);activar();
</script></body></html>
"""


def limpiar_repeticiones(texto):
    texto = REPETICION_LARGA.sub(' ', texto)
    return REPETICION_BREVE.sub(
        lambda coincidencia: coincidencia[0][:2] if coincidencia[1].casefold() in {'l', 'r', 'c'} else coincidencia[1],
        texto,
    )


def pasajes(texto):
    palabras = texto.split()
    if len(palabras) <= 60:
        return [texto]
    return [' '.join(parte) for parte in np.array_split(palabras, int(np.ceil(len(palabras) / 40)))]


def vectores_documentales(textos, modelo):
    trozos = [p for texto in textos for p in pasajes(texto)]
    duenos = np.repeat(np.arange(len(textos)), [len(pasajes(t)) for t in textos])
    emb = modelo.encode(trozos, normalize_embeddings=True, batch_size=64)
    vectores = np.zeros((len(textos), emb.shape[1]), dtype=np.float32)
    np.add.at(vectores, duenos, emb)
    return normalize(vectores)


def polaridades(textos):
    avisos_transformers.set_verbosity_error()
    modelo = pipeline(
        'sentiment-analysis', model='nlptown/bert-base-multilingual-uncased-sentiment',
        top_k=None, truncation=True, max_length=256, device=-1,
    )
    distintos = list(dict.fromkeys(p for t in textos for p in pasajes(t)))
    valores = {}
    for inicio in range(0, len(distintos), 32):
        bloque = distintos[inicio:inicio + 32]
        for texto, respuesta in zip(bloque, modelo(bloque, batch_size=16)):
            probabilidades = {r['label'][0]: r['score'] for r in respuesta}
            valores[texto] = probabilidades['4'] + probabilidades['5'] - probabilidades['1'] - probabilidades['2']
    return np.array([float(np.mean([valores[p] for p in pasajes(t)])) for t in textos])


def lemas_y_ngramas(textos):
    lengua = spacy.load('es_core_news_md', exclude=['ner'])
    lemas, secuencias = [], []
    for doc in lengua.pipe(textos, batch_size=64):
        contenido, expresiones = [], set()
        for oracion in doc.sents:
            ventana = []
            for token in oracion:
                base = token.lemma_.lower().split(' ')[0]
                raiz = base.translate(str.maketrans('áéíóúü', 'aeiouu'))
                forma = token.lower_.translate(str.maketrans('áéíóúü', 'aeiouu'))
                if (
                    not token.is_alpha or token.is_stop or not raiz.isalpha()
                    or len(raiz) < 2 or raiz in VACIAS or forma in VACIAS or lengua.vocab[base].is_stop
                ):
                    ventana.clear()
                    continue
                contenido.append(raiz)
                if not lengua.vocab[base].has_vector or (token.pos_ == 'VERB' and not raiz.endswith(('ar', 'er', 'ir'))):
                    ventana.clear()
                    continue
                ventana.append((raiz, token.pos_))
                ventana = ventana[-3:]
                expresiones.add(('Unigrama', raiz))
                if len(ventana) >= 2:
                    patron = PATRONES.get((ventana[-2][1], ventana[-1][1]))
                    if patron:
                        expresiones.add((patron, ventana[-2][0] + ' ' + raiz))
                if len(ventana) == 3:
                    expresiones.add(('Trigrama', ' '.join(w for w, _ in ventana)))
        lemas.append(contenido)
        secuencias.append(expresiones)
    return lemas, secuencias


def temas_del_corpus(lemas, vectores, fuentes):
    utiles = [i for i, l in enumerate(lemas) if l]
    if len(utiles) < 8:
        raise ValueError('Se necesitan al menos ocho documentos con palabras útiles para identificar tópicos.')
    if len(utiles) > 3000:
        rng = np.random.default_rng(21)
        por_f = defaultdict(list)
        for i in utiles:
            por_f[fuentes[i]].append(i)
        cupo = max(250, 3000 // max(1, len(por_f)))
        elegidos = []
        for lista_i in por_f.values():
            if len(lista_i) <= cupo:
                elegidos.extend(lista_i)
            else:
                elegidos.extend(rng.choice(lista_i, cupo, replace=False).tolist())
        elegidos.sort()
    else:
        elegidos = utiles

    textos = [' '.join(lemas[i]) for i in elegidos]
    emb_sub = vectores[elegidos]
    modelo = BERTopic(
        embedding_model=None,
        umap_model=UMAP(n_neighbors=min(12, len(textos) - 1), n_components=min(5, len(textos) - 2), metric='cosine', random_state=21),
        hdbscan_model=HDBSCAN(min_cluster_size=max(3, min(14, len(textos) // 12)), min_samples=2),
        vectorizer_model=CountVectorizer(token_pattern=r'(?u)\b[^\W\d_]{2,}\b'),
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True), top_n_words=10,
    )
    grupos, _ = modelo.fit_transform(textos, embeddings=emb_sub)
    ids = sorted(set(grupos) - {-1})
    if len(ids) < 2:
        k_respaldo = min(4, max(2, len(textos) // 15))
        etiquetas_km = KMeans(n_clusters=k_respaldo, n_init=10, random_state=21).fit_predict(emb_sub)
        vec = CountVectorizer(token_pattern=r'(?u)\b[^\W\d_]{2,}\b')
        documentos_grupo = [' '.join(textos[j] for j in range(len(textos)) if etiquetas_km[j] == c) for c in range(k_respaldo)]
        matriz_c = vec.fit_transform(documentos_grupo)
        ctfidf = ClassTfidfTransformer(reduce_frequent_words=True).fit_transform(matriz_c).toarray()
        vocab = vec.get_feature_names_out()
        semillas = [
            [(str(vocab[idx]), float(ctfidf[c, idx])) for idx in np.argsort(-ctfidf[c])[:10] if ctfidf[c, idx] > 0]
            for c in range(k_respaldo)
        ]
        return semillas, [int(g) for g in etiquetas_km], len(textos)
    semillas = [[(w, float(p)) for w, p in modelo.get_topic(i)[:10] if w and p > 0] for i in ids]
    return semillas, [int(g) for g in grupos], len(textos)


def lda_guiado(indices, lemas, semillas):
    k_total = len(semillas)
    indices = [i for i in indices if lemas[i]]
    if not indices:
        return pd.DataFrame(columns=range(k_total)), [(0, 0)] * k_total, [[] for _ in range(k_total)]
    diccionario = Dictionary([lemas[i] for i in indices])
    bolsas = [diccionario.doc2bow(lemas[i]) for i in indices]
    eta = np.full((k_total, len(diccionario)), .02, dtype=np.float32)
    compartidas = Counter(w for tema in semillas for w, _ in tema)
    cobertura = []
    for i, tema in enumerate(semillas):
        presentes = {w for w, _ in tema if w in diccionario.token2id}
        cobertura.append((len(presentes), sum(not presentes.isdisjoint(lemas[idx]) for idx in indices)))
        for palabra in presentes:
            tid = diccionario.token2id[palabra]
            eta[i, tid] += max(5, .5 * diccionario.cfs[tid]) / compartidas[palabra]
    modelo = LdaModel(
        id2word=diccionario, num_topics=k_total, eta=eta, alpha='symmetric',
        passes=8, iterations=70, update_every=0, random_state=21,
    )
    modelo.sync_state()
    modelo.update(bolsas)
    gamma, _ = modelo.inference(bolsas)
    theta = pd.DataFrame(gamma / gamma.sum(axis=1, keepdims=True), index=indices)
    vocabulario = [[w for w, _ in modelo.show_topic(i, 10)] for i in range(k_total)]
    return theta, cobertura, vocabulario


def calcular_extremos_topico(theta, codigos, activos, vectores_activos, k=10):
    if theta.empty:
        return {c: dict(total=0, cercanas=[], lejanas=[]) for c in codigos}, []
    posiciones = theta.index.to_numpy(dtype=int)
    probs = theta.to_numpy(dtype=np.float64)
    dominante = np.argmax(probs, axis=1)
    salida = {}
    filas_csv = []
    for t, codigo in enumerate(codigos):
        miembros = np.flatnonzero(dominante == t)
        if not len(miembros):
            salida[codigo] = dict(total=0, cercanas=[], lejanas=[])
            continue
        pos_m = posiciones[miembros]
        vecs = vectores_activos[pos_m]
        centro = vecs.mean(axis=0)
        norma = float(np.linalg.norm(centro))
        centro_u = centro / norma if norma > 0 else centro
        sim = np.clip(vecs @ centro_u, -1.0, 1.0)
        ord_cer = np.argsort(-sim, kind='mergesort')[:k]
        ord_lej = np.argsort(sim, kind='mergesort')[:k]
        cercanas = [
            [str(activos.iloc[pos_m[j]].id_documento), round(float(sim[j]), 4), round(float(probs[miembros[j], t]), 4)]
            for j in ord_cer
        ]
        lejanas = [
            [str(activos.iloc[pos_m[j]].id_documento), round(float(sim[j]), 4), round(float(probs[miembros[j], t]), 4)]
            for j in ord_lej
        ]
        salida[codigo] = dict(total=int(len(miembros)), cercanas=cercanas, lejanas=lejanas)
        for tipo_ext, indices_ord in (('cercana', ord_cer), ('lejana', ord_lej)):
            for rango, j in enumerate(indices_ord, start=1):
                doc_fila = activos.iloc[pos_m[j]]
                filas_csv.append(dict(
                    topico=codigo, extremo=tipo_ext, orden=rango,
                    id_documento=doc_fila.id_documento, fuente=doc_fila.fuente,
                    similitud_centroide=round(float(sim[j]), 6),
                    distancia_coseno=round(float(1 - sim[j]), 6),
                    peso_lda=round(float(probs[miembros[j], t]), 6),
                    texto=doc_fila.texto,
                ))
    return salida, filas_csv


def metricas_acuerdo(bosque, z):
    union = int((bosque | z).sum())
    ambos = int((bosque & z).sum())
    return dict(
        documentos=int(len(bosque)),
        ambos=ambos,
        solo_bosque=int((bosque & ~z).sum()),
        solo_z=int((z & ~bosque).sum()),
        ninguno=int((~bosque & ~z).sum()),
        acuerdo=float((bosque == z).mean()) if len(bosque) else 1.0,
        jaccard=float(ambos / union) if union else None,
    )


def construir_nube_svg(evidencia_patron):
    conteos = {exp: len(ids) for exp, ids in evidencia_patron.items() if ids}
    if not conteos:
        return []
    nube = WordCloud(
        width=1000, height=440, max_words=35, min_font_size=14,
        max_font_size=68, margin=24, prefer_horizontal=1,
        random_state=21, relative_scaling=.5,
    ).generate_from_frequencies(conteos)
    palabras = []
    for (expresion, _), tamano, (y, x), _, _ in nube.layout_:
        fuente_nube = ImageFont.truetype(nube.font_path, int(tamano))
        _, (offset_x, offset_y) = fuente_nube.font.getsize(expresion)
        ascenso, _ = fuente_nube.getmetrics()
        ids = evidencia_patron[expresion]
        palabras.append(dict(
            expresion=expresion, total=len(ids), ejemplos=ids[:5],
            x=int(x - offset_x), y=int(y + ascenso - offset_y), tamano=int(tamano),
        ))
    return palabras


def renderizar_tablero(paquete, titulo):
    fuente_b64 = base64.b64encode(Path(WordCloud().font_path).read_bytes()).decode()
    contenido = json.dumps(paquete, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    titulo_seguro = (
        str(titulo).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('"', '&quot;')
    )
    pagina = PLANTILLA_TABLERO.replace('<!-- TITULO -->', titulo_seguro)
    pagina = pagina.replace('<!-- FUENTE NUBE -->', fuente_b64)
    pagina = pagina.replace('<!-- PLOTLY -->', '<script>' + get_plotlyjs() + '</script>')
    return pagina.replace('<!-- CORPUS -->', contenido)


def asignar_identificadores(corpus, entrada):
    if 'id_documento' in entrada.columns:
        candidatos = entrada.loc[corpus.index, 'id_documento'].astype(str).str.strip()
        if candidatos.ne('').all() and candidatos.is_unique:
            return candidatos.reset_index(drop=True)
    contadores = Counter()
    ids = []
    for fuente in corpus.fuente:
        contadores[fuente] += 1
        prefijo = re.sub(r'[^a-zA-Z0-9_-]+', '_', str(fuente)).strip('_') or 'doc'
        ids.append(f'{prefijo}-{contadores[fuente]}')
    return pd.Series(ids)


PALABRAS_NUMERO = {
    'uno': 1, 'primera': 1, 'primero': 1,
    'dos': 2, 'segunda': 2, 'segundo': 2,
    'tres': 3, 'tercera': 3, 'tercero': 3,
    'cuatro': 4, 'cuarta': 4, 'cuarto': 4,
    'cinco': 5, 'quinta': 5, 'quinto': 5,
    'seis': 6, 'sexta': 6, 'sexto': 6,
    'siete': 7, 'septima': 7, 'séptima': 7,
    'ocho': 8, 'octava': 8,
    'nueve': 9, 'novena': 9,
    'diez': 10, 'decima': 10, 'décima': 10,
}


def leer_csv_flexible(ruta, tiene_encabezado=True, nrows=None):
    cabecera = 0 if tiene_encabezado else None
    ultimo_error = None
    for codificacion in ('utf-8-sig', 'utf-8', 'latin-1'):
        try:
            tabla = pd.read_csv(
                ruta, header=cabecera, nrows=nrows, dtype=str, keep_default_na=False, encoding=codificacion
            )
            if not tiene_encabezado:
                tabla.columns = [f'Columna {i + 1}' for i in range(tabla.shape[1])]
            else:
                tabla.columns = [
                    str(c).strip() if str(c).strip() and not str(c).startswith('Unnamed:') else f'Columna {i + 1}'
                    for i, c in enumerate(tabla.columns)
                ]
            return tabla
        except UnicodeDecodeError as err:
            ultimo_error = err
    raise ultimo_error


def sugerir_tiene_encabezado(ruta):
    muestra = leer_csv_flexible(ruta, tiene_encabezado=False, nrows=10)
    if muestra.empty:
        return True
    fila0 = [str(v).strip() for v in muestra.iloc[0].tolist()]
    no_vacios = [v for v in fila0 if v]
    if not no_vacios or len(no_vacios) != len({v.lower() for v in no_vacios}):
        return False
    claves_comunes = {
        'texto', 'comentario', 'comentarios', 'resena', 'reseña', 'resenas', 'reseñas',
        'opinion', 'opinión', 'review', 'reviews', 'fuente', 'tienda', 'plataforma',
        'categoria', 'categoría', 'producto', 'id', 'id_documento', 'fecha', 'estrellas',
        'calificacion', 'calificación', 'rating', 'autor', 'usuario', 'titulo', 'título',
    }
    for celda in no_vacios:
        if re.fullmatch(r'[-+]?\d+([.,]\d+)?', celda) or re.fullmatch(r'\d{4}[-/]\d{1,2}[-/]\d{1,2}.*', celda):
            return False
        palabras = celda.split()
        if len(celda) > 42 or len(palabras) >= 4:
            return False
        if len(palabras) == 3 and not ({p.lower() for p in palabras} & claves_comunes):
            return False
    if any(c.lower() in claves_comunes for c in no_vacios):
        return True
    if len(muestra) >= 2:
        largo_fila0 = max(len(c) for c in no_vacios)
        resto = muestra.iloc[1:]
        largo_resto = max(
            (resto[col].astype(str).str.len().mean() for col in resto.columns),
            default=0.0,
        )
        if largo_fila0 > 25 and largo_resto <= largo_fila0 * 1.1:
            return False
    return True


def resolver_columna(columnas, seleccion, permitir_ninguna=False):
    if permitir_ninguna and (seleccion is None or str(seleccion).strip().lower() in ('', '0', 'ninguna', 'ninguno', 'no', 'n')):
        return None
    if seleccion is None:
        raise ValueError('No se especificó la columna a utilizar.')
    limpio = str(seleccion).strip()
    if limpio in columnas:
        return limpio
    minusculas = {c.lower(): c for c in columnas}
    if limpio.lower() in minusculas:
        return minusculas[limpio.lower()]
    indice = None
    if limpio.isdigit():
        indice = int(limpio)
    else:
        limpio_col = re.sub(r'^(columna|col)\s*', '', limpio.lower()).strip()
        if limpio_col.isdigit():
            indice = int(limpio_col)
        elif limpio_col in PALABRAS_NUMERO:
            indice = PALABRAS_NUMERO[limpio_col]
    if indice is not None and 1 <= indice <= len(columnas):
        return columnas[indice - 1]
    disponibles = ', '.join(f'{i + 1} ({c})' for i, c in enumerate(columnas))
    raise ValueError(f'No se encontró la columna «{seleccion}». Columnas disponibles: {disponibles}.')


def expandir_rutas_csv(entradas):
    rutas = []
    for entrada in entradas:
        p = Path(entrada).expanduser()
        if p.is_dir():
            rutas.extend(sorted(p.glob('*.csv')))
        elif p.is_file():
            rutas.append(p)
    return rutas


def interpretar_entrada_rutas(respuesta, por_defecto):
    texto = respuesta.strip()
    if not texto:
        return [por_defecto]
    directo = texto.strip().strip('"').strip("'")
    if Path(directo).expanduser().exists():
        return [directo]
    try:
        partes = shlex.split(texto)
        if partes:
            return partes
    except ValueError:
        pass
    return [directo]


def preguntar_consola(mensaje, por_defecto=''):
    sufijo = f' [{por_defecto}]' if str(por_defecto) != '' else ''
    try:
        respuesta = input(f'{mensaje}{sufijo}: ').strip()
    except EOFError:
        return str(por_defecto)
    return respuesta if respuesta else str(por_defecto)


def sugerir_columna_texto(muestra):
    preferidas = ('texto', 'comentario', 'comentarios', 'resena', 'reseña', 'opinion', 'opinión', 'review')
    mapa = {c.lower(): i for i, c in enumerate(muestra.columns)}
    for pref in preferidas:
        if pref in mapa:
            return mapa[pref] + 1
    if muestra.empty:
        return 1
    promedios = [
        muestra[col].astype(str).map(lambda s: len(s.split())).mean()
        for col in muestra.columns
    ]
    return int(np.argmax(promedios)) + 1


def sugerir_columna_fuente(muestra, idx_texto, tiene_encabezado):
    if not tiene_encabezado or len(muestra.columns) < 2:
        return 0
    preferidas = ('fuente', 'tienda', 'plataforma', 'canal', 'categoria', 'categoría', 'producto', 'marca')
    for i, col in enumerate(muestra.columns, start=1):
        if i != idx_texto and col.lower() in preferidas:
            return i
    return 0


def seleccionar_columnas_interactivo(rutas, tiene_encabezado_forzado=None, col_fuente_actual=None):
    primera = rutas[0]
    vista_cruda = leer_csv_flexible(primera, tiene_encabezado=False, nrows=2)
    if vista_cruda.empty:
        raise ValueError(f'El archivo «{primera}» está vacío.')

    if tiene_encabezado_forzado is None:
        sugerencia_enc = sugerir_tiene_encabezado(primera)
        celdas_fila1 = ' | '.join(
            f'«{str(v).strip()[:45]}{"…" if len(str(v).strip()) > 45 else ""}»'
            for v in vista_cruda.iloc[0].tolist()[:5]
        )
        print(f'\nArchivo de referencia: {primera.name}')
        print(f'Primera fila del CSV: {celdas_fila1}')
        resp_enc = preguntar_consola(
            '¿El CSV tiene encabezado en la primera fila? (s/n)',
            's' if sugerencia_enc else 'n',
        ).lower()
        tiene_encabezado = resp_enc not in ('n', 'no', '0', 'false')
    else:
        tiene_encabezado = bool(tiene_encabezado_forzado)

    muestra = leer_csv_flexible(primera, tiene_encabezado=tiene_encabezado, nrows=15)
    columnas = list(muestra.columns)
    etiqueta_modo = 'con encabezado' if tiene_encabezado else 'sin encabezado (numeradas como Columna 1, 2, 3…)'
    print(f'\nColumnas disponibles en «{primera.name}» ({etiqueta_modo}):')
    for i, col in enumerate(columnas, start=1):
        ejemplos_col = [str(v).strip() for v in muestra[col].tolist() if str(v).strip()]
        ejemplo = ejemplos_col[0][:65] + ('…' if ejemplos_col and len(ejemplos_col[0]) > 65 else '') if ejemplos_col else '(vacío)'
        print(f'  [{i}] {col} — ej.: «{ejemplo}»')

    sugerida_txt = sugerir_columna_texto(muestra)
    col_texto = columnas[sugerida_txt - 1]
    idx_texto = sugerida_txt
    for _ in range(4):
        instruccion_txt = (
            '¿En qué columna está el texto? (escribe el número o el encabezado)'
            if tiene_encabezado else
            '¿En qué columna está el texto? (escribe 1, 2, 3… o «Columna 1», «Columna 2»…)'
        )
        eleccion_txt = preguntar_consola(instruccion_txt, str(sugerida_txt))
        try:
            col_texto = resolver_columna(columnas, eleccion_txt)
            idx_texto = columnas.index(col_texto) + 1
            break
        except ValueError as err:
            print(f'  Aviso: {err}')

    col_fuente = None
    if col_fuente_actual is not None:
        try:
            posible = resolver_columna(columnas, col_fuente_actual, permitir_ninguna=True)
            if posible != col_texto:
                col_fuente = posible
        except ValueError:
            col_fuente = None
    elif len(columnas) >= 2:
        sugerida_fte = sugerir_columna_fuente(muestra, idx_texto, tiene_encabezado)
        for _ in range(4):
            eleccion_fte = preguntar_consola(
                '¿Qué columna indica la fuente/categoría? (0 = ninguna, usar nombre del archivo)',
                str(sugerida_fte),
            )
            try:
                elegida = resolver_columna(columnas, eleccion_fte, permitir_ninguna=True)
                if elegida == col_texto:
                    print('  Aviso: Esa columna ya fue elegida para el texto. Elige otra o escribe 0.')
                    continue
                col_fuente = elegida
                break
            except ValueError as err:
                print(f'  Aviso: {err}')

    print(
        f'Configuración elegida -> Texto: «{col_texto}» | '
        f'Fuente: «{col_fuente if col_fuente else "nombre del archivo"}» | '
        f'Encabezado: {"sí" if tiene_encabezado else "no"}\n'
    )
    return tiene_encabezado, col_texto, col_fuente


def cargar_entradas(rutas, col_texto, col_fuente, tiene_encabezado=True):
    partes = []
    for ruta in rutas:
        tabla = leer_csv_flexible(ruta, tiene_encabezado=tiene_encabezado)
        col_txt_real = resolver_columna(list(tabla.columns), col_texto)
        col_fte_real = None
        if col_fuente is not None:
            try:
                candidata = resolver_columna(list(tabla.columns), col_fuente, permitir_ninguna=True)
                if candidata != col_txt_real:
                    col_fte_real = candidata
            except ValueError:
                col_fte_real = None
        parte = pd.DataFrame({
            'texto': tabla[col_txt_real].astype(str),
            'fuente': tabla[col_fte_real].astype(str) if col_fte_real else (ruta.stem or 'General'),
        })
        if tiene_encabezado and 'id_documento' in tabla.columns:
            parte['id_documento'] = tabla['id_documento'].astype(str)
        partes.append(parte)
    return pd.concat(partes, ignore_index=True)


def ejecutar(args):
    rutas = expandir_rutas_csv(args.csv)
    if not rutas:
        raise ValueError('La ruta indicada no contiene archivos CSV.')

    tiene_encabezado = False if getattr(args, 'sin_encabezado', False) else (True if getattr(args, 'con_encabezado', False) else None)
    interactivo = getattr(args, 'elegir_columna', False) or args.texto is None

    if interactivo:
        tiene_enc, col_texto, col_fuente = seleccionar_columnas_interactivo(
            rutas, tiene_encabezado_forzado=tiene_encabezado, col_fuente_actual=args.fuente
        )
    else:
        tiene_enc = True if tiene_encabezado is None else tiene_encabezado
        col_texto = args.texto
        col_fuente = args.fuente if args.fuente is not None else ('fuente' if tiene_enc else None)

    entrada = cargar_entradas(rutas, col_texto, col_fuente, tiene_encabezado=tiene_enc)
    corpus = entrada[['fuente', 'texto']].copy()
    corpus['fuente'] = corpus.fuente.astype(str).str.strip()
    corpus['texto'] = corpus.texto.astype(str)
    mascara_inicial = corpus.fuente.ne('') & corpus.texto.str.split().str.len().ge(3)
    corpus = corpus.loc[mascara_inicial].copy()
    entrada_filtrada = entrada.loc[mascara_inicial].copy()
    corpus['texto'] = corpus.texto.map(limpiar_repeticiones).str.replace(r'\s+', ' ', regex=True).str.strip()
    mascara_limpia = corpus.texto.str.split().str.len().ge(3)
    corpus = corpus.loc[mascara_limpia].reset_index(drop=True)
    entrada_filtrada = entrada_filtrada.loc[mascara_limpia].reset_index(drop=True)
    corpus.insert(0, 'id_documento', asignar_identificadores(corpus, entrada_filtrada))
    if len(corpus) < 10:
        raise ValueError('Se requieren al menos diez documentos válidos.')

    orden_fuentes = list(dict.fromkeys(corpus.fuente))
    etiquetas_conocidas = {
        'amazon': 'Amazon', 'mercadolibre': 'Mercado Libre', 'google': 'Google Reviews',
        'tripadvisor': 'TripAdvisor', 'reddit': 'Reddit', 'instagram': 'Instagram',
    }
    nombres_fuentes = {f: etiquetas_conocidas.get(f.lower(), f) for f in orden_fuentes}

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    encoder = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', local_files_only=True)
    vectores = vectores_documentales(corpus.texto.tolist(), encoder)
    pca = PCA(n_components=2)
    plano = pca.fit_transform(vectores)
    corpus[['x', 'y']] = plano

    # 1. Detección por consenso (Isolation Forest + z-score sobre distancia al centroide de la fuente)
    corpus['bosque'] = False
    corpus['z_score'] = False
    corpus['magnitud_z'] = 0.0
    corpus['corte_z'] = float(args.z_score)
    corpus['puntuacion_bosque'] = 0.0
    for fuente in orden_fuentes:
        ix = np.flatnonzero(corpus.fuente.eq(fuente).to_numpy())
        centro_fuente = normalize(vectores[ix].mean(axis=0, keepdims=True))[0]
        distancia = 1 - vectores[ix] @ centro_fuente
        desviacion = distancia.std()
        z = (distancia - distancia.mean()) / desviacion if desviacion > 1e-12 else np.zeros(len(ix))
        if len(ix) >= 5:
            detector = IsolationForest(contamination=args.contaminacion, n_estimators=200, random_state=21).fit(vectores[ix])
            corpus.loc[ix, 'puntuacion_bosque'] = -detector.score_samples(vectores[ix])
            corpus.loc[ix, 'bosque'] = detector.predict(vectores[ix]) == -1
        corpus.loc[ix, 'magnitud_z'] = z
        corpus.loc[ix, 'z_score'] = z > args.z_score
    corpus['atipico'] = corpus.bosque & corpus.z_score

    votos_csv = []
    acuerdos_tablero = {}
    for fuente in orden_fuentes:
        grupo = corpus.loc[corpus.fuente.eq(fuente)]
        bosque_s, z_s = grupo.bosque.to_numpy(), grupo.z_score.to_numpy()
        union = int((bosque_s | z_s).sum())
        consenso = int((bosque_s & z_s).sum())
        votos_csv.append(dict(
            fuente=fuente, documentos=len(grupo), bosque=int(bosque_s.sum()),
            z_score=int(z_s.sum()), consenso=consenso,
            tasa_consenso=consenso / union if union else 1.0,
        ))
        acuerdos_tablero[fuente] = metricas_acuerdo(bosque_s, z_s)
    acuerdos_tablero['__todas__'] = metricas_acuerdo(corpus.bosque.to_numpy(), corpus.z_score.to_numpy())
    pd.DataFrame(votos_csv).to_csv(salida / 'acuerdo_de_atipicos.csv', index=False)

    centro_global = normalize(vectores.mean(axis=0, keepdims=True))[0]
    corpus['distancia_global'] = np.clip(1 - vectores @ centro_global, 0.0, 2.0)
    pd.DataFrame([
        dict(
            grupo=nombre, documentos=int(mascara.sum()),
            distancia_coseno_media=float(corpus.loc[mascara, 'distancia_global'].mean()),
        )
        for nombre, mascara in [('Bosque', corpus.bosque), ('Z-score', corpus.z_score), ('Consenso', corpus.atipico)]
        if mascara.any()
    ]).to_csv(salida / 'contraste_de_atipicos.csv', index=False)

    contrastes_tablero = []
    for nombre_grupo, mascara in [
        ('Todo el corpus', np.ones(len(corpus), dtype=bool)),
        ('Isolation Forest', corpus.bosque.to_numpy()),
        ('Z-score', corpus.z_score.to_numpy()),
        ('Ambos métodos', corpus.atipico.to_numpy()),
        ('Resto', (~corpus.atipico).to_numpy()),
    ]:
        miembros = vectores[mascara]
        promedio = miembros.mean(axis=0) if len(miembros) else None
        norma = float(np.linalg.norm(promedio)) if promedio is not None else 0.0
        contrastes_tablero.append(dict(
            grupo=nombre_grupo,
            documentos=int(len(miembros)),
            media_individual=float(corpus.loc[mascara, 'distancia_global'].mean()) if len(miembros) else None,
            entre_centroides=float(np.clip(1 - centro_global @ (promedio / norma), 0.0, 2.0)) if norma > 0 else None,
        ))

    # Lematización única sobre todo el corpus
    lemas_todos, expresiones_todas = lemas_y_ngramas(corpus.texto.tolist())
    corpus['lemas_lista'] = lemas_todos
    conteos_corpus_ng = {1: Counter(), 2: Counter(), 3: Counter()}
    for palabras_doc in lemas_todos:
        for n in (1, 2, 3):
            for termino in {(' '.join(palabras_doc[i:i + n])) for i in range(len(palabras_doc) - n + 1)}:
                conteos_corpus_ng[n][termino] += 1
    ngramas_corpus = {
        str(n): [[termino, int(cant)] for termino, cant in sorted(conteos_corpus_ng[n].items(), key=lambda x: (-x[1], x[0]))[:8]]
        for n in (1, 2, 3)
    }

    atipicos = corpus.loc[corpus.atipico].copy()
    secuencias_tablero = []
    nubes_atipicos = {clave_f: {'1': [], '2': [], '3': []} for clave_f in ('__todas__', *orden_fuentes)}
    if len(atipicos):
        frecuencias_atipicas = Counter(
            (fuente, patron, expresion)
            for fuente, idx in zip(atipicos.fuente, atipicos.index)
            for patron, expresion in expresiones_todas[idx]
        )
        pd.DataFrame(
            [(f, p, e, n) for (f, p, e), n in sorted(frecuencias_atipicas.items(), key=lambda x: (-x[1], x[0]))],
            columns=['fuente', 'patron', 'expresion', 'documentos'],
        ).to_csv(salida / 'ngramas_atipicos.csv', index=False)

        por_doc_atipico = {}
        for idx in atipicos.index:
            palabras = lemas_todos[idx]
            unicas = set()
            for n in (1, 2, 3):
                unicas.update((n, ' '.join(palabras[i:i + n])) for i in range(len(palabras) - n + 1))
            por_doc_atipico[idx] = unicas
        for clave_f in ('__todas__', *orden_fuentes):
            evidencia_orden = {1: defaultdict(list), 2: defaultdict(list), 3: defaultdict(list)}
            for idx, unicas in por_doc_atipico.items():
                if clave_f == '__todas__' or corpus.at[idx, 'fuente'] == clave_f:
                    id_doc = corpus.at[idx, 'id_documento']
                    for orden, termino in sorted(unicas):
                        evidencia_orden[orden][termino].append(id_doc)
            for n in (1, 2, 3):
                pares_n = sorted(
                    [(termino, len(ids)) for termino, ids in evidencia_orden[n].items()],
                    key=lambda x: (-x[1], x[0]),
                )[:12]
                secuencias_tablero.extend([clave_f, n, termino, int(cant)] for termino, cant in pares_n)
                nubes_atipicos[clave_f][str(n)] = construir_nube_svg(evidencia_orden[n])
    else:
        pd.DataFrame(columns=['fuente', 'patron', 'expresion', 'documentos']).to_csv(
            salida / 'ngramas_atipicos.csv', index=False
        )
    atipicos.drop(columns=['lemas_lista']).to_csv(salida / 'documentos_atipicos.csv', index=False)

    # 2. Sentimiento y descubrimiento general de tópicos en el corpus activo
    corpus['polaridad'] = polaridades(corpus.texto.tolist())
    corpus['sentimiento'] = np.select(
        [corpus.polaridad > .2, corpus.polaridad < -.2], ['positivo', 'negativo'], default='neutro'
    )
    activos = corpus.loc[~corpus.atipico].copy()
    vectores_activos = vectores[activos.index]
    lemas = [lemas_todos[i] for i in activos.index]
    expresiones = [expresiones_todas[i] for i in activos.index]
    activos['lemas'] = [' '.join(l) for l in lemas]
    pd.crosstab(activos.fuente, activos.sentimiento).to_csv(salida / 'polaridad_por_fuente.csv')

    semillas, grupos_base, n_base_bertopic = temas_del_corpus(lemas, vectores_activos, activos.fuente.tolist())
    codigos_topicos = [f'T{i + 1}' for i in range(len(semillas))]
    nombres_csv_topicos = [f'Tema {i + 1}' for i in range(len(semillas))]
    topicos_meta = [
        dict(
            codigo=codigos_topicos[i],
            semillas=[w for w, _ in tema],
            pesos=[float(p) for _, p in tema],
            documentos_base=int(sum(g == i for g in grupos_base)),
        )
        for i, tema in enumerate(semillas)
    ]
    pd.DataFrame([
        dict(topico=nombres_csv_topicos[i], documentos=topicos_meta[i]['documentos_base'], semillas=', '.join(topicos_meta[i]['semillas']))
        for i in range(len(semillas))
    ]).to_csv(salida / 'temas_del_corpus.csv', index=False)

    # Parte 2: LDA por fuente (positivos + negativos), subcorpus y 10 cercanas/lejanas al centroide por tópico
    fuentes_sent = []
    subcorpus_sent = []
    pesos_sent = []
    ngramas_sent_top = []
    pesos_por_tono_csv = []
    mapas_sent = {}
    nubes_sent = {}
    textos_lematizados = {}
    extremos_sent = {}
    filas_extremos_sent_csv = []
    thetas_por_fuente_polos = []

    for fuente in orden_fuentes:
        locales_todos = np.flatnonzero(activos.fuente.eq(fuente).to_numpy()).tolist()
        locales_polos = [i for i in locales_todos if activos.iloc[i].sentimiento in ('positivo', 'negativo')]
        theta_polos, cob_polos, voc_polos = lda_guiado(locales_polos, lemas, semillas)
        thetas_por_fuente_polos.append(theta_polos)
        medias_polos = theta_polos.mean(axis=0).to_numpy().tolist() if len(theta_polos) else [0.0] * len(semillas)
        for i, codigo in enumerate(codigos_topicos):
            pesos_sent.append(dict(
                fuente=fuente, ajuste='por fuente', topico=codigo,
                peso=float(medias_polos[i]), documentos=int(len(theta_polos)),
                semillas_presentes=int(cob_polos[i][0]), documentos_con_semilla=int(cob_polos[i][1]),
                palabras=voc_polos[i],
            ))
        conteos_tono = activos.iloc[locales_todos].sentimiento.value_counts()
        fuentes_sent.append(dict(
            fuente=fuente, total=int(len(locales_todos)), modelados=int(len(theta_polos)),
            positivo=int(conteos_tono.get('positivo', 0)),
            negativo=int(conteos_tono.get('negativo', 0)),
            neutro=int(conteos_tono.get('neutro', 0)),
        ))

        for tono in ('positivo', 'negativo'):
            miembros = [i for i in locales_todos if activos.iloc[i].sentimiento == tono]
            n_util = sum(bool(lemas[i]) for i in miembros)
            clave_sub = f'{fuente}::{tono}'
            usar_lda = len(miembros) > 200 and n_util > 0
            if usar_lda:
                theta_tono, cob_tono, voc_tono = lda_guiado(miembros, lemas, semillas)
                medias_tono = theta_tono.mean(axis=0).to_numpy().tolist()
                for i, codigo in enumerate(codigos_topicos):
                    pesos_por_tono_csv.append(dict(
                        fuente=fuente, sentimiento=tono, topico=nombres_csv_topicos[i],
                        peso=float(medias_tono[i]), documentos=int(len(theta_tono)),
                    ))
                    pesos_sent.append(dict(
                        fuente=fuente, ajuste=tono, topico=codigo,
                        peso=float(medias_tono[i]), documentos=int(len(theta_tono)),
                        semillas_presentes=int(cob_tono[i][0]), documentos_con_semilla=int(cob_tono[i][1]),
                        palabras=voc_tono[i],
                    ))
                mapas_sent[clave_sub] = [
                    [activos.iloc[pos].id_documento, *[round(float(v), 6) for v in fila.to_numpy()]]
                    for pos, fila in theta_tono.iterrows()
                ]
                ext_sub, csv_sub = calcular_extremos_topico(theta_tono, codigos_topicos, activos, vectores_activos)
                extremos_sent[clave_sub] = dict(origen='LDA guiado propio del subcorpus', topicos=ext_sub)
                for fila_c in csv_sub:
                    filas_extremos_sent_csv.append({'grupo': f'{fuente} ({tono})', **fila_c})
            else:
                conteos = Counter(par for i in miembros for par in expresiones[i])
                nombre_seguro = re.sub(r'[^a-zA-Z0-9_-]', '_', str(fuente))
                pd.DataFrame(
                    [(patron, frase, n) for (patron, frase), n in sorted(conteos.items(), key=lambda x: (-x[1], x[0]))],
                    columns=['patron', 'expresion', 'documentos'],
                ).to_csv(salida / f'ngramas_{nombre_seguro}_{tono}.csv', index=False)

                evidencia_por_tipo = {t: defaultdict(list) for t in TIPOS_NUBE}
                for i in miembros:
                    id_doc = activos.iloc[i].id_documento
                    textos_lematizados[id_doc] = activos.iloc[i].lemas
                    for patron, frase in sorted(expresiones[i]):
                        evidencia_por_tipo[patron][frase].append(id_doc)
                nubes_sent[clave_sub] = {
                    patron: construir_nube_svg(evidencia_por_tipo[patron]) for patron in TIPOS_NUBE
                }
                for patron in TIPOS_NUBE:
                    pares_patron = sorted(
                        [(frase, len(ids)) for frase, ids in evidencia_por_tipo[patron].items()],
                        key=lambda x: (-x[1], x[0]),
                    )[:5]
                    ngramas_sent_top.extend(
                        dict(fuente=fuente, sentimiento=tono, patron=patron, expresion=frase, documentos=int(cant))
                        for frase, cant in pares_patron
                    )
                miembros_en_polos = [m for m in miembros if m in theta_polos.index]
                theta_filtrado = theta_polos.loc[miembros_en_polos] if miembros_en_polos else pd.DataFrame(columns=range(len(semillas)))
                ext_sub, csv_sub = calcular_extremos_topico(theta_filtrado, codigos_topicos, activos, vectores_activos)
                extremos_sent[clave_sub] = dict(origen='LDA guiado de la fuente filtrado por sentimiento', topicos=ext_sub)
                for fila_c in csv_sub:
                    filas_extremos_sent_csv.append({'grupo': f'{fuente} ({tono})', **fila_c})

            subcorpus_sent.append(dict(
                fuente=fuente, sentimiento=tono, total=int(len(miembros)),
                con_lemas=int(n_util), metodo='LDA guiado' if usar_lda else 'N-gramas',
            ))

    theta_global_polos = pd.concat([t for t in thetas_por_fuente_polos if not t.empty]) if any(not t.empty for t in thetas_por_fuente_polos) else pd.DataFrame(columns=range(len(semillas)))
    for tono in ('positivo', 'negativo'):
        idx_tono = [pos for pos in theta_global_polos.index if activos.iloc[int(pos)].sentimiento == tono]
        ext_g, csv_g = calcular_extremos_topico(
            theta_global_polos.loc[idx_tono] if idx_tono else pd.DataFrame(columns=range(len(semillas))),
            codigos_topicos, activos, vectores_activos,
        )
        extremos_sent[f'__todas__::{tono}'] = dict(origen='proyección LDA reunida por sentimiento', topicos=ext_g)
        for fila_c in csv_g:
            filas_extremos_sent_csv.append({'grupo': f'Todas ({tono})', **fila_c})

    pd.DataFrame(
        pesos_por_tono_csv, columns=['fuente', 'sentimiento', 'topico', 'peso', 'documentos']
    ).to_csv(salida / 'temas_por_sentimiento.csv', index=False)
    pd.DataFrame(filas_extremos_sent_csv).to_csv(salida / 'extremos_centroide_sentimiento.csv', index=False)

    # 3. Comparación general entre fuentes y tópicos (todos los tonos activos)
    activos['topico'] = ''
    reparto_completo = {}
    fuentes_comp = []
    puntos_comp = []
    ejemplos_csv = []
    extremos_comp = {}
    filas_extremos_comp_csv = []
    thetas_completos = []

    for fuente in orden_fuentes:
        locales = np.flatnonzero(activos.fuente.eq(fuente).to_numpy()).tolist()
        theta, cobertura, vocabulario = lda_guiado(locales, lemas, semillas)
        thetas_completos.append(theta)
        medias = theta.mean(axis=0).to_numpy() if len(theta) else np.zeros(len(semillas))
        reparto_completo[fuente] = medias.tolist()
        for posicion, valores in theta.iterrows():
            idx_real = activos.index[posicion]
            vals = [float(v) for v in valores.to_numpy()]
            activos.at[idx_real, 'topico'] = nombres_csv_topicos[int(np.argmax(vals))]
            puntos_comp.append([activos.at[idx_real, 'id_documento'], fuente, *[round(v, 6) for v in vals]])

        ext_f, csv_f = calcular_extremos_topico(theta, codigos_topicos, activos, vectores_activos)
        extremos_comp[fuente] = ext_f
        for fila_c in csv_f:
            filas_extremos_comp_csv.append({'ambito': fuente, **fila_c})

        sub_activos = activos.iloc[locales]
        hist, limites = np.histogram(sub_activos.polaridad.to_numpy(), bins=np.linspace(-1, 1, 22))
        conteos_t = sub_activos.sentimiento.value_counts()
        detalle_topicos_fuente = []
        for i, codigo in enumerate(codigos_topicos):
            ejemplo_txt = ''
            if len(theta):
                mejor_pos = int(theta[i].idxmax())
                fila_ej = activos.iloc[mejor_pos]
                ejemplo_txt = f'{fila_ej.id_documento} ({float(theta.loc[mejor_pos, i]):.2f}): {fila_ej.texto[:160]}'
                ejemplos_csv.append(dict(
                    fuente=fuente, topico=nombres_csv_topicos[i], id_documento=fila_ej.id_documento,
                    probabilidad_lda=float(theta.loc[mejor_pos, i]), texto=fila_ej.texto,
                ))
            detalle_topicos_fuente.append(dict(
                codigo=codigo, peso=float(medias[i]), palabras=vocabulario[i],
                semillas_presentes=int(cobertura[i][0]), documentos_con_semilla=int(cobertura[i][1]),
                ejemplo=ejemplo_txt,
            ))
        fuentes_comp.append(dict(
            fuente=fuente, total=int(len(locales)), modelados=int(len(theta)),
            tono=dict(
                positivo=int(conteos_t.get('positivo', 0)),
                neutro=int(conteos_t.get('neutro', 0)),
                negativo=int(conteos_t.get('negativo', 0)),
            ),
            polaridad_media=float(sub_activos.polaridad.mean()) if len(sub_activos) else 0.0,
            histograma=(hist / max(1, len(sub_activos))).tolist(),
            centros_bins=((limites[:-1] + limites[1:]) / 2).tolist(),
            topicos=detalle_topicos_fuente,
        ))

    theta_todo_activo = pd.concat([t for t in thetas_completos if not t.empty]) if any(not t.empty for t in thetas_completos) else pd.DataFrame(columns=range(len(semillas)))
    ext_todo, csv_todo = calcular_extremos_topico(theta_todo_activo, codigos_topicos, activos, vectores_activos)
    extremos_comp['__todas__'] = ext_todo
    for fila_c in csv_todo:
        filas_extremos_comp_csv.append({'ambito': 'Todas', **fila_c})

    pd.DataFrame(ejemplos_csv).to_csv(salida / 'ejemplos_por_topico.csv', index=False)
    pd.DataFrame(filas_extremos_comp_csv).to_csv(salida / 'extremos_centroide_topicos.csv', index=False)

    perfiles_emb = {
        f: normalize(vectores[activos.index[activos.fuente.eq(f)]].mean(axis=0, keepdims=True))[0]
        for f in orden_fuentes
    }
    centro_equiponderado = normalize(np.mean([perfiles_emb[f] for f in orden_fuentes], axis=0, keepdims=True))[0]
    todos_perfiles = {**perfiles_emb, '__promedio__': centro_equiponderado}
    matriz_cosenos = {
        c_ref: {c_obj: float(np.clip(vec_ref @ vec_obj, -1.0, 1.0)) for c_obj, vec_obj in todos_perfiles.items()}
        for c_ref, vec_ref in todos_perfiles.items()
    }
    pd.DataFrame([
        dict(fuente_a=fa, fuente_b=fb, coseno=matriz_cosenos[fa][fb])
        for fa in orden_fuentes for fb in (*orden_fuentes, '__promedio__')
    ]).assign(fuente_b=lambda d: d.fuente_b.replace({'__promedio__': 'Promedio general'})).to_csv(
        salida / 'similitud_entre_fuentes.csv', index=False
    )

    comparacion_df = pd.DataFrame(reparto_completo, index=nombres_csv_topicos)
    comparacion_df['Promedio general'] = comparacion_df[orden_fuentes].mean(axis=1)
    comparacion_df.to_csv(salida / 'pesos_tematicos.csv')

    # 4. Precio, valor y costo
    ancla = encoder.encode([CONCEPTO], normalize_embeddings=True)[0]
    activos['similitud_precio'] = vectores[activos.index] @ ancla
    activos['sobre_precio'] = (
        activos.similitud_precio.ge(args.umbral_precio) & activos.texto.str.split().str.len().ge(5)
    )
    activos.drop(columns=['lemas_lista']).to_csv(salida / 'documentos_analizados.csv', index=False)

    elegibles_precio = activos.loc[activos.texto.str.split().str.len().ge(5)]
    cercanos = (elegibles_precio if len(elegibles_precio) else activos).nlargest(10, 'similitud_precio')
    cercanos[['fuente', 'texto', 'similitud_precio', 'sentimiento']].to_csv(
        salida / 'diez_documentos_cercanos.csv', index=False
    )

    resumen_precio_df = activos.groupby('fuente', sort=False).agg(
        documentos=('texto', 'size'), sobre_precio=('sobre_precio', 'sum'), frecuencia=('sobre_precio', 'mean')
    ).reindex(orden_fuentes)
    resumen_precio_df.to_csv(salida / 'precio_por_fuente.csv')

    seleccionados_precio = activos.loc[activos.sobre_precio]
    tono_precio = pd.crosstab(seleccionados_precio['fuente'], seleccionados_precio['sentimiento'])
    tono_precio.to_csv(salida / 'tono_de_precio_por_fuente.csv')

    contexto_total = Counter(
        (fuente, palabra)
        for fuente, texto in zip(seleccionados_precio['fuente'], seleccionados_precio['texto'])
        for palabra in re.findall(r'[a-záéíóúñ]+', texto.lower())
        if palabra.translate(str.maketrans('áéíóúü', 'aeiouu')) in LEXICO_PRECIO or palabra in LEXICO_PRECIO
    )
    pd.DataFrame(
        [(f, p, n) for (f, p), n in sorted(contexto_total.items(), key=lambda x: (-x[1], x[0]))],
        columns=['fuente', 'palabra', 'menciones'],
    ).to_csv(salida / 'contexto_de_precio.csv', index=False)

    fuentes_precio_tablero = []
    for fuente in orden_fuentes:
        grupo_f = activos.loc[activos.fuente.eq(fuente)]
        sel_f = grupo_f.loc[grupo_f.sobre_precio]
        tokens_f = Counter(
            palabra for texto in sel_f.texto
            for palabra in re.findall(r'[a-záéíóúñ]+', texto.lower())
            if palabra.translate(str.maketrans('áéíóúü', 'aeiouu')) in LEXICO_PRECIO or palabra in LEXICO_PRECIO
        )
        fuentes_precio_tablero.append(dict(
            fuente=fuente,
            total=int(len(grupo_f)),
            relacionados=int(len(sel_f)),
            frecuencia=float(len(sel_f) / len(grupo_f)) if len(grupo_f) else 0.0,
            tono={k: int(v) for k, v in sel_f.sentimiento.value_counts().to_dict().items()},
            contexto=[[pal, int(cnt)] for pal, cnt in tokens_f.most_common(10)],
        ))

    puntos_tablero = [
        [
            fila.id_documento, fila.fuente, bool(fila.bosque), bool(fila.z_score),
            round(float(fila.magnitud_z), 6), round(float(fila.corte_z), 6),
            round(float(fila.puntuacion_bosque), 6), round(float(fila.distancia_global), 6),
            round(float(fila.x), 6), round(float(fila.y), 6), fila.texto,
        ]
        for fila in corpus.itertuples()
    ]

    paquete_tablero = dict(
        orden_fuentes=orden_fuentes,
        nombres_fuentes=nombres_fuentes,
        paleta_inicial=args.paleta,
        parametros=dict(contaminacion=float(args.contaminacion), z_score=float(args.z_score), umbral_precio=float(args.umbral_precio)),
        acuerdos=acuerdos_tablero,
        contrastes=contrastes_tablero,
        varianza=[float(v) for v in pca.explained_variance_ratio_[:2]],
        puntos=puntos_tablero,
        secuencias=secuencias_tablero,
        nubes_atipicos=nubes_atipicos,
        ngramas_corpus=ngramas_corpus,
        posteriores=dict(
            sentimiento=dict(
                fuentes=fuentes_sent,
                subcorpus=subcorpus_sent,
                topicos=topicos_meta,
                pesos=pesos_sent,
                ngramas=ngramas_sent_top,
                base_bertopic=int(n_base_bertopic),
                sin_grupo=int(sum(g == -1 for g in grupos_base)),
                graficas=dict(mapas=mapas_sent, nubes=nubes_sent, textos_lematizados=textos_lematizados),
                extremos=extremos_sent,
            ),
            comparacion=dict(
                topicos=[dict(codigo=t['codigo'], semillas=t['semillas'], documentos_base=t['documentos_base']) for t in topicos_meta],
                fuentes=fuentes_comp,
                matriz_cosenos=matriz_cosenos,
                puntos=puntos_comp,
                base_bertopic=int(n_base_bertopic),
                sin_grupo=int(sum(g == -1 for g in grupos_base)),
                extremos=extremos_comp,
            ),
            precio=dict(
                concepto=CONCEPTO,
                umbral=float(args.umbral_precio),
                fuentes=fuentes_precio_tablero,
                frecuencia_media=float(np.mean([r['frecuencia'] for r in fuentes_precio_tablero])),
                cercanos=[
                    dict(
                        id_documento=r.id_documento, fuente=r.fuente,
                        similitud_precio=float(r.similitud_precio), sentimiento=r.sentimiento, texto=r.texto,
                    )
                    for r in cercanos.itertuples()
                ],
                puntos=[
                    dict(
                        id_documento=r.id_documento, fuente=r.fuente,
                        similitud_precio=round(float(r.similitud_precio), 6),
                        relacionado=bool(r.sobre_precio), polaridad=round(float(r.polaridad), 6),
                        x=round(float(r.x), 6), y=round(float(r.y), 6),
                    )
                    for r in activos.itertuples()
                ],
                textos={r.id_documento: r.texto for r in activos.itertuples()},
            ),
        ),
    )

    (salida / 'tablero.html').write_text(renderizar_tablero(paquete_tablero, args.titulo), encoding='utf-8')
    print('Resultados en', salida.resolve())


def asistente_inicio(lector):
    carpeta = Path(__file__).resolve().parent
    args_prueba = [
        '--csv', str(carpeta / 'data'), '--texto', 'texto', '--fuente', 'fuente',
        '--titulo', 'Comparación de opiniones: imagen proyectada y percibida (ejemplo)',
        '--salida', str(carpeta / 'salidas_ejemplo'),
    ]
    print('\n====================================================================')
    print('  Comparador de textos y opiniones por fuente')
    print('====================================================================')
    print('  [1] Ejecutar la prueba predeterminada (carpeta data/ -> salidas_ejemplo)')
    print('  [2] Analizar un CSV (o carpeta) y escoger en qué columna está el texto')
    try:
        opcion = input('Selecciona una opción (1 o 2) [1]: ').strip()
    except EOFError:
        return lector.parse_args(args_prueba)

    if opcion != '2':
        print('Ejecutando la prueba predeterminada...\n')
        return lector.parse_args(args_prueba)

    ruta_defecto = str(carpeta / 'data')
    while True:
        resp_ruta = preguntar_consola(
            'Ruta del archivo CSV o carpeta (puedes pegar la ruta o presionar Enter para usar data)',
            ruta_defecto,
        )
        candidatas = interpretar_entrada_rutas(resp_ruta, ruta_defecto)
        rutas = expandir_rutas_csv(candidatas)
        if rutas:
            break
        print(f'  Aviso: No se encontraron archivos .csv en «{resp_ruta}». Intenta de nuevo.')
        if not sys.stdin or not sys.stdin.isatty():
            candidatas = [ruta_defecto]
            rutas = expandir_rutas_csv(candidatas)
            break

    tiene_enc, col_texto, col_fuente = seleccionar_columnas_interactivo(rutas)
    salida_sugerida = str(carpeta / ('salidas_ejemplo' if candidatas == [ruta_defecto] else 'salidas'))
    carpeta_salida = preguntar_consola('Carpeta donde guardar resultados', salida_sugerida)
    titulo_tablero = preguntar_consola('Título para el tablero HTML', 'Comparación de textos y opiniones por fuente')

    lista_args = [
        '--csv', *candidatas,
        '--texto', col_texto,
        '--fuente', col_fuente if col_fuente else '0',
        '--titulo', titulo_tablero,
        '--salida', carpeta_salida,
    ]
    lista_args.append('--con-encabezado' if tiene_enc else '--sin-encabezado')
    return lector.parse_args(lista_args)


def argumentos():
    lector = argparse.ArgumentParser(description=__doc__)
    lector.add_argument('--csv', required=True, nargs='+', help='uno o más CSV, o una carpeta con archivos CSV')
    lector.add_argument(
        '--texto', default=None,
        help='nombre o número (1, 2, 3…) de la columna con el texto; si se omite, permite elegirla en consola',
    )
    lector.add_argument(
        '--fuente', default=None,
        help='nombre o número de la columna de fuente/categoría (0 = ninguna, usa el nombre del archivo)',
    )
    grupo_enc = lector.add_mutually_exclusive_group()
    grupo_enc.add_argument('--con-encabezado', action='store_true', help='indica que la primera fila del CSV es encabezado')
    grupo_enc.add_argument('--sin-encabezado', action='store_true', help='indica que el CSV no tiene encabezado (usa Columna 1, 2, 3…)')
    lector.add_argument('--elegir-columna', action='store_true', help='muestra las columnas en consola para elegir cuál analizar')
    lector.add_argument('--titulo', default='Comparación de textos y opiniones por fuente', help='título del tablero HTML')
    lector.add_argument('--paleta', default='original', choices=PALETAS_DISPONIBLES, help='paleta inicial accesible o de alto contraste')
    lector.add_argument('--salida', default='salidas', help='carpeta de salida')
    lector.add_argument('--contaminacion', type=float, default=.05, help='proporción esperada en Isolation Forest')
    lector.add_argument('--z-score', type=float, default=2.0, help='corte z de distancia al centroide por fuente')
    lector.add_argument('--umbral-precio', type=float, default=.35, help='similitud coseno mínima con precio/valor')
    if len(sys.argv) == 1:
        return asistente_inicio(lector)
    return lector.parse_args()


if __name__ == '__main__':
    ejecutar(argumentos())
