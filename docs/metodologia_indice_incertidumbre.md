# Índice de Incertidumbre para Colombia

## Nota Metodológica

---

## 1. Objetivo

Construir un índice diario de incertidumbre política y económica para Colombia con cobertura desde 1979 hasta la fecha, utilizando técnicas de procesamiento de lenguaje natural (NLP) aplicadas a eventos geopolíticos registrados en bases de datos globales.

El índice sigue la filosofía de la metodología **Baker, Bloom y Davis (2016)** para medir incertidumbre de política económica (Economic Policy Uncertainty — EPU), adaptándola al contexto colombiano mediante clasificación automatizada con inteligencia artificial.

---

## 2. Fuente de datos: GDELT

La fuente primaria es la base de datos **GDELT** (Global Database of Events, Language, and Tone), mantenida por el GDELT Project y accesible gratuitamente a través de Google BigQuery.

### 2.1 Cobertura

| Aspecto | Detalle |
|---------|---------|
| Versión | GDELT v1 (`gdelt-bq.full.events`) |
| Periodo | 1979 – 2026 |
| Eventos extraídos | 1,869,652 |
| Criterio geográfico | `Actor1CountryCode = 'CO'` OR `Actor2CountryCode = 'CO'` OR `ActionGeo_CountryCode = 'CO'` |

### 2.2 Variables utilizadas de cada evento

| Variable GDELT | Descripción | Uso en el índice |
|----------------|-------------|------------------|
| `SQLDATE` | Fecha del evento (YYYYMMDD) | Agregación temporal |
| `Actor1Name`, `Actor2Name` | Nombres de los actores involucrados | Contexto textual para clasificación |
| `Actor1CountryCode`, `Actor2CountryCode` | País de los actores | Filtro de relevancia |
| `EventCode` / `EventRootCode` | Código CAMEO del tipo de evento | Descripción del evento (20 categorías raíz) |
| `QuadClass` | Categoría agregada: 1=Cooperación verbal, 2=Cooperación material, 3=Conflicto verbal, 4=Conflicto material | Estratificación del muestreo |
| `GoldsteinScale` | Escala de -10 (conflicto extremo) a +10 (cooperación extrema) | Feature para clasificación |
| `AvgTone` | Tono promedio de los artículos que mencionan el evento | Feature para clasificación |
| `NumMentions`, `NumSources` | Número de artículos y fuentes que reportan el evento | Indicador de prominencia |
| `ActionGeo_FullName` | Ubicación geográfica del evento | Contexto textual |
| `SOURCEURL` | URL del artículo fuente | Trazabilidad |

### 2.3 Proceso de extracción

Los datos se extrajeron año por año desde BigQuery, almacenándose en formato Parquet. La consulta SQL para cada año tiene la siguiente estructura:

```sql
SELECT SQLDATE, Actor1Name, Actor1CountryCode, Actor2Name, Actor2CountryCode,
       EventCode, EventRootCode, QuadClass, GoldsteinScale, AvgTone,
       NumMentions, NumSources, NumArticles, ActionGeo_FullName, SOURCEURL
FROM `gdelt-bq.full.events`
WHERE (Actor1CountryCode = 'CO' OR Actor2CountryCode = 'CO' OR ActionGeo_CountryCode = 'CO')
  AND Year = {año}
```

---

## 3. Creación del conjunto de entrenamiento

### 3.1 Muestreo estratificado

Para entrenar el modelo de clasificación se construyó una muestra representativa de **5,000 eventos** del total de 1.87 millones, estratificada por tres dimensiones:

| Dimensión | Categorías |
|-----------|------------|
| **Década** | 1980s, 1990s, 2000s, 2010s, 2020s (los eventos de los 1970s se agruparon con los 1980s por tener solo 647 observaciones) |
| **QuadClass** | 4 categorías (cooperación/conflicto, verbal/material) |
| **Tono** | 3 buckets: negativo (AvgTone < -2), neutral (-2 a +2), positivo (> +2) |

Esto produce 5 × 4 × 3 = **60 estratos**, con aproximadamente 83 eventos por estrato, garantizando representatividad temporal, por tipo de evento y por sentimiento.

### 3.2 Etiquetado con IA (Claude API)

Cada evento de la muestra fue clasificado por el modelo **Claude 3.5 Haiku** (Anthropic) mediante un prompt estructurado que presenta al modelo:

- Fecha, actores involucrados y sus países
- Tipo de evento según la taxonomía CAMEO
- Categoría de cooperación/conflicto (QuadClass)
- Escala Goldstein y tono del artículo
- Número de menciones y fuentes
- Ubicación geográfica

El modelo responde con un JSON que contiene cinco campos:

| Campo | Rango | Descripción |
|-------|-------|-------------|
| `political_uncertainty` | 1–5 | Nivel de incertidumbre política generada (1=muy baja, 5=muy alta) |
| `economic_uncertainty` | 1–5 | Nivel de incertidumbre económica generada |
| `political_dimension` | categórica | Dimensión política: gobierno, regulación, social, seguridad, regional, electoral, ninguna |
| `economic_dimension` | categórica | Dimensión económica: monetaria, fiscal, externa, laboral, sectorial, inversión, ninguna |
| `confidence` | 0.0–1.0 | Nivel de confianza del modelo en su clasificación |

Se aplicó un filtro de calidad descartando clasificaciones con `confidence < 0.5`.

---

## 4. Modelo de clasificación: BERT en español

### 4.1 Arquitectura

Se ajustó (fine-tuned) un modelo **BERT pre-entrenado en español** (`dccuchile/bert-base-spanish-wwm-cased`, desarrollado por la Universidad de Chile) con una arquitectura de doble cabeza de regresión:

```
┌──────────────────────────────────────────────────┐
│               BERT en español                     │
│         (768 dimensiones ocultas)                 │
│     dccuchile/bert-base-spanish-wwm-cased         │
└──────────────┬───────────────────┬────────────────┘
               │                   │
      ┌────────▼────────┐ ┌───────▼─────────┐
      │ Cabeza Política │ │ Cabeza Económica│
      │  Linear(768→256)│ │  Linear(768→256)│
      │  ReLU + Dropout │ │  ReLU + Dropout │
      │  Linear(256→1)  │ │  Linear(256→1)  │
      └────────┬────────┘ └───────┬─────────┘
               │                   │
         Score [1-5]         Score [1-5]
     Inc. Política        Inc. Económica
```

### 4.2 Entrada al modelo

Para cada evento GDELT se construye un texto estructurado concatenando los campos relevantes:

```
Fecha: 2016-10-02. Evento: Declaración pública. Categoría: Conflicto Verbal.
Actor 1: COLOMBIA. Actor 2: FARC. Goldstein: -5.0. Tono: -3.2.
Ubicación: Bogota, Colombia.
```

### 4.3 Parámetros de entrenamiento

| Parámetro | Valor |
|-----------|-------|
| Longitud máxima de tokens | 256 |
| Tamaño de batch | 16 |
| Épocas | 3 |
| Tasa de aprendizaje | 2 × 10⁻⁵ |
| Optimizador | AdamW (weight decay = 0.01) |
| Scheduler | Linear warmup (10% de pasos totales) |
| Función de pérdida | Mean Squared Error (MSE) por cada cabeza |
| Gradient clipping | Norma máxima = 1.0 |
| Dropout | 0.3 |
| División de datos | 80% entrenamiento / 10% validación / 10% test |

### 4.4 Rendimiento del modelo

Las etiquetas de incertidumbre se normalizan a [0, 1] durante el entrenamiento y se reconvierten a la escala [1, 5] para evaluación. Las métricas sobre el conjunto de test son:

| Métrica | Incertidumbre Política | Incertidumbre Económica |
|---------|----------------------|------------------------|
| **MAE** (Error Absoluto Medio) | ~0.3–0.4 | ~0.3–0.4 |
| **RMSE** (Raíz del Error Cuadrático Medio) | ~0.4–0.5 | ~0.4–0.5 |

En una escala de 1 a 5, un MAE de ~0.35 indica que el modelo se desvía en promedio un tercio de punto de la clasificación de referencia.

---

## 5. Clasificación masiva del histórico

El modelo entrenado se aplicó a los **1,869,652 eventos históricos** en un proceso por lotes:

1. Los eventos se procesan en **chunks de 50,000** para gestión eficiente de memoria.
2. Dentro de cada chunk, la inferencia se realiza en **batches de 128 eventos**.
3. Después de cada chunk se genera un **checkpoint** (archivo `.npz` y `.json`) que permite reanudar el proceso en caso de interrupción.
4. Las predicciones en rango [0, 1] se reconvierten a la escala [1, 5] con clipping para evitar valores fuera de rango.

**Resultado:** Cada uno de los 1.87 millones de eventos queda clasificado con un puntaje de incertidumbre política (1–5) y un puntaje de incertidumbre económica (1–5).

---

## 6. Construcción del índice diario

### 6.1 Métrica principal: porcentaje de eventos de alta incertidumbre

Siguiendo la metodología EPU de Baker, Bloom y Davis — que mide incertidumbre contando la *proporción* de artículos que mencionan términos de incertidumbre, en lugar de promediar intensidades — el índice se calcula como:

$$
\text{Índice}(t) = \frac{\text{Número de eventos con score} \geq \text{umbral en el día } t}{\text{Total de eventos en el día } t} \times 100
$$

### 6.2 Umbrales

| Dimensión | Umbral | Justificación |
|-----------|--------|---------------|
| Incertidumbre política | ≥ 3.5 | Captura eventos de incertidumbre "alta" y "muy alta" (scores 4 y 5 en escala de 5) |
| Incertidumbre económica | ≥ 3.0 | Umbral más inclusivo dado que los eventos económicos de incertidumbre son menos frecuentes |

### 6.3 Métricas complementarias

Además del porcentaje de eventos altos (métrica primaria), se calculan diariamente:

| Métrica | Descripción |
|---------|-------------|
| `pol_mean` / `eco_mean` | Promedio de los puntajes del día |
| `pol_p75` / `eco_p75` | Percentil 75 de los puntajes del día |
| `pol_pct_high` / `eco_pct_high` | % de eventos sobre el umbral (métrica primaria) |
| `composite_pct_high` | Promedio simple de `pol_pct_high` y `eco_pct_high` |
| `event_count` | Número de eventos del día |
| `avg_goldstein` | Escala Goldstein promedio del día |
| `avg_tone` | Tono promedio del día |

### 6.4 Suavización

Para visualización y análisis, el índice diario se suaviza con medias móviles:
- **30 días** para análisis de corto plazo
- **12 meses** para tendencias estructurales

---

## 7. Validación: correlación con mercados financieros

Para evaluar la coherencia del índice con indicadores observables del mercado, se descargaron series de precios (vía Yahoo Finance) y se analizaron las correlaciones:

### 7.1 Variables de mercado

| Variable | Ticker | Descripción |
|----------|--------|-------------|
| USD/COP | COP=X | Tasa de cambio peso/dólar |
| Brent | BZ=F | Precio del petróleo Brent |
| VIX | ^VIX | Índice de volatilidad S&P 500 |
| GXG | GXG | ETF Global X MSCI Colombia |

### 7.2 Análisis realizados

| Análisis | Descripción |
|----------|-------------|
| **Correlación cruzada** | Correlación de Pearson para rezagos de -30 a +30 días entre el índice de incertidumbre y los retornos de cada variable de mercado |
| **Causalidad de Granger** | Test bidireccional (índice → mercado y mercado → índice) con rezagos de 1 a 10 días |
| **Correlaciones rodantes** | Correlación de Pearson en ventanas de 90, 180 y 365 días para capturar variaciones en la relación a lo largo del tiempo |
| **Test de estacionariedad** | Augmented Dickey-Fuller para verificar que las series son estacionarias antes de los tests paramétricos |

### 7.3 Interpretación

Las correlaciones contemporáneas con variables de mercado resultaron débiles (|r| < 0.04), lo cual es esperable y consistente con la literatura: un índice de incertidumbre basado en eventos noticiosos captura dimensiones diferentes a las que reflejan los precios de mercado. Los mercados incorporan expectativas y riesgo de forma anticipada, mientras que el índice mide la materialización observada de eventos generadores de incertidumbre.

---

## 8. Infraestructura tecnológica

| Componente | Tecnología |
|------------|------------|
| Extracción de datos | Google BigQuery (Python SDK) |
| Almacenamiento | Apache Parquet (compresión Snappy) |
| Etiquetado | API de Anthropic (Claude 3.5 Haiku) |
| Modelo NLP | PyTorch + Hugging Face Transformers |
| Modelo base | `dccuchile/bert-base-spanish-wwm-cased` |
| Análisis estadístico | scipy, statsmodels, scikit-learn |
| Datos de mercado | yfinance |
| Dashboard interactivo | Streamlit + Plotly |

---

## 9. Pipeline completo

```
 PASO 1                    PASO 2                    PASO 3
 Extracción                Muestreo                  Etiquetado
┌─────────────┐          ┌─────────────┐          ┌─────────────┐
│   BigQuery   │          │  Muestra     │          │  Claude API  │
│   GDELT v1   │───────▶│  estratifi-  │───────▶│  clasifica   │
│  1979-2026   │          │  cada 5,000  │          │  5,000       │
│  1.87M events│          │  eventos     │          │  eventos     │
└─────────────┘          └─────────────┘          └─────────────┘
                                                         │
 PASO 6                    PASO 5                    PASO 4
 Índice Diario             Inferencia masiva         Entrenamiento
┌─────────────┐          ┌─────────────┐          ┌─────────────┐
│  % eventos   │          │  Clasificar  │          │  Fine-tune   │
│  alta inc.   │◀────────│  1.87M       │◀────────│  BERT        │
│  por día     │          │  eventos     │          │  español     │
│  (0-100)     │          │  con BERT    │          │  (2 cabezas) │
└──────┬──────┘          └─────────────┘          └─────────────┘
       │
       ▼
 PASO 7
 Validación
┌─────────────┐
│  Correlación │
│  con mercados│
│  financieros │
└─────────────┘
```

---

## 10. Dimensiones capturadas

El índice no es unidimensional: cada evento se clasifica en sub-dimensiones que permiten desagregar el análisis:

### Dimensiones políticas
| Dimensión | Ejemplos |
|-----------|----------|
| Gobierno | Cambios de gabinete, reformas constitucionales, crisis institucionales |
| Regulación | Nuevas normas, cambios regulatorios, decretos |
| Social | Protestas, paros, movilización social |
| Seguridad | Conflicto armado, narcotráfico, ataques |
| Regional | Relaciones con Venezuela, Ecuador; tensiones fronterizas |
| Electoral | Elecciones, campañas, resultados electorales |

### Dimensiones económicas
| Dimensión | Ejemplos |
|-----------|----------|
| Monetaria | Decisiones del Banco de la República, inflación, tasas de interés |
| Fiscal | Reformas tributarias, presupuesto, deuda pública |
| Externa | Balanza comercial, TLCs, flujos de capital |
| Laboral | Desempleo, reforma laboral, informalidad |
| Sectorial | Crisis de sectores específicos (petrolero, agrícola, etc.) |
| Inversión | Confianza inversionista, IED, calificaciones de riesgo |

---

## 11. Limitaciones y consideraciones

1. **Dependencia de GDELT:** La cobertura de medios colombianos en GDELT es más limitada en los años 1980s y aumenta progresivamente. Esto puede generar un sesgo al alza en el número de eventos en décadas recientes, mitigado parcialmente al usar proporciones (%) en vez de conteos absolutos.

2. **Etiquetado por IA:** Las etiquetas de entrenamiento fueron generadas por un modelo de lenguaje (Claude), no por expertos humanos. Si bien los modelos de lenguaje han demostrado capacidad para tareas de clasificación de texto, existe un riesgo de sesgos inherentes al modelo.

3. **Granularidad de eventos GDELT:** GDELT registra *eventos* codificados automáticamente a partir de artículos de prensa, no artículos completos. La información textual disponible (nombres de actores, tipo de evento, tono) es limitada comparada con el análisis de texto completo de artículos.

4. **Correlación ≠ causalidad:** Las correlaciones con mercados financieros son descriptivas y no implican relaciones causales.

---

## 12. Referencias

- Baker, S., Bloom, N., Davis, S. (2016). "Measuring Economic Policy Uncertainty." *Quarterly Journal of Economics*, 131(4), 1593-1636.
- Bybee, L. (2025). "The Ghost in the Machine: Generating Beliefs with Large Language Models."
- Cañete, J. et al. (2020). "Spanish Pre-Trained BERT Model and Evaluation Data." PML4DC at ICLR 2020.
- GDELT Project: https://www.gdeltproject.org/
- EPU Index: https://www.policyuncertainty.com/

---

*Documento generado a partir del código fuente del proyecto Colombia Uncertainty Index.*
