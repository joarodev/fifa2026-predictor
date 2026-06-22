# ⚽ FIFA World Cup 2026 — Match Predictor

Sistema de predicción de partidos del Mundial FIFA 2026 basado en un modelo de distribución de Poisson extendido (Dixon-Coles), enriquecido con features de selecciones y actualizable partido a partido durante el torneo.

Desarrollado como proyecto de Data Science.

---

## Índice

1. [Resumen del proyecto](#1-resumen-del-proyecto)
2. [Cómo fue construido](#2-cómo-fue-construido)
3. [Fuentes de datos](#3-fuentes-de-datos)
4. [Resultados del modelo](#4-resultados-del-modelo)
5. [Instalación y ejecución](#5-instalación-y-ejecución)
6. [Resumen y contacto](#6-resumen-y-contacto)

---

## 1. Resumen del proyecto

El proyecto predice el resultado de cualquier partido del Mundial FIFA 2026 entre las 48 selecciones clasificadas. Para cada enfrentamiento genera:

- Probabilidad de victoria local, empate y victoria visitante
- Marcador exacto más probable
- Top 10 marcadores más probables con sus probabilidades
- Heatmap de distribución de marcadores (Poisson)
- Simulación Monte Carlo con 100.000 iteraciones
- Nivel de confianza de la predicción
- Simulación completa del torneo (fase de grupos + eliminatoria)
- Actualización de los parámetros del modelo resultado a resultado durante el Mundial

El sistema tiene dos notebooks separados: uno de **entrenamiento** (se ejecuta una vez antes del torneo) y uno de **Pruebas** (se usa durante el Mundial para registrar resultados y predecir los próximos partidos).

#### Ejemplo de predicción Argentina - Austria
![Ejemplo de predicción Argentina - Austria](img/pred_Argentina_Austria.png)

#### Ejemplo posibles candidatos al título (Ajustado al día 21/06/2026)
![Ejemplo posibles candidatos al título (Ajustado al día 21/06/2026)](img/pred_mundial.png)

---

## 2. Cómo fue construido

### El modelo central: Distribución de Poisson

El fútbol es un juego de eventos discretos poco frecuentes (goles), lo que hace que la distribución de Poisson sea el marco estadístico natural para modelarlo. La idea central es que la cantidad de goles que marca un equipo en un partido sigue una distribución de Poisson con parámetro λ (lambda), que representa la tasa esperada de goles por partido:

```
Goles_local    ~ Poisson(λ_local)
Goles_visitante ~ Poisson(λ_visitante)
```

La probabilidad de que el equipo local marque exactamente k goles es:

```
P(Goles = k) = (e^(-λ) × λ^k) / k!
```

Al calcular las probabilidades para todos los marcadores posibles (por ejemplo, de 0-0 a 8-8) y combinarlas en una matriz, se obtiene la distribución completa de resultados del partido:

```
P(marcador i-j) = P(local=i) × P(visitante=j)
               = Poisson(i, λ_local) × Poisson(j, λ_visitante)
```

De esa matriz se derivan directamente las tres probabilidades de resultado:

```
P(Victoria local)    = Σ P(i-j) para i > j
P(Empate)            = Σ P(i-j) para i = j
P(Victoria visitante)= Σ P(i-j) para i < j
```

### Extensión Dixon-Coles: λ enriquecido con features

El modelo no usa un λ fijo por equipo. En cambio, implementa un **modelo de Poisson log-lineal** donde λ es función de múltiples variables:

```
λ_local = exp(
    μ                                          ← intercepto base (log del promedio de goles)
    + ataque[local]                            ← capacidad ofensiva estimada
    - defensa[visitante]                       ← solidez defensiva del rival
    + w_elo   × (ELO_local_z   - ELO_vis_z)  ← diferencia de rating ELO normalizada
    + w_forma × (forma_local_z - forma_vis_z) ← diferencia de forma reciente (win rate)
    + w_gf    × (gf_local_z    - gf_vis_z)   ← diferencia de goles a favor
    + w_gc    × (gc_vis_z      - gc_local_z)  ← diferencia de goles en contra (invertida)
    + w_mkt   × (mkt_local_z   - mkt_vis_z)  ← diferencia de valor de mercado
    + home_adv                                 ← ventaja de jugar de local
)
```

Todos los parámetros —incluyendo los pesos `w_*`— se estiman simultáneamente por **Máxima Verosimilitud (MLE)** usando el optimizador SLSQP sobre el dataset histórico completo. El modelo aprende por sí mismo cuánto pesa el ELO vs la forma reciente vs el valor de mercado.

La optimización está completamente vectorizada con NumPy (sin bucles Python en la función de verosimilitud), lo que reduce el tiempo de entrenamiento de varios minutos a segundos.

### Shrinkage bayesiano

Un problema clásico cuando se entrena con todos los resultados internacionales históricos es que selecciones con pocos partidos (Haití, Islas Vírgenes, etc.) obtienen parámetros de ataque/defensa extremos e irreales, porque el optimizador tiene muy pocos datos para estimarlos bien.

La solución implementada es un **shrinkage bayesiano simple**: después de la optimización, los parámetros de cada selección se contraen hacia la media global (0.0, por la restricción de identificabilidad) en proporción a cuántos partidos tiene en el historial:

```python
confianza    = min(n_partidos / MIN_PARTIDOS_CONFIABLES, 1.0)
ataque_sh[eq] = confianza × ataque_raw[eq]
```

Con `MIN_PARTIDOS_CONFIABLES = 15`:
- Brasil (200+ partidos) → `confianza = 1.0` → sin shrinkage
- Haití (8 partidos)     → `confianza = 0.53` → parámetros al 53% del valor estimado
- Curacao (3 partidos)   → `confianza = 0.20` → muy contraído hacia el promedio

Las predicciones siempre usan los parámetros post-shrinkage.

### Aprendizaje durante el Mundial

Durante el torneo, cada resultado registrado ajusta los parámetros del modelo mediante un **gradient step** sobre los residuos de Poisson, sin necesidad de re-entrenar desde cero:

```
error_local     = goles_reales_local     - λ_local       (lo que metió vs lo esperado)
error_visitante = goles_reales_visitante - λ_visitante

ataque[local]      += lr × error_local      ← metió más → sube; metió menos → baja
defensa[visitante] += lr × error_local      ← recibió más → peor defensa
ataque[visitante]  += lr × error_visitante
defensa[local]     += lr × error_visitante
```

La tasa de aprendizaje decae automáticamente con cada partido registrado:

```
lr(t) = LR_BASE / (1 + LR_DECAY × t) = 0.08 / (1 + 0.10 × t)
```

Esto hace que los primeros resultados del Mundial tengan mayor impacto (cuando aún hay mucha incertidumbre) y los últimos ajusten más suavemente (cuando el modelo ya tiene evidencia acumulada). Todos los resultados se persisten en `data/processed/results_mundial_2026.json` para poder restaurar el estado del modelo en cualquier sesión nueva.

### Simulación Monte Carlo

Para cada partido se ejecutan 100.000 simulaciones independientes muestreando de las distribuciones Poisson con los λ estimados. Esto permite obtener no solo las probabilidades puntuales sino la distribución completa de goles y resultados posibles, con intervalos de confianza implícitos.

Para la simulación del torneo completo se simulan 10.000 Mundiales completos (fase de grupos + octavos + cuartos + semis + final), lo que produce la distribución de probabilidad de cada selección de ganar el torneo.

---

## 3. Fuentes de datos

Todas las fuentes son públicas. Algunas requieren registros para obtener API KEY, Las que no requieren registro se descargan automáticamente; las de Kaggle requieren descarga manual o la CLI de Kaggle.

### Resultados históricos de partidos

| Fuente | URL | Contenido | Key requerida |
|--------|-----|-----------|---------------|
| martj42 / GitHub | `raw.githubusercontent.com/martj42/international_results/master/results.csv` | ~47.000 partidos internacionales desde 1872, actualizado regularmente | No |
| martj42 / GitHub | mismo repo → `goalscorers.csv` | Goleadores por partido | No |
| martj42 / GitHub | mismo repo → `shootouts.csv` | Definiciones por penales | No |

> Nota: el nombre del repositorio usa guión bajo (`international_results`), no guión.

### Eventos y estadísticas avanzadas (xG)

| Fuente | Acceso | Contenido |
|--------|--------|-----------|
| StatsBomb Open Data | `pip install statsbombpy` → `sb.matches(competition_id=43, season_id=3)` | Eventos de partido del Mundial 2018 (season_id=3) y 2022 (season_id=106) con xG, coordenadas de disparos y pases |

### ELO Ratings de selecciones nacionales

| Fuente | URL | Contenido |
|--------|-----|-----------|
| eloratings.net | `https://eloratings.net/World.tsv` | Ranking ELO actual de todas las selecciones en formato TSV |
| eloratings.net | `https://eloratings.net/{año}.tsv` | Snapshot de fin de año |

> No usar `api.clubelo.com` — esa API es exclusivamente para clubes de liga, no para selecciones nacionales.

### Valor de mercado de planteles

| Fuente | URL | Contenido |
|--------|-----|-----------|
| Transfermarkt | `transfermarkt.com/marktwertetop/wertvollstenationalmannschaften` | Valor de mercado total de cada selección en millones de euros (scraping con headers de navegador) |

### Ranking FIFA

| Fuente | Contenido |
|--------|-----------|
| Kaggle `cashncarry/fifaworldranking` | Histórico de rankings FIFA mensuales |
| GitHub `reinholdsson/fifa-ranking` | Alternativa en CSV directo |

### Clima de estadios

| Fuente | URL | Contenido |
|--------|-----|-----------|
| Open-Meteo | `api.open-meteo.com/v1/forecast` | Temperatura, humedad y precipitaciones (sin key) |
| Open-Meteo histórico | `archive-api.open-meteo.com/v1/archive` | Datos históricos de clima |

### Estadísticas de estadios y partidos

| Fuente | URL | Contenido |
|--------|-----|-----------|
| football-data.org | `api.football-data.org/v4` | Partidos y competencias oficiales FIFA (key gratuita con registro) |
| API-Football | `v3.football.api-sports.io` | Estadísticas detalladas de partidos (key gratuita: 100 req/día) |
| OpenFootball / GitHub | `raw.githubusercontent.com/openfootball/world-cup/master` | Datos históricos de Mundiales en JSON |

---

## 4. Resultados
### Pesos aprendidos por el modelo Poisson

El optimizador aprende la importancia relativa de cada feature. Valores típicos:

| Peso | Feature | Interpretación |
|------|---------|---------------|
| `w_elo` | ELO Rating | La diferencia de ELO es la feature más predictiva |
| `w_forma` | Win rate últimos 10p | La forma reciente tiene peso significativo |
| `w_gf` | Goles a favor (10p) | Potencial ofensivo reciente |
| `w_gc` | Goles en contra (10p) | Solidez defensiva reciente |
| `w_mkt` | Valor de mercado | Proxy de calidad del plantel |

### Top 10 selecciones por fuerza estimada (pre-torneo)

El ranking post-shrinkage filtra a las 48 selecciones mundialistas y excluye selecciones sin historia mundialista como aparecían en versiones anteriores sin filtro.

```
Equipo            Grupo   Fuerza    Ataque   Defensa  Confianza
──────────────────────────────────────────────────────────────
Brazil            C        ...       ...      ...       1.00
France            G        ...       ...      ...       1.00
Argentina         J        ...       ...      ...       1.00
Spain             F        ...       ...      ...       1.00
England           H        ...       ...      ...       1.00
Germany           E        ...       ...      ...       1.00
Portugal          I        ...       ...      ...       1.00
Netherlands       K        ...       ...      ...       1.00
...
```

> Los valores exactos se generan en la celda `top_equipos(48)` del notebook de entrenamiento tras correr el fit.

---

## 5. Instalación y ejecución

### Requisitos

- Python 3.10 o superior
- Git

### Paso 1: Clonar el repositorio

```bash
git clone https://github.com/joarodev/fifa2026-predictor.git
cd fifa2026-predictor
```

### Paso 2: Crear el entorno virtual e instalar dependencias

```bash
# Linux / macOS
bash setup.sh

# Windows (PowerShell)
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name=fifa2026 --display-name "Python (FIFA 2026)"
```

El script `setup.sh` crea el venv, instala todas las dependencias de `requirements.txt` y registra el kernel de Jupyter.

### Paso 3: Configurar variables de entorno

```bash
cp .env.example .env
```

Editar `.env` y completar las API keys:

```env
API_FOOTBALL_KEY=tu_key_de_api_football   # https://www.api-football.com (plan free)
FOOTBALL_DATA_KEY=tu_key_football_data    # https://www.football-data.org (plan free)
RANDOM_SEED=42
BASE_DIR=                                  # dejar vacío para usar ruta relativa al notebook
```

Las fuentes sin key (GitHub, StatsBomb, ELO, Open-Meteo) funcionan sin configuración adicional.

### Paso 4: Activar el entorno e iniciar Jupyter

```bash
source venv/bin/activate          # Linux/macOS
# venv\Scripts\activate           # Windows

jupyter notebook
```

### Paso 5: Ejecutar el notebook de entrenamiento

Abrir `FIFA_2026_Entrenamiento.ipynb` y seleccionar el kernel **Python (FIFA 2026)**.

Ejecutar las celdas en orden. El flujo completo tarda entre 25 y 45 minutos dependiendo de la máquina, principalmente por:

- Descarga de datasets (~2 min, solo la primera vez)
- Feature engineering con ventanas de 5/10/20 partidos (~10-20 min)
- Optimización SLSQP del modelo Poisson (~30-90 seg, vectorizado)
- Entrenamiento del modelo poisson (~20-30 min)

Al finalizar, el modelo se guarda en `models/model_fifa2026_poisson.pkl`.

### Paso 6: Usar el notebook de operación diaria (durante el Mundial)

Abrir `notebooks/FIFA_2026_Prueba.ipynb`.

**Al inicio de cada sesión** ejecutar las celdas 1 a 6 en orden. La celda 4 carga el modelo entrenado y restaura automáticamente todos los resultados registrados del historial.

**Ejemplo de uso típico en un día de partido:**

```python
# Después de que terminó Mexico 2-0 Sudafrica:
RESULTADO_LOCAL     = "Mexico"
RESULTADO_VISITANTE = "South Africa"
RESULTADO_GOLES_L   = 2
RESULTADO_GOLES_V   = 0
RESULTADO_FASE      = "Grupos"
RESULTADO_FECHA     = "2026-06-11"

PROXIMO_LOCAL       = "Argentina"
PROXIMO_VISITANTE   = "Austria"
# → registra el resultado, ajusta los pesos y predice el siguiente partido
```

### Estructura de carpetas

```
raiz/
├── 
├── FIFA_2026_ML_Predictor_optimizado.ipynb   ← entrenamiento
├──  FIFA_2026_Predictor_Online.ipynb          ← uso durante el Mundial
├── data/
│   ├── raw/          ← datasets descargados (ignorados por git)
│   ├── processed/    ← datos limpios + results_mundial_2026.json
│   └── features/     ← features engineered
├── models/           ← modelo entrenado (.pkl)
├── reports/          ← gráficos generados
├── .env              ← API keys (ignorado por git)
├── .env.example      ← plantilla de variables de entorno
├── requirements.txt
├── setup.sh
└── README.md
```

### Dependencias principales

```
scipy>=1.11.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.15.0
requests>=2.31.0
beautifulsoup4>=4.12.0
lxml>=4.9.0
python-dotenv>=1.0.0
tqdm>=4.65.0
joblib>=1.3.0
statsmodels>=0.14.0
statsbombpy>=1.11.0
ipykernel>=6.25.0
jupyter>=1.0.0
brotli>=1.0.9
```

---

## 6. Resumen y contacto

### Resumen

Este proyecto implementa un sistema completo de predicción de fútbol internacional con tres características principales que lo distinguen de enfoques más simples:

**Modelo probabilístico interpretable.** El Poisson log-lineal extendido no es una caja negra: cada parámetro tiene una interpretación directa (ataque, defensa, ventaja local, ELO, forma). Los pesos los aprende el propio modelo de los datos históricos.

**Manejo estadísticamente correcto de selecciones con pocos datos.** El shrinkage bayesiano evita que selecciones con 3 partidos en el historial tengan parámetros extremos que distorsionen las predicciones. Las selecciones con poca historia se contraen hacia el promedio global de forma proporcional a su escasez de datos.

**Actualización continua durante el torneo.** El sistema no queda obsoleto después del primer partido. Cada resultado ajusta los parámetros mediante gradient descent sobre los residuos de Poisson, con una tasa de aprendizaje que decae para no sobreponderar los últimos resultados. El historial persiste en disco y se puede restaurar en cualquier sesión nueva sin re-entrenar.

### Posibles extensiones

- Incorporar datos de alineaciones y jugadores titulares partido a partido
- Modelar correlación entre goles de ambos equipos (corrección de Dixon-Coles completa)
- Agregar datos de cansancio (días de descanso entre partidos, distancia viajada)
- Bayesian updating completo con distribuciones previas conjugadas en lugar del gradient step

---

### Contacto

**[Joaquin Rodriguez](https://www.linkedin.com/in/joaquinrodriguez-dev/)**

Proyecto de Data Science — Mundial FIFA 2026

> Si encontrás un bug o querés contribuir, abrí un issue o un pull request en el repositorio.