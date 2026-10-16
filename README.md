# QuantLab AI — v0.8.1 (simulador educativo)

**Solo dinero virtual.** Proyecto Next.js/TypeScript + FastAPI/Python + SQLite.
La v0.2 permite reproducir la v0.1 con datos sintéticos o efectuar un backtest
con precios de cierre históricos reales importados mediante CSV. **No opera
con dinero real ni conecta brokers; el agente ML y el agente textual son componentes
experimentales separados y no generan ejecución financiera real.**

La versión anterior añadió contabilidad verificable sobre el ledger existente: PnL realizado
y no realizado, coste medio de adquisición, comisiones acumuladas, rentabilidad y
drawdown máximo. Estos cálculos usan precisión decimal y no requieren migraciones
destructivas de SQLite.

La v0.2.2 incorpora el **Laboratorio de Estrategias**. Sus experimentos se ejecutan
con una base SQLite independiente (`backend/quantlab-lab.sqlite3`) y tienen un ID,
procedencia/hash del dataset, parámetros, decisiones, operaciones y snapshots propios.
Incluye Buy & Hold, cruce de medias y Momentum deterministas; no son modelos de IA.

La v0.2.3 añade un paquete separado de barras OHLCV raw y eventos corporativos.
Ese modo registra hashes, versión, proveedor y `as_of`, pero permanece marcado como
point-in-time no demostrado mientras la fuente no aporte timestamps completos de
anuncio y efectividad.

La v0.3.3 incorpora seguimiento prospectivo, ejecución diaria opcional y trazabilidad persistente para el agente experimental de Machine Learning. Usa regresión
logística regularizada, características causales y entrenamiento cronológico. El modelo
se entrena solo con desarrollo; validación y prueba final quedan separadas. Sus artefactos
se guardan localmente en `backend/data/models/`, no se envían a servicios externos y las
simulaciones siguen siendo exclusivamente virtuales. La confianza del modelo no está
calibrada y el dataset RAW conserva su limitación point-in-time.

La v0.4.0 incorpora el **Observatorio de noticias** como subsistema de investigación
aislado. Consulta APIs/RSS oficiales sin credenciales de pago, conserva titulares,
URLs, fuente, símbolo, fecha de publicación y primera observación, y guarda solo
metadata y resúmenes breves en `backend/data/news.sqlite3`. La persistencia es
append-only y no modifica `ml-evaluations.sqlite3`, las simulaciones ni el ciclo
prospectivo. El análisis inicial usa reglas heurísticas explicables: es experimental,
no predictivo y no genera operaciones o recomendaciones.

## Qué cambió desde la v0.1

- Fuente seleccionable: `SYNTHETIC` o `HISTORICAL_CSV`. Etiquetas visibles según origen.
- Para los datos reales se importan cierres históricos de AAPL, MSFT y NVDA; no viene precargado
  un CSV real no verificado. El importador opcional usa Stooq mediante acceso autorizado.
- Validación de CSV: fechas duplicadas, días no bursátiles, precios inválidos, faltantes, orden,
  al menos 25 sesiones, serie alineada por fecha.
- Las señales se calculan con el cierre **anterior**; la ejecución se simula al cierre del
  día siguiente. Evita conocer la vela de ejecución al decidir.
- Dos BD por defecto: `paper.sqlite3` (sintético) y `paper-historical.sqlite3` (histórico).
  El cambio de modo no mezcla resultados.
- Más pruebas automáticas. No se añadieron compras reales ni credenciales de brokers.
- Comparador aislado de estrategias mediante `/api/lab/run` y `/api/lab/compare`.
- Métricas adicionales por experimento: volatilidad anualizada, número de operaciones,
  tasa de acierto y benchmark de mantener efectivo.
- Dataset opcional `HISTORICAL_RAW_PIT`: precios raw, volúmenes y eventos corporativos
  separados, sin sobrescribir el CSV retrospectivamente ajustado anterior.
- Fuentes del observatorio: SEC EDGAR para AAPL/MSFT/NVDA, Apple Newsroom, Microsoft
  News, NVIDIA Newsroom y Federal Reserve Board. SEC requiere User-Agent identificable;
  los endpoints pueden cambiar o estar temporalmente inaccesibles.
- Cada noticia diferencia publicación de primera observación. Ninguna se marca como
  `point_in_time_safe=true` sin evidencia independiente de disponibilidad histórica.

La v0.8.0 incorporó el **Centro de rendimiento y evaluación de agentes**. La v0.8.1 añade
observabilidad persistente de los procesos programados, con registro separado de stdout y
stderr. Es una vista
de solo lectura que reutiliza snapshots, operaciones, pronósticos y evaluaciones
persistidos. Compara las tres carteras virtuales sin duplicar operaciones, no inventa
puntos de equity cuando faltan observaciones y separa accuracy direccional de resultados
financieros simulados. Las advertencias de muestra pequeña y de integridad point-in-time
se mantienen visibles; esta versión no reentrena ni promociona modelos automáticamente.

La v0.4.1 incorpora **Memoria y aprendizaje controlado**. Sincroniza las experiencias
de los pronósticos existentes en `backend/data/ml-memory.sqlite3`, conserva sus campos
originales y agrega el resultado únicamente cuando ya está confirmado. El diagnóstico
distingue error de clasificación, resultado financiero negativo con clasificación
correcta, costes virtuales y sesgos de distribución. Los Challenger se entrenan solo
con experiencias evaluadas, excluyen la prueba final y se guardan en
`backend/data/challengers/`, fuera del directorio que consume el ciclo prospectivo.
La comparación se limita a validación; promoción y rollback son acciones manuales de
registro y no sustituyen automáticamente al Champion.

La v0.4.2 incorpora el segundo componente experimental, **Agente de noticias**. Consume
únicamente los registros ya guardados por el Observatorio y persiste análisis versionados
en la tabla `news_agent_analyses` de `backend/data/news.sqlite3`, sin tocar la memoria,
modelos, pronósticos ni automatización del primer agente. Incluye asociación de empresas,
temas/eventos, sentimiento descriptivo, contradicciones, relevancia, evidencia, abstención
por falta de noticias recientes y evaluación temporal conservadora.

La v0.4.3 activa localmente `tabularisai/ModernFinBERT`, fijado a la revisión
`cc8daf05c1bbb3596f621de4f1d21adc003ec416`, con pesos `safetensors` y verificación
SHA-256. La ficha declara Apache-2.0, pero la procedencia y licencia completa de sus
datos de entrenamiento no está auditada; por ello se limita a investigación educativa
local y no se autoriza su redistribución o uso comercial implícito. La carga usa
`local_files_only=True`, `use_safetensors=True` y `trust_remote_code=False`.

Si el artefacto no está disponible, la interfaz distingue `HEURISTIC_FALLBACK` de
`NLP_REAL`; nunca presenta reglas como inferencia del modelo. Ninguna salida de
sentimiento es una recomendación, una probabilidad calibrada o una señal de inversión;
las noticias siguen sin estar demostradas como point-in-time seguras.

El instalador explícito es `backend/scripts/install_news_model.py`. Descarga únicamente
los cinco archivos necesarios de la revisión fijada y crea un manifiesto con hashes en
`backend/data/news-models/`. El backend puede usar esa ruta por defecto o una ruta
`QUANTLAB_NLP_MODEL_PATH` definida en `backend/.env.local`.

Endpoints principales del agente de noticias:

- `GET /api/news-agent/status`: disponibilidad del adaptador, modelo y memoria.
- `POST /api/news-agent/analyze`: analiza noticias persistidas en modo prospectivo o de investigación.
- `GET /api/news-agent/analyses`: historial inmutable de análisis.
- `POST /api/news-agent/analyses/{analysis_id}/outcome`: agrega un resultado posterior solo con timestamp válido.

La primera ejecución real de v0.4.3 procesó diez noticias por cada símbolo existente.
El agregado fue NEUTRAL para AAPL, MSFT y NVDA; las discrepancias de clasificación
por noticia frente a la heurística fueron 10/10, 9/10 y 10/10 respectivamente. Estos
resultados son descriptivos, no están calibrados y no se utilizaron para operar ni para
optimizar estrategias.

## Agente de mercado experimental v0.4.4

La v0.4.4 incorpora el **Agente de mercado**, un tercer componente de aprendizaje
no supervisado basado en `sklearn.mixture.GaussianMixture`. Construye características
action-aware desde el dataset RAW (retornos, volatilidad, persistencia de tendencia,
volumen, dispersión y correlación del universo AAPL/MSFT/NVDA), corrigiendo splits y
dividendos solamente cuando el evento estaba disponible en la fecha observada. El
escalado, el GMM y los perfiles de los grupos se entrenan únicamente con desarrollo;
validación y prueba final quedan registradas para evaluación descriptiva y no se usan
para seleccionar parámetros.

El artefacto se guarda localmente en `backend/data/regime-models/`, con versión,
hash del dataset, hash del artefacto, semilla y metadatos. El entrenamiento se inicia
de forma explícita y no se ejecuta automáticamente. Los análisis se conservan en la
base separada `backend/data/market-regime.sqlite3`, sin migrar las bases existentes.
Los nombres `REGIME_0`, `REGIME_1`, etc. son agrupaciones estadísticas del universo
observado, no estados económicos universales ni predicciones de precios. Si faltan
sesiones, datos o disponibilidad temporal de una acción corporativa, el agente se
abstiene.

Endpoints del agente de mercado:

- `GET /api/market-regime/status`: estado del dataset, artefacto y entrenamiento.
- `POST /api/market-regime/train`: entrenamiento local explícito sobre desarrollo.
- `POST /api/market-regime/analyze`: análisis de una o las tres acciones.
- `GET /api/market-regime/analyses`: historial persistente e inmutable.
- `GET /api/agents/contract`: contrato común de los tres agentes para un coordinador futuro.

## Agente ML experimental v0.3.3

La sección **Agentes de IA** permite entrenar modelos locales para AAPL, MSFT y NVDA,
consultar sus metadatos y ejecutar simulaciones virtuales sobre validación o prueba final.
El flujo no modifica las tres estrategias deterministas ni persiste las comparaciones del
agente en la base SQLite de experimentos.

El backend también expone:

- `GET /api/agents/models`: modelos entrenados y sus metadatos.
- `POST /api/agents/train`: entrena un modelo RAW con el periodo de desarrollo.
- `POST /api/agents/run`: ejecuta un modelo sobre validación o prueba.
- `POST /api/agents/compare`: compara el agente contra Buy & Hold, medias móviles y Momentum
  bajo condiciones equivalentes, sin guardar nuevos experimentos tradicionales.

El modelo es una regresión logística regularizada con escalado ajustado únicamente sobre
desarrollo. Las etiquetas usan el retorno de la siguiente sesión; ese retorno futuro solo
se utiliza como objetivo de entrenamiento y evaluación, nunca como característica de la
decisión. Las probabilidades no están calibradas. El paquete RAW sigue marcado como
`point_in_time_safe=false` porque OHLC.io se consulta con un `as_of` único.

## Instalación Windows (Python 3.12)

1. **No sobrescribas tu carpeta v0.1 si quieres conservar el historial.** Descomprime
   esta v0.2 en otra carpeta, p. ej. `QuantLab-AI`.
2. Detén las terminales de los servidores anteriores usando `Ctrl+C` en cada una
   (los dos proyectos usan los mismos puertos 8000 y 3000).
3. Desde la nueva carpeta, ejecuta `iniciar-backend.bat` para el modo sintético.
   Utiliza Python 3.12 a través de `pymanager` al crear el entorno.
4. Ejecuta `iniciar-frontend.bat` y entra a `http://localhost:3000`.
5. La API responde en `http://127.0.0.1:8000/api/health`.

Si el lanzador falla, desde `backend` puedes crear el entorno manualmente:

```powershell
pymanager exec -V:3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Para ejecutar tests en una tercera terminal:

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q
```

## Modo histórico con CSV real

1. Importa **únicamente datos legítimos y verificables**. El script
   `backend/scripts/import_stooq.py` usa el endpoint CSV de Stooq y `STOOQ_API_KEY` en
   el entorno privado (nunca la subas a Git). El acceso actual puede devolver una
   verificación web sin la clave y el script falla sin crear datos. Como alternativa,
   `backend/scripts/import_alphavantage.py` usa la API oficial de Alpha Vantage con
   `ALPHAVANTAGE_API_KEY`; su serie diaria ajustada puede depender del plan contratado.
2. Desde `backend` ejecuta:

```powershell
.\.venv\Scripts\python.exe scripts\import_stooq.py
```

Adaptador OHLC.io (recomendado para esta validaciÃ³n):

```powershell
$env:OHLC_API_KEY = "..."  # solo en la sesiÃ³n local; nunca lo guardes en el repositorio
$env:QUANTLAB_HISTORY_START = "2023-01-01"
.\.venv\Scripts\python.exe scripts\import_ohlc.py
```

El adaptador usa `GET /v1/eod` con `adjustment=total_return`, valida las respuestas
y conserva el hash en `source.json`. El plan Free de OHLC.io es para uso personal;
la clave debe obtenerse manualmente y de acuerdo con los tÃ©rminos del proveedor.
No solicita datos sin `OHLC_API_KEY` ni sobrescribe `prices.csv` salvo que se establezca
explÃ­citamente `QUANTLAB_ALLOW_DATA_REPLACE=1`. Los ejemplos de la documentaciÃ³n son
ilustrativos y no se tratan como cotizaciones reales.

Alternativa:

```powershell
.\.venv\Scripts\python.exe scripts\import_alphavantage.py
```

3. Comprueba que se creó `backend/data/prices.csv` con columnas `date,AAPL,MSFT,NVDA`
   y `backend/data/source.json` con metadatos. Si la descarga no está disponible, puedes
   importar un CSV de otra fuente autorizada siguiendo `backend/data/README.md`. El
   panel mostrará proveedor, última fecha disponible y advertirá si el dataset está
   desactualizado; nunca rellenará precios recientes por su cuenta.
4. Detén **solo** el backend sintético con `Ctrl+C` y ejecuta desde la carpeta principal
   `iniciar-backend-historico.bat`. La pestaña Next.js puede seguir abierta: recárgala.
5. El panel debe mostrar **"Precios históricos reales importados"** y nombres AAPL, MSFT, NVDA.

Si da un error de importación, no se puede ejecutar el modo histórico hasta tener los datos.
No inventes datos ni renombres precios sintéticos como reales.

### Paquete raw con eventos corporativos

El adaptador `backend/scripts/import_ohlc_point_in_time.py` consulta `/v1/eod` con
`adjustment=raw`, `/v1/splits` y `/v1/corporate-actions` con `as_of`. Escribe una nueva
carpeta versionada bajo `backend/data/point_in_time/` con `raw_bars.csv`,
`corporate_actions.json` y `manifest.json`; nunca reemplaza `prices.csv` ni
`source.json`.

```powershell
$env:OHLC_API_KEY = "..."  # solo localmente; no mostrar ni guardar en Git
$env:QUANTLAB_HISTORY_START = "2023-01-01"
$env:QUANTLAB_HISTORY_END = "2026-10-12"
$env:QUANTLAB_HISTORY_AS_OF = "2026-10-13"
.\.venv\Scripts\python.exe scripts\import_ohlc_point_in_time.py
```

El proveedor documenta OHLC raw, volumen entero, `execution_date` para splits y
`ex_date`, `pay_date` y `cash_amount` para dividendos. También documenta `as_of`, pero
indica que las fuentes actuales pueden no entregar `announced_at` o `effective_at`.
Por ello el manifiesto no afirma integridad point-in-time completa. Si la cuenta no
posee `corporate-actions.read`, el importador falla sin crear un paquete utilizable.

## Laboratorio de Estrategias

Abre la pestaña **Laboratorio de Estrategias** en el panel. Selecciona dataset, símbolo,
periodo, capital virtual y estrategia. El valor inicial sugerido es US$15 virtuales, pero
puede cambiarse para estudiar otros escenarios. El botón de comparación ejecuta las tres
estrategias con exactamente el mismo periodo, capital, comisión y deslizamiento. El laboratorio usa
por defecto el dataset sintético reproducible; el dataset histórico solo aparece disponible
cuando `backend/data/prices.csv` pasa la validación y su `source.json` puede declarar el
hash SHA-256 y la procedencia.

También se puede llamar a la API local:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/lab/catalog
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/lab/compare `
  -ContentType 'application/json' `
  -Body '{"dataset":"SYNTHETIC","symbol":"NUBE","initial_cash":15}'
```

Cada backtest decide con información hasta el cierre anterior y ejecuta al día siguiente.
Al final liquida la posición virtual para poder comparar los resultados en igualdad de
condiciones. No se conectan brokers, cuentas ni dinero real.

## ¿Qué demuestra realmente?

- Una secuencia de decisiones automáticas **virtuales** con información histórica sin mirar
  datos futuros (las decisiones usan el cierre anterior).
- Registros de compras, ventas, efectivo, valor de cartera y costes ficticios (US$0,02
  por operación + 0,05 % de deslizamiento).
- Límites: sin préstamos, sin ventas en corto, máximo 35 % de patrimonio por compra,
  a lo sumo una compra diaria.

**Limitaciones:** la ejecución al cierre siguiente se supone posible en la simulación y
no reproduce necesariamente condiciones reales; las comisiones no representan las de un
broker; los cierres `total_return` no son precios ejecutables punto-a-punto; pueden faltar
impuestos, fluctuaciones intradía y un ledger de acciones corporativas. Las señales de
las estrategias son reglas matemáticas deterministas, no inteligencia artificial.
Las comparaciones del agente con estrategias pasivas y los modelos de IA vendrán después.
No permite concluir que se obtendrán ganancias.

### Alcance de los datos ajustados y evaluación fuera de muestra

`total_return` debe interpretarse como una serie ajustada retrospectivamente: OHLC.io
aplica factores de splits y dividendos a los cierres históricos. Por ejemplo, el split
10:1 de NVIDIA de junio de 2024 hace comparable el precio anterior al split, pero no
constituye un precio ejecutable que hubiera estado disponible en esa fecha. El motor
evita mirar la fila de ejecución al generar señales, pero el dataset ajustado puede
incorporar información corporativa conocida posteriormente. Las cantidades de la
simulación son unidades equivalentes sobre ese precio ajustado; no existe todavía un
libro separado de acciones corporativas para convertirlas en acciones literales.
Para una evaluación punto-a-punto será necesario importar precios raw y eventos
corporativos con un corte temporal (`as_of`) verificable.

El selector de periodo ofrece una división cronológica fija por dataset: desarrollo
(60 %), validación (20 %) y prueba final (20 %). Las ventanas no se solapan y se
calculan por fechas, no por rentabilidad. Los parámetros pueden explorarse en desarrollo,
seleccionarse con validación y deben quedar congelados antes de consultar la prueba final.

### Diagnostico ML v0.3.3

Las ejecuciones de `/api/agents/run` y `/api/agents/compare` conservan una evaluacion
append-only en `backend/data/ml-evaluations.sqlite3`, separada de la base de
experimentos del laboratorio. Cada registro incluye el modelo, version, hash del
dataset, periodo, parametros, decisiones, operaciones y metricas.

El panel Agentes de IA muestra matrices de confusion, precision/recall/F1 por clase,
balanced accuracy, baseline mayoritaria, distribuciones, diagnostico Brier y curva de
fiabilidad. Las probabilidades siguen marcadas como no calibradas. El endpoint
`POST /api/agents/forecast` registra predicciones prospectivas con la etiqueta real
ausente hasta que pueda evaluarse posteriormente.

### Seguimiento prospectivo v0.3.3

`POST /api/agents/forecast` solo acepta la última sesión conocida y calcula la
próxima sesión NYSE que todavía no está en el dataset. Si la fuente está obsoleta,
la sesión objetivo ya transcurrió o el modelo usa otro paquete, la operación se
rechaza sin inventar precios. `GET /api/agents/tracking` muestra el estado y
`POST /api/agents/forecasts/evaluate` adjunta resultados solo cuando la sesión
objetivo aparece en un paquete posterior.

Los pronósticos se guardan en `backend/data/ml-evaluations.sqlite3` con un hash de
dataset, fecha UTC, características, probabilidades sin calibrar, señal original
y decisión de riesgo. La clave idempotente modelo-activo-sesión evita duplicados;
la evaluación posterior queda separada del documento original. El resultado
financiero es un proxy de un paso con capital virtual, comisiones y deslizamiento,
no una orden real ni una promesa de rentabilidad. La importación de nuevas barras
continúa siendo manual y versionada mediante `scripts/import_ohlc_point_in_time.py`.

El ciclo completo diario se ejecuta manualmente con:

```powershell
cd C:\Users\ignac\Desktop\QuantLab-AI\backend
.\.venv\Scripts\python.exe scripts\run_prospective_cycle.py
```

El proceso consulta OHLC.io, limita el cierre actual hasta una hora posterior
a la sesión, evalúa pendientes, genera pronósticos compatibles y usa un lock
de proceso para impedir ejecuciones concurrentes. Para Task Scheduler se
recomienda una ejecución diaria después de las 17:00 America/New_York, con
reintentos del propio programador y la opción “Do not start a new instance”.
Los feriados quedan como días sin mercado; el script no crea datos de respaldo.

### Automatizacion opcional en Windows

La tarea de Windows no se registra durante la instalacion del proyecto. Para
registrarla de forma explicita, desde la carpeta del proyecto ejecuta:

```powershell
.\instalar-tarea-prospectiva.bat
```

El instalador usa `backend\\.venv\\Scripts\\python.exe`, configura por defecto
las 17:15 de la hora local de Windows y habilita hasta tres reintentos separados
por diez minutos. El ciclo valida por su cuenta el calendario NYSE en
`America/New_York`, exige una fecha EOD comun para AAPL, MSFT y NVDA, y no crea
pronosticos si el proveedor esta incompleto o desactualizado. Puedes cambiar la
hora, sin registrar nada automaticamente, por ejemplo:

```powershell
.\instalar-tarea-prospectiva.bat -StartTime 17:30
```

Para retirar solo la tarea:

```powershell
.\desinstalar-tarea-prospectiva.bat
```

El endpoint `GET /api/agents/automation` y el panel de Agentes de IA muestran
el ultimo ciclo, mercado actualizado, pendientes, evaluaciones y errores. La
interfaz solo muestra la tarea como configurada cuando Windows confirma su
registro; no basta con que exista el archivo marcador. Los ciclos se guardan
append-only en `prospective_cycles` dentro de `ml-evaluations.sqlite3`.

Si el equipo esta apagado, no existe ejecucion remota: la tarea solo podra
iniciarse al volver a estar disponible si se habilita manualmente la opcion
correspondiente de Task Scheduler. El Programador usa la zona horaria local de
Windows; si no coincide con America/New_York, ajusta la hora o la zona del
equipo. No se abren puertos publicos ni se conectan brokers.

## Cartera virtual multiagente v0.6.0

La v0.6.0 agrega tres carteras persistentes e independientes: `ML_ONLY`,
`MULTIAGENT_STRICT` y `MULTIAGENT_PARTIAL`. Cada una usa US$15 virtuales y
guarda su contabilidad en `backend/data/virtual-portfolios.sqlite3`, una base
independiente y aditiva. La creación y activación son manuales; inicializar no
convierte decisiones históricas en operaciones.

Las órdenes BUY/SELL quedan pendientes hasta que existe el cierre raw de la
sesión objetivo. El motor aplica `Decimal`, fracciones, coste medio,
comisiones, deslizamiento una sola vez, splits y dividendos separados, y
controles contra apalancamiento, cortos, efectivo negativo y duplicados.
HOLD, ABSTAIN y NO_DECISION se conservan como disposiciones auditables sin
crear operaciones. Los fills EOD diferidos son simulaciones, no ejecuciones
reales ni precios garantizados.

Endpoints principales: `GET /api/virtual-portfolios/status`,
`POST /api/virtual-portfolios/initialize`,
`GET /api/virtual-portfolios/{portfolio_id}`,
`POST /api/virtual-portfolios/{portfolio_id}/activate`,
`POST /api/virtual-portfolios/{portfolio_id}/pause`,
`POST /api/virtual-portfolios/{portfolio_id}/resume`,
`GET /api/virtual-portfolios/{portfolio_id}/eligible-decisions`,
`POST /api/virtual-portfolios/{portfolio_id}/queue`,
`POST /api/virtual-portfolios/{portfolio_id}/settle` y
`GET /api/virtual-portfolios/{portfolio_id}/orders/{order_id}`.

El modelo canónico usa Champions `ACTIVE` del registro persistente. Si hay
duplicados, se aplica la regla estable de timestamp de registro más antiguo y
luego `model_id`; los demás artefactos se conservan.

## Seguridad

- Rutas de estado de escritura sin autenticación: no expongas el puerto 8000 a internet.
- No hay integración con brokers, llaves de trading ni cuentas financieras.
- Las bases de datos y el CSV de datos no deben subirse a Git.
- No combines una base `paper.sqlite3` de v0.1 con la v0.2 si quieres comparaciones
  reproducibles: el criterio de ejecución se ha corregido. Conserva ambas carpetas.
## Coordinador multiagente v0.5.2

La v0.5.2 conserva el ciclo prospectivo independiente y añade compatibilidad
verificable entre modelos persistidos y snapshots históricos incrementales. Los
agentes siguen funcionando en modo exclusivamente virtual. El ciclo confirma el cierre común del proveedor,
actualiza el observatorio de noticias, alinea timestamps UTC y persiste dos
políticas versionadas: `conservative-context-v1` y `partial-context-v1`.
La política parcial es experimental, registra agentes ausentes y nunca inventa
evidencia ni transforma por sí sola sentimiento o régimen en una orden.

El ciclo se ejecuta manualmente con:

```powershell
cd backend
.venv\Scripts\python.exe scripts\run_multiagent_prospective_cycle.py
```

No activa `run_prospective_cycle.py`, no registra tareas del Programador de
tareas de Windows y no conecta brokers.

### Historial: coordinador multiagente v0.5.0

La v0.5.0 incorpora un **Centro Multiagente** experimental que alinea los
informes del agente cuantitativo, el observatorio NLP y el agente GMM de
condiciones de mercado. La política `conservative-context-v1` es determinista,
versionada y conserva la diferencia entre `HOLD` y `ABSTAIN`/`NO_DECISION`.

El coordinador funciona únicamente en `PAPER_COORDINATION`: no cambia el ciclo
prospectivo existente, no reentrena modelos, no envía órdenes y no conecta
brokers. Comprueba el corte UTC, `first_observed_at_utc`, fechas observadas,
hashes de dataset y advertencias point-in-time antes de coordinar.

Sus decisiones y reportes originales se almacenan de forma append-only en
`backend/data/multiagent.sqlite3` (configurable con
`QUANTLAB_COORDINATOR_DB`). Los resultados posteriores se guardan como eventos
de evaluación separados. El panel se encuentra en **Centro Multiagente** y su
ejecución es manual hasta que exista autorización para una integración futura.

Endpoints nuevos:

- `GET /api/coordinator/status`
- `POST /api/coordinator/run`
- `GET /api/coordinator/decisions`
- `GET /api/coordinator/decisions/{decision_id}`
- `POST /api/coordinator/decisions/{decision_id}/outcome`

La comparación con Agent 1 usa el mismo contexto virtual y se registra como
comparación de decisiones; no constituye evidencia de superioridad financiera.

## Autonomía de carteras virtuales v0.7.0

La v0.7.0 agrega `backend/virtual_portfolio_automation.py`, un orquestador
independiente que reutiliza los ciclos prospectivos existentes, liquida órdenes
virtuales diferidas y encola automáticamente solo decisiones futuras posteriores
a la activación manual. `ML_ONLY`, `MULTIAGENT_STRICT` y `MULTIAGENT_PARTIAL`
mantienen efectivo, posiciones, costes y registros completamente separados.

El flujo es: confirmar datos EOD, evaluar órdenes pendientes, actualizar equity,
leer decisiones prospectivas, auditar el modelo Champion canónico, aplicar la
política de riesgo, registrar HOLD/ABSTAIN/NO_DECISION sin operaciones y
encolar BUY/SELL elegibles. Un conflicto de modelos ACTIVE/CHAMPION bloquea la
operación correspondiente; no se elige silenciosamente un artefacto.

Cada ejecución se persiste en `virtual_automation_cycles` dentro de
`backend/data/virtual-portfolios.sqlite3`, con estado, duración, dataset,
bloqueos y contadores. La migración es aditiva (`CREATE TABLE IF NOT EXISTS`)
y no altera las tablas ni los experimentos anteriores.

Los ciclos clásico, multiagente y de carteras comparten ahora un bloqueo local
no bloqueante en `backend/data/prospective-family.lock`; si coinciden, uno se
omite con estado reintentable en vez de leer o escribir el snapshot a la vez.

El ciclo se puede probar manualmente con:

```powershell
cd backend
.venv\Scripts\python.exe scripts\run_virtual_portfolio_cycle.py
```

Los scripts `instalar-tarea-carteras.bat` y `desinstalar-tarea-carteras.bat`
son opcionales y no registran ninguna tarea por sí mismos. La tarea propuesta
es `QuantLabAI-VirtualPortfolioCycle`, separada de
`QuantLabAI-ProspectiveCycle`, por defecto a las 19:45 hora local de Windows.
El panel solo muestra **AUTONOMÍA VIRTUAL ACTIVADA** cuando Windows verifica la
tarea y al menos una cartera está `ACTIVE`. El sistema sigue siendo
`PAPER_ONLY`: no hay brokers, cuentas financieras, apalancamiento ni
reentrenamiento automático.

## Corrección de automatización v0.7.1

`GET /api/agents/automation` consulta ahora el Programador de tareas de Windows
de forma estructurada. Usa PowerShell/ScheduledTasks cuando está autorizado,
`schtasks.exe` como alternativa y la definición registrada en
`C:\Windows\System32\Tasks` cuando la lectura del estado de ejecución está
restringida. El resultado diferencia `registered`, `running`, `disabled`,
`absent` e `unverifiable`; un error de permisos nunca se presenta como tarea
ausente. La definición encontrada para `QuantLabAI-ProspectiveCycle` permite
mostrar habilitación y próxima ejecución, aunque `LastTaskResult` y última
ejecución siguen siendo `null` si Windows no concede esos datos a la cuenta del
backend.

El marcador JSON se lee con tolerancia a BOM (`utf-8-sig`) y ya no es requisito
para reconocer una tarea realmente registrada. Los ciclos prospectivos registran
por separado pronósticos nuevos y registros recuperados idempotentemente.

La v0.7.1 añade selección manual auditable de Champion, un endpoint de auditoría
de carteras (`/api/virtual-portfolios/audit`) y modo `DRY_RUN` para el ciclo de
carteras. `DRY_RUN` calcula candidatos y bloqueos sin crear órdenes, operaciones
ni modificar el ledger. Todo continúa limitado a capital virtual y datos locales.
