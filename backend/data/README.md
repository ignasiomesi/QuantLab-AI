# Datos históricos en modo de simulación

Coloca un archivo llamado `prices.csv` en esta carpeta. La cabecera requerida es:

```csv
date,AAPL,MSFT,NVDA
```

Cada fila debe incluir una fecha bursátil y los cierres positivos de los tres símbolos.
Necesitas al menos 25 días comunes, sin duplicados, ordenados de antiguo a reciente.
**No inventes los precios** y conserva la fuente, fecha de descarga y ajustes de precios.
El archivo `source.json` adyacente puede declarar `provider`, `source`,
`downloaded_at_utc`, `price_basis`, `corporate_actions` y `dataset_sha256`.
QuantLab AI valida este hash antes de permitir un experimento histórico.
No hay cotizaciones incluidas por defecto; sin CSV, la simulación real no se inicia.

Para obtener los precios desde Stooq (si cuentas con acceso legítimo), usa
`python scripts/import_stooq.py` con `STOOQ_API_KEY` en el entorno. El endpoint
actual requiere el parámetro `apikey` y puede responder una verificación web sin
la clave; el script no intenta eludirla y falla sin crear un CSV.

Como alternativa documentada, `python scripts/import_alphavantage.py` usa la API
oficial de Alpha Vantage con `ALPHAVANTAGE_API_KEY` y `TIME_SERIES_DAILY_ADJUSTED`.
Ese endpoint puede depender del plan contratado. El importador usa `adjusted close`,
inspecciona dividendos/splits declarados por el proveedor y conserva esa información
en `source.json`. Nunca pongas una clave en el código o en Git.

También existe `python scripts/import_ohlc.py` para OHLC.io. Usa el endpoint oficial
`GET /v1/eod`, `OHLC_API_KEY` como Bearer y `adjustment=total_return`; valida OHLCV,
fechas, paginación y `factor_set_version`, y conserva el hash y la procedencia en
`source.json`. El plan Free cubre AAPL, MSFT y NVDA con cinco años para uso personal;
la cuenta y la clave deben ser obtenidas manualmente y de acuerdo con los términos
del proveedor. El adaptador no se ejecuta sin clave y no sobrescribe `prices.csv`
salvo que se establezca explícitamente `QUANTLAB_ALLOW_DATA_REPLACE=1`.

También puedes exportar un CSV compatible de otra fuente autorizada y documentarla.

La simulación es histórica, no representa cotizaciones en vivo. Los precios de cierre
pueden tener diferencias por dividendos/splits dependiendo del proveedor; el motor no
reconstruye impuestos ni condiciones intradía. Nunca utiliza dinero real.

## Paquete raw de v0.2.3

`scripts/import_ohlc_point_in_time.py` crea, sin reemplazar los archivos anteriores,
una carpeta versionada con:

- `raw_bars.csv`: OHLCV sin ajustar, incluyendo volumen.
- `corporate_actions.json`: splits y dividendos como eventos separados.
- `manifest.json`: proveedor, fecha de obtención, `as_of`, versión y hashes SHA-256.

El motor exige `pay_date` y un `cash_amount` único para los dividendos que vaya a
liquidar. Los splits conservan el coste total y multiplican las unidades por
`split_to / split_from`. Los dividendos se atribuyen a la cantidad existente en
`ex_date` y se abonan una sola vez en `pay_date`.

El paquete se etiqueta `HISTORICAL_RAW_PIT`, pero no se considera completamente
point-in-time: `as_of` limita la respuesta del proveedor, mientras que sus fuentes
actuales pueden no aportar la hora exacta de anuncio o efectividad. El panel muestra
esta advertencia y mantiene separado el modo retrospectivo `HISTORICAL_CSV`.

## Advertencia sobre `total_return`

El modo `total_return` es retrospectivo: los precios anteriores a un split o dividendo
se reexpresan con factores del proveedor. Esto permite comparar retornos, pero no
representa el precio que necesariamente habría sido ejecutable en cada fecha. El
importador marca el dataset como no punto-en-tiempo (`point_in_time_safe=false`) y como
ajustado retrospectivamente (`adjustment_lookahead=true`). El split 10:1 de NVIDIA de
junio de 2024 es un ejemplo: el precio histórico se escala para mantener continuidad,
mientras la simulación conserva unidades equivalentes, no una contabilidad de acciones
corporativas literales. Para eliminar esta limitación se necesita una fuente raw más un
ledger de eventos con corte temporal; el adaptador actual no solicita `as_of`.
