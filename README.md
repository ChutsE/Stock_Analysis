# Stock Analysis (LSTM)

Proyecto para descargar históricos de acciones, entrenar un modelo LSTM y monitorear predicciones para múltiples tickers y enviar a Gmail el historial semanal del dashboard.

## Requisitos

```bash
pip install -r requirements.txt
```

## Scripts y configuración

| Archivo | Función |
| --- | --- |
| `get_stock_history.py` | Descarga precios históricos de Yahoo Finance y, con `--stats`, estadísticas por ticker. |
| `train_lstm_model.py` | Entrena una LSTM por CSV histórico y guarda el modelo, las métricas y las gráficas. |
| `monitor_stocks.py` | Carga el modelo de cada activo, calcula RSI, medias móviles, ATR y pronósticos. Evalúa las señales y genera ventanas o un dashboard HTML. |
| `update_dashboard.py` | Define los activos del tablero diario, prepara las dependencias locales, regenera el HTML y archiva la observación publicada. |
| `dashboard_server.py` | Sirve el HTML por HTTP en la red local y permite al navegador detectar una actualización. |
| `dashboard_history.py` | Lee las tarjetas y la serie de precios del HTML de Plotly. Guarda un JSON por fecha y hora de publicación, incluidos los tickers que fallaron. También importa un dashboard anterior. |
| `weekly_report.py` | Reúne siete días de observaciones, agrupa los activos por señal, calcula la variación semanal y prepara el texto. Genera el HTML y admite vista previa, prueba de entrega y envío programado. |
| `weekly_html.py` y `weekly_template.html` | Crean el informe local con tabla de activos, historial, patrones del escáner y revisión de Codex cuando está disponible. |
| `weekly_scanner.py` | Ejecuta las reglas de patrones de precio de `.agents/skills/trader-scanner/scan.py` sobre cierres de EE. UU. presentes en los dashboards archivados. Incluye fecha y RSI. |
| `codex_review.py` | Consulta el saldo disponible, selecciona el modelo y el esfuerzo, e invoca la revisión con Codex. Ejecutarlo directamente muestra la selección. |
| `email_sender.py` | Configura el buzón personal, crea el mensaje y lo entrega a Gmail por SMTP con TLS. Comparte la cuenta con Japon_2027, admite un adjunto HTML y registra los envíos con clave para evitar duplicados. |
| `tests/test_weekly_email.py` | Comprueba precios y señales, los tres días de corte, el adjunto HTML, los comprobantes de prueba y los reintentos con SMTP simulado. |
| `tests/test_codex_review.py` | Prueba el umbral de recursos, los argumentos de Codex y la exclusión de barras intradía del escáner. |
| `requirements.txt` | Dependencias para descarga, entrenamiento e inferencia. El historial, el informe y el envío usan la biblioteca estándar de Python 3.10 o posterior. |
| `systemd/stock-dashboard-{server,update}.service` y `stock-dashboard-update.timer` | Mantienen el servidor y programan la generación diaria. |
| `systemd/stock-weekly-email.service` y `stock-weekly-email.timer` | Ejecutan una vez el informe con Codex y Gmail, y programan esa ejecución los lunes, miércoles y viernes a las 09:00 en Ciudad de México. |

## Carpetas

| Ruta | Contenido |
| --- | --- |
| `data/dashboard/` | HTML publicado que alimenta el servidor y el historial. |
| `data/historical/` | CSV de precios y metadatos. `done/` conserva descargas anteriores y `logs/` contiene registros históricos. |
| `data/models/` | Modelos por ticker. `images/` contiene gráficas y `logs/` registra entrenamientos y métricas. |
| `data/weekly/history/` | Observaciones locales fechadas que permiten reconstruir qué señal apareció cada día. |
| `data/weekly/reports/` y `data/weekly/test/` | Copias de los informes HTML y de las pruebas de envío, respectivamente. |
| `data/weekly/delivery/` | Comprobantes locales de entrega por buzón y fecha de corte, utilizados al reintentar. |
| `docs/` | Guías de configuración y operación. |
| `reports/` | Informes exportados, comparativos y borradores para lectura. |
| `.github/agents/` | Definición de Stock Analysis Operator y reglas de interpretación. |
| `.agents/skills/` | Instrucciones y herramientas del proyecto. La tabla siguiente describe cada subcarpeta. |
| `systemd/` | Unidades de servicio y temporizadores de usuario para Linux. |
| `tests/` | Pruebas locales. Se ejecutan con `python3 -m unittest discover -s tests`. |
| `.dashboard-deps/`, `.dashboard-cache/` | Dependencias locales de Plotly y caché de Matplotlib usadas por el actualizador. |
| `~/.config/stock-analysis/` | Configuración privada del buzón, fuera del repositorio. |

### Herramientas de análisis en `.agents/skills/`

| Carpeta | Script | Función |
| --- | --- | --- |
| `trader-dashboard/` | `SKILL.md` | Describe los activos, la operación del dashboard y el uso de las capturas en el informe por correo. |
| `trader-scanner/` | `scan.py`, `scan_history.py` | Detectan patrones en acciones de EE. UU. y permiten reproducir una sesión desde CSV. El informe usa las reglas de precio de `scan.py`. |
| `trader-analyst/` | `facts.py` | Consulta fundamentales y compara periodos con datos de la SEC. |
| `trader-news/` | `news.py` | Busca noticias y publicaciones regulatorias con fecha y fuente. |
| `trader-pelosi/` | `ptr.py` | Consulta declaraciones públicas de operaciones de miembros de la Cámara de Representantes de EE. UU. |
| `trader-entry/` | `entry.py` | Comprueba una condición de entrada en velas intradía. |
| `trader-exit/` | `exit.py` | Calcula el stop, el objetivo y el riesgo por acción de un plan de salida. |
| `trader-budget/` | `size.py` | Dimensiona posiciones simuladas con el presupuesto y los límites elegidos. |
| `trader-risk/` | `check.py` | Comprueba efectivo, exposición, horario y otros límites de una propuesta. |
| `trader-broker/` | `ticket.py` | Administra tickets y revisiones de operaciones simuladas. |
| `trader-alerts/` | `alerts.py` | Consulta el reloj de mercado y crea o comprueba alertas de precio. |
| `trader-timemachine/` | `timemachine.py` | Simula planes intradía y los compara con sesiones anteriores. |

## Flujo recomendado (orden de ejecución)

### 1) Descargar históricos

```bash
python get_stock_history.py AAPL MSFT OXY --period 10y --interval 1d --output-dir data/historical --stats
```

Ejemplo mínimo:

```bash
python get_stock_history.py OXY --output-dir data/historical
```

> Nota: usa `--output-dir data/historical` para que `train_lstm_model.py` encuentre los CSV automáticamente.

### 2) Entrenar modelos

```bash
python train_lstm_model.py
```

Salida esperada:

- Modelos `.h5` en `data/models/`
- Logs en `data/models/logs/`
- Imágenes de entrenamiento en `data/models/images/`

### 3) Monitorear múltiples tickers

```bash
python monitor_stocks.py --tickers OXY AAPL --days 7
```

Para dibujar también predicciones iniciadas en días históricos recientes, usa `--past-days`. El valor indica cuántos días anteriores se añaden como anclas; el día actual siempre se incluye. Por ejemplo, muestra 6 líneas de 7 días cada una:

```bash
python monitor_stocks.py --tickers OXY AAPL --days 7 --past-days 5
```

Este ejemplo selecciona automáticamente el modelo de cada ticker.

```bash
python monitor_stocks.py --tickers IVVPESO.MX OXY RENDER-USD SOL-USD BBAI ETH-USD --days 7
```

## Comandos útiles

### Ver el dashboard desde otros dispositivos de la red

Genera el dashboard y deja un servidor HTTP activo:

```bash
python monitor_stocks.py --tickers OXY BBAI --days 7 --past-days 7 --view dashboard --serve --port 8000
```

Si el dashboard ya existe, puedes servirlo sin descargar datos ni cargar modelos:

```bash
python dashboard_server.py --port 8000
```

En esta computadora abre `http://localhost:8000/`. Desde otro dispositivo de la misma red abre `http://IP_DE_ESTA_COMPUTADORA:8000/` (por ejemplo, `http://192.168.1.20:8000/`). En Linux puedes consultar la IP con `hostname -I`. Si el firewall bloquea la conexión, permite el puerto elegido en la red local.

El servidor escucha en todas las interfaces (`--host 0.0.0.0`) y solo publica el HTML del dashboard. Para limitarlo a esta computadora usa `--host 127.0.0.1`. Detén el servidor con Ctrl+C. Los datos son los de la última generación; después de regenerar el archivo, recarga la página para ver los cambios.

Ver ayuda de cada script:

```bash
python get_stock_history.py --help
python monitor_stocks.py --help
```

### Actualización diaria en esta computadora Linux

El temporizador de usuario `stock-dashboard-update.timer` genera el dashboard a las **08:00 America/Mexico_City**, con los activos configurados en `update_dashboard.py`, `--days 7` y `--past-days 7`. Los archivos de configuración están en `systemd/` y se instalan en `~/.config/systemd/user/`. El script usa Plotly instalado en `.dashboard-deps/` y el ajuste de compatibilidad HTTP `chrome131`.

`stock-dashboard-server.service` mantiene el servidor en el puerto 8000. La página comprueba cada minuto si cambió el dashboard y se recarga automáticamente. La publicación del HTML es atómica; si ningún activo se procesa, se conserva la versión anterior. Si algunos fallan, el dashboard indica cuáles.

```bash
systemctl --user list-timers stock-dashboard-update.timer
journalctl --user -u stock-dashboard-update.service
systemctl --user start stock-dashboard-update.service  # actualizar manualmente
systemctl --user disable --now stock-dashboard-update.timer  # desactivar horario
```

La computadora debe estar encendida y conectada a internet. El temporizador recupera una ejecución pendiente al volver a activarse si estuvo apagada. Se habilitó `linger` para que los servicios de usuario funcionen sin sesión abierta.

## Informe de siete días por correo

Cada **lunes, miércoles y viernes a las 09:00, hora de Ciudad de México**, se inicia el análisis de los últimos siete días. El asunto usa la fecha de corte, por ejemplo `Stock Analysis | 2026-12-16`. El correo conserva el resumen de señales y la revisión de Codex cuando está disponible. Incluye un enlace al Stock Analysis Dashboard en la red local y adjunta una copia de `data/dashboard/stock_dashboard.html` para abrirla en el navegador. El informe semanal detallado se conserva en el equipo.

| Desde la raíz del proyecto | Resultado |
| --- | --- |
| `python3 weekly_report.py` | Vista previa local con HTML en `data/weekly/reports/`. |
| `python3 weekly_report.py --codex --test-send` | Envía una prueba real a Gmail con el asunto marcado como `[PRUEBA]`. El HTML se guarda en `data/weekly/test/`. |
| `systemctl --user list-timers --all stock-weekly-email.timer` | Muestra el siguiente inicio programado. |

Cada prueba tiene su propio comprobante y permite que el envío ordinario de la misma fecha se realice por separado. Consulta la [guía de configuración, entrega y diagnóstico](docs/weekly-email.md).

## Notas

- En el modo de ventanas, `monitor_stocks.py` crea un proceso por ticker.
- La selección automática usa el modelo coincidente más reciente de cada ticker en `data/models/`.
- Las señales y los pronósticos se presentan con fines educativos.
