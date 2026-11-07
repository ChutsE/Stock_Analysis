# Stock Analysis (LSTM)

Proyecto para descargar históricos de acciones, entrenar un modelo LSTM y monitorear predicciones para múltiples tickers.

## Requisitos

```bash
pip install -r requirements.txt
```

## Archivos principales

- `get_stock_history.py`: descarga históricos desde Yahoo Finance.
- `train_lstm_model.py`: entrena modelos LSTM usando CSV históricos.
- `monitor_stocks.py`: abre ventanas por ticker con predicción de próximos días.
- `requirements.txt`: dependencias del proyecto.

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

Con modelo específico:

```bash
python monitor_stocks.py --ticker IVVPESO.MX OXY RENDER-USD SOL-USD BBAI ETH-USD --days 7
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

El temporizador de usuario `stock-dashboard-update.timer` genera el dashboard a las **08:00 America/Mexico_City**, con los 13 activos configurados en `update_dashboard.py`, `--days 7` y `--past-days 7`. Los archivos de configuración están en `systemd/` y se instalan en `~/.config/systemd/user/`. El script usa Plotly instalado en `.dashboard-deps/` y el ajuste de compatibilidad HTTP `chrome131`.

`stock-dashboard-server.service` mantiene el servidor en el puerto 8000. La página comprueba cada minuto si cambió el dashboard y se recarga automáticamente. La publicación del HTML es atómica; si ningún activo se procesa, se conserva la versión anterior. Si algunos fallan, el dashboard indica cuáles.

```bash
systemctl --user list-timers stock-dashboard-update.timer
journalctl --user -u stock-dashboard-update.service
systemctl --user start stock-dashboard-update.service  # actualizar manualmente
systemctl --user disable --now stock-dashboard-update.timer  # desactivar horario
```

La computadora debe estar encendida y conectada a internet. El temporizador recupera una ejecución pendiente al volver a activarse si estuvo apagada. Se habilitó `linger` para que los servicios de usuario funcionen sin sesión abierta.

## Estructura esperada

```text
Stock_Analysis/
├── data/
│   ├── historical/
│   └── models/
│       ├── images/
│       └── logs/
├── get_stock_history.py
├── train_lstm_model.py
├── monitor_stocks.py
└── requirements.txt
```

## Notas

- `monitor_stocks.py` usa multiprocessing: cada ticker abre su propia ventana.
- Si no pasas `--model`, el monitor usa el primer `.h5` disponible en `data/models/`.
- Esto es para fines educativos; no es asesoría financiera.
