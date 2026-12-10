---
name: trader-dashboard
description: Actualiza el dashboard de Stock_Analysis con modelos LSTM existentes y configura nuevos tickers para la actualización diaria.
license: MIT
---

# trader-dashboard

Ejecuta los comandos desde la raíz de `Stock_Analysis`. El dashboard se genera en `data/dashboard/stock_dashboard.html` y usa modelos `.h5` guardados en `data/models/`.

## Agregar nuevos modelos al dashboard

1. Confirma que existe un modelo para cada ticker en `data/models/` con el patrón `{TICKER}_historical_*_lstm_model.h5`. El monitor busca coincidencia por ticker y elige el nombre más reciente en orden descendente. No asignes el modelo de un ticker a otro.
2. Para incluir tickers solo en una generación, ejecuta `monitor_stocks.py` con todos los tickers que deben aparecer, `--view dashboard`, `--days 7` y `--past-days 7`. Por ejemplo:

   ```bash
   python monitor_stocks.py --tickers AMD NVDA TSM XRP-USD --view dashboard --days 7 --past-days 7
   ```

3. Para que aparezcan en las ejecuciones diarias, agrega esos tickers a la lista `--tickers` de `sys.argv` en `update_dashboard.py`. Conserva los activos que ya están configurados. La tarea diaria invoca ese wrapper; no basta con copiar un `.h5` nuevo a `data/models/`.
4. Regenera el HTML ahora con `python update_dashboard.py` o inicia `systemctl --user start stock-dashboard-update.service`. Al terminar, recarga el navegador; si el servidor persistente detecta el nuevo HTML, la página servida se actualiza automáticamente.

Actualizar el dashboard reutiliza los modelos existentes y descarga datos recientes para calcular las predicciones. No entrenes modelos de nuevo salvo que el usuario lo pida o falte un modelo para un ticker. Si falta, indica el archivo faltante y usa `train_lstm_model.py` solo cuando el alcance autorizado incluya entrenamiento.

## Configuración actual

La actualización diaria incluye `BBAI CX DASH-USD ETH-USD INTC IVVPESO.MX LABB.MX NAFTRACISHRS.MX OXY PAXG-USD QCOM RENDER-USD SOL-USD AMD NVDA TSM XRP-USD`. Mantén esta lista sincronizada con `update_dashboard.py` cuando se agreguen o retiren activos.
