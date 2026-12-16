---
name: trader-dashboard
description: Actualiza el dashboard de Stock_Analysis con modelos LSTM existentes y configura nuevos tickers para la actualización diaria. Explica cómo se archivan las señales para el correo de lunes, miércoles y viernes.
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

La actualización diaria incluye `BBAI CX DASH-USD ETH-USD INTC IVVPESO.MX LABB.MX NAFTRACISHRS.MX OXY PAXG-USD QCOM RENDER-USD SOL-USD AMD NVDA TSM XRP-USD PANW SHOP DIS IBM RTX`. Mantén esta lista sincronizada con `update_dashboard.py` cuando se agreguen o retiren activos.

## Historial para el informe de inversiones

La actualización diaria de las 08:00 guarda la captura publicada en `data/weekly/history/`. Para archivar manualmente el tablero actual, ejecuta `python3 dashboard_history.py`. Se utiliza la fecha de publicación del HTML. Consulta las señales guardadas para cada día y distingue los días sin captura de los días con señal ESPERA.

Los lunes, miércoles y viernes a las 09:00 en Ciudad de México se prepara un resumen con el HTML de los últimos siete días. Para revisar un periodo, ejecuta `python3 weekly_report.py --end AAAA-MM-DD`. El archivo se guarda en `data/weekly/reports/`. Cuando recibas los resultados ya calculados para redactar el resumen, usa las fechas, señales y precios suministrados. [Guía del correo de inversiones](../../../docs/weekly-email.md)
