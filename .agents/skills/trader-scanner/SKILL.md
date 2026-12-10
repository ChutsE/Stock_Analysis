---
name: trader-scanner
description: Escanea acciones y ADR de EE. UU. para buscar patrones diarios o rupturas intradía. Puede reproducir cierres archivados de Stock_Analysis.
license: MIT
---

# trader-scanner

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-scanner/scan.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

Para los históricos del proyecto, ejecuta `python3 .agents/skills/trader-scanner/scan_history.py --date 2026-11-05 data/historical/{BBAI,CX,INTC,OXY,QCOM}_historical_max_20261105.csv` desde la raíz. Sustituye la sesión y los archivos por los pedidos. La salida distingue valores filtrados, patrones encontrados y símbolos sin patrón. Identifica la fecha de la observación.

Con acceso a datos, `scan.py daily --symbols INTC,QCOM,OXY --no-write --json` analiza cierres. `scan.py orb --symbols INTC,QCOM,OXY --no-write --json` analiza velas intradía. `scan.py universe` prepara el universo estadounidense. Omite `--no-write` para entregar `trader/watchlist.json` al siguiente módulo si forma parte del encargo. En el proyecto, las series `.MX` y de cripto requieren su propio calendario. Usa SMA, RSI y ATR del tablero como contexto y etiqueta el horizonte de la LSTM.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-scanner/SKILL.md)
