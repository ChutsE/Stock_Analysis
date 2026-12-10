---
name: trader-timemachine
description: Simula la trayectoria de un plan intradía y contrasta sus resultados con sesiones históricas del mismo símbolo.
license: MIT
---

# trader-timemachine

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-timemachine/timemachine.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

Ejecuta `timemachine.py run --json` con el plan de `trader/plan.json`. Para una reproducción usa las velas históricas de cinco minutos con `--offline ARCHIVO`, una semilla explícita y `--until` igual a la hora límite del plan. Informa cuántas sesiones completas alimentaron la estimación, cuántas activaron la regla, objetivo primero, stop primero y salida por tiempo. Distingue frecuencia histórica y simulada. El modelo simplifica los huecos de precio al cruzar el stop. Informa aparte los supuestos de spread, deslizamiento y comisiones para cualquier cálculo de rendimiento neto.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-timemachine/SKILL.md)
