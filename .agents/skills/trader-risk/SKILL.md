---
name: trader-risk
description: Revisa propuestas de operaciones y explica qué límites de riesgo, efectivo y horario aprobarían o bloquearían cada una.
license: MIT
---

# trader-risk

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-risk/check.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

Ejecuta `check.py --no-write --json` para inspeccionar las propuestas de `trader/orders.json` y su estado asociado. `--now` fija la hora en una reproducción. Distingue la aprobación de los límites de una evaluación sobre el rendimiento de la estrategia. Explica los bloqueos concretos y qué datos utilizó el cálculo.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-risk/SKILL.md)
