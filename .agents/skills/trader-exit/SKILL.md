---
name: trader-exit
description: Construye un plan de salida intradía a partir de una entrada, un nivel de invalidación y un objetivo.
license: MIT
---

# trader-exit

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-exit/exit.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

`exit.py plan --stop or-mid --target 1R --json` lee `trader/entry.json`. Si el usuario pide guardar el plan para simulación, añade `--write`. Informa entrada, stop, objetivo, riesgo por acción y hora de salida. Un R equivale a la distancia inicial entre la entrada y el stop por acción. Presenta el precio del stop como un supuesto de ejecución.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-exit/SKILL.md)
