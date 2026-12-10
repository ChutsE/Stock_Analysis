---
name: trader-budget
description: Calcula el tamaño de una posición simulada a partir de un plan, el efectivo y los límites de pérdida indicados.
license: MIT
---

# trader-budget

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-budget/size.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

`size.py --json` lee `trader/plan.json` y los límites del proyecto. `config.example.json` contiene cantidades ilustrativas en USD. Identifica como supuestos las que se utilicen en un ejemplo y usa el presupuesto que dé el usuario para su escenario. Informa acciones, importe, pérdida al stop y restricción que limita el tamaño. `--write` genera la propuesta en `trader/orders.json` si se necesita para la revisión de riesgo.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-budget/SKILL.md)
