---
name: trader-alerts
description: Consulta el calendario de la sesión estadounidense y configura o comprueba alertas de precio, stop y objetivo.
license: MIT
---

# trader-alerts

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-alerts/alerts.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

`alerts.py clock` muestra el reloj de mercado, `alerts.py list` las alertas guardadas y `alerts.py check` evalúa las que existan. `alerts.py add --from-plan` crea alertas desde el plan cuando se soliciten. Distingue una comprobación puntual de una alerta programada y verifica la fecha de las cotizaciones.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-alerts/SKILL.md)
