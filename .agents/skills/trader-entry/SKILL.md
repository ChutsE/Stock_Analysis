---
name: trader-entry
description: Comprueba con velas intradía cerradas si un símbolo cruzó el rango de apertura de EE. UU. o un nivel definido.
license: MIT
---

# trader-entry

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-entry/entry.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

Ejecuta `entry.py check INTC --setup orb --json`. Para reproducir la sesión usa `--offline ARCHIVO --now 'AAAA-MM-DD HH:MM'` en hora de Nueva York. Usa `--write` para pasar el resultado a `trader/entry.json` cuando se requiera. Informa si se activó la condición, qué vela la confirmó y a qué hora quedó disponible. Un CSV diario sólo permite estudiar patrones de cierre.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-entry/SKILL.md)
