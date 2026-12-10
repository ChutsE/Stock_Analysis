---
name: trader-broker
description: Inspecciona tickets de operaciones simuladas y su revisión de riesgo en Stock_Analysis.
license: MIT
---

# trader-broker

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-broker/ticket.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

Para revisar una propuesta local utiliza `ticket.py show`. Muestra el modo de cuenta, la vigencia de la revisión y los términos del ticket. El script administra el registro local. Para una consulta de análisis, termina con la revisión. Una operación externa requeriría una solicitud explícita, conexión configurada, revisión de riesgo vigente y aprobación del usuario sobre el ticket exacto. Registra estados o ejecuciones únicamente si se produjeron.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-broker/SKILL.md)
