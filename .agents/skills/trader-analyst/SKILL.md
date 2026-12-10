---
name: trader-analyst
description: Lee datos fundamentales publicados en SEC EDGAR y compara trimestres y utilidades de empresas con cobertura.
license: MIT
---

# trader-analyst

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-analyst/facts.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

Usa `facts.py INTC --quarters 4` con el identificador SEC del usuario o `--offline DIRECTORIO` con los datos archivados. Compara ingresos, márgenes y utilidad por acción con el mismo trimestre del año anterior. Cita el informe y la fecha de presentación. Revisa la cobertura de emisores extranjeros, como CX, antes de asumir que se dispone de informes trimestrales comparables.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-analyst/SKILL.md)
