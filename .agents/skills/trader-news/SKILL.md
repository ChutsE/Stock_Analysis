---
name: trader-news
description: Busca noticias y reportes regulatorios de los símbolos seleccionados y fecha los posibles catalizadores de una sesión.
license: MIT
---

# trader-news

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-news/news.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

Usa `news.py --tickers INTC QCOM --hours 24 --dry-run` para una consulta puntual. Sin símbolos explícitos, lee la lista de seguimiento y el plan del proyecto. Para la SEC usa el identificador de contacto configurado por el usuario. `--no-sec` permite consultar sólo titulares. Al reproducir una sesión, acepta únicamente noticias publicadas antes de la hora de evaluación y conserva el enlace y la hora de la fuente.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-news/SKILL.md)
