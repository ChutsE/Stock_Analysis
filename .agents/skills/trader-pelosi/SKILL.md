---
name: trader-pelosi
description: Consulta declaraciones públicas de operaciones de miembros de la Cámara de Representantes de EE. UU.
license: MIT
---

# trader-pelosi

Ejecuta desde la raíz de `Stock_Analysis`. El script se encuentra en `.agents/skills/trader-pelosi/ptr.py` y se invoca con `python3`. Las rutas relativas de datos parten de la raíz del proyecto.

`ptr.py index --member pelosi` consulta el índice. Para interpretar un documento archivado, usa `ptr.py parse ARCHIVO --help` y elige formato y fecha según el archivo. Distingue fecha de operación y de publicación. Reporta rangos de importe y fuente. La conversión de un PDF local requiere `pdftotext` para extraer el texto.

Para consultar las opciones completas usa `--help`. [Guía del autor](https://github.com/Jakeschincariol/day-trader-skill/blob/main/trader-pelosi/SKILL.md)
