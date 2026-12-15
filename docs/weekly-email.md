# Informe de inversiones de los lunes, miércoles y viernes

Los lunes, miércoles y viernes a las **09:00, hora de Ciudad de México**, el servicio empieza a preparar un correo para el mismo buzón personal que autentica el envío. Al terminar el análisis, el servicio intenta enviar el resumen y el HTML adjunto. Si el equipo estaba apagado, el temporizador persistente puede recuperar la ejecución al volver a activarse.

## Antes de empezar

Ejecuta los comandos desde la raíz del repositorio, con la cuenta de Linux que ejecutará los servicios. El informe necesita Python 3.10 o posterior, un dashboard publicado durante el periodo y acceso a internet para entregar el correo. Para la revisión del modelo, instala Codex CLI en el PATH de la unidad y autentícalo con esa misma cuenta. El servicio envía por SMTP directamente desde el equipo y funciona independientemente del conector de Gmail de ChatGPT.

Comprueba que el actualizador diario ejecuta el `update_dashboard.py` de esta copia del proyecto. En otra instalación, revisa `WorkingDirectory` y `ExecStart` en las unidades instaladas. `python3 dashboard_history.py` archiva el HTML actual con su fecha original.

## Contenido del mensaje

El asunto usa la fecha de corte en Ciudad de México, por ejemplo `Stock Analysis | 2026-12-16`. El mensaje resume la cobertura, los cambios de señal y los activos en compra, venta o sin datos disponibles. Conserva la revisión de Codex cuando está disponible.

El enlace al **Stock Analysis Dashboard** abre la última publicación desde la red local en `http://<nombre-del-equipo>.local:8000/`. El adjunto `stock_dashboard.html` es una copia del archivo publicado al enviar el mensaje. Descárgalo y ábrelo en un navegador para ver las gráficas interactivas sin conexión. Si el envío se retrasó o se eligió un corte anterior con `--end`, el tablero puede ser más reciente que el resumen. Consulta la fecha de generación en su encabezado. Si falta el archivo y hay historial suficiente, el correo indica que el adjunto no está disponible.

La vista previa y el envío ordinario guardan el informe semanal detallado con la tabla de señales y los patrones del escáner en `data/weekly/reports/`.

El flujo parte del HTML que ve el usuario. Cada actualización diaria archiva sus precios, señales, motivos y horizonte de pronóstico en `data/weekly/history/`. El informe conserva la última publicación de cada día de Ciudad de México e incluye todos los activos que aparecieron o fallaron durante el periodo. Una fecha sin captura se indica en el correo. Las barras de precio anteriores sí pueden estar disponibles en una gráfica posterior.

La variación compara el último precio observado durante la semana con la barra más reciente de los siete días previos al inicio. El informe muestra las fechas de las barras, incluidas las de fin de semana en cripto. La señal recoge el resultado de `monitor_stocks.py`. COMPRA y VENTA exigen al menos tres de cuatro condiciones y se presentan en el correo como BUY y SELL. ESPERA aparece como WAIT. El precio más reciente puede provenir de una sesión en curso. Un ticker sin tarjeta en la fecha final o con datos anteriores al periodo figura como UNAVAILABLE y conserva su historial.

## Ver un borrador

Desde la raíz de `Stock_Analysis`, ejecuta una de estas variantes. La vista previa imprime el informe completo y guarda el HTML. Puedes usarla sin credenciales de Gmail.

```bash
python3 weekly_report.py
python3 weekly_report.py --end 2026-12-11
python3 weekly_report.py --end 2026-12-11 --codex
```

Por defecto la vista previa termina hoy. Cada informe cubre siete días naturales. Para consultar una semana pasada, indica su fecha de corte con `--end`. Puedes importar una copia anterior del HTML con `python3 dashboard_history.py ruta/al/dashboard.html`. Se conserva la fecha de generación escrita en el HTML.

## Probar el envío hoy

Desde la raíz de `Stock_Analysis`, este comando **envía un correo real** a la cuenta configurada.

```bash
python3 -B weekly_report.py --codex --test-send
```

La prueba usa los siete días hasta hoy en Ciudad de México. El asunto comienza con `[PRUEBA]` y el informe semanal detallado queda en `data/weekly/test/`. Para elegir la fecha de corte, añade `--end AAAA-MM-DD`. Si quieres comprobar solo el análisis local y la entrega, omite `--codex`.

**Prueba realizada el 12 de diciembre de 2026.** El envío manual desde la Raspberry Pi dejó un comprobante de prueba con estado `accepted`. Gmail aceptó el mensaje. Para verificar una ejecución automática, consulta el comprobante ordinario de su fecha de corte y el registro de systemd.

## Cómo dispara systemd a Codex

```text
stock-weekly-email.timer
  → stock-weekly-email.service
    → weekly_report.py --codex --send
      → historial del tablero y señales por activo
      → trader-scanner sobre cierres de EE. UU.
      → account/rateLimits/read para seleccionar modelo y esfuerzo
      → codex exec con Stock Analysis Operator, trader-dashboard y trader-scanner
      → weekly_html.py + weekly_template.html → informe semanal local
      → data/dashboard/stock_dashboard.html → tablero adjunto
      → email_sender.py → Gmail
```

El informe ejecuta `find_setups` del escáner local en cada vista previa y envío. Combina precios archivados conocidos al publicar cada tablero, omite la sesión estadounidense en curso y exige los 30 cierres que requiere el escáner. La sección indica qué patrones encontró y qué símbolos tienen historial insuficiente. El análisis de patrones usa precios. El filtro de liquidez del escáner completo requiere volumen, un campo ausente del tablero. Los activos mexicanos y cripto conservan las señales y los precios de sus propias tarjetas.

Con `--codex`, el servicio ejecuta la revisión desde la raíz del repositorio. El prompt incluye las referencias de Stock Analysis Operator y de las skills `$trader-dashboard` y `$trader-scanner`, junto con los resultados calculados. El revisor contrasta patrones y cambios de señal. Si la inferencia falla o supera diez minutos, el correo indica que faltó la revisión y conserva los resultados locales. [Ejecución no interactiva](https://developers.openai.com/codex/noninteractive/) · [Skills de Codex](https://developers.openai.com/codex/skills/)

## Selección del modelo según el saldo

Antes de cada revisión, `codex_review.py` consulta `account/rateLimits/read` mediante el app-server de la misma instalación de Codex. La configuración predeterminada usa el menor porcentaje restante entre las ventanas disponibles de la cuota general de Codex. [Protocolo del app-server](https://developers.openai.com/codex/app-server/)

| Porcentaje restante | Modelo | Esfuerzo |
| --- | --- | --- |
| Más del 50 % | `gpt-6.2-astra` | `xhigh` |
| 50 % o menos | `gpt-6-luna` | `high` |
| Saldo desconocido | `gpt-6-luna` | `high` |

Para usar créditos comprados, define `STOCK_REPORT_CREDIT_BUDGET` con el total de referencia. Por ejemplo, con un presupuesto de 200 créditos, un saldo de 101 selecciona Astra y un saldo de 100 selecciona Luna. Esta modalidad usa el campo de saldo de créditos que devuelva la cuenta. Si falta, se indica que el saldo está indisponible. Para aplicar la variable al servicio, usa `systemctl --user edit stock-weekly-email.service` y añade `Environment=STOCK_REPORT_CREDIT_BUDGET=200` en `[Service]`, sustituyendo 200 por tu total.

```bash
python3 codex_review.py                             # consultar la selección sin ejecutar el modelo
python3 weekly_report.py --end 2026-12-11 --codex   # revisar un borrador, sin enviarlo
```

El informe identifica el perfil seleccionado. El registro del servicio muestra los contadores de tokens que devuelve Codex al completar la revisión. Comprueba la sesión del servicio con `codex login status`.

## Configurar Gmail

En la cuenta personal, activa la verificación en dos pasos y crea una contraseña de aplicación si tu cuenta admite esta opción. Ejecuta la configuración en una terminal local. El programa solicita la dirección y oculta la contraseña mientras la escribes. Guarda ambas en `~/.config/stock-analysis/gmail.json` con permisos `0600`. El remitente y el destinatario son el mismo buzón. El remitente intenta TLS en el puerto 465 de `smtp.gmail.com`. Si falla la conexión antes de transmitir el mensaje, puede usar STARTTLS en el puerto 587. Un rechazo de autenticación detiene el intento. [Contraseñas de aplicación de Google](https://support.google.com/accounts/answer/185833) · [SMTP de Gmail](https://developers.google.com/workspace/gmail/imap/imap-smtp)

```bash
python3 email_sender.py --setup
```

En la Raspberry Pi, `Japon_2027` y Stock Analysis comparten remitente y credenciales. Si la cuenta ya funciona, pasa directamente al horario. Ejecutar `--setup` sustituye la configuración para ambos proyectos. Introduce la clave en el campo oculto de la terminal. Para revisar los permisos basta con `stat -c '%a %n' ~/.config/stock-analysis/gmail.json`.

## Instalar o actualizar el horario

```bash
install -Dm644 systemd/stock-weekly-email.service ~/.config/systemd/user/stock-weekly-email.service
install -Dm644 systemd/stock-weekly-email.timer ~/.config/systemd/user/stock-weekly-email.timer
systemctl --user daemon-reload
systemctl --user enable stock-weekly-email.timer
systemctl --user restart stock-weekly-email.timer
systemctl --user list-timers stock-weekly-email.timer
```

La unidad usa `~/Trabajo/Stock_Analysis`. El tablero diario comienza a actualizarse a las 08:00. El correo toma las capturas disponibles para su periodo y muestra la hora de la última publicación. Las 09:00 indican el inicio del análisis.

| Corte en Ciudad de México | Periodo incluido | Corte que usa `--send` justo antes de las 09:00 de ese día |
| --- | --- | --- |
| Lunes a las 09:00 | Del martes anterior al lunes | Viernes anterior |
| Miércoles a las 09:00 | Del jueves anterior al miércoles | Lunes anterior |
| Viernes a las 09:00 | Del sábado anterior al viernes | Miércoles anterior |

Al reiniciar, `Persistent=true` permite recuperar el último corte vencido. Comprueba con `loginctl show-user "$USER" -p Linger` si el gestor de usuario puede arrancar sin iniciar sesión. Se necesita conexión a internet para entregar el mensaje.

- **Enviar el último corte ahora** con `systemctl --user start stock-weekly-email.service`. Esto ejecuta `weekly_report.py --codex --send` y usa el comprobante ordinario.
- **Pausar el horario** con `systemctl --user disable --now stock-weekly-email.timer`.
- **Reactivarlo** con `systemctl --user enable --now stock-weekly-email.timer`.

También puedes usar solamente el remitente. Este comando **envía** el contenido de un archivo de texto al buzón configurado.

```bash
python3 email_sender.py --subject "Informe personal" < informe.txt
```

## Confirmar la entrega y evitar duplicados

En `data/weekly/delivery/`, las pruebas usan `test-AAAA-MM-DD-*.status` y los envíos ordinarios usan `AAAA-MM-DD-*.status`. La fecha corresponde al final del periodo. El sufijo identifica el envío para ese buzón. El remitente independiente con `--subject` envía cada vez que se ejecuta.

```bash
grep -H . data/weekly/delivery/*.status
journalctl --user -u stock-weekly-email.service -n 30 --no-pager
```

| Resultado | Cómo interpretarlo |
| --- | --- |
| `accepted` | Gmail aceptó el mensaje. Busca `in:anywhere subject:"Stock Analysis"` en Gmail. Repetir la misma modalidad, fecha y cuenta evita un segundo envío. |
| `pending` o `Delivery unconfirmed` | El envío quedó reservado. Comprueba en Gmail con `in:anywhere rfc822msgid:IDENTIFICADOR` usando el identificador del aviso sin los signos angulares. Si aparece, marca ese comprobante como `accepted`. Solo si confirmas que falló, retira el comprobante correspondiente y repite el envío. |
| Falta el comprobante | Revisa la salida de la terminal para una prueba manual o el diario de systemd para el servicio. El HTML puede haberse generado antes del fallo. |
| `gaierror` o `Temporary failure in name resolution` | Ejecuta `getent hosts smtp.gmail.com` en la Raspberry Pi. Si falla, revisa la red y el DNS del equipo desde el que se ejecuta el envío. El fallo ocurre antes de validar la clave. |
| SMTP `534` o `535` | Comprueba la cuenta, la verificación en dos pasos y la contraseña de aplicación. Actualiza la clave compartida si corresponde. |
| `Codex overview unavailable` | Revisa `codex login status` y el registro del servicio. El informe local puede haberse entregado con el escáner y las señales del tablero. |

## Verificar una instalación existente

| Qué comprobar | Comando | Qué indica |
| --- | --- | --- |
| Permisos de la configuración | `stat -c '%a %n' ~/.config/stock-analysis/gmail.json` | Debe mostrar 600. |
| Horario habilitado | `systemctl --user is-enabled stock-weekly-email.timer` | `enabled` indica que se activa con el gestor de servicios del usuario. |
| Próxima ejecución | `systemctl --user list-timers --all stock-weekly-email.timer` | La columna NEXT muestra la hora prevista en la zona que usa la terminal. |
| Resultado del último intento | `journalctl --user -u stock-weekly-email.service -n 30 --no-pager` | El mensaje de aceptación confirma que Gmail recibió el envío. |
| Pruebas locales | `python3 -m unittest discover -s tests` | Verifica calendario, selección de modelo, borrador y reintentos mediante SMTP simulado. |

Si el informe indica que faltan observaciones, revisa las fechas en `data/weekly/history/` y los registros de `stock-dashboard-update.service`. Si cambias el horario, ajusta también el corte de `last_scheduled_date` en `weekly_report.py`, ejecuta las pruebas, reinstala el temporizador, ejecuta `systemctl --user daemon-reload` y reinicia la unidad con `systemctl --user restart stock-weekly-email.timer`.
