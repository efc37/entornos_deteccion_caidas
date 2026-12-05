# Póster A2 (versión 2)

Póster del Trabajo 17 (versión sintetizada, dos columnas y texto grande) siguiendo la guía del DTIC
cabecera · introducción (problema AAL) · objetivos medibles · dataset · propuesta y arquitectura ·
metodología · experimentación · resultados con matriz de confusión · integración · discusión y
limitaciones · conclusiones · referencias con QR.

Regenerar:

```bash
python poster/make_figs.py results poster        # figuras SVG desde los CSV de results/
node poster/render.js "$PWD/poster/poster.html" poster/poster.pdf   # requiere Playwright
```

* Fuentes: Lora (títulos) y TeX Gyre Heros (texto y figuras).
* `trace.json`: probabilidad de la demo (digitalizada de `results/demo/`), usada en la línea temporal.
* `qr_referencias.svg`: enlace a `REFERENCIAS.md` del repositorio.
* La versión anterior se conserva como `poster_v1.pdf`.
