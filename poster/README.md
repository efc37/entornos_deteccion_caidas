# Póster (A2, PDF)

* `poster.pdf`: póster final (420 × 594 mm).
* `qr_referencias.svg`: código QR que abre [`REFERENCIAS.md`](../REFERENCIAS.md) en GitHub
  (`https://github.com/efc37/entornos_deteccion_caidas/blob/main/REFERENCIAS.md`).
* `poster.html`: fuente del póster (editar textos aquí).
* `fig_*.svg`: figuras, generadas con `python poster/make_figs.py results poster`.

Regenerar el PDF tras editar el HTML (requiere Node y Playwright con Chromium):

```
node poster/render.js "$(pwd)/poster/poster.html" "$(pwd)/poster/poster.pdf"
```

El HTML usa las fuentes **Poppins** y **TeX Gyre Heros Cn** (gratuitas); si no están
instaladas, el navegador usará otras y el ajuste a una página puede cambiar. El PDF ya
lleva las fuentes incrustadas.
