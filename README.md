# Detección de caídas mediante visión por computador (Trabajo 17)

Entornos Inteligentes (AAL) · Universidad de Alicante · Práctica 3, grupo 3
Joël Expósito · Elena Fernández · Alejandro Operé

Servicio de una **casa que te cuida** que detecta posibles caídas en una habitación a
partir de la **pose (esqueleto)** extraída localmente con YOLOv8-Pose. Las distingue de
actividades cotidianas con un **modelo temporal** (GRU / ST-GCN), reduce las falsas
alarmas con **persistencia, comprobación de inactividad y confirmación verbal**, y
**no guarda ni transmite imágenes**.

```
cámara ─► YOLOv8n-Pose ─► esqueleto (17 pts) ─► ventana 1,3 s ─► GRU / ST-GCN ─► p(caída)
              └─ la imagen se descarta                                              │
     persistencia ─► ¿sigue en el suelo 2 s? ─► "¿Se encuentra bien?" ─► aviso a contacto
```

La justificación completa (estado del arte, decisiones, datos, protocolo, integración y
referencias) está en [`docs/metodologia.md`](docs/metodologia.md).

## Estructura

```
├── scripts/
│   ├── download_urfd.py        descarga URFD desde la web oficial
│   └── run_all.ps1 / .sh       pipeline completo de principio a fin
├── src/
│   ├── config.py               parámetros (rutas, ventanas, umbrales, modelos)
│   ├── datasets.py             indexado de URFD/Le2i y etiquetas por frame
│   ├── extract_skeletons.py    YOLOv8-Pose -> .npz (solo coordenadas)
│   ├── preprocessing.py        limpieza, remuestreo a 25 fps, ventanas, normalización
│   ├── baseline_features.py    25 features geométricas/cinemáticas + reglas
│   ├── train_baseline.py       método base: reglas, Random Forest, SVM
│   ├── models_deep.py          GRU, ST-GCN y aumento de datos
│   ├── train_deep_model.py     entrenamiento de los modelos profundos
│   ├── postprocess.py          persistencia + confirmación de inactividad
│   ├── evaluation.py           métricas por ventana y por evento
│   ├── experiments.py          experimentos E1-E6, tablas y figuras
│   ├── synthetic.py            datos sintéticos (solo para probar el código)
│   └── service/
│       ├── fall_service.py     máquina de estados del servicio
│       └── demo_service.py     demo sobre secuencias o con webcam
├── tests/test_pipeline.py      pruebas automáticas
├── docs/metodologia.md         justificación, resultados y conclusiones
├── data/README.md              origen de los datos y licencias
├── results/                    tablas (csv, summary.md) y figuras generadas
├── poster/                     póster A2 (PDF + fuente HTML + figuras)
└── REFERENCIAS.md              bibliografía y fuentes de datos (enlazado por el QR del póster)
```

## Instalación (Windows, GPU NVIDIA)

Con Anaconda/Miniconda (como se ejecutó el proyecto):

```powershell
cd entornos_deteccion_caidas
conda create -n caidas python=3.11 -y
conda activate caidas
# 1) PyTorch con CUDA PRIMERO. GPU RTX 50xx (Blackwell): cu128 o superior;
#    GPU anteriores: cu121/cu124 (ver https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2) Resto de dependencias
pip install -r requirements.txt
# 3) Comprobación
python -c "import torch; print(torch.cuda.is_available())"   # debe imprimir True
python -m pytest -q                                          # pruebas con datos sintéticos
```

También vale un `venv` normal (`python -m venv .venv` y `.venv\Scripts\activate`).

## Datos

Los datasets **no se incluyen** en el repositorio (licencias). Detalles en
[`data/README.md`](data/README.md).

1. **URFD** (CC BY-NC-SA 4.0), descarga automática (~2-3 GB):
   ```powershell
   python scripts/download_urfd.py            # o:  --format mp4   (más ligero)
   ```
2. **Le2i**: la web oficial (https://imvia.ube.fr/?p=346) no tiene ahora enlace activo.
   Se usó la copia de Kaggle `tuyenldvn/falldataset-imvia`, copiada en `data/raw/le2i/`
   (comando en [`data/README.md`](data/README.md)). El código localiza solo los vídeos y
   sus `Annotation_files`.
3. Comprobación: `python -m src.datasets --check`

## Ejecución

Todo de una vez, en la misma ventana donde está activado el entorno (`conda activate caidas`):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\run_all.ps1
```

No uséis `powershell -File ...`: abre otra sesión y conda vuelve a activar `base`.

O paso a paso:

```powershell
# 1. Esqueletos (GPU 0). Solo se guardan coordenadas en data/skeletons/
python -m src.extract_skeletons --dataset urfd le2i --device 0

# 2. Experimentos E1-E6 -> results/summary.md, results/*.csv, results/figures/*.png
python -m src.experiments
#    variantes: --models rules rf gru   |   --quick (pocas épocas)   |   --no-occlusion

# 3. Modelos finales para el servicio
python -m src.train_baseline   --train urfd le2i --model rf
python -m src.train_deep_model --train urfd le2i --arch gru

# 4. Demostración del servicio (respuesta simulada: ok | ayuda | ninguna | todas)
python -m src.service.demo_service --model results/models/gru_urfd+le2i.pt `
       --seq data/skeletons/urfd/fall-01.npz data/skeletons/urfd/adl-01.npz --respuesta todas
#    en directo con la webcam (los fotogramas se descartan):
python -m src.service.demo_service --model results/models/gru_urfd+le2i.pt --webcam 0
```

Sin datos reales se puede probar todo el flujo con esqueletos sintéticos (los
resultados **no tienen valor científico** y no deben usarse en el póster):

```powershell
python -m src.experiments --synthetic        # -> results_synthetic/
python -m src.service.demo_service --synthetic
```

Tiempo orientativo con GPU: extracción ~10-20 min, experimentos ~15-30 min (la SVM en
Le2i es la parte más lenta en CPU).

## Experimentos

| Id | Pregunta | Protocolo |
|---|---|---|
| E1 | ¿Distingue caídas de ADL? | URFD, 5 particiones agrupadas por secuencia |
| E2 | ¿Funciona en una habitación nueva? | Le2i, una escena fuera cada vez |
| E3 | ¿Generaliza a otra cámara y dataset? | URFD → Le2i y Le2i → URFD, sin reajuste |
| E4 | ¿Cuántas falsas alarmas genera? | Streaming: umbral / + persistencia / + inactividad |
| E5 | ¿Cómo afectan el campo de visión y las oclusiones? | F1 por escena y con articulaciones ocultas |
| E6 | ¿Qué conserva y cuánto cuesta cada representación? | bytes/s, ms/frame, información personal |

Comparación: **método base** (reglas, Random Forest, SVM sobre features) frente a la
**propuesta** (GRU y ST-GCN sobre la secuencia; GRU con y sin aumento de datos).

## Resultados

Ejecución con URFD (70 secuencias) y Le2i (127 secuencias anotadas, 4 escenas) en una
RTX 5070 Laptop. Tablas completas en [`results/summary.md`](results/summary.md) y figuras
en [`results/figures/`](results/figures/).

**F1 por ventana** (umbral 0,5; en CV, predicciones de todas las particiones de prueba)

| Modelo | URFD (CV) | Le2i (por escena) | URFD → Le2i | Le2i → URFD |
|---|---|---|---|---|
| Reglas (sin entrenamiento) | 0,54 | 0,81 | 0,81 | 0,54 |
| Random Forest | 0,83 | 0,89 | 0,66 | 0,59 |
| SVM | 0,84 | 0,88 | 0,78 | 0,56 |
| **GRU (con aumento)** | 0,78 | 0,88 | **0,83** | **0,63** |
| GRU sin aumento | 0,85 | 0,83 | 0,58 | 0,50 |
| ST-GCN | 0,81 | 0,89 | 0,75 | 0,59 |

**Por evento, URFD → Le2i, GRU** (96 caídas)

| Decisión | Caídas detectadas | Falsas alarmas/h* | Latencia |
|---|---|---|---|
| Solo umbral | 95 % | 108 | 0,0 s |
| + persistencia (3 ventanas) | 94 % | 49 | 0,2 s |
| + confirmación de inactividad (2 s) | 91 % | 6,6 | 2,1 s |

\* Extrapoladas a partir de ~18 min de actividad normal: útiles para comparar, no como cifra absoluta.

Hallazgos principales:
* Dentro de un mismo dataset los modelos entrenados rinden parecido (F1 0,78-0,89); la
  variación entre escenas (±0,15) es mayor que la diferencia entre modelos. Home_02 es la
  escena más difícil (F1 ≈ 0,5 en todos).
* **Entre datasets** el rendimiento cae; la GRU con aumento de datos es la que mejor
  generaliza (+25 puntos de F1 frente a la misma GRU sin aumento en URFD → Le2i).
* La **confirmación de inactividad** reduce las falsas alarmas unas 15 veces con una pérdida
  pequeña de sensibilidad. No basta cuando la actividad cotidiana termina tumbado
  (Le2i → URFD: ~170 falsas alarmas/h).
* Con las piernas ocultas en el 80 % de la ventana, GRU y ST-GCN mantienen F1 ≈ 0,77-0,80,
  mientras que Random Forest y SVM caen a 0,07 y 0,00.
* El esqueleto ocupa ~6 KB/s frente a ~1,6 MB/s del vídeo JPEG (≈260× menos); la pose
  tarda ~8,5 ms/frame (≈118 fps).
* YOLOv8-Pose pierde a la persona con frecuencia cuando está tumbada en el suelo; por eso
  el servicio pregunta igualmente si la persona desaparece tras una posible caída.

Demo del servicio (`results/demo/`, GRU entrenada solo con URFD sobre un vídeo de Le2i no
visto): caída en `Home_01/video_1` (etiqueta 5,7-6,5 s) → posible caída a los 5,9 s →
pregunta a los 7,9 s → cancelada / alerta según la respuesta; ningún evento en la ADL
`Coffee_room_02/video_66`.

**Conclusión: qué modelo usar**

| Situación | Recomendación |
|---|---|
| Casa o cámara nueva (caso real) | **GRU + aumento de datos + confirmación de inactividad**: mejor generalización (0,83 / 0,63), robusta a oclusiones (0,77), 6,6 falsas alarmas/h |
| Muebles que tapan a la persona | GRU o ST-GCN (≈ 0,8 con las piernas ocultas); la ST-GCN generaliza algo peor y deja más falsas alarmas |
| Misma casa y cámara que el entrenamiento | Random Forest o SVM: igual rendimiento (0,83-0,89), más ligeros, pero frágiles fuera de dominio |
| Sin datos para entrenar | Reglas, solo como referencia (0,54-0,81) |

Para reducir falsas alarmas, la decisión temporal (persistencia + confirmación) importa más
que el modelo elegido.

## Privacidad

* La imagen solo existe en memoria durante la inferencia de pose; en disco hay
  coordenadas (experimentos) o eventos (servicio).
* Ni los datos originales ni los esqueletos derivados se versionan.
* Quitar la imagen **no equivale a anonimizar**: el esqueleto conserva postura,
  proporciones y forma de andar. Ver la discusión en `docs/metodologia.md`.

## Referencias

Bibliografía principal, fuentes de los datos y licencias en [`REFERENCIAS.md`](REFERENCIAS.md)
(es la página a la que lleva el código QR del póster). El póster está en [`poster/`](poster/).

## Licencia y citas

Código bajo la licencia del repositorio (`LICENSE`). Los datos pertenecen a sus
autores: URFD (Kwolek y Kepski, 2014; CC BY-NC-SA 4.0) y Le2i (Charfi et al., 2013).
YOLOv8-Pose es de Ultralytics (AGPL-3.0).
