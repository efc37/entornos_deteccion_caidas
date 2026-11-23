# Referencias y fuentes de los datos

Proyecto: **Detección de caídas mediante visión por computador para una casa que te cuida**
(Entornos Inteligentes · Práctica 3 · Grupo 3 · Trabajo 17 · Universidad de Alicante).

Esta es la página a la que lleva el código QR del póster. Recoge las fuentes de los datos,
la bibliografía principal y el software utilizado.

---

## 1. Fuentes de los datos

Los datasets **no se redistribuyen** en este repositorio; cada uno se descarga de su fuente
(ver [`data/README.md`](data/README.md)).

### UR Fall Detection Dataset (URFD)
* **Fuente:** Universidad de Rzeszów (Polonia) · https://fenix.ur.edu.pl/mkepski/ds/uf.html
* **Licencia:** CC BY-NC-SA 4.0 (uso no comercial, citando a los autores).
* **Uso en el proyecto:** 30 caídas y 40 actividades cotidianas de la cámara frontal (`cam0`, RGB
  640×480, 30 fps) y las etiquetas por frame `urfall-cam0-falls.csv`. Descarga automática con
  `python scripts/download_urfd.py`.
* **Cita:** B. Kwolek y M. Kepski, «Human fall detection on embedded platform using depth maps and
  wireless accelerometer», *Computer Methods and Programs in Biomedicine*, vol. 117, n.º 3,
  pp. 489–501, 2014.

### Le2i Fall Detection Dataset
* **Fuente original:** laboratorio Le2i / ImViA, Université de Bourgogne (Francia) ·
  https://imvia.ube.fr/?p=346 (en noviembre de 2026 la web indica que el enlace de descarga está
  pendiente de renovarse).
* **Copia utilizada:** espejo público en Kaggle, «falldataset-imvia» ·
  https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia
* **Licencia:** la web oficial no especifica licencia; se usa solo con fines académicos y citando
  el trabajo original.
* **Uso en el proyecto:** 127 vídeos anotados (96 caídas, 31 actividades cotidianas) de 4
  escenarios: Coffee room 1-2 y Home 1-2 (RGB 320×240, 25 fps). Office y Lecture room se
  excluyen porque la copia no trae sus anotaciones.
* **Cita:** I. Charfi, J. Mitéran, J. Dubois, M. Atri y R. Tourki, «Optimized spatio-temporal
  descriptors for real-time fall detection: comparison of support vector machine and
  Adaboost-based classification», *Journal of Electronic Imaging*, vol. 22, n.º 4, 041106, 2013.
  https://doi.org/10.1117/1.JEI.22.4.041106

---

## 2. Contexto del problema (AAL)

* Organización Mundial de la Salud (OMS), «Falls», hoja informativa (consultada el 21/11/2026).
  https://www.who.int/news-room/fact-sheets/detail/falls
  → Cifra del póster: ≈842 000 muertes por caídas en 2023, el 71 % en mayores de 60 años; segunda
  causa de muerte por lesión no intencionada.

---

## 3. Estado del arte: revisiones

1. F. X. Gaya-Morey, C. Manresa-Yee y J. M. Buades-Rubio, «Deep learning for computer vision based
   activity recognition and fall detection of the elderly: a systematic review», *Applied
   Intelligence*, vol. 54, pp. 8982–9007, 2024. https://doi.org/10.1007/s10489-024-05645-1
   (versión abierta: https://arxiv.org/abs/2401.11790)
2. J. Gutiérrez, V. Rodríguez y S. Martin, «Comprehensive Review of Vision-Based Fall Detection
   Systems», *Sensors*, vol. 21, n.º 3, 947, 2021. https://doi.org/10.3390/s21030947
3. A. Benkaci, L. Sliman y H. N. Dellys, «Vision-based Human Fall Detection Systems: A Review»,
   *Procedia Computer Science*, vol. 241, pp. 203–211, 2024.
   https://doi.org/10.1016/j.procs.2024.08.028
4. E. Alam, A. Sufian, P. Dutta y M. Leo, «Vision-based human fall detection systems using deep
   learning: A review», *Computers in Biology and Medicine*, vol. 146, 105626, 2022.
   https://doi.org/10.1016/j.compbiomed.2022.105626

## 4. Trabajos de detección de caídas basados en pose

5. A. Raza, M. H. Yousaf, W. Ahmad, S. A. Velastin y S. Viriri, «Human fall detection using pose
   estimation: From traditional machine learning to vision transformers», *Engineering
   Applications of Artificial Intelligence*, vol. 143, 2025.
   https://doi.org/10.1016/j.engappai.2024.109809
6. A. BenAbdennour, M. Sameh, B. A. Khawaja, A. K. Vallappil, A. M. Alenezi, Q. H. Abbasi y
   S. Qazi, «Real-time human fall detection from video using YOLOv11 with pose estimation: a
   paradigm shift toward efficient transformer-based architectures», *IEEE Access*, vol. 14,
   pp. 45658–45675, 2026. https://doi.org/10.1109/ACCESS.2026.3674843
7. E. Alam, A. Sufian, P. Dutta y M. Leo, «A Pose Landmark-Based Lightweight Human Fall-Detection
   Framework Using Spatiotemporal Features», *Information*, vol. 17, n.º 10, 976, 2026.
   https://doi.org/10.3390/info17100976
8. H. Ramirez, S. A. Velastin, I. Meza, E. Fabregas, D. Makris y G. Farias, «Fall Detection and
   Activity Recognition Using Human Skeleton Features», *IEEE Access*, vol. 9, pp. 33532–33542,
   2021. https://doi.org/10.1109/ACCESS.2021.3061626
9. O. Keskes y R. Noumeir, «Vision-Based Fall Detection Using ST-GCN», *IEEE Access*, vol. 9, 2021.
10. «Real-Time Fall Detection for the Elderly in Home Settings Using a Vision-Based YOLOv8-Pose
    Model», *Journal of Al-Qadisiyah for Computer Science and Mathematics*.
    https://jqcsm.qu.edu.iq/index.php/journalcm/article/view/2425
    *(autores, volumen y año por completar desde la página del artículo)*
11. Artículo de *Engineering Applications of Artificial Intelligence* consultado durante la
    investigación: https://www.sciencedirect.com/science/article/pii/S0952197625035389
    *(título y autores por completar desde la página del artículo)*

## 5. Modelos y métodos utilizados

12. S. Yan, Y. Xiong y D. Lin, «Spatial Temporal Graph Convolutional Networks for Skeleton-Based
    Action Recognition», *AAAI Conference on Artificial Intelligence*, 2018.
    https://arxiv.org/abs/1801.07455 → base de nuestra ST-GCN.
13. K. Cho et al., «Learning Phrase Representations using RNN Encoder-Decoder for Statistical
    Machine Translation», *EMNLP*, 2014. https://arxiv.org/abs/1406.1078 → unidad GRU.

## 6. Software

* G. Jocher, A. Chaurasia y J. Qiu, *Ultralytics YOLOv8* (modelo `yolov8n-pose.pt`), 2023.
  https://github.com/ultralytics/ultralytics · licencia AGPL-3.0.
* PyTorch · https://pytorch.org
* F. Pedregosa et al., «Scikit-learn: Machine Learning in Python», *Journal of Machine Learning
  Research*, vol. 12, pp. 2825–2830, 2011. https://scikit-learn.org
* OpenCV · https://opencv.org · FFmpeg (vía imageio-ffmpeg) · https://ffmpeg.org

---

### Dónde se usa cada referencia

| En el póster | Referencias |
|---|---|
| Problema AAL (cifras de caídas) | OMS (§2) |
| Estado del arte y huecos (generalización, privacidad, falsas alarmas) | 1–4 |
| Elección de pose + modelo temporal | 5–10, 12, 13 |
| Datos, permisos y limitaciones | URFD y Le2i (§1) |
| Estimación de pose, modelos y métricas | §6 |
