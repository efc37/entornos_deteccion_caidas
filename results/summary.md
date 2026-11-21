# Resultados

> Generado automáticamente por `python -m src.experiments`.

## Métricas por ventana (umbral 0.5)

| protocol | modelo | sensitivity | specificity | precision | f1 | roc_auc | infer_ms_per_window |
|---|---|---|---|---|---|---|---|
| URFD (CV) | Reglas | 0.808 | 0.811 | 0.405 | 0.540 | 0.862 | 0.337 |
| URFD (CV) | Random Forest | 0.743 | 0.991 | 0.929 | 0.825 | 0.973 | 0.455 |
| URFD (CV) | SVM | 0.882 | 0.966 | 0.803 | 0.840 | 0.982 | 0.357 |
| URFD (CV) | GRU | 0.902 | 0.934 | 0.684 | 0.778 | 0.975 | 0.141 |
| URFD (CV) | GRU sin aumento | 0.857 | 0.976 | 0.850 | 0.854 | 0.967 | 0.156 |
| URFD (CV) | ST-GCN | 0.869 | 0.956 | 0.758 | 0.810 | 0.957 | 0.162 |
| Le2i (CV) | Reglas | 0.865 | 0.959 | 0.767 | 0.813 | 0.968 | 0.336 |
| Le2i (CV) | Random Forest | 0.900 | 0.979 | 0.872 | 0.886 | 0.990 | 0.362 |
| Le2i (CV) | SVM | 0.957 | 0.967 | 0.820 | 0.883 | 0.991 | 0.348 |
| Le2i (CV) | GRU | 0.932 | 0.972 | 0.839 | 0.883 | 0.989 | 0.122 |
| Le2i (CV) | GRU sin aumento | 0.953 | 0.946 | 0.733 | 0.829 | 0.986 | 0.134 |
| Le2i (CV) | ST-GCN | 0.950 | 0.970 | 0.832 | 0.887 | 0.992 | 0.155 |
| URFD → Le2i | Reglas | 0.865 | 0.959 | 0.767 | 0.813 | 0.968 | 0.350 |
| URFD → Le2i | Random Forest | 0.504 | 0.998 | 0.975 | 0.664 | 0.944 | 0.350 |
| URFD → Le2i | SVM | 0.723 | 0.979 | 0.842 | 0.778 | 0.946 | 0.367 |
| URFD → Le2i | GRU | 0.797 | 0.980 | 0.861 | 0.828 | 0.900 | 0.115 |
| URFD → Le2i | GRU sin aumento | 0.484 | 0.970 | 0.716 | 0.578 | 0.677 | 0.123 |
| URFD → Le2i | ST-GCN | 0.787 | 0.950 | 0.713 | 0.748 | 0.921 | 0.150 |
| Le2i → URFD | Reglas | 0.808 | 0.811 | 0.405 | 0.540 | 0.862 | 0.325 |
| Le2i → URFD | Random Forest | 0.833 | 0.839 | 0.450 | 0.585 | 0.905 | 0.371 |
| Le2i → URFD | SVM | 0.853 | 0.813 | 0.420 | 0.563 | 0.928 | 0.352 |
| Le2i → URFD | GRU | 0.890 | 0.850 | 0.486 | 0.628 | 0.936 | 0.128 |
| Le2i → URFD | GRU sin aumento | 0.853 | 0.755 | 0.356 | 0.502 | 0.873 | 0.118 |
| Le2i → URFD | ST-GCN | 0.857 | 0.835 | 0.453 | 0.592 | 0.934 | 0.151 |

## Métricas por evento (simulación en streaming)

| protocol | modelo | level | event_sensitivity | false_alarms | false_alarms_per_hour | latency_s |
|---|---|---|---|---|---|---|
| URFD (CV) | Reglas | raw | 1.000 | 24 | 275.054 | 0.657 |
| URFD (CV) | Reglas | persist | 1.000 | 21 | 240.672 | 0.839 |
| URFD (CV) | Reglas | confirm | 0.967 | 19 | 217.751 | 1.892 |
| URFD (CV) | Random Forest | raw | 1.000 | 11 | 126.066 | 0.625 |
| URFD (CV) | Random Forest | persist | 0.967 | 3 | 34.382 | 0.821 |
| URFD (CV) | Random Forest | confirm | 0.933 | 2 | 22.921 | 1.909 |
| URFD (CV) | SVM | raw | 1.000 | 21 | 240.672 | 0.508 |
| URFD (CV) | SVM | persist | 0.967 | 13 | 148.988 | 0.683 |
| URFD (CV) | SVM | confirm | 0.933 | 7 | 80.224 | 1.899 |
| URFD (CV) | GRU | raw | 1.000 | 20 | 229.212 | 0.505 |
| URFD (CV) | GRU | persist | 1.000 | 17 | 194.830 | 0.665 |
| URFD (CV) | GRU | confirm | 0.967 | 7 | 80.224 | 1.869 |
| URFD (CV) | GRU sin aumento | raw | 0.967 | 13 | 148.988 | 0.476 |
| URFD (CV) | GRU sin aumento | persist | 0.967 | 8 | 91.685 | 0.636 |
| URFD (CV) | GRU sin aumento | confirm | 0.933 | 2 | 22.921 | 1.843 |
| URFD (CV) | ST-GCN | raw | 1.000 | 18 | 206.291 | 0.513 |
| URFD (CV) | ST-GCN | persist | 1.000 | 14 | 160.448 | 0.673 |
| URFD (CV) | ST-GCN | confirm | 0.967 | 7 | 80.224 | 1.857 |
| Le2i (CV) | Reglas | raw | 0.729 | 42 | 137.876 | 0.443 |
| Le2i (CV) | Reglas | persist | 0.719 | 37 | 121.462 | 0.534 |
| Le2i (CV) | Reglas | confirm | 0.875 | 6 | 19.697 | 2.129 |
| Le2i (CV) | Random Forest | raw | 0.979 | 14 | 45.959 | 0.151 |
| Le2i (CV) | Random Forest | persist | 0.979 | 11 | 36.110 | 0.314 |
| Le2i (CV) | Random Forest | confirm | 0.927 | 2 | 6.566 | 2.273 |
| Le2i (CV) | SVM | raw | 0.854 | 31 | 101.765 | 0.108 |
| Le2i (CV) | SVM | persist | 0.906 | 22 | 72.221 | 0.271 |
| Le2i (CV) | SVM | confirm | 0.938 | 6 | 19.697 | 2.154 |
| Le2i (CV) | GRU | raw | 0.938 | 21 | 68.938 | 0.098 |
| Le2i (CV) | GRU | persist | 0.927 | 20 | 65.655 | 0.271 |
| Le2i (CV) | GRU | confirm | 0.927 | 4 | 13.131 | 2.194 |
| Le2i (CV) | GRU sin aumento | raw | 0.927 | 30 | 98.483 | 0.115 |
| Le2i (CV) | GRU sin aumento | persist | 0.927 | 27 | 88.634 | 0.282 |
| Le2i (CV) | GRU sin aumento | confirm | 0.938 | 6 | 19.697 | 2.255 |
| Le2i (CV) | ST-GCN | raw | 0.885 | 26 | 85.352 | 0.208 |
| Le2i (CV) | ST-GCN | persist | 0.896 | 22 | 72.221 | 0.338 |
| Le2i (CV) | ST-GCN | confirm | 0.948 | 3 | 9.848 | 2.199 |
| URFD → Le2i | Reglas | raw | 0.729 | 42 | 137.876 | 0.443 |
| URFD → Le2i | Reglas | persist | 0.719 | 37 | 121.462 | 0.534 |
| URFD → Le2i | Reglas | confirm | 0.875 | 6 | 19.697 | 2.129 |
| URFD → Le2i | Random Forest | raw | 0.917 | 5 | 16.414 | 0.301 |
| URFD → Le2i | Random Forest | persist | 0.823 | 4 | 13.131 | 0.465 |
| URFD → Le2i | Random Forest | confirm | 0.792 | 2 | 6.566 | 2.428 |
| URFD → Le2i | SVM | raw | 0.823 | 38 | 124.745 | 0.074 |
| URFD → Le2i | SVM | persist | 0.875 | 18 | 59.090 | 0.185 |
| URFD → Le2i | SVM | confirm | 0.875 | 4 | 13.131 | 2.152 |
| URFD → Le2i | GRU | raw | 0.948 | 33 | 108.331 | -0.006 |
| URFD → Le2i | GRU | persist | 0.938 | 15 | 49.241 | 0.165 |
| URFD → Le2i | GRU | confirm | 0.906 | 2 | 6.566 | 2.123 |
| URFD → Le2i | GRU sin aumento | raw | 0.615 | 36 | 118.179 | 0.122 |
| URFD → Le2i | GRU sin aumento | persist | 0.594 | 30 | 98.483 | 0.314 |
| URFD → Le2i | GRU sin aumento | confirm | 0.583 | 3 | 9.848 | 2.276 |
| URFD → Le2i | ST-GCN | raw | 0.844 | 54 | 177.269 | -0.054 |
| URFD → Le2i | ST-GCN | persist | 0.917 | 41 | 134.593 | 0.085 |
| URFD → Le2i | ST-GCN | confirm | 0.948 | 7 | 22.979 | 2.058 |
| Le2i → URFD | Reglas | raw | 1.000 | 24 | 275.054 | 0.657 |
| Le2i → URFD | Reglas | persist | 1.000 | 21 | 240.672 | 0.839 |
| Le2i → URFD | Reglas | confirm | 0.967 | 19 | 217.751 | 1.892 |
| Le2i → URFD | Random Forest | raw | 1.000 | 25 | 286.515 | 0.655 |
| Le2i → URFD | Random Forest | persist | 1.000 | 22 | 252.133 | 0.815 |
| Le2i → URFD | Random Forest | confirm | 0.967 | 15 | 171.909 | 1.902 |
| Le2i → URFD | SVM | raw | 1.000 | 28 | 320.896 | 0.612 |
| Le2i → URFD | SVM | persist | 1.000 | 23 | 263.594 | 0.780 |
| Le2i → URFD | SVM | confirm | 0.967 | 17 | 194.830 | 1.899 |
| Le2i → URFD | GRU | raw | 1.000 | 32 | 366.739 | 0.561 |
| Le2i → URFD | GRU | persist | 1.000 | 28 | 320.896 | 0.721 |
| Le2i → URFD | GRU | confirm | 0.967 | 15 | 171.909 | 1.879 |
| Le2i → URFD | GRU sin aumento | raw | 1.000 | 35 | 401.121 | 0.625 |
| Le2i → URFD | GRU sin aumento | persist | 1.000 | 35 | 401.121 | 0.785 |
| Le2i → URFD | GRU sin aumento | confirm | 0.967 | 24 | 275.054 | 1.890 |
| Le2i → URFD | ST-GCN | raw | 1.000 | 24 | 275.054 | 0.607 |
| Le2i → URFD | ST-GCN | persist | 1.000 | 24 | 275.054 | 0.767 |
| Le2i → URFD | ST-GCN | confirm | 0.967 | 20 | 229.212 | 1.888 |

## Privacidad y coste por representación

| dataset | representation | bytes_per_s | info |
|---|---|---|---|
| urfd | Vídeo RGB sin comprimir | 27,648,000 | Identidad (cara, ropa), hogar, otras personas, actividad |
| urfd | Vídeo RGB (JPEG q=90) | 1,616,901 | Igual que el anterior |
| urfd | Esqueleto 2D (17 puntos) | 6,120 | Postura, proporciones corporales y forma de andar (re-identificación posible) |
| urfd | Probabilidad + eventos | 60 | Solo hora y tipo de evento |
| urfd | Tiempo de estimación de pose (ms/frame) | – | 8.5 ms |
| le2i | Vídeo RGB sin comprimir | 5,760,000 | Identidad (cara, ropa), hogar, otras personas, actividad |
| le2i | Vídeo RGB (JPEG q=90) | 468,269 | Igual que el anterior |
| le2i | Esqueleto 2D (17 puntos) | 5,100 | Postura, proporciones corporales y forma de andar (re-identificación posible) |
| le2i | Probabilidad + eventos | 50 | Solo hora y tipo de evento |
| le2i | Tiempo de estimación de pose (ms/frame) | – | 8.1 ms |

## Registro

```
[urfd] 70 secuencias (30 caídas)
[le2i] 127 secuencias (96 caídas)

=== URFD (CV) · 5-fold agrupado · 5 particiones ===
  Reglas           F1=0.540  sens=0.808  esp=0.811  AUC=0.862  (23 s)
  Random Forest    F1=0.825  sens=0.743  esp=0.991  AUC=0.973  (28 s)
  SVM              F1=0.840  sens=0.882  esp=0.966  AUC=0.982  (25 s)
  GRU              F1=0.778  sens=0.902  esp=0.934  AUC=0.975  (29 s)
  GRU sin aumento  F1=0.854  sens=0.857  esp=0.976  AUC=0.967  (24 s)
  ST-GCN           F1=0.810  sens=0.869  esp=0.956  AUC=0.957  (30 s)

=== Le2i (CV) · leave-one-group-out · 4 particiones ===
  Reglas           F1=0.813  sens=0.865  esp=0.959  AUC=0.968  (9 s)
  Random Forest    F1=0.886  sens=0.900  esp=0.979  AUC=0.990  (21 s)
  SVM              F1=0.883  sens=0.957  esp=0.967  AUC=0.991  (19 s)
  GRU              F1=0.883  sens=0.932  esp=0.972  AUC=0.989  (23 s)
  GRU sin aumento  F1=0.829  sens=0.953  esp=0.946  AUC=0.986  (14 s)
  ST-GCN           F1=0.887  sens=0.950  esp=0.970  AUC=0.992  (49 s)

=== URFD → Le2i · entre datasets · 1 particiones ===
  Reglas           F1=0.813  sens=0.865  esp=0.959  AUC=0.968  (9 s)
  Random Forest    F1=0.664  sens=0.504  esp=0.998  AUC=0.944  (10 s)
  SVM              F1=0.778  sens=0.723  esp=0.979  AUC=0.946  (10 s)
  GRU              F1=0.828  sens=0.797  esp=0.980  AUC=0.900  (7 s)
  GRU sin aumento  F1=0.578  sens=0.484  esp=0.970  AUC=0.677  (5 s)
  ST-GCN           F1=0.748  sens=0.787  esp=0.950  AUC=0.921  (8 s)

=== Le2i → URFD · entre datasets · 1 particiones ===
  Reglas           F1=0.540  sens=0.808  esp=0.811  AUC=0.862  (2 s)
  Random Forest    F1=0.585  sens=0.833  esp=0.839  AUC=0.905  (6 s)
  SVM              F1=0.563  sens=0.853  esp=0.813  AUC=0.928  (5 s)
  GRU              F1=0.628  sens=0.890  esp=0.850  AUC=0.936  (8 s)
  GRU sin aumento  F1=0.502  sens=0.853  esp=0.755  AUC=0.873  (4 s)
  ST-GCN           F1=0.592  sens=0.857  esp=0.835  AUC=0.934  (22 s)
```