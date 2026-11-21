# Ejecuta el pipeline completo en Windows (PowerShell), desde la raiz del repositorio
# y CON EL ENTORNO ACTIVADO (conda activate caidas):
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#   .\scripts\run_all.ps1
# (No usar "powershell -File ...": abre otra sesion y conda vuelve a activar "base".)

function Run {
    # Ejecuta python con los argumentos dados y se detiene si falla
    & python @args
    if ($LASTEXITCODE -ne 0) { throw "Fallo en: python $args" }
}

Write-Host "0) Comprobacion del entorno"
Run -c "import sys, cv2, torch, ultralytics, sklearn; print(sys.executable); print('GPU:', torch.cuda.is_available())"

Write-Host "1) Descarga de URFD (se omite lo ya descargado)"
Run scripts/download_urfd.py

Write-Host "2) Comprobacion de datos"
Run -m src.datasets --check

Write-Host "3) Extraccion de esqueletos con YOLOv8-Pose (GPU 0)"
Run -m src.extract_skeletons --dataset urfd le2i --device 0

Write-Host "4) Experimentos E1-E6 (tablas y figuras en results\)"
Run -m src.experiments

Write-Host "5) Modelos finales para el servicio (entrenados con URFD + Le2i)"
Run -m src.train_baseline --train urfd le2i --model rf
Run -m src.train_deep_model --train urfd le2i --arch gru

Write-Host "6) Demostracion del servicio sobre una caida y una ADL de URFD"
Run -m src.service.demo_service --model results/models/gru_urfd+le2i.pt --seq data/skeletons/urfd/fall-01.npz data/skeletons/urfd/adl-01.npz --respuesta todas

Write-Host "Hecho. Resumen en results\summary.md"
