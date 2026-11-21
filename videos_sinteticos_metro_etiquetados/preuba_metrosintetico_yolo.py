import os
import cv2
import numpy as np
from ultralytics import YOLO

# ==============================================================================
# 1. CARGAR AMBOS MODELOS (Tu detector de 4 clases + YOLO26-Pose para articulaciones)
# ==============================================================================
RUTA_DETECTOR = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\entrenamientos_yolo\detector_4clases_v8n\weights\best.pt"
RUTA_METRO_TEST = r"C:\Users\AyudantesyPractica\Desktop\videos_sinteticos_metro_etiquetados\video1\images"

if not os.path.exists(RUTA_DETECTOR):
    raise FileNotFoundError("No se encontró el archivo 'best.pt' del detector de 4 clases.")

print("Cargando detector de 4 clases (98.4% mAP50)...")
modelo_detector = YOLO(RUTA_DETECTOR)

print("Cargando modelo de Keypoints (YOLO26-Pose)...")
# Usamos el modelo oficial de pose de Ultralytics (yolov8m-pose.pt o la variante equivalente de alta precisión)
modelo_pose = YOLO("yolov8m-pose.pt")

NOMBRES_CLASES = {0: "Persona", 1: "Silla de Ruedas", 2: "Baston/Muleta", 3: "Andador"}
COLORES_CLASES = {
    0: (255, 140, 0),   # Persona: Azul
    1: (0, 180, 0),     # Silla de Ruedas: Verde
    2: (0, 0, 230),     # Bastón/Muleta: Rojo
    3: (200, 0, 200)    # Andador: Morado
}

fotos = sorted([f for f in os.listdir(RUTA_METRO_TEST) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
if not fotos:
    raise RuntimeError(f"No se encontraron imágenes en {RUTA_METRO_TEST}")

print("=" * 70)
print("INICIANDO VISUALIZACIÓN EN CASCADA (DETECTOR 4 CLASES + POSE ARTICULAR)")
print(" - ESPACIO : Siguiente fotograma")
print(" - Tecla q : Salir")
print("=" * 70)

idx = 0
while 0 <= idx < len(fotos):
    foto = fotos[idx]
    ruta_img = os.path.join(RUTA_METRO_TEST, foto)
    
    img = cv2.imread(ruta_img)
    if img is None:
        idx += 1
        continue

    img_cascada = img.copy()

    # PASO 1: Detectar las 4 clases en el andén del metro
    resultados_det = modelo_detector(img, imgsz=960, conf=0.35, verbose=False)
    
    # PASO 2: Extraer keypoints articulares con el modelo de pose
    resultados_pose = modelo_pose(img, imgsz=960, conf=0.40, verbose=False)

    # Dibujar esqueletos articulares detectados por YOLO-Pose
    if len(resultados_pose) > 0 and resultados_pose[0].keypoints is not None:
        try:
            # Dibuja automáticamente las líneas del esqueleto y articulaciones sobre la imagen
            img_cascada = resultados_pose[0].plot(boxes=False, labels=False, conf=False)
        except Exception:
            pass

    # Dibujar las cajas delimitadoras de tus 4 clases entrenadas (Ayudas técnicas y personas)
    if len(resultados_det) > 0 and resultados_det[0].boxes is not None:
        cajas = resultados_det[0].boxes
        for box in cajas:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
            conf = float(box.conf[0].cpu().numpy())
            id_c = int(box.cls[0].cpu().numpy())
            
            color = COLORES_CLASES.get(id_c, (0, 255, 255))
            etiqueta = f"{NOMBRES_CLASES.get(id_c, 'Obj')} {conf:.2f}"
            
            # Dibujar caja del detector de 4 clases
            cv2.rectangle(img_cascada, (x1, y1), (x2, y2), color, 2)
            
            # Etiqueta superior
            (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            y_top = max(y1, th + 8)
            cv2.rectangle(img_cascada, (x1, y_top - th - 6), (x1 + tw + 6, y_top), color, -1)
            cv2.putText(img_cascada, etiqueta, (x1 + 3, y_top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Redimensionar para mostrar fluido en pantalla
    escala = min(1.0, 1400.0 / img_cascada.shape[1])
    vista = cv2.resize(img_cascada, (int(img_cascada.shape[1] * escala), int(img_cascada.shape[0] * escala)))
    
    cv2.imshow(f"Cascada Movilidad Metro [{idx+1}/{len(fotos)}]: {foto}", vista)
    
    tecla = cv2.waitKey(0) & 0xFF
    if tecla == ord('q') or tecla == 27:
        break
    elif tecla == ord('a'):
        idx = max(0, idx - 1)
    else:
        idx = (idx + 1) % len(fotos)

cv2.destroyAllWindows()