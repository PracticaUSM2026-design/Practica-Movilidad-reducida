import os
import cv2
import numpy as np
from ultralytics import YOLO

# ==============================================================================
# 1. CARGAR MODELO DE 4 CLASES (99.5% mAP50) + ESTIMADOR DE POSE EN CASCADA
# ==============================================================================
RUTA_CAJAS = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\entrenamientos_yolo\detector_4clases_2directorios\weights\best.pt"
if not os.path.exists(RUTA_CAJAS):
    RUTA_CAJAS = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\entrenamientos_yolo\detector_4clases_y_pose_unificado\weights\best.pt"

print("Cargando detector de 4 clases en GPU...")
modelo_cajas = YOLO(RUTA_CAJAS)

print("Cargando estimador de pose articular en GPU...")
modelo_pose = YOLO("yolov8m-pose.pt")

DIR_POSE_UNIFICADO = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\Dataset_Unificado_4Clases_Pose"
carpeta_capturas = os.path.join(DIR_POSE_UNIFICADO, "capturas_visor_4clases_pose")
os.makedirs(carpeta_capturas, exist_ok=True)

NOMBRES = {0: "Persona", 1: "Silla de Ruedas", 2: "Baston/Muleta", 3: "Andador"}
COLORES = {
    0: (255, 140, 0),   # Persona: Azul
    1: (0, 180, 0),     # Silla de Ruedas: Verde
    2: (0, 0, 230),     # Bastón/Muleta: Rojo
    3: (200, 0, 200)    # Andador: Morado
}

PARES_ESQUELETO = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)
]

def dibujar_caja(lienzo, x1, y1, x2, y2, id_clase, texto_extra=""):
    color = COLORES.get(id_clase, (0, 255, 255))
    etiqueta = f"{NOMBRES.get(id_clase, 'Obj')}{texto_extra}"
    cv2.rectangle(lienzo, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    y_top = max(int(y1), th + 10)
    cv2.rectangle(lienzo, (int(x1), y_top - th - 8), (int(x1) + tw + 8, y_top), color, -1)
    cv2.putText(lienzo, etiqueta, (int(x1) + 4, y_top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

def dibujar_esqueleto(lienzo, kpts_xy, kpts_vis, umbral=0.30):
    for p1, p2 in PARES_ESQUELETO:
        if kpts_vis[p1] >= umbral and kpts_vis[p2] >= umbral:
            pt1 = (int(kpts_xy[p1][0]), int(kpts_xy[p1][1]))
            pt2 = (int(kpts_xy[p2][0]), int(kpts_xy[p2][1]))
            if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                cv2.line(lienzo, pt1, pt2, (0, 255, 255), 2)
    for i in range(len(kpts_xy)):
        if kpts_vis[i] >= umbral:
            x, y = int(kpts_xy[i][0]), int(kpts_xy[i][1])
            if x > 0 and y > 0:
                cv2.circle(lienzo, (x, y), 4, (0, 128, 255), -1)

def cargar_dataset_unificado():
    c_imgs = os.path.join(DIR_POSE_UNIFICADO, "images", "train")
    c_lbls = os.path.join(DIR_POSE_UNIFICADO, "labels", "train")
    lista_ma, lista_sint = [], []
    if os.path.exists(c_imgs):
        fotos = sorted([f for f in os.listdir(c_imgs) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        for f in fotos:
            base = os.path.splitext(f)[0]
            ruta_img = os.path.join(c_imgs, f)
            ruta_txt = os.path.join(c_lbls, base + ".txt")
            if f.startswith("ma_"):
                lista_ma.append(("MOBILITY_AIDS", f, ruta_img, ruta_txt))
            elif "_r0_" in f or not f.startswith("sint_"):
                lista_sint.append(("METRO_SINTETICO", f, ruta_img, ruta_txt))
    return lista_sint, lista_ma

lista_metro, lista_mobility = cargar_dataset_unificado()
modos = [("MOBILITY AIDS", lista_mobility), ("METRO SINTÉTICO", lista_metro), ("AMBOS UNIDOS", lista_mobility + lista_metro)]
modos = [m for m in modos if len(m[1]) > 0]

print("=" * 80)
print("CONTROLES DEL VISOR:")
print(" - ESPACIO / 'a'   : Siguiente / Anterior fotograma")
print(" - Tecla 'd'       : Cambiar Dataset (Mobility Aids / Metro Sintético / Ambos)")
print(" - Tecla 'i'       : Invertir lados (cambiar Izquierda <-> Derecha)")
print(" - Tecla '0'..'3'  : Filtrar por clase: 0=Persona | 1=Silla | 2=Bastón | 3=Andador")
print(" - Tecla '+' / '-' : Subir o bajar umbral de confianza (+0.05 / -0.05)")
print(" - Tecla 'g'       : Guardar captura comparativa")
print(" - Tecla 'q' o ESC : Salir")
print("=" * 80)

idx_modo = 0
archivos = modos[idx_modo][1]
idx = min(2433, len(archivos) - 1)
umbral = 0.35
filtro_clase = None
intentos_busqueda = 0
invertir_lados = False  # False = GT a la Izquierda y Modelo a la Derecha

while 0 <= idx < len(archivos):
    etiqueta_origen, foto, ruta_img, ruta_txt = archivos[idx]

    gt_lineas = []
    clases_presentes = set()
    if os.path.exists(ruta_txt):
        with open(ruta_txt, "r", encoding="utf-8") as f:
            for linea in f:
                p = linea.strip().split()
                if len(p) >= 5:
                    clases_presentes.add(int(float(p[0])))
                    gt_lineas.append(p)

    if filtro_clase is not None:
        if filtro_clase not in clases_presentes:
            intentos_busqueda += 1
            if intentos_busqueda >= len(archivos):
                filtro_clase, intentos_busqueda = None, 0
            else:
                idx = (idx + 1) % len(archivos)
                continue
        else:
            filtro_clase, intentos_busqueda = None, 0

    img = cv2.imread(ruta_img)
    if img is None:
        idx = (idx + 1) % len(archivos)
        continue

    alto, ancho = img.shape[:2]
    img_gt = img.copy()
    img_pred = img.copy()

    # 1. PANEL DE VERDAD FUNDAMENTAL (Solo cajas manuales originales sin predicciones del modelo)
    for p in gt_lineas:
        id_c = int(float(p[0]))
        xc, yc, w, h = float(p[1]), float(p[2]), float(p[3]), float(p[4])
        dibujar_caja(img_gt, (xc - w/2)*ancho, (yc - h/2)*alto, (xc + w/2)*ancho, (yc + h/2)*alto, id_c, " (GT)")

    # 2. PANEL DEL MODELO DETECTADO (Cajas de 4 clases + Esqueletos de todas las personas)
    res_pose = modelo_pose(img, imgsz=960, conf=0.25, device=0, verbose=False)
    num_esq = 0
    if len(res_pose) > 0 and res_pose[0].keypoints is not None and res_pose[0].keypoints.conf is not None:
        kpts_xy = res_pose[0].keypoints.xy.cpu().numpy()
        kpts_conf = res_pose[0].keypoints.conf.cpu().numpy()
        num_esq = len(kpts_xy)
        for i in range(num_esq):
            dibujar_esqueleto(img_pred, kpts_xy[i], kpts_conf[i], umbral=0.30)

    res_cajas = modelo_cajas(img, imgsz=960, conf=umbral, device=0, verbose=False)
    num_cajas = 0
    if len(res_cajas) > 0 and res_cajas[0].boxes is not None:
        cajas = res_cajas[0].boxes
        num_cajas = len(cajas)
        for box in cajas:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            id_c = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            dibujar_caja(img_pred, x1, y1, x2, y2, id_c, f" {conf:.2f}")

    cv2.rectangle(img_gt, (10, 10), (700, 52), (245, 245, 245), -1)
    cv2.putText(img_gt, f"[{etiqueta_origen}] {idx+1}/{len(archivos)} | VERDAD FUNDAMENTAL: {len(gt_lineas)} cajas",
                (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (0, 0, 0), 2)

    cv2.rectangle(img_pred, (10, 10), (740, 52), (245, 245, 245), -1)
    cv2.putText(img_pred, f"MODELO DETECTADO (conf={umbral:.2f}): {num_cajas} cajas | {num_esq} poses",
                (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (0, 0, 0), 2)

    # Ordenar izquierda / derecha según preferencia (Tecla 'i' invierte lados)
    comparativa = np.hstack((img_pred, img_gt)) if invertir_lados else np.hstack((img_gt, img_pred))
    escala = min(1.0, 1500.0 / comparativa.shape[1])
    vista = cv2.resize(comparativa, (int(comparativa.shape[1] * escala), int(comparativa.shape[0] * escala)))
    cv2.imshow("Comparativa Cascada [Tecla D: Dataset | Tecla I: Invertir Izq/Der | 0..3: Filtrar]", vista)

    tecla = cv2.waitKey(0) & 0xFF
    if tecla == ord('q') or tecla == 27:
        break
    elif tecla == ord('a'):
        idx = max(0, idx - 1)
    elif tecla == ord('i'):
        invertir_lados = not invertir_lados
    elif tecla in [ord('+'), ord('=')]:
        umbral = min(0.95, round(umbral + 0.05, 2))
    elif tecla in [ord('-'), ord('_')]:
        umbral = max(0.05, round(umbral - 0.05, 2))
    elif tecla in [ord('0'), ord('1'), ord('2'), ord('3')]:
        filtro_clase, intentos_busqueda = int(chr(tecla)), 0
        idx = (idx + 1) % len(archivos)
    elif tecla == ord('d'):
        idx_modo = (idx_modo + 1) % len(modos)
        archivos = modos[idx_modo][1]
        idx = 0
        print(f"Vista cambiada a: {modos[idx_modo][0]} ({len(archivos)} imágenes)")
    elif tecla == ord('g'):
        salida = os.path.join(carpeta_capturas, f"comp_{etiqueta_origen}_{foto}")
        cv2.imwrite(salida, comparativa)
        print(f"Captura guardada en: {salida}")
    else:
        idx = (idx + 1) % len(archivos)

cv2.destroyAllWindows()