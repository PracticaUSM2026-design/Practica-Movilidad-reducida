import os
import re
import json
import cv2
import numpy as np
from ultralytics import YOLO

# ==============================================================================
# 1. CARGAR EL NUEVO MODELO CONJUNTO ENTRENADO (99.5% mAP50)
# ==============================================================================
RUTA_BEST = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\entrenamientos_yolo\detector_4clases_2directorios\weights\best.pt"
RUTA_LAST = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\entrenamientos_yolo\detector_4clases_2directorios\weights\last.pt"

ruta_modelo = RUTA_BEST if os.path.exists(RUTA_BEST) else RUTA_LAST
if not os.path.exists(ruta_modelo):
    raise FileNotFoundError(f"No se encontró el modelo en: {ruta_modelo}")

print("=" * 80)
print(f"MODELO CARGADO EN GPU:\n -> {ruta_modelo}")
print("=" * 80)
modelo = YOLO(ruta_modelo)

DIR_SINTETICOS = r"C:\Users\AyudantesyPractica\Desktop\videos_sinteticos_metro_etiquetados"
DIR_MOBILITY_AIDS = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\Dataset_YOLO_4Clases"
DIR_SINTETICOS_YOLO = os.path.join(DIR_SINTETICOS, "Dataset_Sintetico_Listo")

carpeta_capturas = os.path.join(DIR_SINTETICOS, "capturas_verdad_fundamental")
os.makedirs(carpeta_capturas, exist_ok=True)

TRADUCTOR_CLASES = {
    "person": 0, "persona": 0, "pedestrian": 0,
    "wheelchair": 1, "silla_de_ruedas": 1, "silla de ruedas": 1, "push_wheelchair": 1,
    "crutches": 2, "crutch": 2, "baston_muleta": 2, "baston": 2, "muleta": 2,
    "walking_frame": 3, "walker": 3, "andador": 3
}

NOMBRES = {0: "Persona", 1: "Silla de Ruedas", 2: "Baston/Muleta", 3: "Andador"}
COLORES = {
    0: (255, 140, 0),   # Persona: Azul/Celeste
    1: (0, 180, 0),     # Silla de Ruedas: Verde
    2: (0, 0, 230),     # Bastón/Muleta: Rojo
    3: (200, 0, 200)    # Andador: Magenta/Morado
}

def limpiar_sufijo_copia(nombre_sin_ext):
    return re.sub(r"\s*\(\d+\)$", "", nombre_sin_ext).strip().lower()

def parsear_linea_gt(partes):
    vals = [float(x) for x in partes[1:]]
    if len(vals) >= 8:
        xs = vals[0::2]
        ys = vals[1::2]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        return (x_min + x_max) / 2.0, (y_min + y_max) / 2.0, x_max - x_min, y_max - y_min
    return vals[0], vals[1], vals[2], vals[3]

def dibujar_caja(lienzo, x1, y1, x2, y2, id_clase, texto_extra=""):
    color = COLORES.get(id_clase, (0, 255, 255))
    etiqueta = f"{NOMBRES.get(id_clase, 'Obj')}{texto_extra}"
    cv2.rectangle(lienzo, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    y_top = max(int(y1), th + 10)
    cv2.rectangle(lienzo, (int(x1), y_top - th - 8), (int(x1) + tw + 8, y_top), color, -1)
    cv2.putText(lienzo, etiqueta, (int(x1) + 4, y_top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

def cargar_dataset(origen):
    registros = []
    if origen == "metro_auto" and os.path.exists(os.path.join(DIR_SINTETICOS_YOLO, "images", "train")):
        c_imgs = os.path.join(DIR_SINTETICOS_YOLO, "images", "train")
        c_lbls = os.path.join(DIR_SINTETICOS_YOLO, "labels", "train")
        fotos = sorted([f for f in os.listdir(c_imgs) if f.lower().endswith((".jpg", ".jpeg", ".png")) and "_r0_" in f])
        for f in fotos:
            base = os.path.splitext(f)[0]
            registros.append(("METRO+AUTO", f, os.path.join(c_imgs, f), os.path.join(c_lbls, base + ".txt"), {0:0, 1:1, 2:2, 3:3}))
        return registros

    if origen == "mobility_aids" and os.path.exists(DIR_MOBILITY_AIDS):
        for split in ["test", "val", "train"]:
            c_imgs = os.path.join(DIR_MOBILITY_AIDS, "images", split)
            c_lbls = os.path.join(DIR_MOBILITY_AIDS, "labels", split)
            if os.path.exists(c_imgs) and os.path.exists(c_lbls):
                fotos = sorted([f for f in os.listdir(c_imgs) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
                for f in fotos:
                    base = os.path.splitext(f)[0]
                    registros.append((f"MOBILITY_{split.upper()}", f, os.path.join(c_imgs, f), os.path.join(c_lbls, base + ".txt"), {0:0, 1:1, 2:2, 3:3}))
                if registros:
                    return registros

    subcarpetas = sorted([
        d for d in os.listdir(DIR_SINTETICOS)
        if os.path.isdir(os.path.join(DIR_SINTETICOS, d)) and d.lower().startswith("video")
    ])
    for nombre_video in subcarpetas:
        ruta_v = os.path.join(DIR_SINTETICOS, nombre_video)
        c_imgs, c_lbls = os.path.join(ruta_v, "images"), os.path.join(ruta_v, "labels")
        if not os.path.exists(c_imgs) or not os.path.exists(c_lbls):
            continue

        mapa_id = {}
        ruta_notes = os.path.join(ruta_v, "notes.json")
        ruta_classes = os.path.join(ruta_v, "classes.txt")
        if os.path.exists(ruta_notes):
            with open(ruta_notes, "r", encoding="utf-8") as fn:
                for cat in json.load(fn).get("categories", []):
                    nom = cat["name"].strip().lower()
                    if nom in TRADUCTOR_CLASES:
                        mapa_id[int(cat["id"])] = TRADUCTOR_CLASES[nom]
        elif os.path.exists(ruta_classes):
            with open(ruta_classes, "r", encoding="utf-8") as fc:
                for idx_c, nom in enumerate([l.strip().lower() for l in fc if l.strip()]):
                    if nom in TRADUCTOR_CLASES:
                        mapa_id[idx_c] = TRADUCTOR_CLASES[nom]

        mapa_hash = {}
        for t in os.listdir(c_lbls):
            if t.lower().endswith(".txt"):
                ruta_t = os.path.join(c_lbls, t)
                base_limpia = limpiar_sufijo_copia(os.path.splitext(t)[0])
                if os.path.getsize(ruta_t) > 0 or base_limpia not in mapa_hash:
                    mapa_hash[base_limpia] = ruta_t

        fotos = sorted([f for f in os.listdir(c_imgs) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        for f in fotos:
            base_img_limpia = limpiar_sufijo_copia(os.path.splitext(f)[0])
            if base_img_limpia in mapa_hash:
                registros.append((nombre_video.upper(), f, os.path.join(c_imgs, f), mapa_hash[base_img_limpia], mapa_id))
    return registros

modos_origen = ["metro_auto", "metro_original", "mobility_aids"]
idx_origen = 0
archivos = cargar_dataset(modos_origen[idx_origen])
if not archivos:
    idx_origen = 1
    archivos = cargar_dataset(modos_origen[idx_origen])

print("CONTROLES DEL VISOR:")
print(" - ESPACIO         : Siguiente fotograma")
print(" - Tecla 'a'       : Fotograma anterior")
print(" - Tecla 'd'       : Alternar entre Metro+Auto, Metro LabelStudio puro y Mobility Aids")
print(" - Tecla '0'..'3'  : Saltar a: 0=Persona | 1=Silla | 2=Bastón | 3=Andador")
print(" - Tecla '+' / '-' : Subir o bajar umbral de confianza (+0.05 / -0.05)")
print(" - Tecla 'g'       : Guardar captura comparativa")
print(" - Tecla 'q' o ESC : Salir")
print("=" * 80)

idx = 0
umbral = 0.35
filtro_clase = None
intentos_busqueda = 0

while 0 <= idx < len(archivos):
    etiqueta_origen, foto, ruta_img, ruta_txt, mapa_id = archivos[idx]

    gt_objetos = []
    if os.path.exists(ruta_txt):
        with open(ruta_txt, "r", encoding="utf-8", errors="ignore") as f:
            for linea in f:
                partes = linea.strip().split()
                if len(partes) >= 5:
                    id_ls = int(float(partes[0]))
                    id_oficial = mapa_id.get(id_ls, id_ls)
                    xc, yc, w, h = parsear_linea_gt(partes)
                    gt_objetos.append((id_oficial, xc, yc, w, h))

    if filtro_clase is not None:
        clases_en_foto = {obj[0] for obj in gt_objetos}
        if filtro_clase not in clases_en_foto:
            intentos_busqueda += 1
            if intentos_busqueda >= len(archivos):
                print(f"No hay imágenes con {NOMBRES[filtro_clase]} en esta vista.")
                filtro_clase = None
                intentos_busqueda = 0
            else:
                idx = (idx + 1) % len(archivos)
                continue
        else:
            filtro_clase = None
            intentos_busqueda = 0

    img = cv2.imread(ruta_img)
    if img is None:
        idx = (idx + 1) % len(archivos)
        continue

    alto, ancho = img.shape[:2]
    img_gt = img.copy()
    img_pred = img.copy()

    for id_c, xc, yc, w, h in gt_objetos:
        x1 = (xc - w / 2.0) * ancho
        y1 = (yc - h / 2.0) * alto
        x2 = (xc + w / 2.0) * ancho
        y2 = (yc + h / 2.0) * alto
        dibujar_caja(img_gt, x1, y1, x2, y2, id_c, " (GT)")

    resultados = modelo(img, imgsz=960, conf=umbral, device=0, verbose=False)
    num_pred = 0
    if len(resultados) > 0 and resultados[0].boxes is not None:
        cajas = resultados[0].boxes
        num_pred = len(cajas)
        for box in cajas:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            id_c = int(box.cls[0].cpu().numpy())
            dibujar_caja(img_pred, x1, y1, x2, y2, id_c, f" {conf:.2f}")

    cv2.rectangle(img_gt, (10, 10), (700, 52), (245, 245, 245), -1)
    cv2.putText(img_gt, f"[{etiqueta_origen}] {idx+1}/{len(archivos)} | VERDAD FUNDAMENTAL: {len(gt_objetos)} objs",
                (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    cv2.rectangle(img_pred, (10, 10), (660, 52), (245, 245, 245), -1)
    cv2.putText(img_pred, f"MODELO CONJUNTO (conf={umbral:.2f}): {num_pred} detectados",
                (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    comparativa = np.hstack((img_gt, img_pred))
    escala = min(1.0, 1500.0 / comparativa.shape[1])
    vista = cv2.resize(comparativa, (int(comparativa.shape[1] * escala), int(comparativa.shape[0] * escala)))
    cv2.imshow("Comparativa: Verdad Fundamental (Izq) vs. Modelo Conjunto 99.5% (Der) [Tecla D: Cambiar Dataset]", vista)

    tecla = cv2.waitKey(0) & 0xFF
    if tecla == ord('q') or tecla == 27:
        break
    elif tecla == ord('a'):
        idx = max(0, idx - 1)
    elif tecla in [ord('+'), ord('=')]:
        umbral = min(0.95, round(umbral + 0.05, 2))
    elif tecla in [ord('-'), ord('_')]:
        umbral = max(0.05, round(umbral - 0.05, 2))
    elif tecla in [ord('0'), ord('1'), ord('2'), ord('3')]:
        filtro_clase = int(chr(tecla))
        intentos_busqueda = 0
        idx = (idx + 1) % len(archivos)
    elif tecla == ord('d'):
        idx_origen = (idx_origen + 1) % len(modos_origen)
        nuevos = cargar_dataset(modos_origen[idx_origen])
        if nuevos:
            archivos = nuevos
            idx = 0
            print(f"Cambiado a vista: {modos_origen[idx_origen].upper()} ({len(archivos)} imágenes)")
    elif tecla == ord('g'):
        salida = os.path.join(carpeta_capturas, f"comp_{etiqueta_origen}_{foto}")
        cv2.imwrite(salida, comparativa)
        print(f"Captura guardada en: {salida}")
    else:
        idx = (idx + 1) % len(archivos)

cv2.destroyAllWindows()