import os
import re
import json
import glob
import shutil
import hashlib
from ultralytics import YOLO

print(">>> INICIANDO SCRIPT DE ENTRENAMIENTO CONJUNTO EN GPU...")

DIR_SINTETICOS = r"C:\Users\AyudantesyPractica\Desktop\videos_sinteticos_metro_etiquetados"
DIR_MOBILITY_AIDS = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\Dataset_YOLO_4Clases"

DIR_SINTETICOS_YOLO = os.path.join(DIR_SINTETICOS, "Dataset_Sintetico_Listo")
ARCHIVO_YAML_CONJUNTO = os.path.join(DIR_SINTETICOS, "entrenamiento_conjunto_ambos_datasets.yaml")
PROYECTO_SALIDA = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\entrenamientos_yolo"

FACTOR_SOBREMUESTREO_METRO = 3

TRADUCTOR_CLASES = {
    "person": 0, "persona": 0, "pedestrian": 0,
    "wheelchair": 1, "silla_de_ruedas": 1, "silla de ruedas": 1, "push_wheelchair": 1,
    "crutches": 2, "crutch": 2, "baston_muleta": 2, "baston": 2, "muleta": 2,
    "walking_frame": 3, "walker": 3, "andador": 3
}

def limpiar_sufijo_copia(nombre_sin_ext):
    return re.sub(r"\s*\(\d+\)$", "", nombre_sin_ext).strip().lower()

def parsear_linea_label_studio(partes):
    vals = [float(x) for x in partes[1:]]
    if len(vals) >= 8:
        xs = vals[0::2]
        ys = vals[1::2]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        return (x_min + x_max) / 2.0, (y_min + y_max) / 2.0, x_max - x_min, y_max - y_min
    return vals[0], vals[1], vals[2], vals[3]

def calcular_iou(caja1, caja2):
    x1_min, y1_min = caja1[0] - caja1[2] / 2.0, caja1[1] - caja1[3] / 2.0
    x1_max, y1_max = caja1[0] + caja1[2] / 2.0, caja1[1] + caja1[3] / 2.0
    x2_min, y2_min = caja2[0] - caja2[2] / 2.0, caja2[1] - caja2[3] / 2.0
    x2_max, y2_max = caja2[0] + caja2[2] / 2.0, caja2[1] + caja2[3] / 2.0

    inter_w = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min))
    inter_h = max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    return inter_area / float(caja1[2] * caja1[3] + caja2[2] * caja2[3] - inter_area + 1e-6)

def contar_imagenes_en_ruta(ruta_imgs):
    if not os.path.exists(ruta_imgs):
        return 0
    return len([f for f in os.listdir(ruta_imgs) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

def preparar_y_unir_ambos_datasets(modelo_base):
    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            for archivo_prev in glob.glob(os.path.join(DIR_MOBILITY_AIDS, sub, split, "sint_video*")):
                os.remove(archivo_prev)

    for cache_file in glob.glob(os.path.join(DIR_MOBILITY_AIDS, "labels", "*.cache")):
        os.remove(cache_file)

    if os.path.exists(DIR_SINTETICOS_YOLO):
        shutil.rmtree(DIR_SINTETICOS_YOLO)
    os.makedirs(os.path.join(DIR_SINTETICOS_YOLO, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(DIR_SINTETICOS_YOLO, "labels", "train"), exist_ok=True)

    subcarpetas = sorted([
        d for d in os.listdir(DIR_SINTETICOS)
        if os.path.isdir(os.path.join(DIR_SINTETICOS, d)) and d.lower().startswith("video")
    ])

    patron_copia = re.compile(r"^(.+?)\s*\(\d+\)(\.[^.]+)$")
    total_unicos_metro = 0
    total_train_metro = 0

    print("=" * 80)
    print("PASO 1: PROCESANDO VIDEOS SINTÉTICOS DE METRO (video1 .. video5) EN GPU")
    print("=" * 80)

    for nombre_video in subcarpetas:
        ruta_v = os.path.join(DIR_SINTETICOS, nombre_video)
        carpeta_imgs = os.path.join(ruta_v, "images")
        carpeta_lbls = os.path.join(ruta_v, "labels")
        if not os.path.exists(carpeta_imgs) or not os.path.exists(carpeta_lbls):
            continue

        mapa_id_local = {}
        ruta_notes = os.path.join(ruta_v, "notes.json")
        ruta_classes = os.path.join(ruta_v, "classes.txt")
        if os.path.exists(ruta_notes):
            with open(ruta_notes, "r", encoding="utf-8") as fn:
                for cat in json.load(fn).get("categories", []):
                    nom = cat["name"].strip().lower()
                    if nom in TRADUCTOR_CLASES:
                        mapa_id_local[int(cat["id"])] = TRADUCTOR_CLASES[nom]
        elif os.path.exists(ruta_classes):
            with open(ruta_classes, "r", encoding="utf-8") as fc:
                for idx_c, nom in enumerate([l.strip().lower() for l in fc if l.strip()]):
                    if nom in TRADUCTOR_CLASES:
                        mapa_id_local[idx_c] = TRADUCTOR_CLASES[nom]

        mapa_hash_exacto = {}
        for t in os.listdir(carpeta_lbls):
            if t.lower().endswith(".txt"):
                ruta_t = os.path.join(carpeta_lbls, t)
                base_limpia = limpiar_sufijo_copia(os.path.splitext(t)[0])
                if os.path.getsize(ruta_t) > 0 or base_limpia not in mapa_hash_exacto:
                    mapa_hash_exacto[base_limpia] = ruta_t

        hashes_md5_vistos = set()
        archivos_img = sorted(os.listdir(carpeta_imgs), key=lambda x: ("(" in x, len(x), x))
        pares_validos = []

        for img_file in archivos_img:
            ext = os.path.splitext(img_file)[1].lower()
            if ext not in [".jpg", ".jpeg", ".png"] or patron_copia.match(img_file):
                continue
            base_img_limpia = limpiar_sufijo_copia(os.path.splitext(img_file)[0])
            if base_img_limpia not in mapa_hash_exacto:
                continue

            ruta_img_origen = os.path.join(carpeta_imgs, img_file)
            with open(ruta_img_origen, "rb") as f_bin:
                h_md5 = hashlib.md5(f_bin.read()).hexdigest()
            if h_md5 in hashes_md5_vistos:
                continue
            hashes_md5_vistos.add(h_md5)
            pares_validos.append((img_file, ext, base_img_limpia, ruta_img_origen, mapa_hash_exacto[base_img_limpia]))

        for img_file, ext, base_img_limpia, ruta_img_origen, ruta_txt_origen in pares_validos:
            cajas_manuales, lineas_traducidas = [], []
            with open(ruta_txt_origen, "r", encoding="utf-8", errors="ignore") as f_txt:
                for linea in f_txt:
                    partes = linea.strip().split()
                    if len(partes) >= 5:
                        id_ls = int(float(partes[0]))
                        xc, yc, w, h = parsear_linea_label_studio(partes)
                        xc, yc = max(0.0, min(1.0, xc)), max(0.0, min(1.0, yc))
                        w, h = max(0.005, min(1.0, w)), max(0.005, min(1.0, h))
                        if id_ls in mapa_id_local:
                            id_oficial = mapa_id_local[id_ls]
                            cajas_manuales.append((xc, yc, w, h))
                            lineas_traducidas.append(f"{id_oficial} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            if not lineas_traducidas:
                continue

            pred_fondo = modelo_base(ruta_img_origen, imgsz=960, conf=0.45, classes=[0], device=0, verbose=False)
            if len(pred_fondo) > 0 and pred_fondo[0].boxes is not None:
                for box in pred_fondo[0].boxes:
                    xc_p, yc_p, w_p, h_p = [float(v) for v in box.xywhn[0].cpu().numpy()]
                    caja_cand = (xc_p, yc_p, w_p, h_p)
                    if all(calcular_iou(caja_cand, cm) < 0.15 for cm in cajas_manuales):
                        cajas_manuales.append(caja_cand)
                        lineas_traducidas.append(f"0 {xc_p:.6f} {yc_p:.6f} {w_p:.6f} {h_p:.6f}")

            for rep in range(FACTOR_SOBREMUESTREO_METRO):
                nuevo_base = f"sint_{nombre_video}_r{rep}_{base_img_limpia}"
                shutil.copy2(ruta_img_origen, os.path.join(DIR_SINTETICOS_YOLO, "images", "train", nuevo_base + ext))
                with open(os.path.join(DIR_SINTETICOS_YOLO, "labels", "train", nuevo_base + ".txt"), "w", encoding="utf-8") as fo:
                    fo.write("\n".join(lineas_traducidas) + "\n")
                total_train_metro += 1

            total_unicos_metro += 1

        print(f" -> {nombre_video}: {len(pares_validos)} fotogramas únicos procesados.")

    ruta_ma_train = os.path.join(DIR_MOBILITY_AIDS, "images", "train")
    ruta_sint_train = os.path.join(DIR_SINTETICOS_YOLO, "images", "train")
    total_mobility_aids = contar_imagenes_en_ruta(ruta_ma_train)

    contenido_yaml = f"""train:
  - {ruta_ma_train}
  - {ruta_sint_train}

val:
  - {ruta_ma_train}

nc: 4
names:
  0: persona
  1: silla_de_ruedas
  2: baston_muleta
  3: andador
"""
    with open(ARCHIVO_YAML_CONJUNTO, "w", encoding="utf-8") as fy:
        fy.write(contenido_yaml)

    print("=" * 80)
    print(f" -> Imágenes Mobility Aids (Directorio 1)      : {total_mobility_aids}")
    print(f" -> Imágenes Metro Sintético x{FACTOR_SOBREMUESTREO_METRO} (Directorio 2): {total_train_metro} ({total_unicos_metro} únicas)")
    print(f" -> TOTAL ENTRENANDO EN CONJUNTO               : {total_mobility_aids + total_train_metro}")
    print("=" * 80)

if __name__ == "__main__":
    modelo = YOLO("yolov8m.pt")
    preparar_y_unir_ambos_datasets(modelo)

    modelo.train(
        data=ARCHIVO_YAML_CONJUNTO,
        epochs=35,
        imgsz=960,
        batch=32,
        device=0,
        workers=8,
        val=False,
        close_mosaic=10,
        box=7.5,
        cls=1.0,
        scale=0.6,
        exist_ok=True,
        project=PROYECTO_SALIDA,
        name="detector_4clases_2directorios"
    )

    print("¡ENTRENAMIENTO CONJUNTO COMPLETADO EXITOSAMENTE!")