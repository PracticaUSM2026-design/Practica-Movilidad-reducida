import os
import re
import csv
import cv2
from ultralytics import YOLO

# ==============================================================================
# 1. RUTAS DEL MODELO Y DEL DATASET SINTÉTICO
# ==============================================================================
DIR_SINT = r"C:\Users\AyudantesyPractica\Desktop\videos_sinteticos_metro_etiquetados"
DIR_ENTRENAMIENTOS = r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids\entrenamientos_yolo"

RUTAS_MODELO_CANDIDATAS = [
    os.path.join(DIR_ENTRENAMIENTOS, "yolo26m_pose_independiente_MA_SINT", "weights", "best.pt"),
    os.path.join(DIR_ENTRENAMIENTOS, "yolo26m_pose_independiente_MA_SINT", "weights", "last.pt"),
    os.path.join(DIR_ENTRENAMIENTOS, "yolo26m_pose_train_MA_val_SINT", "weights", "best.pt"),
    os.path.join(DIR_ENTRENAMIENTOS, "yolo26m_pose_train_MA_val_SINT", "weights", "last.pt"),
]

NOMBRES = {0: "Persona", 1: "Silla de Ruedas", 2: "Baston/Muleta", 3: "Andador"}
EXTENSIONES_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
UMBRAL_CONF = 0.35
UMBRAL_IOU = 0.35

def resolver_ruta_modelo():
    for r in RUTAS_MODELO_CANDIDATAS:
        if os.path.exists(r):
            return r
    # Buscar cualquier .pt reciente dentro de entrenamientos_yolo
    encontrados = []
    for raiz, _, archivos in os.walk(DIR_ENTRENAMIENTOS):
        for f in archivos:
            if f.endswith(".pt"):
                ruta_p = os.path.join(raiz, f)
                encontrados.append((os.path.getmtime(ruta_p), ruta_p))
    if encontrados:
        encontrados.sort(reverse=True)
        return encontrados[0][1]
    return ""

# ==============================================================================
# 2. RECOLECTAR IMÁGENES SINTÉTICAS Y SUS ETIQUETAS .TXT
# ==============================================================================
def recolectar_sintetico(carpeta_raiz):
    imgs_por_base = {}
    lbls_por_base = {}
    lbls_por_frame = {}

    for raiz, _, archivos in os.walk(carpeta_raiz):
        for f in archivos:
            baja = f.lower()
            base = os.path.splitext(f)[0].lower()
            ruta_comp = os.path.join(raiz, f)

            if baja.endswith(EXTENSIONES_IMG):
                imgs_por_base[base] = ruta_comp
            elif baja.endswith(".txt") and baja not in {"classes.txt", "notes.txt"}:
                lbls_por_base[base] = ruta_comp
                m = re.search(r"(frame_\d+)", base)
                if m:
                    lbls_por_frame.setdefault(m.group(1), []).append(ruta_comp)

    pares = []
    for base, r_img in sorted(imgs_por_base.items()):
        r_lbl = ""
        if base in lbls_por_base:
            r_lbl = lbls_por_base[base]
        else:
            limpio = re.sub(r"^(sint_)+", "", base)
            if limpio in lbls_por_base:
                r_lbl = lbls_por_base[limpio]
            else:
                m = re.search(r"(frame_\d+)", limpio)
                if m and m.group(1) in lbls_por_frame:
                    r_lbl = lbls_por_frame[m.group(1)][0]

        if r_lbl and os.path.exists(r_lbl):
            pares.append((r_img, r_lbl))

    return pares

def parsear_linea_gt(linea, ancho, alto):
    partes = linea.strip().split()
    if len(partes) < 5:
        return None
    try:
        id_c = int(float(partes[0]))
        vals = [float(v) for v in partes[1:]]
    except ValueError:
        return None

    if len(vals) == 4:
        xc, yc, w, h = vals
        return (id_c, (xc - w / 2.0) * ancho, (yc - h / 2.0) * alto, (xc + w / 2.0) * ancho, (yc + h / 2.0) * alto)

    xs = vals[0::2]
    ys = vals[1::2]
    if not xs or not ys or len(xs) != len(ys):
        return None
    return (id_c, min(xs) * ancho, min(ys) * alto, max(xs) * ancho, max(ys) * alto)

def calcular_iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / float(a1 + a2 - inter + 1e-6)

# ==============================================================================
# 3. VALIDACIÓN EN DATASET SINTÉTICO
# ==============================================================================
if __name__ == "__main__":
    ruta_modelo = resolver_ruta_modelo()
    if not ruta_modelo:
        raise FileNotFoundError(f"No se encontró ningún archivo .pt en {DIR_ENTRENAMIENTOS}. Espera a que se guarde best.pt o last.pt.")

    if not os.path.exists(DIR_SINT):
        raise FileNotFoundError(f"No se encontró la carpeta sintética: {DIR_SINT}")

    pares = recolectar_sintetico(DIR_SINT)
    print(f"Modelo utilizado: {ruta_modelo}")
    print(f"Pares imagen + etiqueta sintética encontrados: {len(pares)}")

    if not pares:
        raise RuntimeError("No se encontraron pares de imagen y .txt en la carpeta sintética.")

    modelo = YOLO(ruta_modelo)
    stats = {c: {"TP": 0, "FP": 0, "FN": 0} for c in [0, 1, 2, 3]}

    for idx, (r_img, r_lbl) in enumerate(pares):
        if (idx + 1) % 300 == 0:
            print(f"Validando {idx + 1}/{len(pares)}...")

        img = cv2.imread(r_img)
        if img is None:
            continue
        alto, ancho = img.shape[:2]

        gts = []
        with open(r_lbl, "r", encoding="utf-8", errors="ignore") as f:
            for linea in f:
                item = parsear_linea_gt(linea, ancho, alto)
                if item and item[0] in stats:
                    gts.append([item[0], item[1], item[2], item[3], item[4], False])

        res = modelo(img, imgsz=640, conf=UMBRAL_CONF, device=0, verbose=False)
        preds = []
        if len(res) > 0 and res[0].boxes is not None:
            for box in res[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                id_c = int(box.cls[0].cpu().numpy())
                if id_c in stats:
                    preds.append((id_c, x1, y1, x2, y2))

        for c_pred, px1, py1, px2, py2 in preds:
            mejor_iou = 0.0
            mejor_idx = -1
            for j, gt in enumerate(gts):
                if not gt[5] and gt[0] == c_pred:
                    iou = calcular_iou((px1, py1, px2, py2), gt[1:5])
                    if iou > mejor_iou:
                        mejor_iou = iou
                        mejor_idx = j
            if mejor_iou >= UMBRAL_IOU:
                gts[mejor_idx][5] = True
                stats[c_pred]["TP"] += 1
            else:
                stats[c_pred]["FP"] += 1

        for gt in gts:
            if not gt[5]:
                stats[gt[0]]["FN"] += 1

    carpeta_salida = os.path.dirname(os.path.dirname(ruta_modelo)) if os.path.basename(os.path.dirname(ruta_modelo)) == "weights" else os.path.dirname(ruta_modelo)
    csv_salida = os.path.join(carpeta_salida, "validacion_sintetico.csv")

    print("\n" + "=" * 96)
    print(f"RESULTADOS DE VALIDACIÓN EN METRO SINTÉTICO (conf={UMBRAL_CONF:.2f} | IoU={UMBRAL_IOU:.2f})")
    print("=" * 96)
    print(f"{'Clase':<18} | {'Total GT':>8} | {'TP':>6} | {'FN':>6} | {'FP':>6} | {'Precisión':>9} | {'Recall':>8} | {'F1-Score':>8} | {'Accuracy':>8}")
    print("-" * 96)

    filas = [["Clase", "Total_GT", "TP", "FN", "FP", "Precision_%", "Recall_%", "F1_Score_%", "Accuracy_%"]]
    tp_g, fp_g, fn_g = 0, 0, 0

    for c_id in [0, 1, 2, 3]:
        tp = stats[c_id]["TP"]
        fp = stats[c_id]["FP"]
        fn = stats[c_id]["FN"]
        tot_gt = tp + fn

        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / tot_gt * 100.0) if tot_gt > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp / (tp + fp + fn) * 100.0) if (tp + fp + fn) > 0 else 0.0

        print(f"{NOMBRES[c_id]:<18} | {tot_gt:8d} | {tp:6d} | {fn:6d} | {fp:6d} | {prec:8.2f}% | {rec:7.2f}% | {f1:7.2f}% | {acc:7.2f}%")
        filas.append([NOMBRES[c_id], tot_gt, tp, fn, fp, round(prec, 2), round(rec, 2), round(f1, 2), round(acc, 2)])

        tp_g += tp
        fp_g += fp
        fn_g += fn

    tot_g = tp_g + fn_g
    p_g = (tp_g / (tp_g + fp_g) * 100.0) if (tp_g + fp_g) > 0 else 0.0
    r_g = (tp_g / tot_g * 100.0) if tot_g > 0 else 0.0
    f1_g = (2 * p_g * r_g / (p_g + r_g)) if (p_g + r_g) > 0 else 0.0
    acc_g = (tp_g / (tp_g + fp_g + fn_g) * 100.0) if (tp_g + fp_g + fn_g) > 0 else 0.0

    print("-" * 96)
    print(f"{'GLOBAL':<18} | {tot_g:8d} | {tp_g:6d} | {fn_g:6d} | {fp_g:6d} | {p_g:8.2f}% | {r_g:7.2f}% | {f1_g:7.2f}% | {acc_g:7.2f}%")
    print("=" * 96)

    filas.append(["GLOBAL", tot_g, tp_g, fn_g, fp_g, round(p_g, 2), round(r_g, 2), round(f1_g, 2), round(acc_g, 2)])
    with open(csv_salida, mode="w", newline="", encoding="utf-8") as f_csv:
        csv.writer(f_csv).writerows(filas)

    print(f"\nTabla guardada en: {csv_salida}")