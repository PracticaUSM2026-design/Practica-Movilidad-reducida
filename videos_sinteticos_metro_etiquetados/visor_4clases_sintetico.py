import os
import re
import cv2
import numpy as np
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
EXTENSIONES_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Orden real según classes.txt del dataset sintético:
# 0: crutches -> 2 (Baston/Muleta)
# 1: person -> 0 (Persona)
# 2: walking_frame -> 3 (Andador)
# 3: wheelchair -> 1 (Silla de Ruedas)
MAPA_ID_GT = {
    0: 2,
    1: 0,
    2: 3,
    3: 1,
}

def resolver_ruta_modelo():
    for r in RUTAS_MODELO_CANDIDATAS:
        if os.path.exists(r):
            return r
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
# 2. RECOLECTAR IMÁGENES SINTÉTICAS Y PARSEAR ETIQUETAS REALES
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

def cargar_gts(ruta_txt, ancho, alto):
    cajas = []
    if not ruta_txt or not os.path.exists(ruta_txt):
        return cajas
    with open(ruta_txt, "r", encoding="utf-8", errors="ignore") as f:
        for linea in f:
            item = parsear_linea_gt(linea, ancho, alto)
            if item is not None:
                id_orig, x1, y1, x2, y2 = item
                if id_orig in MAPA_ID_GT:
                    cajas.append((MAPA_ID_GT[id_orig], x1, y1, x2, y2))
    return cajas

# ==============================================================================
# 3. DIBUJO DE CAJAS Y ESQUELETOS
# ==============================================================================
def dibujar_caja(lienzo, x1, y1, x2, y2, id_clase, texto_extra=""):
    color = COLORES.get(id_clase, (0, 255, 255))
    etiqueta = f"{NOMBRES.get(id_clase, 'Obj')}{texto_extra}"
    escala_txt = max(0.60, lienzo.shape[1] / 1600.0)
    grosor_txt = 2 if escala_txt < 0.85 else 3
    grosor_caja = 3 if escala_txt >= 0.85 else 2

    cv2.rectangle(lienzo, (int(x1), int(y1)), (int(x2), int(y2)), color, grosor_caja)
    (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, escala_txt, grosor_txt)
    y_top = max(int(y1), th + 12)
    cv2.rectangle(lienzo, (int(x1), y_top - th - 10), (int(x1) + tw + 10, y_top), color, -1)
    cv2.putText(lienzo, etiqueta, (int(x1) + 5, y_top - 5), cv2.FONT_HERSHEY_SIMPLEX, escala_txt, (255, 255, 255), grosor_txt, cv2.LINE_AA)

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

# ==============================================================================
# 4. VISOR DE VALIDACIÓN SINTÉTICA
# ==============================================================================
if __name__ == "__main__":
    ruta_modelo = resolver_ruta_modelo()
    if not ruta_modelo:
        raise FileNotFoundError(f"No se encontró ningún archivo .pt en {DIR_ENTRENAMIENTOS}.")

    pares = recolectar_sintetico(DIR_SINT)
    if not pares:
        raise RuntimeError("No se encontraron pares imagen + etiqueta en la carpeta sintética.")

    carpeta_salida = os.path.dirname(os.path.dirname(ruta_modelo)) if os.path.basename(os.path.dirname(ruta_modelo)) == "weights" else os.path.dirname(ruta_modelo)
    carpeta_capturas = os.path.join(carpeta_salida, "capturas_validacion_sintetico")
    os.makedirs(carpeta_capturas, exist_ok=True)

    print(f"Modelo cargado: {ruta_modelo}")
    print(f"Total pares sintéticos a visualizar: {len(pares)}")
    print("CONTROLES: 'p'=Play/Pausa | ESPACIO/'a'=Sig/Ant | 's'=+50 | '0'..'3'=Filtrar | '+'/'-'=Umbral | 'g'=Capturar | 'q'=Salir")

    modelo = YOLO(ruta_modelo)
    idx = 0
    umbral = 0.35
    filtro_clase = None
    intentos = 0
    auto_play = False

    ventana = "Validacion Sintetico [P: Play | Espacio/A: Avanzar | 0..3: Filtrar | +/-: Umbral]"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)

    while 0 <= idx < len(pares):
        r_img, r_lbl = pares[idx]
        foto = os.path.basename(r_img)
        img = cv2.imread(r_img)
        if img is None:
            idx = (idx + 1) % len(pares)
            continue

        alto, ancho = img.shape[:2]
        cajas_gt = cargar_gts(r_lbl, ancho, alto)
        clases_presentes = {id_c for (id_c, _, _, _, _) in cajas_gt}

        if filtro_clase is not None:
            if filtro_clase not in clases_presentes:
                intentos += 1
                if intentos >= len(pares):
                    filtro_clase, intentos = None, 0
                else:
                    idx = (idx + 1) % len(pares)
                    continue
            else:
                filtro_clase, intentos = None, 0

        img_gt, img_pred = img.copy(), img.copy()

        for id_c, x1, y1, x2, y2 in cajas_gt:
            dibujar_caja(img_gt, x1, y1, x2, y2, id_c, " (GT)")

        res = modelo(img, imgsz=640, conf=umbral, device=0, verbose=False)
        num_cajas, num_poses = 0, 0
        if len(res) > 0:
            if res[0].keypoints is not None and res[0].keypoints.conf is not None:
                kpts_xy = res[0].keypoints.xy.cpu().numpy()
                kpts_conf = res[0].keypoints.conf.cpu().numpy()
                num_poses = len(kpts_xy)
                for i in range(num_poses):
                    dibujar_esqueleto(img_pred, kpts_xy[i], kpts_conf[i], umbral=0.30)
            if res[0].boxes is not None:
                cajas = res[0].boxes
                num_cajas = len(cajas)
                for box in cajas:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    id_c = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    dibujar_caja(img_pred, x1, y1, x2, y2, id_c, f" {conf:.2f}")

        escala_hdr = max(0.65, ancho / 1700.0)
        grosor_hdr = 2 if escala_hdr < 0.85 else 3
        estado_txt = "PLAY" if auto_play else "PAUSA"

        cv2.rectangle(img_gt, (10, 10), (int(ancho * 0.85), int(46 * escala_hdr + 18)), (245, 245, 245), -1)
        cv2.putText(img_gt, f"SINTETICO {idx+1}/{len(pares)} | GT: {len(cajas_gt)} | {estado_txt}",
                    (16, int(34 * escala_hdr + 10)), cv2.FONT_HERSHEY_SIMPLEX, escala_hdr, (0, 0, 0), grosor_hdr, cv2.LINE_AA)

        cv2.rectangle(img_pred, (10, 10), (int(ancho * 0.88), int(46 * escala_hdr + 18)), (245, 245, 245), -1)
        cv2.putText(img_pred, f"PREDICCION (conf={umbral:.2f}): {num_cajas} cajas | {num_poses} poses",
                    (16, int(34 * escala_hdr + 10)), cv2.FONT_HERSHEY_SIMPLEX, escala_hdr, (0, 0, 0), grosor_hdr, cv2.LINE_AA)

        comparativa = np.hstack((img_gt, img_pred))
        escala = min(1.0, 1550.0 / comparativa.shape[1])
        vista = cv2.resize(comparativa, (int(comparativa.shape[1] * escala), int(comparativa.shape[0] * escala)))
        cv2.imshow(ventana, vista)

        tecla = cv2.waitKey(25 if auto_play else 0) & 0xFF
        if tecla == ord('q') or tecla == 27:
            break
        elif tecla == ord('p'):
            auto_play = not auto_play
        elif tecla == ord('a'):
            auto_play = False
            idx = max(0, idx - 1)
        elif tecla == ord('s'):
            idx = (idx + 50) % len(pares)
        elif tecla in [ord('+'), ord('=')]:
            umbral = min(0.95, round(umbral + 0.05, 2))
        elif tecla in [ord('-'), ord('_')]:
            umbral = max(0.05, round(umbral - 0.05, 2))
        elif tecla in [ord('0'), ord('1'), ord('2'), ord('3')]:
            filtro_clase, intentos = int(chr(tecla)), 0
            idx = (idx + 1) % len(pares)
        elif tecla == ord('g'):
            salida = os.path.join(carpeta_capturas, f"val_sint_{foto}")
            cv2.imwrite(salida, comparativa)
            print(f"Captura guardada en: {salida}")
        else:
            idx = (idx + 1) % len(pares)

    cv2.destroyAllWindows()