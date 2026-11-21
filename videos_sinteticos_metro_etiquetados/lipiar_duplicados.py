import os
import re
import hashlib

# Busca automáticamente la ruta exacta de 'videos_sinteticos_metro_etiquetados' en el servidor
posibles_raices = [
    r"C:\Users\AyudantesyPractica\Desktop",
    r"C:\Users\AyudantesyPractica\Desktop\mobility_Aids",
    r"C:\Users\AyudantesyPractica\Downloads",
    r"C:\Users\AyudantesyPractica\Documents",
    r"C:\Users\AyudantesyPractica",
    r"E:\\",
    r"D:\\"
]

carpeta_base = None
for raiz in posibles_raices:
    candidata = os.path.join(raiz, "videos_sinteticos_metro_etiquetados")
    if os.path.exists(candidata):
        carpeta_base = candidata
        break

if carpeta_base is None:
    for disco in [r"C:\Users\AyudantesyPractica", r"E:\\", r"D:\\"]:
        if os.path.exists(disco):
            for root, dirs, _ in os.walk(disco):
                if "videos_sinteticos_metro_etiquetados" in dirs:
                    carpeta_base = os.path.join(root, "videos_sinteticos_metro_etiquetados")
                    break
        if carpeta_base:
            break

if not carpeta_base:
    raise FileNotFoundError("No se encontró la carpeta 'videos_sinteticos_metro_etiquetados'.")

# Si quieres limpiar solo 'video1', apunta a video1; si hay más carpetas (video2, etc.), limpia todas
carpeta_objetivo = os.path.join(carpeta_base, "video1")
if not os.path.exists(carpeta_objetivo):
    carpeta_objetivo = carpeta_base

print(f"Limpiando duplicados dentro de: {carpeta_objetivo}")

patron_copia = re.compile(r"^(.+?)\s*\(\d+\)(\.[^.]+)$")
hashes_vistos = {}
borrados_img = 0
borrados_txt = 0

for root, _, files in os.walk(carpeta_objetivo):
    # Ordenamos para procesar primero el archivo original (ej. foto.jpg) y después la copia (foto (2).jpg)
    archivos_ordenados = sorted(files, key=lambda x: ("(" in x, len(x), x))
    
    for nombre in archivos_ordenados:
        ruta_completa = os.path.join(root, nombre)
        ext = os.path.splitext(nombre)[1].lower()

        if ext not in [".jpg", ".jpeg", ".png", ".txt"]:
            continue

        eliminar = False

        # 1. Detectar copias por nombre tipo "archivo (2).jpg"
        m = patron_copia.match(nombre)
        if m:
            nombre_original = m.group(1) + m.group(2)
            if os.path.exists(os.path.join(root, nombre_original)):
                eliminar = True

        # 2. Detectar imágenes 100% idénticas en contenido (aunque tengan distinto prefijo hash)
        if not eliminar and ext in [".jpg", ".jpeg", ".png"]:
            with open(ruta_completa, "rb") as f:
                h = hashlib.md5(f.read()).hexdigest()
            clave_hash = (root, h)
            if clave_hash in hashes_vistos:
                eliminar = True
            else:
                hashes_vistos[clave_hash] = nombre

        if eliminar:
            os.remove(ruta_completa)
            if ext == ".txt":
                borrados_txt += 1
            else:
                borrados_img += 1
                # Si borramos una imagen en /images, borrar también su .txt en /labels si existe
                carpeta_padre = os.path.dirname(root)
                carpeta_labels = os.path.join(carpeta_padre, "labels")
                base_sin_ext = os.path.splitext(nombre)[0]
                ruta_txt_asociado = os.path.join(carpeta_labels, base_sin_ext + ".txt")
                if os.path.exists(ruta_txt_asociado):
                    os.remove(ruta_txt_asociado)
                    borrados_txt += 1

# Contar cuántos archivos limpios quedaron
restantes_img = sum(
    1 for r, _, fs in os.walk(carpeta_objetivo)
    for f in fs if os.path.splitext(f)[1].lower() in [".jpg", ".jpeg", ".png"]
)
restantes_txt = sum(
    1 for r, _, fs in os.walk(carpeta_objetivo)
    for f in fs if os.path.splitext(f)[1].lower() == ".txt"
)

print("=" * 65)
print(f"LIMPIEZA COMPLETADA EN: {carpeta_objetivo}")
print(f" - Imágenes duplicadas eliminadas : {borrados_img}")
print(f" - Etiquetas (.txt) eliminadas    : {borrados_txt}")
print(f" - Imágenes únicas restantes      : {restantes_img}")
print(f" - Etiquetas (.txt) restantes     : {restantes_txt}")
print("=" * 65)