import os
import cv2

# Lista con las rutas de los nuevos videos
videos = ["video4.mp4", "video5.mp4"]

# Usamos start=4 para que las carpetas se llamen frames_video_4 y frames_video_5
for i, video_path in enumerate(videos, start=4):
  cap = cv2.VideoCapture(video_path)

  if not cap.isOpened():
    print(f'Error al abrir el video: {video_path}')
    continue

  output_folder = f'frames_video_{i}'
  os.makedirs(output_folder, exist_ok=True)

  frame_count = 0
  while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
      break  # Fin del video

    # Guardar el fotograma como imagen
    output_path = os.path.join(output_folder, f'frame_{frame_count:04d}.jpg')
    cv2.imwrite(output_path, frame)

    frame_count += 1

  cap.release()
  print(
      f'Video {i} procesado con éxito. Se guardaron {frame_count} fotogramas en'
      f' "{output_folder}".'
  )