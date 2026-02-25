import os
import cv2
from dotenv import load_dotenv
from roboflow import Roboflow
from ultralytics import YOLO

# 1. Cargar configuración desde el archivo .env
load_dotenv()
api_key = os.getenv("ROBOFLOW_API_KEY")
workspace = os.getenv("ROBOFLOW_WORKSPACE")
project_name = os.getenv("ROBOFLOW_PROJECT")

def main():
    print("--- Iniciando Sistema de Detección ---")

# 2. Conexión con Roboflow y descarga del modelo
    try:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(workspace).project(project_name)
        # Descarga el modelo entrenado (YOLOv8)
        dataset = project.version(1).download("yolov8")
        print(f"✅ Modelo descargado en: {dataset.location}")

# 3. Cargar el modelo en Ultralytics
        # Nota: En la Jetson cambiaremos 'best.pt' por 'best.engine' para máxima velocidad
        model_path = os.path.join(dataset.location, "weights/best.pt")
        model = YOLO(model_path)
        print("✅ Modelo cargado correctamente.")

    except Exception as e:
        print(f"❌ Error al conectar con Roboflow: {e}")
        return

    # 4. Inferencia en Tiempo Real
    print("--- Iniciando Webcam (Pulsa 'q' para salir) ---")
    cap = cv2.VideoCapture(0) # 0 suele ser la webcam por defecto

    if not cap.isOpened():
        print("⚠️ No se detecta webcam. Es normal si estás en una VM.")
        print("El script ha verificado la conexión y el modelo con éxito.")
        return

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Ejecutar detección
        results = model(frame, conf=0.5)

        # Visualizar resultados
        annotated_frame = results[0].plot()
        cv2.imshow("Jetson Textile Defect Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
