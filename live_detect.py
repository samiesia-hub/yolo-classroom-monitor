import cv2
from ultralytics import YOLO

# 1. Charger VOTRE modèle entraîné (le fichier créé à l'étape 2)
model = YOLO('best.pt')

# 2. Ouvrir la webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    # 3. Exécuter l'IA sur le flux vidéo en direct
    results = model(frame, conf=0.5)

    # 4. Dessiner les boîtes de détection
    annotated_frame = results[0].plot()

    # 5. Affichage
    cv2.imshow("Mon IA pour la classe", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()