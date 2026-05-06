from ultralytics import YOLO

# 1. Charger le petit modèle 'Nano' (idéal pour 2 Go de mémoire)
model = YOLO('yolov8n.pt')

# 2. Entraîner le modèle
# Nous utilisons 'data.yaml' pour lui indiquer où se trouvent les sacs à dos, les stylos et les personnes
model.train(
    data='data.yaml', 
    epochs=20, 
    imgsz=360,     # Correspond à votre prétraitement Roboflow
    batch=6,       # Valeur sûre pour vos 2 Go de VRAM
    device='cpu',  # Utiliser 'cpu' pour éviter les erreurs de mémoire, ou 0 pour le GPU
    project='classroom_results',
    name='v1_experiment'
)

# Note : Ce script génère le fichier 'best.pt' (dans le dossier 'classroom_results/v1_experiment/weights/')
# que vous utiliserez ensuite pour les tests et la détection en direct.