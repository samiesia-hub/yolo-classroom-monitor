# 🏫 Classroom Object Detection (YOLOv8)

> Un système intelligent basé sur l'IA pour détecter et identifier des objets courants dans un environnement de classe (stylos, sacs à dos, personnes).

---

## 🌟 Présentation
Ce projet utilise l'architecture **YOLOv8** d'Ultralytics pour effectuer une détection d'objets en temps réel. Le modèle a été entraîné pour reconnaître des éléments spécifiques essentiels au suivi ou à l'automatisation dans une salle de classe.

### 🎯 Classes Détectées
- 🖋️ **Pen** (Stylo)
- 🎒 **Backpack** / **Bagpack** (Sac à dos)
- 👤 **Person** (Personne)

---

## 🚀 Installation

Assurez-vous d'avoir Python installé sur votre machine.

1. **Installer les dépendances :**
   ```bash
   pip install ultralytics opencv-python
   ```

---

## 🛠️ Utilisation

Le projet est structuré en trois phases principales :

### 1. Entraînement (`train_script.py`)
Lance l'entraînement du modèle sur le dataset défini dans `data.yaml`.
```bash
python train_script.py
```
*Le script est configuré pour s'exécuter sur CPU (optimisé pour 2 Go de VRAM) et sauvegarde les résultats dans `classroom_results/`.*

### 2. Évaluation et Tests (`test.py`)
Permet de valider la précision du modèle sur un jeu de données de test.
```bash
python test.py
```

### 3. Détection en Direct (`live_detect.py`)
Ouvre le flux de votre webcam et affiche les détections en temps réel avec le modèle `best.pt`.
```bash
python live_detect.py
```
*Appuyez sur **'q'** pour quitter le flux vidéo.*

---

## 📁 Structure du Projet
- `data.yaml` : Configuration du dataset (Roboflow).
- `train_script.py` : Script d'entraînement.
- `test.py` : Script de test des performances.
- `live_detect.py` : Interface de détection webcam.
- `best.pt` : Poids du meilleur modèle entraîné.
- `yolov8n.pt` : Modèle de base pré-entraîné (Nano).

---

## 💡 Crédits
Dataset géré via **Roboflow** (Classroom-tools0).
Projet réalisé dans le cadre du module **M2I S1**.
