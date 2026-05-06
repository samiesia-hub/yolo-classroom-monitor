from ultralytics import YOLO

# 1. Charger votre nouveau modèle personnalisé
model = YOLO('best.pt')

# 2. Lancer la validation sur le dossier de TEST
# Nous utilisons imgsz=360 pour correspondre à votre prétraitement
metrics = model.val(split='test', imgsz=360)

# 3. Extraire les métriques spécifiques
precision = metrics.results_dict['metrics/precision(B)']
recall = metrics.results_dict['metrics/recall(B)']
f1_score = metrics.results_dict['metrics/mAP50(B)'] # mAP50 est utilisé comme standard de "Précision"
f1_actual = 2 * (precision * recall) / (precision + recall) # Calcul manuel du F1

# 4. Afficher les résultats clairement
print("\n--- MÉTRIQUES DU PROJET FINAL ---")
print(f"Précision (Precision) : {precision:.2f} (À quel point les prédictions sont exactes)")
print(f"Rappel (Recall) :       {recall:.2f} (Combien d'objets ont été trouvés)")
print(f"Score F1 (F1-Score) :   {f1_actual:.2f} (L'équilibre entre les deux)")
print(f"mAP@50 :                {f1_score:.2f} (Précision globale de détection)")
print("---------------------------------\n")

# 5. Obtenir les métriques pour CHAQUE classe (Stylo, Sac à dos, Personne)
print("Détail par classe :")
for i, name in enumerate(model.names.values()):
    p = metrics.box.p[i] # Précision pour cette classe
    r = metrics.box.r[i] # Rappel pour cette classe
    print(f"- {name} : Précision={p:.2f}, Rappel={r:.2f}")
print("***************************************************")

print(f"La note de l'IA sur le test : {metrics.results_dict['metrics/mAP50(B)'] * 100:.2f}%")