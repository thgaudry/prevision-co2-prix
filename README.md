# Prévision à 48 h du taux de CO₂ et du prix spot — application Streamlit

Chaque matin, une tâche GitHub Actions télécharge les données récentes, calcule avec le GRU la
prévision émise à 9 h, et l'enregistre dans le dépôt. L'application Streamlit (Community Cloud)
affiche la prévision du jour, les créneaux favorables pour piloter les bâtiments, et l'historique
de qualité du modèle.

```
depot_streamlit/
├── app.py                         application web (sans TensorFlow)
├── tache_matin.py                 tâche du matin : données → prévision de 9 h → archive
├── mise_a_jour_donnees.py         éCO2mix temps réel (ODRÉ) + prix day-ahead (ENTSO-E)
├── deploiement_gru.py             chargement du modèle, prévision, graphique
├── preparation_donnees.py         lecture des sources de data_ref
├── recup_entsoe.py                client de l'API ENTSO-E
├── requirements.txt               dépendances de l'application (Streamlit Cloud)
├── requirements-tache.txt         dépendances de la tâche du matin (avec TensorFlow)
├── .github/workflows/prevision_quotidienne.yml
├── .streamlit/config.toml
├── data_ref/                      données sources (+ co2_recent.csv, prix_recent.csv chaque matin)
├── modele_deploye/                ← à copier : model_gru.keras + parametres.json
└── previsions/historique.csv      ← créé à l'étape 2
```

## 1. Compléter le dossier (sur le Mac)

`data_ref/` contient déjà les données sources (copie de `V1-2/data_ref`). Il reste à copier
`modele_deploye/`, enregistré depuis le notebook (`model_gru.keras` et `parametres.json`).

## 2. Remplir l'historique (une fois, sur le Mac)

Pour que l'onglet « Historique et qualité » ne soit pas vide au lancement, calculez les prévisions
de 9 h passées (période de test) :

```bash
cd depot_streamlit
python tache_matin.py --sans-maj --rejouer 2026-03-06 2026-11-28
```

Les jours dont les 7 jours précédents contiennent un trou de données sont ignorés avec un message
(par exemple, les prix du 21/11/2026 sont absents de l'export ENTSO-E : re-téléchargez-le pour
combler ce trou).

## 3. Créer le dépôt GitHub (privé)

1. Sur github.com : **New repository** → nom `prevision-co2-prix` → **Private** → Create.
2. Dans le terminal (la première commande met le fichier d'automatisation à sa place :
   GitHub ne le reconnaît que dans `.github/workflows/`) :

```bash
cd depot_streamlit
mkdir -p .github/workflows && mv a_placer_dans_.github_workflows/prevision_quotidienne.yml .github/workflows/
rmdir a_placer_dans_.github_workflows
git init
git add .
git commit -m "Première version"
git branch -M main
git remote add origin https://github.com/<votre-compte>/prevision-co2-prix.git
git push -u origin main
```

3. **Settings → Secrets and variables → Actions → New repository secret** :
   nom `ENTSOE_TOKEN`, valeur = votre jeton ENTSO-E.
4. **Actions** → « Prévision quotidienne » → **Run workflow** pour un premier essai.
   La tâche doit se terminer en vert et ajouter un commit « Prévision du … à 9 h ».

## 4. Mettre l'application en ligne

1. Sur **share.streamlit.io**, connectez-vous avec votre compte GitHub.
2. **Create app** → dépôt `prevision-co2-prix`, branche `main`, fichier `app.py`.
3. **Advanced settings** → Python **3.12**.
4. **Deploy**. Après quelques minutes, l'application est en ligne.
5. **Share** (en haut à droite de l'application) → rendez-la privée et invitez vos collègues par
   e-mail. Community Cloud ne permet qu'une seule application privée par espace de travail.

À chaque nouvelle prévision (commit de la tâche du matin), l'application se met à jour d'elle-même.

## Fonctionnement quotidien

| Heure (Paris) | Ce qui se passe |
|---|---|
| ~ 9 h 35 | GitHub Actions lance `tache_matin.py` (l'heure exacte peut varier de quelques minutes) |
| | téléchargement d'éCO2mix temps réel (sans clé) et des prix ENTSO-E (jeton) |
| | prévision émise à 9 h, archivée dans `previsions/historique.csv`, commit dans le dépôt |
| ~ 9 h 45 | l'application affiche la nouvelle prévision |

La tâche tolère jusqu'à 3 heures manquantes juste avant 9 h (dernière valeur reprise), car les
toutes dernières mesures temps réel sont parfois publiées avec retard.

## En cas de problème

- **Tâche en rouge dans Actions** : ouvrez-la pour lire le message (données manquantes, jeton
  ENTSO-E absent ou expiré, API ODRÉ indisponible). Relancez avec **Run workflow**.
- **« La prévision du jour n'est pas encore disponible »** : la tâche n'a pas encore tourné, ou a échoué.
- **Réentraîner le modèle** : dans le notebook, puis remplacez `modele_deploye/` et poussez sur GitHub.
  Si l'onglet Historique montre une erreur qui remonte durablement vers celle de la référence J-7,
  c'est le signal.
- **Application en veille** : sans visite pendant quelques jours, Community Cloud la met en veille ;
  un clic sur « Wake up » la relance.
