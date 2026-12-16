"""
Tâche quotidienne : mise à jour des données, prévision à 48 h émise à 9 h, archivage.
Lancée chaque matin par GitHub Actions (.github/workflows/prevision_quotidienne.yml).

  python tache_matin.py                       met à jour les données puis prévoit aujourd'hui 9 h
  python tache_matin.py --sans-maj            prévoit sans télécharger (data_ref déjà à jour)
  python tache_matin.py --date 2026-11-20     prévision d'un autre jour (9 h)
  python tache_matin.py --sans-maj --rejouer 2026-03-06 2026-11-28
                                              remplit l'historique avec les prévisions de 9 h passées
                                              (à faire une fois, en local, avant la mise en ligne)

Archive : previsions/historique.csv (une ligne par heure prévue, une prévision par jour).
Code de sortie 1 en cas d'échec, pour que GitHub Actions le signale.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pandas as pd  # noqa: E402

from deploiement_gru import FUSEAU, charger_modele, predire_48h  # noqa: E402
from preparation_donnees import DOSSIER_SCRIPT  # noqa: E402

ARCHIVE = "previsions/historique.csv"
COLONNES = ["emission", "heure", "horizon_h", "co2_prevu_g_kwh", "prix_prevu_eur_mwh",
            "prix_publie", "creneau_favorable", "calcule_le"]


def archiver(lignes: pd.DataFrame, fichier: str):
    os.makedirs(os.path.dirname(fichier), exist_ok=True)
    if os.path.exists(fichier):
        lignes = pd.concat([pd.read_csv(fichier, sep=";"), lignes], ignore_index=True)
    lignes = lignes.drop_duplicates(["emission", "horizon_h"], keep="last").sort_values(["emission", "horizon_h"])
    lignes[COLONNES].to_csv(fichier, sep=";", index=False)


def prevoir(model, P, t0: pd.Timestamp, donnees: str, combler: int) -> pd.DataFrame:
    res = predire_48h(model, P, t0, donnees, poids_co2=0.5, combler=combler)
    return pd.DataFrame({
        "emission": t0.isoformat(),
        "heure": res["heure"].map(lambda h: h.isoformat()),
        "horizon_h": range(1, len(res) + 1),
        "co2_prevu_g_kwh": res["co2_prevu_g_kwh"],
        "prix_prevu_eur_mwh": res["prix_prevu_eur_mwh"],
        "prix_publie": res["prix_publie"].astype(int),
        "creneau_favorable": res["creneau_favorable"].astype(int),
        "calcule_le": datetime.now().astimezone().isoformat(timespec="seconds"),
    })


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=None, help="jour de la prévision (défaut : aujourd'hui)")
    p.add_argument("--heure", type=int, default=9)
    p.add_argument("--rejouer", nargs=2, metavar=("DEBUT", "FIN"), help="prévisions passées, une par jour")
    p.add_argument("--sans-maj", action="store_true", help="ne pas télécharger les données récentes")
    p.add_argument("--combler", type=int, default=3,
                   help="heures manquantes tolérées juste avant l'émission (défaut 3)")
    p.add_argument("--modele", default="modele_deploye")
    p.add_argument("--donnees", default="data_ref")
    a = p.parse_args()

    if not a.sans_maj:
        from mise_a_jour_donnees import mettre_a_jour
        mettre_a_jour(a.donnees)

    model, P = charger_modele(a.modele)
    fichier = os.path.join(DOSSIER_SCRIPT, ARCHIVE)

    if a.rejouer:
        jours = pd.date_range(a.rejouer[0], a.rejouer[1], freq="D")
        combler = 0                                  # historique : pas de comblement
    else:
        if a.date:
            jours = [pd.Timestamp(a.date)]
        else:
            maintenant = pd.Timestamp.now(tz=FUSEAU)
            jour = maintenant.normalize().tz_localize(None)
            if maintenant.hour < a.heure:                # lancé avant 9 h : la prévision du jour n'existe pas encore
                jour -= pd.Timedelta(days=1)
                print(f"Avant {a.heure} h : prévision de la veille ({jour:%d/%m/%Y}).")
            jours = [jour]
        combler = a.combler

    toutes, echecs = [], 0
    for j in jours:
        t0 = pd.Timestamp(j).replace(hour=a.heure).tz_localize(FUSEAU)
        try:
            toutes.append(prevoir(model, P, t0, a.donnees, combler))
            if len(jours) == 1:
                r = toutes[-1]
                print(f"Prévision du {t0:%d/%m/%Y à %Hh} : CO2 moyen {r['co2_prevu_g_kwh'].mean():.1f} g/kWh, "
                      f"prix moyen {r['prix_prevu_eur_mwh'].mean():.1f} €/MWh")
        except (ValueError, KeyError) as e:
            echecs += 1
            print(f"✗ {t0:%d/%m/%Y %Hh} : {e}", file=sys.stderr)

    if toutes:
        archiver(pd.concat(toutes, ignore_index=True), fichier)
        print(f"{len(toutes)} prévision(s) archivée(s) dans {fichier}")
    sys.exit(1 if not toutes else 0)


if __name__ == "__main__":
    main()
