"""
Mise à jour quotidienne des données récentes (appelée par tache_matin.py, ou seule).

  data_ref/co2_recent.csv   éCO2mix national temps réel (ODRÉ, sans clé) : CO2, consommation,
                            prévisions J-1 et J, au pas horaire UTC, même format que
                            co2_france_eco2mix_v1.csv
  data_ref/prix_recent.csv  prix day-ahead France (ENTSO-E, jeton ENTSOE_TOKEN), format Ember

Les fichiers historiques (co2_france_eco2mix_v1.csv, prix Ember, GUI_ENERGY_PRICES_*.csv) ne sont
pas modifiés : preparation_donnees.py lit les fichiers « recent » en plus, et ils sont prioritaires.
On ne garde que les JOURS_CONSERVES derniers jours, pour que le dépôt GitHub reste léger.

Utilisation :  python mise_a_jour_donnees.py            (10 derniers jours)
               python mise_a_jour_donnees.py --jours 30
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from preparation_donnees import FICHIER_CO2_RECENT, FICHIER_PRIX_RECENT, chemin

URL_ODRE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-national-tr/exports/csv"
CHAMPS_ODRE = {"taux_co2": "co2_g_kwh", "consommation": "consommation_mw",
               "prevision_j1": "prevision_conso_j1_mw", "prevision_j": "prevision_conso_j_mw"}
JOURS_CONSERVES = 60


def fusionner(chemin_csv: str, nouveau: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les nouvelles lignes (prioritaires) et ne garde que les derniers jours."""
    if os.path.exists(chemin_csv):
        ancien = pd.read_csv(chemin_csv, sep=";")
        nouveau = pd.concat([ancien, nouveau], ignore_index=True)
    nouveau["t"] = pd.to_datetime(nouveau["datetime_utc"], utc=True)
    nouveau = nouveau.drop_duplicates("t", keep="last").sort_values("t")
    limite = nouveau["t"].max() - pd.Timedelta(days=JOURS_CONSERVES)
    nouveau = nouveau[nouveau["t"] >= limite].drop(columns="t")
    nouveau.to_csv(chemin_csv, sep=";", index=False)
    return nouveau


def maj_co2(dossier: str, jours: int) -> int:
    debut = (datetime.now(timezone.utc) - timedelta(days=jours)).strftime("%Y-%m-%d")
    params = {"select": "date_heure," + ",".join(CHAMPS_ODRE), "where": f"date_heure >= date'{debut}'",
              "timezone": "UTC", "delimiter": ";", "limit": -1}
    r = requests.get(URL_ODRE, params=params, timeout=120)
    r.raise_for_status()
    q = pd.read_csv(io.StringIO(r.text), sep=";")
    if q.empty:
        raise RuntimeError("ODRÉ n'a renvoyé aucune donnée éCO2mix temps réel.")
    q["t"] = pd.to_datetime(q["date_heure"], utc=True)
    q = q.set_index("t").sort_index()
    for c in CHAMPS_ODRE:
        q[c] = pd.to_numeric(q[c], errors="coerce")

    # Pas de 15 min → horaire (moyenne sur l'heure UTC), comme le fichier historique
    h = q[list(CHAMPS_ODRE)].resample("1h").mean()
    n_co2 = q["taux_co2"].resample("1h").count()
    h = h[n_co2 > 0]
    n_co2 = n_co2[n_co2 > 0]
    # la dernière heure n'est gardée que si elle est complète (4 quarts d'heure)
    if len(h) and n_co2.iloc[-1] < 4:
        h, n_co2 = h.iloc[:-1], n_co2.iloc[:-1]

    out = h.rename(columns=CHAMPS_ODRE).round(1).reset_index(names="t")
    out.insert(0, "datetime_utc", out.pop("t").dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    out["qualite"] = ["ok" if n >= 4 else "partiel" for n in n_co2]
    out["nature"] = "temps réel"
    out["n_pas_co2"] = n_co2.to_numpy()
    fusionner(os.path.join(dossier, FICHIER_CO2_RECENT), out)
    print(f"CO2 temps réel : {len(out)} heures, jusqu'au {out['datetime_utc'].iloc[-1]}")
    return len(out)


def maj_prix(dossier: str, jours: int) -> int:
    jeton = os.environ.get("ENTSOE_TOKEN")
    if not jeton:
        print("⚠ ENTSOE_TOKEN absent : prix du jour non mis à jour (ajoutez le secret dans GitHub).")
        return 0
    from recup_entsoe import REQUETES, recuperer
    auj = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    s = recuperer(jeton, REQUETES["prix"], auj - timedelta(days=jours), auj + timedelta(days=2), pas_jours=30)
    if s.empty:
        print("⚠ ENTSO-E n'a renvoyé aucun prix.")
        return 0
    out = pd.DataFrame({"datetime_utc": s.index.strftime("%Y-%m-%dT%H:%M:%SZ"), "prix_eur_mwh": s.round(2).values,
                        "qualite": "ok", "source": "ENTSO-E API"})
    fusionner(os.path.join(dossier, FICHIER_PRIX_RECENT), out)
    print(f"Prix day-ahead : {len(out)} heures, jusqu'au {out['datetime_utc'].iloc[-1]}")
    return len(out)


def mettre_a_jour(dossier="data_ref", jours=10) -> bool:
    dossier = chemin(dossier)
    ok = True
    for nom, f in [("CO2", maj_co2), ("prix", maj_prix)]:
        try:
            f(dossier, jours)
        except Exception as e:                       # on continue : l'autre source peut suffire
            print(f"✗ Mise à jour {nom} impossible : {e}", file=sys.stderr)
            ok = False
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--donnees", default="data_ref")
    p.add_argument("--jours", type=int, default=10)
    a = p.parse_args()
    sys.exit(0 if mettre_a_jour(a.donnees, a.jours) else 1)
