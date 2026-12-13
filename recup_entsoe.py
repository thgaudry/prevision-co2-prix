"""
Récupération des données ENTSO-E Transparency Platform pour la France (zone 10YFR-RTE------C) :
  - prix day-ahead                        (documentType A44)            → prix_entsoe.csv
  - prévision J-1 éolien terrestre / mer   (A69, psrType B19 / B18)
    et solaire                            (A69, psrType B16)            → previsions_entsoe.csv
  - prévision J-1 de consommation          (A65, processType A01)

Prérequis :
  1. Compte sur https://transparency.entsoe.eu, puis demander l'accès API
     (« Restful API access » par e-mail au support ENTSO-E), et générer le jeton
     dans « My Account Settings ».
  2. Dans le fichier .env (à côté des identifiants RTE) :  ENTSOE_TOKEN=votre_jeton
  3. pip install requests pandas python-dotenv

Utilisation :
  python recup_entsoe.py --debut 2022-01-01 --sortie data_ref        # historique
  python recup_entsoe.py --jours 10 --sortie data_live                # mise à jour quotidienne

Formats de sortie (heure UTC, pas horaire) :
  prix_entsoe.csv        datetime_utc;prix_eur_mwh;qualite;source   (même format qu'Ember)
  previsions_entsoe.csv  datetime_utc;prev_eolien_terrestre_mw;prev_eolien_mer_mw;
                         prev_solaire_mw;prev_conso_entsoe_mw
Depuis octobre 2025, le marché day-ahead est au pas de 15 min : les prix sont moyennés à l'heure.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

URL = "https://web-api.tp.entsoe.eu/api"
FR = "10YFR-RTE------C"
SOURCE = "ENTSO-E Transparency Platform"

REQUETES = {
    "prix": {"documentType": "A44", "in_Domain": FR, "out_Domain": FR,
             "contract_MarketAgreement.type": "A01"},
    "prev_eolien_terrestre_mw": {"documentType": "A69", "processType": "A01",
                                 "in_Domain": FR, "psrType": "B19"},
    "prev_eolien_mer_mw": {"documentType": "A69", "processType": "A01",
                           "in_Domain": FR, "psrType": "B18"},
    "prev_solaire_mw": {"documentType": "A69", "processType": "A01",
                        "in_Domain": FR, "psrType": "B16"},
    "prev_conso_entsoe_mw": {"documentType": "A65", "processType": "A01",
                             "outBiddingZone_Domain": FR},
}

RESOLUTIONS = {"PT15M": 15, "PT30M": 30, "PT60M": 60}


def nom_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def enfant(el, nom):
    for c in el:
        if nom_local(c.tag) == nom:
            return c
    return None


def enfants(el, nom):
    return [c for c in el if nom_local(c.tag) == nom]


def lire_xml(texte: str) -> list[tuple[pd.Timestamp, float, int]]:
    """Renvoie [(horodatage UTC, valeur, résolution en minutes)]."""
    racine = ET.fromstring(texte)
    if nom_local(racine.tag) == "Acknowledgement_MarketDocument":
        return []  # « No matching data found » ou erreur de requête
    points = []
    for ts in enfants(racine, "TimeSeries"):
        for per in enfants(ts, "Period"):
            ti = enfant(per, "timeInterval")
            debut = pd.Timestamp(enfant(ti, "start").text)
            fin = pd.Timestamp(enfant(ti, "end").text)
            res = RESOLUTIONS.get(enfant(per, "resolution").text)
            if res is None:
                continue
            n = int((fin - debut) / pd.Timedelta(minutes=res))
            valeurs = {}
            for pt in enfants(per, "Point"):
                pos = int(enfant(pt, "position").text)
                v = enfant(pt, "price.amount")
                if v is None:
                    v = enfant(pt, "quantity")
                valeurs[pos] = float(v.text)
            # Courbe « A03 » : une position absente reprend la valeur précédente
            dernier = None
            for pos in range(1, n + 1):
                dernier = valeurs.get(pos, dernier)
                if dernier is not None:
                    points.append((debut + pd.Timedelta(minutes=res * (pos - 1)), dernier, res))
    return points


def vers_horaire(points) -> pd.Series:
    if not points:
        return pd.Series(dtype=float)
    df = pd.DataFrame(points, columns=["t", "v", "res"])
    df["t"] = pd.to_datetime(df["t"], utc=True)
    df["h"] = df["t"].dt.floor("h")
    # si plusieurs résolutions coexistent pour une heure, on garde la plus fine
    df = df[df["res"] == df.groupby("h")["res"].transform("min")]
    return df.groupby("h")["v"].mean()


def recuperer(jeton, params, debut, fin, pas_jours=30) -> pd.Series:
    morceaux, cur = [], debut
    while cur < fin:
        nxt = min(cur + timedelta(days=pas_jours), fin)
        q = {**params, "securityToken": jeton,
             "periodStart": cur.strftime("%Y%m%d%H%M"), "periodEnd": nxt.strftime("%Y%m%d%H%M")}
        for essai in range(4):
            try:
                r = requests.get(URL, params=q, timeout=90)
            except requests.exceptions.RequestException as e:
                print(f"  ! réseau ({e}), nouvel essai", file=sys.stderr)
                time.sleep(5 * (essai + 1)); continue
            if r.status_code == 401:
                sys.exit("Jeton ENTSO-E refusé (401) : vérifiez ENTSOE_TOKEN et que l'accès API est activé.")
            if r.status_code == 429:
                time.sleep(30); continue
            if r.status_code in (200, 400):   # 400 = souvent « pas de données » au format XML
                morceaux.append(vers_horaire(lire_xml(r.text)))
                break
            print(f"  ! HTTP {r.status_code} {cur:%Y-%m-%d} : {r.text[:200]}", file=sys.stderr)
            time.sleep(5)
        cur = nxt
        time.sleep(0.3)
    if not morceaux:
        return pd.Series(dtype=float)
    s = pd.concat(morceaux)
    return s[~s.index.duplicated(keep="last")].sort_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--debut", help="AAAA-MM-JJ (défaut : --jours avant aujourd'hui)")
    p.add_argument("--fin", help="AAAA-MM-JJ (défaut : après-demain, pour inclure les prix publiés)")
    p.add_argument("--jours", type=int, default=10)
    p.add_argument("--sortie", default="data_live")
    a = p.parse_args()

    jeton = os.environ.get("ENTSOE_TOKEN")
    if not jeton:
        sys.exit("Définissez ENTSOE_TOKEN dans le fichier .env (voir l'en-tête du script).")

    auj = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    fin = (datetime.fromisoformat(a.fin).replace(tzinfo=timezone.utc) if a.fin
           else auj + timedelta(days=2))
    debut = (datetime.fromisoformat(a.debut).replace(tzinfo=timezone.utc) if a.debut
             else auj - timedelta(days=a.jours))
    os.makedirs(a.sortie, exist_ok=True)

    series = {}
    for nom, params in REQUETES.items():
        print(f"{nom} : {debut:%Y-%m-%d} → {fin:%Y-%m-%d}")
        series[nom] = recuperer(jeton, params, debut, fin)
        s = series[nom]
        print(f"   {len(s):,} heures" + (f", jusqu'au {s.index.max()}" if len(s) else " (aucune donnée)"))

    prix = series.pop("prix")
    if len(prix):
        out = pd.DataFrame({"datetime_utc": prix.index.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "prix_eur_mwh": prix.round(2).values, "qualite": "ok", "source": SOURCE})
        out.to_csv(os.path.join(a.sortie, "prix_entsoe.csv"), sep=";", index=False)

    prev = pd.DataFrame(series)
    if len(prev):
        prev.insert(0, "datetime_utc", prev.index.strftime("%Y-%m-%dT%H:%M:%SZ"))
        prev.round(0).to_csv(os.path.join(a.sortie, "previsions_entsoe.csv"), sep=";", index=False)
    print(f"\nFichiers écrits dans « {a.sortie} ».")


if __name__ == "__main__":
    main()
