"""
Lecture et mise en forme des données sources (module commun du projet GRU CO2 / prix).

Sources attendues dans data_ref/ :
  - co2_france_eco2mix_v1.csv               éCO2mix horaire UTC : taux de CO2, consommation,
                                            prévisions de consommation J-1 et J (définitif,
                                            consolidé puis temps réel)
  - prix_spot_france_ember_v1.csv           prix spot day-ahead (historique Ember)
  - GUI_ENERGY_PRICES_*.csv                 exports ENTSO-E Transparency (prix day-ahead au pas
                                            15 min) : prolongent Ember et sont prioritaires
                                            sur la période commune (valeurs identiques)

Produit une table horaire (index UTC) :
  co2, conso, prev_conso_j1, prev_conso_j, prix  + variables calendaires
  (h_sin, h_cos, js_sin, js_cos, an_sin, an_cos, ferie, jour_local, heure_locale)

Utilisation :
  - en module :  from preparation_donnees import construire_table
  - en script :  python preparation_donnees.py      → data_prep/table_horaire.csv + rapport_qualite.txt

La normalisation et les séquences sont faites dans donnees_gru_keras.py.
"""

from __future__ import annotations

import argparse
import glob
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

FUSEAU = "Europe/Paris"
PARIS = FUSEAU
DOSSIER_SCRIPT = os.path.dirname(os.path.abspath(__file__))
DOSSIER_DONNEES = "data_ref"

FICHIER_CO2 = "co2_france_eco2mix_v1.csv"
FICHIER_EMBER = "prix_spot_france_ember_v1.csv"
MOTIF_ENTSOE = "GUI_ENERGY_PRICES_*.csv"
# Fichiers alimentés chaque matin par mise_a_jour_donnees.py (mêmes formats, prioritaires)
FICHIER_CO2_RECENT = "co2_recent.csv"
FICHIER_PRIX_RECENT = "prix_recent.csv"

COLONNES_CO2 = {
    "co2_g_kwh": "co2",
    "consommation_mw": "conso",
    "prevision_conso_j1_mw": "prev_conso_j1",
    "prevision_conso_j_mw": "prev_conso_j",
}
VARS_CAL = ["h_sin", "h_cos", "js_sin", "js_cos", "an_sin", "an_cos", "ferie"]


def chemin(p: str | None) -> str | None:
    """Chemin relatif : cherché depuis le dossier courant, puis à côté de ce script, puis dans
    le dossier parent (structure Drive : Projet_GRU_tf/ et data_ref/ au même niveau).
    VS Code ou Colab lancent souvent les scripts depuis un autre dossier."""
    if p is None or os.path.isabs(p) or os.path.exists(p):
        return p
    for base in (DOSSIER_SCRIPT, os.path.dirname(DOSSIER_SCRIPT)):
        if os.path.exists(os.path.join(base, p)):
            return os.path.join(base, p)
    return os.path.join(DOSSIER_SCRIPT, p)


# --------------------------------------------------------------------------------------
# Lecture des sources
# --------------------------------------------------------------------------------------
def lire_co2(dossier: str, rapport: list | None = None) -> pd.DataFrame:
    f = os.path.join(dossier, FICHIER_CO2)
    if not os.path.exists(f):
        raise FileNotFoundError(f"Fichier introuvable : {os.path.abspath(f)}")
    e = pd.read_csv(f, sep=";")
    f_recent = os.path.join(dossier, FICHIER_CO2_RECENT)
    if os.path.exists(f_recent):                                 # données temps réel récentes
        e = pd.concat([e, pd.read_csv(f_recent, sep=";")], ignore_index=True)
    e["t"] = pd.to_datetime(e["datetime_utc"], utc=True)
    e = e.set_index("t").sort_index(kind="stable")
    e = e[~e.index.duplicated(keep="last")]                      # le fichier récent l'emporte

    df = e[list(COLONNES_CO2)].rename(columns=COLONNES_CO2).apply(pd.to_numeric, errors="coerce")
    df.loc[e["qualite"] == "manquant"] = np.nan              # heures absentes chez RTE
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="1h", tz="UTC"))

    if rapport is not None:
        q = e["qualite"].value_counts().to_dict()
        nat = e.groupby("nature").apply(lambda g: f"{g.index.min():%d/%m/%Y} → {g.index.max():%d/%m/%Y}")
        rapport.append(f"CO2 éCO2mix : {len(df):,} heures, du {df.index.min()} au {df.index.max()} (UTC)")
        rapport.append(f"   qualité : {q}")
        for k, v in nat.items():
            rapport.append(f"   {k} : {v}")
    return df


def lire_prix(dossier: str, rapport: list | None = None) -> pd.Series:
    morceaux = []

    f = os.path.join(dossier, FICHIER_EMBER)
    if os.path.exists(f):
        e = pd.read_csv(f, sep=";")
        e["t"] = pd.to_datetime(e["datetime_utc"], utc=True)
        if "qualite" in e.columns:
            e.loc[e["qualite"] != "ok", "prix_eur_mwh"] = np.nan
        s = e.set_index("t")["prix_eur_mwh"].sort_index()
        ember = s[~s.index.duplicated()].resample("1h").mean()
        morceaux.append(("Ember", ember))

    fs = sorted(glob.glob(os.path.join(dossier, MOTIF_ENTSOE)))
    if fs:
        g = pd.concat([pd.read_csv(x) for x in fs], ignore_index=True)
        g["t"] = pd.to_datetime(g["MTU (UTC)"].str.slice(0, 19), format="%d/%m/%Y %H:%M:%S", utc=True)
        g["p"] = pd.to_numeric(g["Day-ahead Price (EUR/MWh)"], errors="coerce")
        g = g.drop_duplicates("t", keep="last").set_index("t").sort_index()
        entsoe = g["p"].resample("1h").mean()                   # 15 min → horaire
        morceaux.append(("ENTSO-E", entsoe))

    f = os.path.join(dossier, FICHIER_PRIX_RECENT)
    if os.path.exists(f):                                        # prix du jour (ENTSO-E API)
        r = pd.read_csv(f, sep=";")
        r["t"] = pd.to_datetime(r["datetime_utc"], utc=True)
        s = r.set_index("t")["prix_eur_mwh"].sort_index()
        morceaux.append(("récents", s[~s.index.duplicated(keep="last")].resample("1h").mean()))

    if not morceaux:
        raise FileNotFoundError(f"Aucun fichier de prix ({FICHIER_EMBER} ou {MOTIF_ENTSOE}) dans {dossier}")

    prix = None
    for nom, s in reversed(morceaux):        # le plus récent prioritaire : récents > ENTSO-E > Ember
        prix = s if prix is None else prix.combine_first(s)
    if rapport is not None:
        for nom, s in morceaux:
            s = s.dropna()
            rapport.append(f"Prix {nom} : {len(s):,} heures, du {s.index.min()} au {s.index.max()}")
        if len(morceaux) >= 2:
            com = pd.concat([m[1] for m in morceaux[:2]], axis=1).dropna()
            if len(com):
                ec = (com.iloc[:, 0] - com.iloc[:, 1]).abs()
                rapport.append(f"   Ember vs ENTSO-E sur {len(com):,} h communes : écart moyen "
                               f"{ec.mean():.3f} €/MWh, max {ec.max():.2f}")
    return prix.rename("prix")


# --------------------------------------------------------------------------------------
# Calendrier
# --------------------------------------------------------------------------------------
def paques(a: int) -> date:
    b, c = a // 100, a % 100
    h = (19 * (a % 19) + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    l = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = ((a % 19) + 11 * h + 22 * l) // 451
    return date(a, (h + l - 7 * m + 114) // 31, (h + l - 7 * m + 114) % 31 + 1)


def jours_feries(annees) -> set:
    s = set()
    for a in annees:
        p = paques(a)
        s |= {date(a, 1, 1), date(a, 5, 1), date(a, 5, 8), date(a, 7, 14), date(a, 8, 15),
              date(a, 11, 1), date(a, 11, 11), date(a, 12, 25),
              p + timedelta(1), p + timedelta(39), p + timedelta(50)}
    return s


def ajouter_calendrier(df: pd.DataFrame) -> pd.DataFrame:
    loc = df.index.tz_convert(FUSEAU)
    df["h_sin"], df["h_cos"] = np.sin(2 * np.pi * loc.hour / 24), np.cos(2 * np.pi * loc.hour / 24)
    df["js_sin"], df["js_cos"] = np.sin(2 * np.pi * loc.dayofweek / 7), np.cos(2 * np.pi * loc.dayofweek / 7)
    df["an_sin"] = np.sin(2 * np.pi * loc.dayofyear / 365.25)
    df["an_cos"] = np.cos(2 * np.pi * loc.dayofyear / 365.25)
    feries = jours_feries(range(loc.year.min(), loc.year.max() + 1))
    df["ferie"] = np.array([d in feries for d in loc.date], dtype=float)
    df["jour_local"] = (pd.to_datetime(loc.date) - pd.Timestamp("2000-01-01")).days
    df["heure_locale"] = loc.hour
    return df


# --------------------------------------------------------------------------------------
# Table horaire complète
# --------------------------------------------------------------------------------------
def construire_table(dossier: str = DOSSIER_DONNEES, fin: pd.Timestamp | None = None,
                     rapport: list | None = None) -> pd.DataFrame:
    """Table horaire UTC. `fin` prolonge l'index (heures futures sans mesure, pour la prévision)."""
    dossier = chemin(dossier)
    co2 = lire_co2(dossier, rapport)
    prix = lire_prix(dossier, rapport)

    debut = co2.index.min()
    dernier = max(co2.index.max(), prix.dropna().index.max())
    if fin is not None:
        dernier = max(dernier, pd.Timestamp(fin).tz_convert("UTC"))
    idx = pd.date_range(debut, dernier, freq="1h", tz="UTC")
    df = co2.reindex(idx).join(prix, how="left")

    avant = df.isna().sum()
    df = df.interpolate(limit=3, limit_area="inside")          # trous ≤ 3 h entre deux mesures
    if rapport is not None:
        bouche = (avant - df.isna().sum())[lambda s: s > 0]
        if len(bouche):
            rapport.append("Valeurs interpolées (trous ≤ 3 h) : "
                           + ", ".join(f"{k}={v}" for k, v in bouche.items()))
        fin_co2 = df["co2"].last_valid_index()
        rapport.append(f"Table : {len(df):,} heures ; CO2 mesuré jusqu'au {fin_co2}, "
                       f"prix connus jusqu'au {df['prix'].last_valid_index()}")
    return ajouter_calendrier(df)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entree", default=DOSSIER_DONNEES)
    p.add_argument("--sortie", default="data_prep")
    a = p.parse_args()
    sortie = a.sortie if os.path.isabs(a.sortie) else os.path.join(DOSSIER_SCRIPT, a.sortie)
    os.makedirs(sortie, exist_ok=True)

    rapport: list[str] = []
    table = construire_table(a.entree, rapport=rapport)
    table.to_csv(os.path.join(sortie, "table_horaire.csv"), index_label="t_utc",
                 sep=";", decimal=",", float_format="%.6g")
    txt = "\n".join(rapport)
    with open(os.path.join(sortie, "rapport_qualite.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    print(f"\n→ {os.path.join(sortie, 'table_horaire.csv')}")


if __name__ == "__main__":
    main()
