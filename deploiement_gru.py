"""
Fonctions de déploiement du GRU entraîné dans le notebook : chargement, prévision à 48 h, graphique.

Le dossier « modele_deploye » contient ce qu'a enregistré le notebook :
  model_gru.keras      le modèle
  parametres.json      la normalisation et les variables (indissociables du modèle)

Utilisé par predire_gru.py (ligne de commande) et utilisable depuis un notebook :
  from deploiement_gru import charger_modele, predire_48h, tracer_48h
"""

from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from preparation_donnees import chemin, construire_table

FUSEAU = "Europe/Paris"


def charger_modele(dossier="modele_deploye"):
    import keras
    dossier = chemin(dossier)
    model = keras.models.load_model(os.path.join(dossier, "model_gru.keras"), compile=False)
    with open(os.path.join(dossier, "parametres.json"), encoding="utf-8") as f:
        P = json.load(f)
    return model, P


def normaliser_avec(df, P):
    out = df[P["features"]].copy()
    for v in P["num"]:
        out[v] = (df[v] - P["moyenne"][v]) / P["ecart_type"][v]
    out["prix"] = np.arcsinh((df["prix"] - P["med_prix"]) / P["mad_prix"])
    return out


def bornes_prevision(P, dossier_donnees="data_ref"):
    """Première et dernière heure d'émission possibles (heure de Paris)."""
    df = construire_table(dossier_donnees)
    debut = df["co2"].first_valid_index() + pd.Timedelta(hours=P["lookback"])
    fin = df["co2"].last_valid_index() + pd.Timedelta(hours=1)
    return debut.tz_convert(FUSEAU), fin.tz_convert(FUSEAU)


def lire_date(texte, heure_defaut=9):
    """Accepte « 15/06/2026 », « 15/06/2026 9h », « 15/06/2026 14:00 », « 2026-06-15 14:00 »."""
    t = texte.strip().lower().replace("à", " ")
    t = re.sub(r"(\d{1,2})\s*h\s*(\d{2})?", lambda m: f"{m.group(1)}:{m.group(2) or '00'}", t)
    d = pd.to_datetime(t, dayfirst=not re.match(r"^\d{4}-", t))
    if not re.search(r"\d:\d", t):                  # pas d'heure saisie → 9 h
        d = d.replace(hour=heure_defaut, minute=0)
    return d.tz_localize(FUSEAU).floor("h")


def _meilleures(score, part=0.25):
    """True pour les `part` × 48 heures au score le plus bas (exactement 12 h sur 48, même en cas d'égalité)."""
    n = int(round(len(score) * part))
    garde = np.zeros(len(score), bool)
    garde[np.argsort(score, kind="stable")[:n]] = True
    return garde


def predire_48h(model, P, t0=None, dossier_donnees="data_ref", poids_co2=0.5, combler=0):
    """Prévision à 48 h émise à t0 (Timestamp ou texte en heure de Paris).
    Sans t0 : à partir de l'heure qui suit la dernière mesure de CO2. Renvoie un DataFrame de 48 lignes.
    combler : nombre d'heures manquantes tolérées juste avant t0 (reprise de la dernière valeur),
    utile en exploitation quand la toute dernière heure n'est pas encore publiée."""
    L, H = P["lookback"], P["horizon"]
    df = construire_table(dossier_donnees)
    if t0 is None:
        t0 = df["co2"].last_valid_index() + pd.Timedelta(hours=1)
    else:
        t0 = pd.Timestamp(t0)
        t0 = (t0.tz_localize(FUSEAU) if t0.tzinfo is None else t0).floor("h").tz_convert("UTC")
    df = construire_table(dossier_donnees, fin=t0 + pd.Timedelta(hours=H))   # ajoute les heures futures
    i0 = df.index.get_loc(t0)

    xdf = normaliser_avec(df, P).iloc[i0 - L:i0]
    if combler:
        xdf = xdf.ffill(limit=combler)
    x = xdf.to_numpy(np.float32)
    if len(x) < L or np.isnan(x).any():
        raise ValueError(f"Données manquantes dans les {L} h avant le "
                         f"{t0.tz_convert(FUSEAU):%d/%m/%Y %Hh} : mettez à jour data_ref.")
    y = model.predict(x[None], verbose=0)[0]                                   # (48, 2) normalisé
    co2 = y[:, 0] * P["ecart_type"]["co2"] + P["moyenne"]["co2"]
    prix = np.sinh(y[:, 1]) * P["mad_prix"] + P["med_prix"]

    fut = df.iloc[i0:i0 + H]
    heures = fut.index.tz_convert(FUSEAU)
    # prix day-ahead déjà publiés (J, et J+1 après 13 h) : on prend le vrai prix
    publie = (heures.normalize() <= heures[0].normalize() + pd.Timedelta(days=int(heures[0].hour >= 13))) \
        & fut["prix"].notna().to_numpy()
    prix = np.where(publie, fut["prix"].to_numpy(), prix)

    z = lambda v: (v - v.mean()) / (v.std() or 1)
    score = poids_co2 * z(co2) + (1 - poids_co2) * z(prix)
    return pd.DataFrame({
        "heure": heures, "co2_prevu_g_kwh": co2.round(1), "prix_prevu_eur_mwh": prix.round(2),
        "prix_publie": publie, "creneau_favorable": _meilleures(score, 0.25),
        "co2_reel": fut["co2"].to_numpy(), "prix_reel": fut["prix"].to_numpy()})


def tracer_48h(res, chemin_png=None, afficher=True, retourner=False):
    """Graphique CO2 + prix sur 48 h ; enregistré si chemin_png, affiché si afficher,
    renvoyé (figure matplotlib, pour Streamlit) si retourner."""
    import matplotlib
    if not afficher:
        matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    for ax, col, reel, nom, unite in [(axes[0], "co2_prevu_g_kwh", "co2_reel", "Taux de CO₂", "g/kWh"),
                                      (axes[1], "prix_prevu_eur_mwh", "prix_reel", "Prix spot", "€/MWh")]:
        ax.plot(res["heure"], res[col], color="darkorange", lw=2.5, marker="s", markersize=3, label="Prévision GRU")
        if res[reel].notna().any():
            ax.plot(res["heure"], res[reel], color="steelblue", lw=1.5, ls="--", label="Réel")
        ax.fill_between(res["heure"], 0, 1, where=res["creneau_favorable"], transform=ax.get_xaxis_transform(),
                        color="green", alpha=0.12, label="Créneau favorable")
        for m in res["heure"][res["heure"].dt.hour == 0]:
            ax.axvline(m, color="black", lw=0.8, alpha=0.4)
        ax.set_ylabel(f"{nom} ({unite})", fontweight="bold"); ax.grid(alpha=0.3); ax.legend(loc="upper left")
    axes[0].set_title(f"Prévision à 48 h émise le {res['heure'].iloc[0]:%d/%m/%Y à %H:%M}",
                      fontsize=14, fontweight="bold")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh", tz=res["heure"].dt.tz))
    fig.tight_layout()
    if chemin_png:
        fig.savefig(chemin_png, dpi=120)
    if retourner:
        return fig
    if afficher:
        plt.show()
    plt.close(fig)
