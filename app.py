"""
Application Streamlit (Streamlit Community Cloud) : prévisions à 48 h du taux de CO2 et du prix spot.

Application légère : elle n'exécute pas le modèle. Elle lit les prévisions calculées chaque matin
par tache_matin.py (previsions/historique.csv) et les données mesurées (data_ref) pour comparer.

Lancement local :  streamlit run app.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st

from deploiement_gru import FUSEAU, tracer_48h
from preparation_donnees import DOSSIER_SCRIPT, construire_table

ARCHIVE = os.path.join(DOSSIER_SCRIPT, "previsions", "historique.csv")
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
jour_fr = lambda t: f"{JOURS[t.dayofweek]} {t:%d/%m}"

st.set_page_config(page_title="Prévision CO₂ et prix — 48 h", page_icon="⚡", layout="wide")


# ---------------------------------------------------------------- données (rafraîchies toutes les 30 min)
@st.cache_data(ttl=1800, show_spinner="Chargement des prévisions…")
def lire_archive() -> pd.DataFrame:
    a = pd.read_csv(ARCHIVE, sep=";")
    a["emission"] = pd.to_datetime(a["emission"], utc=True).dt.tz_convert(FUSEAU)
    a["heure"] = pd.to_datetime(a["heure"], utc=True).dt.tz_convert(FUSEAU)
    return a


@st.cache_data(ttl=1800, show_spinner="Chargement des mesures…")
def lire_mesures() -> pd.DataFrame:
    t = construire_table("data_ref")[["co2", "prix"]]
    t.index = t.index.tz_convert(FUSEAU)
    return t


def meilleures(score, part=0.25):
    garde = np.zeros(len(score), bool)
    garde[np.argsort(score, kind="stable")[:int(round(len(score) * part))]] = True
    return garde


def une_prevision(archive, mesures, emission, poids_co2):
    r = archive[archive["emission"] == emission].sort_values("horizon_h").copy()
    r = r.join(mesures, on="heure").rename(columns={"co2": "co2_reel", "prix": "prix_reel"})
    r["prix_publie"] = r["prix_publie"].astype(bool)
    z = lambda v: (v - v.mean()) / (v.std() or 1)
    score = poids_co2 * z(r["co2_prevu_g_kwh"].to_numpy()) + (1 - poids_co2) * z(r["prix_prevu_eur_mwh"].to_numpy())
    r["creneau_favorable"] = meilleures(score)
    return r.reset_index(drop=True)


def erreurs_par_prevision(archive, mesures):
    """MAE de chaque prévision archivée dont le réel est connu, et référence J-7."""
    a = archive.join(mesures, on="heure")
    j7 = mesures.copy()
    j7.index = j7.index + pd.Timedelta(days=7)
    a = a.join(j7.rename(columns={"co2": "co2_j7", "prix": "prix_j7"}), on="heure")
    lignes = []
    for e, g in a.groupby("emission"):
        if g["co2"].isna().any() or g["prix"].isna().any():
            continue                                  # réel pas encore entièrement connu
        inc = g["prix_publie"] == 0
        lignes.append({"emission": e,
                       "MAE CO₂ (g/kWh)": (g["co2_prevu_g_kwh"] - g["co2"]).abs().mean(),
                       "J-7 CO₂": (g["co2_j7"] - g["co2"]).abs().mean(),
                       "MAE prix (€/MWh)": (g["prix_prevu_eur_mwh"] - g["prix"])[inc].abs().mean(),
                       "J-7 prix": (g["prix_j7"] - g["prix"])[inc].abs().mean()})
    return pd.DataFrame(lignes).set_index("emission") if lignes else pd.DataFrame()


# ---------------------------------------------------------------- page
st.title("⚡ SobrIAté - Prévision à 48 h — taux de CO₂ et prix spot")
st.caption("Modèle GRU · France · signal commun aux bâtiments de Lyon, Paris et Nantes · prévision émise chaque jour à 9 h")

if not os.path.exists(ARCHIVE):
    st.error("Aucune prévision archivée (previsions/historique.csv). Lancez tache_matin.py.")
    st.stop()

archive, mesures = lire_archive(), lire_mesures()
emissions = sorted(archive["emission"].unique(), reverse=True)
derniere = emissions[0]
aujourdhui = pd.Timestamp.now(tz=FUSEAU).normalize()
if derniere.normalize() < aujourdhui:
    st.warning(f"La prévision du jour n'est pas encore disponible : dernière prévision le "
               f"{derniere:%d/%m/%Y à %Hh}. Elle est calculée chaque matin vers 9 h 30.")

with st.sidebar:
    st.header("Paramètres")
    emission = st.selectbox("Prévision émise le", emissions, index=0,
                            format_func=lambda e: f"{JOURS[e.dayofweek]} {e:%d/%m/%Y à %Hh}")
    poids = st.slider("Priorité des créneaux favorables", 0.0, 1.0, 0.5, 0.1, help="0 = prix seul · 1 = CO₂ seul")
    st.caption(f"CO₂ {poids:.0%} · prix {1 - poids:.0%}")
    st.divider()
    st.caption(f"{len(emissions)} prévisions archivées · mesures jusqu'au "
               f"{mesures['co2'].last_valid_index():%d/%m/%Y %Hh}")

onglet_prev, onglet_hist = st.tabs(["📈 Prévision", "📊 Historique et qualité"])

with onglet_prev:
    res = une_prevision(archive, mesures, emission, poids)
    reel_connu = res["co2_reel"].notna().all() and res["prix_reel"].notna().all()
    inc = ~res["prix_publie"]
    st.subheader(f"Prévision émise le {emission:%d/%m/%Y à %H:%M}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CO₂ moyen prévu", f"{res['co2_prevu_g_kwh'].mean():.1f} g/kWh")
    c2.metric("Prix moyen prévu", f"{res['prix_prevu_eur_mwh'].mean():.1f} €/MWh",
              help=f"{int(res['prix_publie'].sum())} heures déjà publiées sur 48")
    c3.metric("Créneaux favorables", f"{int(res['creneau_favorable'].sum())} h")
    if reel_connu:
        c4.metric("Erreur (réel connu)", f"{(res['co2_prevu_g_kwh'] - res['co2_reel']).abs().mean():.1f} g/kWh",
                  f"prix {(res['prix_prevu_eur_mwh'] - res['prix_reel'])[inc].abs().mean():.1f} €/MWh",
                  delta_color="off")
    else:
        c4.metric("Réel", "pas encore connu")

    st.pyplot(tracer_48h(res, afficher=False, retourner=True))

    gauche, droite = st.columns([1, 2])
    with gauche:
        st.markdown("**🟢 Créneaux favorables**")
        fav = res.loc[res["creneau_favorable"], ["heure", "co2_prevu_g_kwh", "prix_prevu_eur_mwh"]].copy()
        fav["heure"] = fav["heure"].map(lambda h: f"{jour_fr(h)} {h:%Hh}")
        st.dataframe(fav.rename(columns={"heure": "Heure", "co2_prevu_g_kwh": "CO₂ (g/kWh)",
                                         "prix_prevu_eur_mwh": "Prix (€/MWh)"}), hide_index=True)
    with droite:
        st.markdown("**Détail des 48 heures**")
        tab = res[["heure", "co2_prevu_g_kwh", "prix_prevu_eur_mwh", "prix_publie", "creneau_favorable",
                   "co2_reel", "prix_reel"]].copy()
        tab["heure"] = tab["heure"].dt.strftime("%d/%m %Hh")
        tab["prix_publie"] = np.where(tab["prix_publie"], "publié", "prévu")
        tab["creneau_favorable"] = np.where(tab["creneau_favorable"], "✔", "")
        tab = tab.rename(columns={"heure": "Heure", "co2_prevu_g_kwh": "CO₂ prévu", "prix_prevu_eur_mwh": "Prix prévu",
                                  "prix_publie": "Prix", "creneau_favorable": "Favorable",
                                  "co2_reel": "CO₂ réel", "prix_reel": "Prix réel"})
        if not reel_connu:
            tab = tab.drop(columns=["CO₂ réel", "Prix réel"])
        st.dataframe(tab, hide_index=True, height=360)

    export = res.drop(columns=["calcule_le"], errors="ignore").copy()
    export["heure"] = export["heure"].dt.strftime("%d/%m/%Y %H:%M")
    export["emission"] = export["emission"].dt.strftime("%d/%m/%Y %H:%M")
    st.download_button("⬇️ Télécharger cette prévision (CSV)",
                       export.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       file_name=f"prevision_{emission:%Y%m%d_%Hh}.csv", mime="text/csv")

with onglet_hist:
    err = erreurs_par_prevision(archive, mesures)
    if err.empty:
        st.info("Pas encore de prévision dont le réel est entièrement connu (il faut 48 h).")
    else:
        st.subheader(f"Qualité des {len(err)} prévisions dont le réel est connu")
        moy = err.mean()
        c1, c2 = st.columns(2)
        c1.metric("MAE CO₂ moyenne", f"{moy['MAE CO₂ (g/kWh)']:.2f} g/kWh",
                  f"{(moy['MAE CO₂ (g/kWh)'] / moy['J-7 CO₂'] - 1) * 100:+.0f} % vs J-7", delta_color="inverse")
        c2.metric("MAE prix moyenne (heures non publiées)", f"{moy['MAE prix (€/MWh)']:.2f} €/MWh",
                  f"{(moy['MAE prix (€/MWh)'] / moy['J-7 prix'] - 1) * 100:+.0f} % vs J-7", delta_color="inverse")

        glissant = err.rolling(7, min_periods=1).mean()
        glissant.index = glissant.index.tz_localize(None)
        st.markdown("**MAE CO₂ (moyenne glissante sur 7 prévisions)**")
        st.line_chart(glissant[["MAE CO₂ (g/kWh)", "J-7 CO₂"]])
        st.markdown("**MAE prix (moyenne glissante sur 7 prévisions)**")
        st.line_chart(glissant[["MAE prix (€/MWh)", "J-7 prix"]])
        st.caption("Si l'erreur du modèle remonte durablement vers celle de la référence J-7, "
                   "il est temps de le réentraîner avec les données récentes.")
        with st.expander("Détail par prévision"):
            d = err.round(2).copy()
            d.index = d.index.strftime("%d/%m/%Y %Hh")
            st.dataframe(d)
