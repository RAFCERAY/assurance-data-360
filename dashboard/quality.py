"""Controls for the four source tables of the insurance simulation."""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TableQuality:
    rows: int
    anomalies: int | None = None
    failed_by_rule: dict[str, int] | None = None
    reason: str | None = None

    @property
    def score(self) -> float | None:
        if self.anomalies is None:
            return None
        return (self.rows - self.anomalies) / self.rows * 100

    @property
    def score_label(self) -> str:
        score = self.score
        if score is None:
            return "Non calculable"
        rounded = round(score, 3)
        if self.anomalies and rounded == 100:
            return "< 100/100"
        return f"{rounded:g}".replace(".", ",") + "/100"


def _text(column: pd.Series) -> pd.Series:
    return column.astype("string").str.strip().replace("", pd.NA)


def _unique_id(ids: pd.Series) -> pd.Series:
    return ids.notna() & ~ids.duplicated(keep=False)


def _date(column: pd.Series) -> pd.Series:
    return pd.to_datetime(_text(column), format="%Y-%m-%d", errors="coerce")


def _nonnegative(column: pd.Series) -> pd.Series:
    return pd.to_numeric(column, errors="coerce").between(0, float("inf"), inclusive="left")


def _audit(
    table: str,
    frames: dict[str, pd.DataFrame],
    required: dict[str, set[str]],
    controls: Callable[[], dict[str, pd.Series]],
) -> TableQuality:
    frame = frames[table]
    for source, columns in required.items():
        missing = columns.difference(frames[source].columns)
        if missing:
            return TableQuality(len(frame), reason=f"Colonnes manquantes ({source}) : {', '.join(sorted(missing))}.")
        if frames[source].empty:
            return TableQuality(len(frame), reason=f"Table sans ligne ({source}).")

    checks = pd.DataFrame(controls(), index=frame.index).fillna(False).astype(bool)
    return TableQuality(
        rows=len(frame),
        anomalies=int((~checks.all(axis=1)).sum()),
        failed_by_rule={rule: int(failed) for rule, failed in (~checks).sum().items()},
    )


def evaluate_data_quality(
    clients: pd.DataFrame,
    interactions: pd.DataFrame,
    contrats: pd.DataFrame,
    sinistres: pd.DataFrame,
) -> dict[str, TableQuality]:
    """Score each table by the share of rows that pass every enabled control."""
    frames = {"Clients": clients, "Interactions": interactions, "Contrats": contrats, "Sinistres": sinistres}

    def known_client(client_ids: pd.Series) -> pd.Series:
        ids = _text(clients["client_id"])
        return _text(client_ids).isin(ids[_unique_id(ids)])

    def claim_controls() -> dict[str, pd.Series]:
        contract_ids = _text(contrats["contrat_id"])
        unique = _unique_id(contract_ids)
        reference = contrats.loc[unique].set_index(contract_ids[unique])
        matched_id = _text(sinistres["contrat_id"])
        client = _text(sinistres["client_id"])
        expected_client = matched_id.map(_text(reference["client_id"]))
        product = _text(sinistres["produit"])
        expected_product = matched_id.map(_text(reference["produit"]))
        claim_date = _date(sinistres["date_sinistre"])
        contract_date = matched_id.map(_date(reference["date_souscription"]))
        return {
            "Identifiant sinistre renseigné et unique": _unique_id(_text(sinistres["sinistre_id"])),
            "Client référencé dans la table Clients": known_client(client),
            "Contrat référencé dans la table Contrats": matched_id.isin(reference.index),
            "Client et produit cohérents avec le contrat": client.eq(expected_client) & product.eq(expected_product),
            "Date du sinistre valide": claim_date.notna(),
            "Sinistre à partir de la date de souscription": claim_date.ge(contract_date),
            "Montant indemnisé positif ou nul": _nonnegative(sinistres["montant_indemnise"]),
        }

    return {
        "Clients": _audit(
            "Clients", frames, {"Clients": {"client_id", "age", "statut"}},
            lambda: {
                "Identifiant client renseigné et unique": _unique_id(_text(clients["client_id"])),
                "Âge dans la plage simulée (18 à 79 ans)": pd.to_numeric(clients["age"], errors="coerce").between(18, 79),
                "Statut client reconnu": _text(clients["statut"]).isin({"prospect", "client_actif", "client_inactif", "résilié"}),
            },
        ),
        "Interactions": _audit(
            "Interactions", frames,
            {"Interactions": {"interaction_id", "client_id", "date", "duree_minutes", "satisfaction"}, "Clients": {"client_id"}},
            lambda: {
                "Identifiant interaction renseigné et unique": _unique_id(_text(interactions["interaction_id"])),
                "Client référencé dans la table Clients": known_client(interactions["client_id"]),
                "Date de l’interaction valide": _date(interactions["date"]).notna(),
                "Durée de l’interaction positive ou nulle": _nonnegative(interactions["duree_minutes"]),
                "Satisfaction entre 0 et 10": pd.to_numeric(interactions["satisfaction"], errors="coerce").between(0, 10),
            },
        ),
        "Contrats": _audit(
            "Contrats", frames,
            {"Contrats": {"contrat_id", "client_id", "date_souscription", "prime_annuelle"}, "Clients": {"client_id"}},
            lambda: {
                "Identifiant contrat renseigné et unique": _unique_id(_text(contrats["contrat_id"])),
                "Client référencé dans la table Clients": known_client(contrats["client_id"]),
                "Date de souscription valide": _date(contrats["date_souscription"]).notna(),
                "Prime annuelle positive ou nulle": _nonnegative(contrats["prime_annuelle"]),
            },
        ),
        "Sinistres": _audit(
            "Sinistres", frames,
            {
                "Sinistres": {"sinistre_id", "contrat_id", "client_id", "produit", "date_sinistre", "montant_indemnise"},
                "Contrats": {"contrat_id", "client_id", "produit", "date_souscription"},
                "Clients": {"client_id"},
            },
            claim_controls,
        ),
    }
