"""Writes result tables and figures to the output directory."""

import json
import unicodedata
from pathlib import Path

import matplotlib
from loguru import logger

matplotlib.use("Agg")  # files only; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from src.scoring.evaluation import TARGET_COLUMN, WEIGHT_COLUMN  # noqa: E402

FIGURE_DPI = 150


def write_json(payload: dict[str, object], path: Path) -> None:
    """Writes a JSON file with stable key order."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")


def province_summary(frame: pd.DataFrame, probability: pd.Series, tiers: pd.Series) -> pd.DataFrame:
    """Observed and predicted stunting per province, and who the programme reaches.

    Args:
        frame: Modelling frame with province, target and survey weights.
        probability: Out-of-fold probabilities of the selected model.
        tiers: Risk tiers of the selected model.

    Returns:
        One row per province, sorted by observed prevalence. ENDI publishes
        weights normalized to mean 1, so results are weighted shares, not
        population counts.
    """
    summary = pd.DataFrame(
        {
            "province": frame["province"],
            "weight": frame[WEIGHT_COLUMN],
            "observed": frame[TARGET_COLUMN] * frame[WEIGHT_COLUMN],
            "predicted": probability * frame[WEIGHT_COLUMN],
            "high_tier_weight": (tiers == "high") * frame[WEIGHT_COLUMN],
        }
    )
    totals = summary.groupby("province").agg(
        sampled_children=("weight", "size"),
        total_weight=("weight", "sum"),
        observed=("observed", "sum"),
        predicted=("predicted", "sum"),
        high_tier_weight=("high_tier_weight", "sum"),
    )
    totals["observed_prevalence"] = totals["observed"] / totals["total_weight"]
    totals["predicted_prevalence"] = totals["predicted"] / totals["total_weight"]
    totals["high_tier_share"] = totals["high_tier_weight"] / totals["total_weight"]
    summary_table: pd.DataFrame = (
        totals[
            [
                "sampled_children",
                "observed_prevalence",
                "predicted_prevalence",
                "high_tier_share",
            ]
        ]
        .sort_values("observed_prevalence", ascending=False)
        .reset_index()
    )
    return summary_table


def plot_calibration(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """Reliability diagram: predicted vs observed prevalence per risk decile."""
    figure, axis = plt.subplots(figsize=(5.5, 5))
    upper = max(float(table[["predicted", "observed"]].max().max()) for table in tables.values())
    axis.plot([0, upper], [0, upper], linestyle="--", color="grey", label="Perfect")
    for model_name, table in tables.items():
        axis.plot(table["predicted"], table["observed"], marker="o", label=model_name)
    axis.set_xlabel("Predicted prevalence (decile mean)")
    axis.set_ylabel("Observed prevalence")
    axis.set_title("Calibration, out-of-fold")
    axis.legend(fontsize=8)
    _save(figure, path)


def plot_top_points(points: pd.DataFrame, path: Path, top_n: int = 15) -> None:
    """Horizontal bars with the answers that add the most risk points."""
    top = points.nlargest(top_n, "points").iloc[::-1]
    labels = top["feature"] + " = " + top["level"].astype(str)
    figure, axis = plt.subplots(figsize=(7, 0.35 * top_n + 1))
    axis.barh(labels, top["points"], color="#3b6ea5")
    axis.set_xlabel("Points (a full score is 100)")
    axis.set_title("Answers that add the most risk")
    _save(figure, path)


def plot_group_recall(fairness: pd.DataFrame, attribute: str, path: Path) -> None:
    """Share of each group's stunted children reached by the high tier, per model."""
    subset = fairness.loc[fairness["attribute"] == attribute]
    pivot = subset.pivot(index="group", columns="model", values="high_tier_recall")
    figure, axis = plt.subplots(figsize=(7, 4))
    pivot.plot.bar(ax=axis, rot=20)
    axis.set_ylabel("Stunted children reached by high tier")
    axis.set_xlabel("")
    axis.set_title(f"Who the programme reaches, by {attribute}")
    axis.legend(fontsize=8)
    _save(figure, path)


def plot_province_map(provinces: pd.DataFrame, shapefile_path: Path, path: Path) -> bool:
    """Choropleth of observed stunting by province, if geopandas is installed.

    Args:
        provinces: Output of `province_summary`.
        shapefile_path: Ecuador province boundaries (HDX, `ADM1_ES` names).
        path: Output PNG path.

    Returns:
        True if the map was written; False when geopandas or the shapefile is
        unavailable (the map is optional).
    """
    if not shapefile_path.is_file():
        logger.warning("Shapefile not found at {}; skipping the map", shapefile_path)
        return False
    try:
        import geopandas as gpd
    except (ImportError, OSError) as error:
        # OSError: geopandas installed but its spatial-index C library is not
        logger.warning("geopandas unavailable ({}); skipping the province map", error)
        return False

    boundaries = gpd.read_file(shapefile_path)
    boundaries["province_key"] = boundaries["ADM1_ES"].map(_province_key)
    values = provinces.assign(province_key=provinces["province"].map(_province_key))
    mapped = boundaries.merge(values, on="province_key", how="left")
    # Galápagos sits ~1000 km offshore and was not sampled in round 1
    mainland = mapped.loc[mapped["observed_prevalence"].notna()]

    figure, axis = plt.subplots(figsize=(6, 7))
    mainland.plot(
        column="observed_prevalence",
        cmap="OrRd",
        legend=True,
        ax=axis,
        edgecolor="white",
        linewidth=0.5,
        legend_kwds={"label": "Prevalence", "shrink": 0.6},
    )
    axis.set_axis_off()
    axis.set_title("Stunting under 5 by province\nENDI 2022-2023")
    _save(figure, path)
    return True


def _province_key(name: str) -> str:
    """Accent-free lowercase province name; ENDI abbreviates 'Santo' to 'Sto'."""
    ascii_name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return ascii_name.lower().replace("sto ", "santo ").strip()


def _save(figure: Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    logger.info("Wrote {}", path.name)
