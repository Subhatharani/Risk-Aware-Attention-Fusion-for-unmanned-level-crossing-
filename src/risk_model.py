"""
risk_model.py
=============
Historical statistical risk model - the "actuarial" side of the fusion.

Loads a table of historical risk factors per crossing / time-of-day / day-type
and produces a base risk score independent of what the camera currently sees.

The bundled data/historical_risk_data.csv is SYNTHETIC placeholder data for
demonstration purposes only. For your actual paper, replace it with real
historical incident data for your target crossings (accident/near-miss logs,
footfall counts, train frequency) - the interface below (`get_risk_features`)
stays the same.
"""

from dataclasses import dataclass
import pandas as pd


@dataclass
class HistoricalRiskFeatures:
    base_risk_score: float          # 0-1, from historical data
    historical_incidents_5yr: int
    avg_daily_footfall: int
    avg_train_frequency_per_hour: float
    is_weekend: bool


class HistoricalRiskModel:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)

    def get_risk_features(self, crossing_id: str, hour_of_day: int,
                           day_of_week: int) -> HistoricalRiskFeatures:
        """
        Look up (or interpolate to nearest hour bucket) historical risk
        features for a given crossing at a given time.
        """
        subset = self.df[self.df["crossing_id"] == crossing_id]
        if subset.empty:
            # Unknown crossing: fall back to a conservative, dataset-wide average
            subset = self.df

        subset = subset.copy()
        subset["hour_dist"] = (subset["hour_of_day"] - hour_of_day).abs()
        row = subset.sort_values("hour_dist").iloc[0]

        return HistoricalRiskFeatures(
            base_risk_score=float(row["base_risk_score"]),
            historical_incidents_5yr=int(row["historical_incidents_5yr"]),
            avg_daily_footfall=int(row["avg_daily_footfall"]),
            avg_train_frequency_per_hour=float(row["avg_train_frequency_per_hour"]),
            is_weekend=bool(row["is_weekend"]),
        )
