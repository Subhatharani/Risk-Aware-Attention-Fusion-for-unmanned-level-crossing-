"""
real_risk_model.py
===================
Historical statistical risk model grounded in REAL published research on
Indian Railways road-rail level crossing (RRLC/HRLC) accidents:

    Chhotu, A.K.; Suman, S.K. "Prediction of Fatalities at Northern Indian
    Railways' Road-Rail Level Crossings Using Machine Learning Algorithms."
    Infrastructures 2023, 8(6), 101. https://doi.org/10.3390/infrastructures8060101
    Open Access, CC BY 4.0 license.

Study basis: 225 unmanned/manned level crossings in the Northern Railway
zone of India with at least one accident between 2006-2021 (data collected
via RTI Act requests to zonal/divisional railway offices). Fatal vs.
non-fatal accident as the binary dependent variable, N=225.

This is the COMPLETE logistic regression from the paper's Table 4 (all 15
predictors + intercept), transcribed directly from the published PDF -
not an earlier partial/truncated version.

IMPORTANT CAVEATS (state these explicitly in your paper's methodology):
  1. This predicts P(a given accident is FATAL | conditions, an accident
     has occurred) - it is a SEVERITY model, not an incidence/frequency
     model. The dataset only includes crossings that already had >=1
     accident. Your system needs this fused with a separate incidence/
     frequency signal (e.g. historical accident counts per crossing,
     footfall) to get a full "how likely is an incident at all" picture -
     see `historical_risk_data.csv` / `risk_model.py` for that piece.
  2. Coefficients are specific to Northern Railway zone data, 2006-2021.
     Several predictors were NOT statistically significant in the original
     study (flagged below) - they are included for completeness/fidelity
     to the published table, but you may want to drop or down-weight them.
  3. The paper's own logistic regression achieved 96% accuracy / AUC 0.94
     on ITS OWN held-out data - that is not a guarantee of transfer
     performance to crossings you monitor directly.
  4. Cite this paper in your related work / references if you use this
     model, per its CC BY license.
"""

import math
from dataclasses import dataclass


# Full Table 4, Chhotu & Suman (2023) - logistic regression, fatality (1) vs
# non-fatal (0) accident as dependent variable. (estimate, p_value, significant)
COEFFICIENTS = {
    "intercept":          (-27.037, 0.004, True),
    "rural_or_urban":     (8.941,   0.000, True),   # 0=rural, 1=urban
    "num_tracks":         (6.794,   0.007, True),   # 0=single, 1=double
    "day_or_night":       (3.823,   0.010, True),   # 0=day, 1=night
    "weather":            (3.067,   0.045, True),   # 0=dry, 1=wet
    "manned_unmanned":    (-1.233,  0.042, True),   # 0=manned, 1=unmanned
    "road_surface":       (-1.185,  0.365, False),  # 0=concrete, 1=earthen
    "avg_speed_kmh":      (0.237,   0.000, True),   # continuous, km/h
    "goods_train":        (-1.725,  0.371, False),  # 0=passenger, 1=goods
    "heavy_vehicle":      (-0.716,  0.223, False),  # 0=light, 1=heavy
    "straight_geometry":  (-0.640,  0.047, True),   # 0=curve, 1=straight
    "warning_device_ok":  (2.320,   0.048, True),   # 0=not installed properly, 1=installed properly
    "weekday":            (4.119,   0.063, False),  # 0=weekend, 1=weekday (borderline)
    "peak_hour":          (0.744,   0.583, False),  # 0=non-peak, 1=peak
    "broad_gauge":        (0.271,   0.847, False),  # 0=meter gauge, 1=broad gauge
    "driver_negligence":  (-0.444,  0.032, True),   # 0=gateman fault, 1=driver fault
}


@dataclass
class RealCrossingConditions:
    is_urban: bool = False
    is_double_track: bool = False
    is_night: bool = False
    is_wet_weather: bool = False
    is_unmanned: bool = True          # your target use case is UMLCs
    is_earthen_surface: bool = False
    train_speed_kmh: float = 60.0
    is_goods_train: bool = False
    is_heavy_vehicle: bool = False
    is_straight_geometry: bool = True
    warning_device_installed: bool = False  # UMLCs by definition have minimal/no active warning
    is_weekday: bool = True
    is_peak_hour: bool = False
    is_broad_gauge: bool = True
    driver_at_fault: bool = True      # vs. gateman - moot for unmanned crossings, kept for fidelity


FIELD_TO_COEFF_KEY = {
    "is_urban": "rural_or_urban",
    "is_double_track": "num_tracks",
    "is_night": "day_or_night",
    "is_wet_weather": "weather",
    "is_unmanned": "manned_unmanned",
    "is_earthen_surface": "road_surface",
    "is_goods_train": "goods_train",
    "is_heavy_vehicle": "heavy_vehicle",
    "is_straight_geometry": "straight_geometry",
    "warning_device_installed": "warning_device_ok",
    "is_weekday": "weekday",
    "is_peak_hour": "peak_hour",
    "is_broad_gauge": "broad_gauge",
    "driver_at_fault": "driver_negligence",
}


def predict_fatality_probability(cond: RealCrossingConditions, use_only_significant: bool = False) -> float:
    """
    Returns P(fatal | accident occurs) per the published logistic model.

    use_only_significant=True restricts to the 8 predictors that were
    statistically significant (p < 0.05) in the original study - a more
    conservative, defensible choice to cite in your methodology if you
    don't want to rely on the paper's non-significant coefficients.
    """
    intercept, _, _ = COEFFICIENTS["intercept"]
    z = intercept

    for field_name, coeff_key in FIELD_TO_COEFF_KEY.items():
        estimate, p_value, significant = COEFFICIENTS[coeff_key]
        if use_only_significant and not significant:
            continue
        value = getattr(cond, field_name)
        z += estimate * (1 if value else 0)

    speed_est, speed_p, speed_sig = COEFFICIENTS["avg_speed_kmh"]
    if not use_only_significant or speed_sig:
        z += speed_est * cond.train_speed_kmh

    p = 1 / (1 + math.exp(-z))
    return p


def base_risk_score_from_real_model(cond: RealCrossingConditions, use_only_significant: bool = True) -> float:
    """Convenience wrapper matching pipeline.py's expected 0-1 base_risk_score."""
    return predict_fatality_probability(cond, use_only_significant=use_only_significant)


if __name__ == "__main__":
    scenarios = [
        ("Rural UMLC, single track, day, dry, 40 km/h",
         RealCrossingConditions(is_urban=False, is_double_track=False, is_night=False,
                                 is_wet_weather=False, is_unmanned=True, train_speed_kmh=40)),
        ("Urban UMLC, double track, night, wet, 90 km/h",
         RealCrossingConditions(is_urban=True, is_double_track=True, is_night=True,
                                 is_wet_weather=True, is_unmanned=True, train_speed_kmh=90)),
        ("Urban UMLC, double track, day, dry, 60 km/h",
         RealCrossingConditions(is_urban=True, is_double_track=True, is_night=False,
                                 is_wet_weather=False, is_unmanned=True, train_speed_kmh=60)),
        ("Rural UMLC, single track, night, wet, 100 km/h (worst case)",
         RealCrossingConditions(is_urban=False, is_double_track=False, is_night=True,
                                 is_wet_weather=True, is_unmanned=True, train_speed_kmh=100)),
    ]
    print("Using only statistically significant predictors (p < 0.05):\n")
    for name, cond in scenarios:
        p_sig = predict_fatality_probability(cond, use_only_significant=True)
        p_all = predict_fatality_probability(cond, use_only_significant=False)
        print(f"{name}")
        print(f"    P(fatal | accident), significant-only = {p_sig:.3f}")
        print(f"    P(fatal | accident), all coefficients  = {p_all:.3f}\n")
