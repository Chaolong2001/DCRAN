"""ECDF calibration and chronological warning evaluation."""
import numpy as np


def ring(calibration, q_in, q_out):
    ordered = np.sort(np.asarray(calibration, dtype=np.float64))
    if (ordered.ndim != 1 or ordered.size < 2 or not np.isfinite(ordered).all()
            or np.any(ordered < 0) or not 0 <= q_in < q_out <= 1):
        raise ValueError("Expected at least two finite nonnegative distances and ordered quantiles.")
    return ordered, *np.quantile(ordered, [q_in, q_out])


def ecdf_risk(distances, ordered, inner, outer):
    """Use F(d) = count(reference <= d) / n, with an explicit tie convention."""
    distances = np.asarray(distances)
    if not np.isfinite(distances).all():
        raise ValueError("Online latent distances must be finite.")
    counts = np.searchsorted(ordered, distances, side="right")
    lo, hi = np.searchsorted(ordered, [inner, outer], side="right")
    if lo == hi:
        # The ECDF has no mass in the transition region. Keep the outer crossing.
        return (distances > outer).astype(np.float64)
    scaled = np.clip((counts - lo) / (hi - lo), 0, 1)
    return np.where(distances < inner, 0, np.where(distances > outer, 1, scaled))


def alarms(probability, first_index, threshold, consecutive, fpf, interval):
    probability = np.asarray(probability)
    if (probability.ndim != 1 or not len(probability)
            or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))
            or first_index < 1 or consecutive < 1):
        raise ValueError("Invalid probability trace or alarm parameters.")
    above = probability > threshold
    edges = np.diff(np.r_[False, above, False].astype(int))
    start, stop = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    runs = start[(stop - start) >= consecutive]
    first = int(runs[0]) if len(runs) else None
    warning = first_index + first if first is not None else None
    lead = fpf - warning if fpf is not None and warning is not None else None
    return {
        "warning_location": warning,
        "confirmation_location": warning + consecutive - 1 if warning is not None else None,
        "lead_samples": lead,
        "lead_seconds": lead * interval if lead is not None and interval is not None else None,
        "false_alarm_samples": int(above[:first].sum()),
        "false_alarm_censored": warning is None,
    }
