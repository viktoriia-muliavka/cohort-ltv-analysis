"""
ltv_analysis.py

End-to-end cohort retention + ARPU + LTV analysis for subscription-like payments.

Key ideas:
- Filter to "settled" transactions up to a cutoff date.
- Define each user's cohort as their first payment month.
- Compute monthly retention and ARPU by cohort and months-since-cohort.
- Compute monthly LTV component = retention_rate * ARPU.
- Optionally extend retention with a simple multiplicative decay forecast to a horizon.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Pricing:
    """Pricing rules for trial vs recurring payments."""
    trial_price: float = 9.99
    recurring_price: float = 29.99


@dataclass(frozen=True)
class Filters:
    """Filtering rules for transactional data."""
    status_value: str = "settled"
    cutoff_utc: str = "2025-06-30 23:59:59+00:00"  # inclusive


REQUIRED_COLUMNS = {"order_id", "user_id", "created_at", "status"}


def load_csv(url_or_path: str) -> pd.DataFrame:
    """Load data from a CSV file path or a URL."""
    df = pd.read_csv(url_or_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def normalize_and_filter(df: pd.DataFrame, filters: Filters = Filters()) -> pd.DataFrame:
    """
    - Parse created_at to tz-aware UTC timestamps
    - Filter to settled transactions up to cutoff (inclusive)
    - Sort deterministically by user_id, created_at, order_id
    """
    out = df.copy()

    # Parse and normalize timestamps
    out["created_at"] = pd.to_datetime(out["created_at"], utc=True, errors="coerce")
    if out["created_at"].isna().any():
        bad = out[out["created_at"].isna()]
        raise ValueError(
            f"Found {len(bad)} rows with unparseable created_at. "
            f"Examples: {bad.head(3).to_dict(orient='records')}"
        )

    cutoff = pd.Timestamp(filters.cutoff_utc)
    out = out[(out["status"] == filters.status_value) & (out["created_at"] <= cutoff)].copy()

    # Deterministic ordering
    out.sort_values(["user_id", "created_at", "order_id"], inplace=True)
    out.reset_index(drop=True, inplace=True)
    return out


def add_transaction_index(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-user transaction_index (0-based order of payments)."""
    out = df.copy()
    out["transaction_index"] = out.groupby("user_id").cumcount()
    return out


def compute_trial_to_paid_conversion(df: pd.DataFrame) -> float:
    """
    Trial-to-paid conversion rate:
    - trial users: users with >= 1 settled payment in window
    - converted users: users with >= 2 settled payments in window
    """
    counts = df.groupby("user_id").size()
    trial_users = (counts >= 1).sum()
    converted_users = (counts >= 2).sum()
    return float(converted_users / trial_users) if trial_users else 0.0


def assign_pricing(df: pd.DataFrame, pricing: Pricing = Pricing()) -> pd.DataFrame:
    """
    Assign payment_amount using a simple rule:
    - first payment (transaction_index == 0) is trial_price
    - subsequent payments are recurring_price
    """
    out = add_transaction_index(df)
    out["payment_amount"] = np.where(
        out["transaction_index"].to_numpy() == 0,
        pricing.trial_price,
        pricing.recurring_price,
    )
    return out


def build_cohort_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add cohort_month, event_month, months_since_cohort.
    cohort_month is the month of first payment (Period[M]).
    months_since_cohort is integer difference in months.
    """
    out = df.copy()
    first_ts = out.groupby("user_id")["created_at"].transform("min")
    out["cohort_month"] = first_ts.dt.to_period("M")
    out["event_month"] = out["created_at"].dt.to_period("M")

    # Period arithmetic: subtract gives MonthEnd offset; .astype(int) works for period deltas
    out["months_since_cohort"] = (out["event_month"] - out["cohort_month"]).astype(int)
    return out


def cohort_components(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cohort-month components by months_since_cohort:
    - n_users: unique users in cohort (cohort size)
    - active_users: unique users transacting in that month offset
    - revenue: sum of payment_amount in that month offset
    - retention_rate = active_users / n_users
    - arpu = revenue / active_users (active user ARPU)
    - monthly_ltv = retention_rate * arpu
    """
    if "payment_amount" not in df.columns:
        raise ValueError("payment_amount missing; run assign_pricing() first.")
    if "months_since_cohort" not in df.columns:
        raise ValueError("months_since_cohort missing; run build_cohort_table() first.")

    n_users = df.groupby("cohort_month")["user_id"].nunique().rename("n_users").reset_index()
    active_users = (
        df.groupby(["cohort_month", "months_since_cohort"])["user_id"]
        .nunique()
        .rename("active_users")
        .reset_index()
    )
    revenue = (
        df.groupby(["cohort_month", "months_since_cohort"])["payment_amount"]
        .sum()
        .rename("revenue")
        .reset_index()
    )

    comp = revenue.merge(active_users, on=["cohort_month", "months_since_cohort"]).merge(n_users, on="cohort_month")
    comp["retention_rate"] = comp["active_users"] / comp["n_users"]

    # Avoid division-by-zero; if active_users == 0, ARPU is undefined; set NaN (will propagate)
    comp["arpu"] = comp["revenue"] / comp["active_users"].replace({0: np.nan})
    comp["monthly_ltv"] = comp["retention_rate"] * comp["arpu"]
    return comp


def pivot_matrix(comp: pd.DataFrame, value: str) -> pd.DataFrame:
    """Pivot comp table into cohort_month x months_since_cohort matrix for a given value."""
    return comp.pivot(index="cohort_month", columns="months_since_cohort", values=value).sort_index()


def forecast_retention_multiplicative(
    retention_matrix: pd.DataFrame,
    horizon_months: int = 6,
    warmup_months: int = 3,
    drop_window: Tuple[int, int] = (1, 2),
) -> pd.Series:
    """
    Simple retention forecast:
    - Take average retention by month offset across cohorts.
    - Use month-to-month ratios over drop_window to estimate a multiplicative decay.
    - Seed with first warmup_months actual averages; then extend to horizon_months.
    Returns a Series indexed by month offset (0..horizon_months-1).
    """
    idx = np.arange(horizon_months)
    avg = retention_matrix.mean(axis=0).reindex(idx).ffill()

    ratios = []
    for m in range(drop_window[0], drop_window[1] + 1):
        if m in avg.index and (m - 1) in avg.index:
            prev = avg.loc[m - 1]
            cur = avg.loc[m]
            if pd.notna(prev) and prev > 0 and pd.notna(cur):
                ratios.append(float(cur / prev))
    decay = float(np.mean(ratios)) if ratios else 1.0

    seeded = avg.reindex(np.arange(warmup_months)).tolist()
    while len(seeded) < horizon_months:
        seeded.append(seeded[-1] * decay)

    return pd.Series(seeded, index=idx, name="predicted_retention")


def build_ltv_matrices(
    comp: pd.DataFrame,
    pricing: Pricing = Pricing(),
    horizon_months: int = 6,
) -> dict[str, pd.DataFrame]:
    """
    Return a dict of matrices:
    - retention_matrix
    - arpu_matrix
    - monthly_ltv_actual
    - monthly_ltv_combined (actual + forecasted where missing)
    - ltv_cumulative
    """
    retention = pivot_matrix(comp, "retention_rate")
    arpu = pivot_matrix(comp, "arpu")
    monthly_ltv_actual = pivot_matrix(comp, "monthly_ltv")

    predicted_ret = forecast_retention_multiplicative(retention, horizon_months=horizon_months)

    predicted_arpu = pd.Series([pricing.trial_price] + [pricing.recurring_price] * (horizon_months - 1), index=np.arange(horizon_months))
    # Build predicted monthly LTV (retention * ARPU) for each cohort, filling missing retention with prediction
    predicted_monthly_ltv = pd.DataFrame(index=retention.index, columns=np.arange(horizon_months), dtype=float)
    for cohort in retention.index:
        cohort_ret = retention.loc[cohort].reindex(np.arange(horizon_months))
        filled_ret = cohort_ret.combine_first(predicted_ret)
        predicted_monthly_ltv.loc[cohort] = (filled_ret * predicted_arpu).to_numpy()

    monthly_ltv_combined = monthly_ltv_actual.combine_first(predicted_monthly_ltv)
    ltv_cumulative = monthly_ltv_combined.cumsum(axis=1)

    return {
        "retention_matrix": retention,
        "arpu_matrix": arpu,
        "monthly_ltv_actual": monthly_ltv_actual,
        "monthly_ltv_combined": monthly_ltv_combined,
        "ltv_cumulative": ltv_cumulative,
    }


def plot_cumulative_ltv(ltv_cumulative: pd.DataFrame, title: str = "Cumulative LTV by cohort") -> None:
    """Simple line plot of cumulative LTV curves."""
    plt.figure(figsize=(12, 6))
    for cohort in ltv_cumulative.index.astype(str):
        plt.plot(ltv_cumulative.columns, ltv_cumulative.loc[cohort], marker="o", label=cohort)

    plt.title(title)
    plt.xlabel("Months since cohort")
    plt.ylabel("Cumulative revenue per user ($)")
    plt.ylim(bottom=0)
    plt.grid(True)
    plt.legend(loc="upper left")
    plt.show()


def run_pipeline(url_or_path: str) -> dict[str, object]:
    """Convenience: run the full pipeline and return key artifacts."""
    raw = load_csv(url_or_path)
    filtered = normalize_and_filter(raw)
    conversion = compute_trial_to_paid_conversion(filtered)

    priced = assign_pricing(filtered)
    cohort_df = build_cohort_table(priced)
    comp = cohort_components(cohort_df)
    matrices = build_ltv_matrices(comp)

    return {
        "conversion_rate": conversion,
        "filtered_df": filtered,
        "cohort_df": cohort_df,
        "components": comp,
        **matrices,
    }


if __name__ == "__main__":
    # Example usage: edit the URL/path below or pass it via CLI in a small wrapper.
    raise SystemExit("Import this module and call run_pipeline(url_or_path).")
