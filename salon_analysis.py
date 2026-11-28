"""
Salon Experiment & Causal Analysis
IMPORTANT: This project uses a synthetic (simulated) dataset, not real company records.
Run: python salon_analysis.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "salon_appointments_simulated.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA, parse_dates=["appointment_date"])
    print("Rows loaded:", len(df))
    print("Missing values before cleaning:\\n", df.isna().sum())

    # Basic cleaning
    df = df.drop_duplicates(subset=["appointment_id"]).copy()
    df["stylist_id"] = df["stylist_id"].fillna("Unknown")
    df["product_sales"] = df["product_sales"].fillna(0)
    df["period"] = df["period"].fillna("Unknown")
    df["total_revenue"] = df["service_revenue"].fillna(0) + df["product_sales"]

    # Summary by outlet and service
    summary = (df.groupby(["outlet_id", "service_type"], as_index=False)
                 .agg(appointments=("appointment_id", "count"),
                      completed=("completed", "sum"),
                      no_show_rate=("no_show", "mean"),
                      avg_total_revenue=("total_revenue", "mean")))
    summary.to_csv(OUT / "outlet_service_summary.csv", index=False)

    # A/B-style comparison: treated outlets vs comparison outlets in the post period.
    # This is observational/simulated, not a randomized live experiment.
    post = df[df["period"] == "Post"]
    groups = post.groupby("is_treated_outlet").agg(
        n=("appointment_id", "count"),
        no_show_rate=("no_show", "mean"),
        avg_revenue=("total_revenue", "mean")
    )
    groups.to_csv(OUT / "post_period_group_comparison.csv")

    treated = post.loc[post["is_treated_outlet"] == 1, "no_show"]
    control = post.loc[post["is_treated_outlet"] == 0, "no_show"]
    t_stat, p_value = stats.ttest_ind(treated, control, equal_var=False)

    # Difference-in-differences on no-show rate
    rates = df.groupby(["is_treated_outlet", "period"])["no_show"].mean()
    pre_t, post_t = rates.loc[(1, "Pre")], rates.loc[(1, "Post")]
    pre_c, post_c = rates.loc[(0, "Pre")], rates.loc[(0, "Post")]
    did = (post_t - pre_t) - (post_c - pre_c)

    # Customer retention proxy: customers with >=2 completed appointments
    completed = df[df["completed"] == 1]
    visits = completed.groupby("customer_id")["appointment_id"].count()
    repeat_customer_share = (visits >= 2).mean()

    # Visuals
    monthly = (df.assign(month=df["appointment_date"].dt.to_period("M").astype(str))
                 .groupby("month")["total_revenue"].sum())
    plt.figure(figsize=(10, 5))
    monthly.plot()
    plt.title("Monthly Total Revenue (Simulated Data)")
    plt.xlabel("Month"); plt.ylabel("Revenue")
    plt.xticks(rotation=45); plt.tight_layout()
    plt.savefig(OUT / "monthly_revenue.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 5))
    groups["no_show_rate"].plot(kind="bar")
    plt.title("Post-period No-show Rate by Group (Simulated Data)")
    plt.xlabel("Group (0=Comparison, 1=Treated)"); plt.ylabel("No-show rate")
    plt.tight_layout()
    plt.savefig(OUT / "post_no_show_comparison.png", dpi=150); plt.close()

    results = {
        "post_treated_no_show_rate": float(post_t),
        "post_control_no_show_rate": float(post_c),
        "welch_ttest_p_value": float(p_value),
        "difference_in_differences_no_show": float(did),
        "repeat_customer_share_among_customers_with_completed_visits": float(repeat_customer_share),
        "post_treated_avg_revenue_per_appointment": float(groups.loc[1, "avg_revenue"]),
        "post_control_avg_revenue_per_appointment": float(groups.loc[0, "avg_revenue"])
    }
    pd.Series(results).to_csv(OUT / "key_results.csv", header=["value"])
    print("\\nKEY RESULTS")
    for k, v in results.items():
        print(f"{k}: {v:.5f}")

if __name__ == "__main__":
    main()
