from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    count = 800
    age = rng.integers(18, 75, count)
    spend = np.clip(rng.normal(850, 270, count), 150, 1900)
    tenure = rng.integers(1, 73, count)
    tickets = rng.poisson(1.3, count)
    contract = rng.choice(["monthly", "annual", "two_year"], count, p=[0.55, 0.28, 0.17])
    internet = rng.choice(["fiber", "dsl", "none"], count, p=[0.5, 0.35, 0.15])
    city_tier = rng.choice(["tier_1", "tier_2", "tier_3"], count, p=[0.35, 0.4, 0.25])
    logit = (
        -1.0
        + (contract == "monthly") * 1.05
        - (contract == "two_year") * 0.85
        + (internet == "fiber") * 0.25
        + tickets * 0.42
        - tenure * 0.025
        + (spend < 500) * 0.35
        + (age < 25) * 0.3
    )
    probability = 1 / (1 + np.exp(-logit))
    churned = np.where(rng.random(count) < probability, "yes", "no")
    frame = pd.DataFrame(
        {
            "customer_age": age,
            "monthly_spend": spend.round(2),
            "tenure_months": tenure,
            "support_tickets_90d": tickets,
            "contract_type": contract,
            "internet_service": internet,
            "city_tier": city_tier,
            "churned": churned,
        }
    )
    # Intentionally add a few missing values to demonstrate quality checks and imputation.
    for column in ["monthly_spend", "internet_service"]:
        indexes = rng.choice(frame.index, size=14, replace=False)
        frame.loc[indexes, column] = np.nan
    output = Path(__file__).resolve().parents[1] / "data" / "raw" / "sample_churn.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Generated {len(frame)} synthetic rows at {output}")


if __name__ == "__main__":
    main()
