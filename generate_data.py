"""Create a small synthetic transaction Dataset for the tutorial."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_DIR = Path(
    os.environ.get("TRANSACTION_REVIEW_DATASET", "/mnt/data/AML")
)
OUTPUT_PATH = DATASET_DIR / "transactions.csv"
LOCATIONS = [
    ("Chicago", "United States"),
    ("London", "United Kingdom"),
    ("Mexico City", "Mexico"),
    ("Mumbai", "India"),
    ("Singapore", "Singapore"),
    ("Sydney", "Australia"),
    ("Toronto", "Canada"),
    ("Zurich", "Switzerland"),
]
STREETS = ["Market Street", "Oak Avenue", "Park Road", "River Lane"]


def synthetic_location(rng) -> tuple[str, str]:
    city, country = LOCATIONS[rng.integers(len(LOCATIONS))]
    address = f"{rng.integers(10, 1_000)} {rng.choice(STREETS)}, {city}"
    return address, country


def main() -> None:
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Create and mount the AML Dataset at {DATASET_DIR}"
        )

    rng = np.random.default_rng(6480)
    record_count = 300
    amount = np.round(np.exp(rng.uniform(np.log(50), np.log(50_000), record_count)), 2)
    age_days = rng.integers(5, 1_500, record_count)
    recent_count = rng.integers(0, 11, record_count)
    recent_amount = np.round(amount * rng.uniform(0.5, 4.0, record_count), 2)
    channel = rng.choice(["batch", "online", "treasury"], record_count)

    probability = 1 / (
        1
        + np.exp(
            -(
                -4.0
                + 0.00005 * amount
                + 0.18 * recent_count
                + 0.00001 * recent_amount
                + 0.7 * (age_days < 45)
            )
        )
    )
    needs_review = rng.binomial(1, probability)
    transaction_date = pd.Timestamp("2026-05-01") + pd.to_timedelta(
        rng.integers(0, 90, record_count), unit="D"
    )
    origins = [synthetic_location(rng) for _ in range(record_count)]
    destinations = [synthetic_location(rng) for _ in range(record_count)]

    transactions = pd.DataFrame(
        {
            "transaction_id": [f"TX-{index:04d}" for index in range(1, record_count + 1)],
            "transaction_date": transaction_date.strftime("%Y-%m-%d"),
            "amount": amount,
            "counterparty_age_days": age_days,
            "recent_transaction_count": recent_count,
            "recent_aggregate_amount": recent_amount,
            "channel": channel,
            "origin_address": [address for address, _ in origins],
            "origin_country": [country for _, country in origins],
            "destination_address": [address for address, _ in destinations],
            "destination_country": [country for _, country in destinations],
            "needs_review": needs_review,
        }
    )
    transactions.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(transactions)} synthetic transactions to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
