"""
End-to-end salary prediction demo using synthetic data and scikit-learn.

The script creates a toy compensation dataset, trains a regression model,
prints evaluation metrics, and performs an example prediction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "experience_years",
    "age",
    "certifications",
    "recent_performance",
    "remote_ratio",
]

CATEGORICAL_FEATURES = ["education_level", "role", "city"]


def generate_salary_dataset(n_samples: int = 500, seed: int = 7) -> pd.DataFrame:
    """Create a semi-realistic salary dataset."""

    rng = np.random.default_rng(seed)
    roles = ["Data Scientist", "ML Engineer", "Data Analyst", "Software Engineer"]
    education_levels = ["Bachelors", "Masters", "PhD"]
    cities = ["NYC", "London", "Berlin", "Toronto", "Bengaluru", "Sydney"]

    experience = rng.integers(0, 20, size=n_samples)
    age = experience + rng.integers(22, 30, size=n_samples)
    certifications = rng.integers(0, 6, size=n_samples)
    perf = rng.normal(loc=3.5, scale=0.8, size=n_samples).clip(1, 5)
    remote_ratio = rng.integers(0, 100, size=n_samples)

    role = rng.choice(roles, size=n_samples)
    edu = rng.choice(education_levels, size=n_samples, p=[0.55, 0.35, 0.10])
    city = rng.choice(cities, size=n_samples)

    # Salary heuristics for signal
    role_base = {
        "Data Scientist": 105_000,
        "ML Engineer": 120_000,
        "Data Analyst": 85_000,
        "Software Engineer": 110_000,
    }
    edu_multiplier = {"Bachelors": 1.0, "Masters": 1.15, "PhD": 1.35}
    city_adjustment = {
        "NYC": 1.35,
        "London": 1.25,
        "Berlin": 1.05,
        "Toronto": 1.10,
        "Bengaluru": 0.75,
        "Sydney": 1.20,
    }

    salary = []
    for idx in range(n_samples):
        base = role_base[role[idx]]
        exp_bonus = 4_000 * experience[idx]
        perf_bonus = 7_000 * (perf[idx] - 3)
        cert_bonus = 2_500 * certifications[idx]
        remote_penalty = -1_000 * (remote_ratio[idx] / 100 - 0.5)

        total = (
            base
            + exp_bonus
            + perf_bonus
            + cert_bonus
            + remote_penalty
        )

        total *= edu_multiplier[edu[idx]]
        total *= city_adjustment[city[idx]]
        noise = rng.normal(0, 8_000)
        salary.append(total + noise)

    df = pd.DataFrame(
        {
            "experience_years": experience,
            "age": age,
            "certifications": certifications,
            "recent_performance": perf.round(1),
            "remote_ratio": remote_ratio,
            "education_level": edu,
            "role": role,
            "city": city,
            "salary": np.round(salary, -1),
        }
    )

    return df


def build_pipeline() -> Pipeline:
    """Construct preprocessing + model pipeline."""

    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


@dataclass
class Metrics:
    r2: float
    mae: float
    rmse: float

    def __str__(self) -> str:
        return (
            f"R2: {self.r2:.3f}\n"
            f"MAE: ${self.mae:,.0f}\n"
            f"RMSE: ${self.rmse:,.0f}"
        )


def evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Metrics:
    """Compute standard regression metrics."""

    preds = model.predict(X_test)
    return Metrics(
        r2=r2_score(y_test, preds),
        mae=mean_absolute_error(y_test, preds),
        rmse=math.sqrt(mean_squared_error(y_test, preds)),
    )


def run_example_prediction(model: Pipeline) -> float:
    """Predict salary for a sample profile."""

    sample = pd.DataFrame(
        {
            "experience_years": [6],
            "age": [32],
            "certifications": [2],
            "recent_performance": [4.2],
            "remote_ratio": [60],
            "education_level": ["Masters"],
            "role": ["ML Engineer"],
            "city": ["Toronto"],
        }
    )

    return float(model.predict(sample)[0])


def main() -> None:
    dataset = generate_salary_dataset()
    print("Dataset preview:")
    print(dataset.head())
    print("\nAverage salary by role:")
    print(dataset.groupby("role")["salary"].mean().round(0))

    X = dataset.drop(columns="salary")
    y = dataset["salary"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    print("\nEvaluation metrics:")
    print(metrics)

    example_salary = run_example_prediction(pipeline)
    print(
        "\nSample profile prediction "
        f"(6yrs exp ML Engineer, Masters, Toronto): ${example_salary:,.0f}"
    )


if __name__ == "__main__":
    main()

