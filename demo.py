"""Forecast next-day kitchen prep from deterministic, fully synthetic sales."""

import argparse
import random
from dataclasses import dataclass
from datetime import date, timedelta
from math import ceil
from statistics import mean


START = date(2025, 1, 6)
DAYS = 280
TEST_DAYS = 56
WARMUP_DAYS = 28
ITEMS = ("Pizza dough balls", "Burger buns")


@dataclass(frozen=True)
class Day:
    date: date
    promotion: bool
    sales: tuple[int, int]


def synthetic_history() -> list[Day]:
    """Simulate daily item sales with enough stock to meet all simulated demand."""
    rng = random.Random(42)
    history = []
    trend = 0.0
    for offset in range(DAYS):
        day = START + timedelta(days=offset)
        weekend = day.weekday() >= 4  # Friday to Sunday in this simulation.
        promotion = rng.random() < 0.22  # Assume scheduled by the prior close.
        trend = 0.85 * trend + rng.uniform(-3, 3)
        dough = 32 + 14 * weekend + 17 * promotion + trend + rng.gauss(0, 3)
        buns = 26 + 9 * weekend + 12 * promotion + trend + rng.gauss(0, 3)
        history.append(Day(day, promotion, (max(0, round(dough)), max(0, round(buns)))))
    return history


def forecast_inputs(history: list[Day], target_date: date, promotion: bool, item: int):
    """Use history through the closing date and tomorrow's known calendar."""
    recent_sales = mean(day.sales[item] for day in history[-7:])
    same_weekday_sales = [
        row.sales[item] for row in history[-WARMUP_DAYS:]
        if row.date.weekday() == target_date.weekday()
    ]
    baseline = mean(same_weekday_sales)
    features = (int(target_date.weekday() >= 4), int(promotion), recent_sales, baseline)
    return features, baseline


@dataclass
class RegressionTree:
    prediction: float
    split: tuple[int, float] | None = None
    children: tuple["RegressionTree", "RegressionTree"] | None = None

    def predict(self, features) -> float:
        if self.split is None:
            return self.prediction
        feature, threshold = self.split
        left, right = self.children
        return (left if features[feature] <= threshold else right).predict(features)


def squared_error(rows, center):
    return sum((target - center) ** 2 for _, target in rows)


def fit_tree(rows, depth=4, min_leaf=10):
    """Fit a small supervised regression tree using squared error."""
    center = mean(target for _, target in rows)
    node = RegressionTree(center)
    if depth == 0 or len(rows) < 2 * min_leaf:
        return node

    best_error = squared_error(rows, center)
    best_children = None
    for column in range(len(rows[0][0])):
        ordered = sorted(rows, key=lambda row: row[0][column])
        for index in range(min_leaf, len(ordered) - min_leaf + 1):
            low = ordered[index - 1][0][column]
            high = ordered[index][0][column]
            if low == high:
                continue
            left, right = ordered[:index], ordered[index:]
            left_mean = mean(target for _, target in left)
            right_mean = mean(target for _, target in right)
            error = squared_error(left, left_mean) + squared_error(right, right_mean)
            if error < best_error:
                best_error = error
                node.split = (column, (low + high) / 2)
                best_children = (left, right)

    if best_children is not None:
        left, right = best_children
        node.children = (fit_tree(left, depth - 1, min_leaf), fit_tree(right, depth - 1, min_leaf))
    return node


def evaluate(history: list[Day], item: int, test_start: int):
    train_rows, test_rows = [], []
    for index in range(WARMUP_DAYS, len(history)):
        target = history[index]
        features, baseline = forecast_inputs(
            history[:index], target.date, target.promotion, item
        )
        actual = target.sales[item]
        if index < test_start:
            train_rows.append((features, actual))
        else:
            test_rows.append((features, baseline, actual))

    model = fit_tree(train_rows)
    model_mae = mean(abs(model.predict(x) - actual) for x, _, actual in test_rows)
    baseline_mae = mean(abs(baseline - actual) for _, baseline, actual in test_rows)
    # Once evaluation is complete, use all completed days for the next forecast.
    final_model = fit_tree(train_rows + [(x, actual) for x, _, actual in test_rows])
    return model_mae, baseline_mae, final_model


def nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("stock must be zero or a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dough-stock", type=nonnegative_int, default=8)
    parser.add_argument("--bun-stock", type=nonnegative_int, default=5)
    parser.add_argument("--promotion", action="store_true", help="Tomorrow's promotion is already scheduled")
    args = parser.parse_args()

    history = synthetic_history()
    test_start = len(history) - TEST_DAYS
    tomorrow = history[-1].date + timedelta(days=1)
    print("SYNTHETIC DEMO ONLY")
    print(f"Training targets: {history[WARMUP_DAYS].date} to {history[test_start - 1].date}")
    print(f"Test targets: {history[test_start].date} to {history[-1].date} ({TEST_DAYS} days)")
    print("\nMean absolute error (units/day, lower is better)")
    print(f"{'Item':<20} {'Tree':>8} {'Baseline':>8}")
    recommendations = []

    for item, (name, stock) in enumerate(zip(ITEMS, (args.dough_stock, args.bun_stock))):
        model_mae, baseline_mae, final_model = evaluate(history, item, test_start)
        print(f"{name:<20} {model_mae:>8.2f} {baseline_mae:>8.2f}")
        features, _ = forecast_inputs(history, tomorrow, args.promotion, item)
        forecast = final_model.predict(features)
        prep = max(0, ceil(forecast) - stock)
        recommendations.append((name, forecast, stock, prep))

    promotion = "yes" if args.promotion else "no"
    print(f"\nPrep for {tomorrow} | scheduled promotion: {promotion}")
    print(f"{'Item':<20} {'Demand':>8} {'Usable':>8} {'Prep':>8}")
    for name, forecast, stock, prep in recommendations:
        print(f"{name:<20} {forecast:>8.2f} {stock:>8} {prep:>8}")


if __name__ == "__main__":
    main()
