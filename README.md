# KitchenCast: AI Prep Forecasting for Small Restaurants
Building AI course project

## Summary

KitchenCast forecasts tomorrow's demand for pizza dough balls and burger buns at closing time. Staff count usable stock and adjust the suggested prep quantities. London Bite in Kala Shah Kaku, Pakistan, is the proposed pilot site for this idea.

## Background

Small restaurants make prep decisions every day with limited time and storage. Preparing too much ties up stock and can lead to waste. Preparing too little can mean turning away orders. KitchenCast grew out of a practical question at London Bite: how many dough balls and buns should the kitchen have ready tomorrow?

## How is it used?

At closing time, a kitchen lead or manager reviews tomorrow's scheduled promotion and counts the stock expected to be usable tomorrow. KitchenCast forecasts demand for each item and suggests an additional quantity to prepare or have ready. The demo rounds forecast demand up to a whole unit, subtracts usable stock, and floors the result at zero. Staff can rerun it with corrected counts and override the suggested quantity in their prep plan using their knowledge of bookings, storage, and kitchen capacity.

### Run the demo

Use Python 3.10 or newer. The demo uses the standard library and generates its own **synthetic data** with a fixed seed. No packages, credentials, or input files are required. From the repository folder, run:

```bash
python3 --version
python3 demo.py --dough-stock 8 --bun-stock 5 --promotion
```

Omit `--promotion` when no promotion is scheduled. Change the stock flags to match the number of units expected to be usable tomorrow.

Example for the synthetic forecast date, 2025-10-13, with a promotion:

| Item | Forecast demand | Usable stock | Additional units to have ready |
| --- | ---: | ---: | ---: |
| Pizza dough balls | 46.08 | 8 | 39 |
| Burger buns | 36.62 | 5 | 32 |

## Data sources and AI methods

The demo generates 280 consecutive days of simulated sales. The simulation assumes sufficient stock throughout and includes a Friday-to-Sunday uplift, planned promotions, changing demand, and random variation. It contains no London Bite POS records.

For a future pilot, the proposed inputs are daily item counts derived from private POS totals and recipe mappings, item-level stockout logs, and a promotion calendar recorded as of each closing time. The item counts represent dough balls and buns required by orders, including any units sold as part of deals.

- **Baseline.** Average the sales from the last four occurrences of the forecast weekday.
- **Supervised model.** Train a separate shallow regression tree for each item. It learns from past daily sales using the target date's Friday-to-Sunday indicator, scheduled promotion, average sales over the last seven completed days, and the four-matching-weekday average.
- **Evaluation.** After a four-week history warm-up, fit the model on targets dated 2025-02-03 through 2025-08-17. Score both methods on the same 56 later targets, 2025-08-18 through 2025-10-12. The fitted model stays fixed during scoring. On each test date, both forecasts use only earlier observed sales and the model uses the promotion assumed known at the prior close. After scoring, the demo refits the model on all eligible completed dates for its sample next-day recommendation.

Mean absolute error (MAE) is the average size of the forecast miss in units per day. Lower is better.

| Item | Regression tree MAE | Four-matching-weekday baseline MAE |
| --- | ---: | ---: |
| Pizza dough balls | 3.58 | 8.42 |
| Burger buns | 4.04 | 7.57 |

The lower errors apply to this simulation. The size and regularity of the simulated promotion effect may make it easier to learn than real restaurant demand.

## Challenges

- When an item runs out, recorded sales can understate demand. Treating those sales as full demand can train the model to recommend too little. A pilot should flag stockout days, log unavailable or refused orders where possible, and evaluate forecast errors separately on days with full availability. A stockout flag by itself cannot recover missing demand.
- Holidays, sudden large orders, unplanned promotions, and missing sales records can make forecasts unreliable. Staff can override quantities and record the reason.
- The recommendation uses a point forecast and has no safety buffer. Any pilot buffer should be chosen with the kitchen after observing the trade-off between leftovers and stockouts.

## What next?

Propose a pilot at London Bite in Kala Shah Kaku, Pakistan. Start by logging each item's closing usable stock, next-day sales, leftover units at closing, discarded units, and whether the item became unavailable during service. Keep the POS data private.

First run KitchenCast alongside the usual prep planning without changing quantities. Compare its forecasts with the weekday baseline on dates with full availability. Then trial staff-reviewed recommendations and compare average leftover units per operating day and the share of operating days with at least one stockout for each item against a comparable usual-practice period. Match weekdays where possible and track promotions, closures, and overrides. Use both outcomes to decide whether to extend the pilot. The pilot and any savings remain to be measured.

## Acknowledgments

Thanks to the University of Helsinki and MinnaLearn for the [Building AI course and “Your AI idea” project guidance](https://buildingai.elementsofai.com/Conclusion/your-ai-idea). The project is inspired by day-to-day prep planning at London Bite.
