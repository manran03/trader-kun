# trader-kun

**Can a trading signal on Indian stocks survive an honest backtest?** This is a research project on NSE stocks, built to catch the mistakes that make backtests look better than they are: peeking at the future, using today's index members in the past, and ignoring costs.

**So far, no strategy here beats the Nifty 50 after costs.** The results below say so plainly.

> For research and learning only. Not investment advice.

## Where the code is

| Branch | What's in it |
| --- | --- |
| [`ml_trade`](https://github.com/manran03/trader-kun/tree/ml_trade) | Machine learning pipeline: LightGBM ranks stocks from a list of 491, with quarterly walk-forward testing, a realistic backtester and automated tests |
| [`notebooks`](https://github.com/manran03/trader-kun/tree/notebooks) | Rule-based study: EMA and ADX signals, a hidden Markov regime filter, and an event-driven backtester |

## Avoiding look-ahead

| Risk | What the project does |
| --- | --- |
| Features that see the future | Rebuilds features without the later rows and checks that nothing changes |
| Trading on a price you couldn't have had | Signals form at the close and trade at the next open |
| Training labels that overlap the test period | Each model trains only on labels that were complete before its test period began |
| Survivorship bias | The rule-based study uses dated index membership for part of the Nifty 50. **The machine learning study does not**, so its results are optimistic |
| Ignoring costs | Charges taxes, exchange fees and slippage. The machine learning pipeline uses NSE delivery rates |
| Reusing the final test | The machine learning code blocks results from 30 July 2026 onwards unless you allow them |

## Results

### Machine learning

The model was retrained every quarter from January 2024 to July 2026, then compared with simple strategies and 20 random portfolios. Every setting was fixed in advance.

**It ranks stocks slightly better than chance, but that didn't turn into profit.**

| Measure | Machine learning | Momentum | Low volatility |
| --- | --- | --- | --- |
| Average daily rank correlation (IC) | **0.044** | 0.020 | 0.034 |
| 95% interval | 0.015 to 0.069 | -0.012 to 0.051 | -0.001 to 0.066 |

![Total return of each strategy compared with 20 random portfolios and the Nifty 50](docs/walk-forward.png)

- **The top 10 picks weren't special.** Before costs, they returned the same as the average stock in the list (95% interval: -0.6% to +0.6% per 14 sessions).
- **It matched random picks.** The model returned 1.0%, against a median of 1.6% for the random portfolios and 11.5% for the Nifty 50.
- **It isn't clearly better than a simple rule.** The gap between its rank correlation and that of low volatility could be chance.
- **Small accounts did much worse.** Starting with 20,000 rupees, the same strategy lost 28.7%, because some shares cost more than the money available and fixed fees weigh more.
- **The model is unstable.** Early stopping kept between 1 and 104 trees, depending on the quarter.

The stock list only includes companies that exist today. That flatters every strategy here, so treat these results as a check of the method, not as evidence of an edge. The full numbers are in [`results/`](https://github.com/manran03/trader-kun/tree/ml_trade/trading_ml/results/walk_forward_2024_2026).

### Rule-based signals

![Returns before and after costs for five variants](docs/rule-variants.png)

- **The regime filter made things worse.** It raised the number of trades from 131 to 317, and costs more than doubled.
- **Costs erased the small edge.** The best variant made 0.9% before costs and lost 3.7% after them.
- **Buying and holding the Nifty 50 did better**, returning 4.1% in the same engine.

## Run it

**Machine learning pipeline** (a full download can take 1 to 3 hours or more):

```bash
git clone -b ml_trade https://github.com/manran03/trader-kun.git
cd trader-kun
pip install -r requirements.txt
cd trading_ml
python main.py download
python main.py features
python main.py targets
python main.py master
python scripts/walk_forward_test.py
```

The data isn't stored in the repository. These steps download it from Yahoo Finance and build it.

To run the tests, use `python -m pytest tests` in `trading_ml`. They don't need any data.

**Rule-based study:** check out the `notebooks` branch, install its `requirements.txt` and open `initial/starter.ipynb`.

## Next steps

1. Add historical index membership and delisted stocks to the machine learning study, to remove survivorship bias.
2. Find out why the model ranks the whole list slightly well but doesn't pick a better top 10. `scripts/diagnostics.py` is a start.
3. Make training more stable, for example by choosing the number of trees before the test period.
4. Run the final test once on data from 30 July 2026 onwards.

## License

See [LICENSE](LICENSE).
