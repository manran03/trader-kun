# trader-kun

**Can a trading signal on Indian stocks survive an honest backtest?** This is a research project on NSE stocks, built to catch the mistakes that make backtests look better than they are: peeking at the future, using today's index members in the past, and ignoring costs.

**So far, no strategy here beats the Nifty 50 after costs.** The results below say so plainly.

> For research and learning only. Not investment advice.

## Where the code is

| Branch | What's in it |
| --- | --- |
| [`ml_trade`](https://github.com/manran03/trader-kun/tree/ml_trade) | Machine learning pipeline: LightGBM and random forest rank stocks, with walk-forward training and a holdout test |
| [`notebooks`](https://github.com/manran03/trader-kun/tree/notebooks) | Rule-based study: EMA and ADX signals, a hidden Markov regime filter, and an event-driven backtester |

## Avoiding look-ahead

| Risk | What the project does |
| --- | --- |
| Features that see the future | Rebuilds features on cut-off data and checks that they match (`notebooks`) |
| Trading on a price you couldn't have had | Signals form at the close and trade at the next open (`notebooks`) |
| Survivorship bias | Uses a table of who was in the Nifty 50 and when, covering a subset of the index (`notebooks`) |
| Regime model fitted on all of history | Refits the hidden Markov model on past data only (`notebooks`) |
| Training labels that overlap the test period | Drops the last 14 trading days before each validation period (`ml_trade`) |
| Ignoring costs | Charges brokerage, securities transaction tax and slippage (both) |

## Results

### Rule-based signals

![Returns before and after costs for five variants](docs/rule-variants.png)

- **The regime filter made things worse.** It raised the number of trades from 131 to 317, and costs more than doubled.
- **Costs erased the small edge.** The best variant made 0.9% before costs and lost 3.7% after them.
- **Buying and holding the Nifty 50 did better**, returning 4.1% in the same engine.

### Machine learning

The model was trained on data up to 29 January 2026 and tested on the following months.

| Measure | Result |
| --- | --- |
| Average daily rank correlation (IC) | 0.10, positive on 60% of days |
| Return, weekly rebalance with ATR stop | -12.5% |
| Return, fixed 14-day hold | -16.2% |

The rank correlation looks encouraging, but this run doesn't prove much:

- **It covered only 10 stocks, and the strategy buys 10.** The ranking therefore never chose between stocks. The pipeline's full list has 491.
- **The target favours volatile stocks.** It's based on the highest price in the next 14 days, which isn't a return you can reliably capture.
- **This backtest buys at the same close that its features use.** The rule-based one waits for the next open.

## Run it

**Machine learning pipeline** (a full download can take 1 to 3 hours or more):

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone -b ml_trade https://github.com/manran03/trader-kun.git
cd trader-kun
pip install -r requirements.txt
cd trading_ml
python main.py download
python main.py features
python main.py targets
python main.py master
python main.py holdout
```

`GIT_LFS_SKIP_SMUDGE=1` skips a 787 MB data file that these steps rebuild. In PowerShell, run `$env:GIT_LFS_SKIP_SMUDGE=1` first instead.

**Rule-based study:** check out the `notebooks` branch, install its `requirements.txt` and open `initial/starter.ipynb`.

## Next steps

1. Rerun the holdout on the full stock list, so the ranking has a real choice to make.
2. Trade at the next open in the ML backtest too.
3. Compare against a target you can actually trade, such as the return from open to close over the holding period.
4. Use historical index membership in the ML pipeline. Its stock list is fixed today, so survivorship bias remains.

## License

See [LICENSE](LICENSE).
