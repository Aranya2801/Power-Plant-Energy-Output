# Power Plant Energy Output

Predicting the net hourly electrical output (PE, in MW) of a combined cycle power plant from four ambient readings: temperature (AT), exhaust vacuum (V), ambient pressure (AP) and relative humidity (RH).

The dataset is the UCI *Combined Cycle Power Plant* set (Tüfekci, 2014). It has 9,568 hourly averages from a plant running at full load between 2006 and 2011. Lots of people have fit models to it. Most stop at "XGBoost gets R² = 0.96", so I wanted to ask a few more interesting questions:

1. How much better than the original paper can we actually do, **measured the same way** and with a significance test instead of eyeballing a table?
2. Do features derived from thermodynamics (humid-air density) help, and for which kinds of model?
3. What happens on days **hotter than anything in the training data**? That is exactly when an operator most needs a good forecast.
4. Can we put honest error bars on a prediction, and when do they stop being honest?

## Main findings

- **Gradient boosting beats the paper's best model by about 15%.** Under the paper's 5×2 cross-validation, LightGBM gets RMSE 3.23 MW vs 3.79 MW for Tüfekci's bagged REP trees. LightGBM, XGBoost and sklearn's HistGB are statistically indistinguishable (p > 0.5). All three are significantly better than random forest and everything else (p < 0.001).
- **The physics feature helps smooth models and hurts tree ensembles.** Adding air density lowers linear regression RMSE by 4% (p < 0.001). It makes random forest 3.7% *worse*. My explanation: density is almost a function of AT, so random forest's feature subsampling spends splits on a redundant copy of the same information.
- **Marginal correlations are misleading here.** RH correlates *positively* with output (r = +0.39), but its partial effect is slightly *negative*. Humid hours tend to be cool hours. In the same way, V's strong negative correlation (−0.87) mostly reflects AT, since the two correlate at 0.84.
- **Every model degrades on unseen hot days, and the trees fail in a systematic way.** Trained on the coolest 80% of hours and tested on the hottest 20%, LightGBM's RMSE goes from 3.09 to 4.75. It over-predicts by +2.4 MW on average, and the error grows with temperature, because a tree can't predict values below the lowest output it saw in training.
- **A single physically justified monotone constraint is close to a free win.** Telling LightGBM only that output decreases with AT leaves the random-split RMSE unchanged (3.11 vs 3.09) and lowers the hot-day RMSE to 4.48. Constraining every feature by the sign of its correlation gives the best hot-day score (4.37), but it costs 1 MW of accuracy everywhere else. That's the confounding from the previous point at work.
- **Conformal intervals work as advertised, until the distribution shifts.** Raw LightGBM quantile regression covers only 75% of test points when asked for 90%. Split conformal fixes this (89.6%), with an interval about ±4.7 MW wide. On the hot-day split, coverage falls to around 64% for every method.

## Results

All numbers below are produced by the scripts in `experiments/`. Raw outputs are in `results/` and plots are in `figures/`.

### 1. Benchmark (5×2 CV, 9,527 rows after removing duplicates)

| Model | RMSE (MW) | MAE (MW) | R² |
|---|---|---|---|
| **LightGBM** | **3.234 ± 0.060** | 2.306 | 0.964 |
| XGBoost | 3.239 ± 0.070 | 2.312 | 0.964 |
| HistGradientBoosting | 3.246 ± 0.061 | 2.305 | 0.964 |
| Random forest | 3.410 ± 0.062 | 2.459 | 0.960 |
| Extra trees | 3.443 ± 0.076 | 2.455 | 0.959 |
| Bagged trees (≈ paper's BREP) | 3.710 ± 0.059 | 2.701 | 0.953 |
| kNN (k = 7) | 3.861 ± 0.076 | 2.817 | 0.949 |
| MLP (64-64) | 3.958 ± 0.074 | 2.987 | 0.946 |
| SVR (RBF) | 4.020 ± 0.065 | 2.988 | 0.944 |
| Polynomial (deg 3) + ridge | 4.174 ± 0.063 | 3.245 | 0.940 |
| Polynomial (deg 2) + ridge | 4.269 ± 0.061 | 3.362 | 0.937 |
| Linear regression | 4.562 ± 0.049 | 3.628 | 0.928 |
| *Tüfekci (2014), BREP* | *3.787* | *2.818* | — |

![benchmark](figures/benchmark_rmse.png)

My bagged-tree baseline lands at 3.71, close to the paper's 3.79 for the same kind of model. I take that as a sanity check that the protocol matches. Significance uses Alpaydin's combined 5×2cv F-test (`results/benchmark_ftests.csv`). I picked it over a plain paired t-test on CV folds because that t-test is known to be overconfident.

The ± values are standard deviations across the 10 folds. Note that an R² around 0.96 is the realistic ceiling for this dataset. If you see 0.99 reported for it, check whether there was leakage.

### 2. Physics-informed features

I added moist-air density ρ, from the ideal gas law plus the Magnus formula for vapour pressure (`ccpp/features.py`), and the water-vapour partial pressure. Gas-turbine power roughly scales with intake mass flow, and mass flow scales with ρ.

| Model | RMSE raw | RMSE + physics | Change | p |
|---|---|---|---|---|
| Linear | 4.562 | 4.377 | −4.1% | 0.0003 |
| Poly-2 ridge | 4.269 | 4.216 | −1.2% | <0.001 |
| Poly-3 ridge | 4.174 | 4.116 | −1.4% | 0.0006 |
| kNN | 3.861 | 3.812 | −1.3% | 0.012 |
| MLP | 3.958 | 3.946 | −0.3% | 0.56 |
| Random forest | 3.410 | 3.536 | **+3.7%** | <0.001 |
| LightGBM | 3.234 | 3.260 | +0.8% | 0.025 |

So domain features are useful when the model can't easily build the interaction itself. They don't help boosted trees, which already find it.

### 3. What the model learned

Permutation importance on held-out data: shuffling AT raises RMSE by 17.2 MW, V by 3.3, AP by 1.0, RH by 0.9. The average partial-dependence slope for AT is about **−1.9 MW per °C**. The curve is close to linear across the whole range:

![pdp](figures/partial_dependence.png)

The RH and V panels are the interesting ones. Neither looks anything like its raw correlation, which is why I didn't trust the correlation table when choosing monotone constraints.

### 4. Extrapolation to hot days

Training on AT ≤ 26.8 °C (7,622 rows) and testing on hotter hours (1,905 rows), compared with a random 80/20 split of the same size:

| Model | RMSE random | RMSE hot | Mean bias on hot (MW) |
|---|---|---|---|
| LightGBM, monotone on all (naive) | 4.102 | **4.374** | −0.21 |
| LightGBM, monotone on AT only | 3.105 | 4.481 | +1.72 |
| LightGBM | **3.092** | 4.746 | +2.38 |
| Poly-3 ridge | 4.215 | 4.747 | −0.73 |
| Random forest | 3.299 | 4.950 | +2.79 |
| MLP | 3.929 | 4.998 | −1.84 |
| Linear + physics | 4.414 | 5.132 | −2.07 |
| kNN | 3.743 | 5.916 | +3.37 |
| Linear | 4.602 | 6.241 | −3.96 |

![extrapolation](figures/extrapolation_bias.png)

The tree-based models over-predict more and more as it gets hotter, and the smooth models (linear, MLP) under-predict. The polynomial model stays roughly unbiased until about 34 °C. If I were deploying this, I'd use the AT-constrained LightGBM and flag any input outside the training range (`predict.py` does that).

### 5. Prediction intervals (target 90%)

| Setting | Method | Coverage | Mean width (MW) |
|---|---|---|---|
| random split | LightGBM quantile regression, uncalibrated | 0.754 | 8.36 |
| random split | Split conformal | 0.896 | 9.41 |
| random split | CQR | 0.900 | 11.05 |
| hot-day shift | Split conformal | 0.640 | 9.31 |
| hot-day shift | CQR | 0.654 | 9.78 |

![coverage](figures/interval_coverage_by_AT.png)

CQR was supposed to give adaptive, narrower intervals, but here it came out wider than plain split conformal. My reading is that the noise is fairly homoscedastic in this dataset, so there's nothing for the adaptive version to exploit. Coverage is also lowest in the hottest quintile even on the random split, which fits the extrapolation results.

## Running it

```bash
pip install -r requirements.txt

python experiments/01_eda.py              # stats, correlations, VIF
python experiments/02_benchmark.py        # ~10 min on a laptop
python experiments/03_physics_features.py
python experiments/04_extrapolation.py
python experiments/05_uncertainty.py
python experiments/06_interpretation.py   # PDP/ICE is slow, ~8 min

pytest                                    # unit tests

python predict.py --at 25 --v 60 --ap 1012 --rh 70
```

Example output:

```
  AT    V     AP   RH  PE_pred  lo_90  hi_90  outside_train_range
25.0 60.0 1012.0 70.0    444.5 439.09 448.06                False
```

## Layout

```
ccpp/            data loading, physics features, models, 5x2cv + F-test, conformal
experiments/     one script per question above
results/         csv outputs of the experiments
figures/         plots
tests/           pytest
predict.py       small CLI
data/            original UCI xlsx
```

## Notes and limitations

- The file contains **41 exact duplicate rows**. I drop them (`load_ccpp(drop_duplicates=False)` keeps them). The paper didn't, so the comparison with it is close but not perfectly like for like.
- The rows are **shuffled and have no timestamps**, so this can't be framed as time-series forecasting. Lag features, LSTMs and similar aren't possible with this data.
- Hyperparameters were set by hand on one random split rather than by nested CV. The effect on the ranking is probably small (the top three are within 0.01 MW of each other), but strictly the best numbers are slightly optimistic.
- "Hot days" here means the top 20% of hours by temperature. That's a proxy for distribution shift, not a real deployment test on a different year or plant.
- The data covers a single plant. I wouldn't expect the absolute numbers to transfer, although the AT slope is in the range you'd expect for a gas turbine.

## Ideas I haven't tried yet

- Physics-based residual model: a simple thermodynamic model of the plant, with boosting fitted only to the residuals. This should extrapolate better than either part alone.
- Weighted / adaptive conformal methods designed for covariate shift (e.g. Tibshirani et al., 2019).
- Shape-constrained GAMs (EBM / pyGAM), as an interpretable alternative to the monotone LightGBM.

## References

- P. Tüfekci, *Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods*, Int. J. Electrical Power & Energy Systems 60 (2014) 126–140.
- H. Kaya, P. Tüfekci, S. F. Gürgen, *Local and global learning methods for predicting power of a combined gas & steam turbine*, ICETCEE 2012.
- E. Alpaydin, *Combined 5×2 cv F test for comparing supervised classification learning algorithms*, Neural Computation 11 (1999).
- Y. Romano, E. Patterson, E. Candès, *Conformalized quantile regression*, NeurIPS 2019.
- Dataset: [UCI ML Repository #294](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant)

MIT licence. Aranya Ghosh
