# Predicting jet engine failure with XGBoost

An XGBoost classifier that flags turbofan engines likely to fail within the next 30 cycles, using sensor data from NASA's C-MAPSS simulation. The aim is to support maintenance planning by warning early enough to schedule an inspection.

## Data

NASA C-MAPSS Turbofan Engine Degradation Simulation data, subset FD001 (`train_FD001.txt`). Available from [NASA Open Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) and as a mirror on [Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps).

- 100 engines run to failure, 20,631 cycles in total
- One operating condition and one fault mode (HPC degradation)
- 21 sensors, of which 14 were used after removing constant ones

The data files are not included in this repository. Download the dataset and place `train_FD001.txt` in a `data/` folder.

## Method

- Target `fail_soon` marks the last 30 cycles before failure (15% of rows)
- Cycle count was excluded so the model must detect wear from sensor readings
- 5-fold cross-validation grouped by engine, so no engine appears in both training and validation data
- Alarm rule with probability threshold 0.2 and three consecutive positive predictions, to filter out single noisy spikes

## Results

Cycle-level performance (threshold 0.5, mean ± std across folds)

| Precision | Recall | F1 | PR-AUC |
|---|---|---|---|
| 0.88 ± 0.05 | 0.83 ± 0.05 | 0.85 ± 0.02 | 0.95 ± 0.01 |

Engine-level performance with the final alarm rule

- All 100 engines were flagged before failure
- Median warning 28 cycles before failure, latest warning 13 cycles before failure
- 3 engines were flagged more than 60 cycles early

Most errors fall near the 30-cycle boundary. Missed alarms have a median of 25 cycles left and false alarms a median of 38 cycles left, so the model tends to be a few cycles late or early rather than wrong.

The threshold was chosen on a precautionary basis, since an unnecessary inspection costs less than a late warning. Lowering the threshold improved warning time only slightly, which indicates the limit is in the signal. Earlier warnings would require redefining the target with a longer horizon.

## Key drivers

SHAP analysis shows that the model relies mainly on sensors at the high-pressure compressor (HPC) outlet. In order of importance, the top five are Ps30 (s11, HPC outlet static pressure), phi (s12, fuel flow to Ps30 ratio), T50 (s4, LPT outlet temperature), BPR (s15, bypass ratio) and P30 (s7, HPC outlet total pressure). This matches the fault mode in FD001.

## Limitations

- The threshold was selected on the same cross-validated predictions used for evaluation, so results are slightly optimistic
- Default XGBoost hyperparameters were used without tuning
- The model has not yet been evaluated on the hold-out test set
- FD001 has one operating condition and one fault mode, so the results do not show how the model handles varying conditions

## How to run

```bash
pip install -r requirements.txt
```

Place `train_FD001.txt` in `data/` and run `turbofan_xgboost.ipynb` from top to bottom.

## Future work

1. **Hold-out evaluation on `test_FD001`.** Test trajectories end before failure, and `RUL_FD001.txt` gives the true remaining life at the last observed cycle. Row-level labels can be reconstructed as `rul = last_cycle + true_rul - cycle`. The final model would be trained on all training data, with the threshold (0.2) and the three-cycle rule kept fixed, and evaluated once on cycle-level metrics and alarms. Only 25 of the 100 test engines reach the 30-cycle window, so the other 75 can only be used to measure false alarms.
2. **Remaining useful life regression.** Predict the number of cycles left for each test engine with `XGBRegressor`, using a piecewise-linear target capped at 125 cycles and rolling sensor features (mean, standard deviation and trend). Predictions would be compared with `RUL_FD001.txt` using RMSE and the asymmetric PHM08 score, which penalises late predictions more than early ones.
3. **Hyperparameter tuning and unbiased threshold selection.** Tune the model inside grouped cross-validation and select the threshold in a nested loop to remove the optimistic bias.
4. **Other subsets.** FD003 adds a second fault mode (fan degradation) under the same operating condition. FD002 and FD004 have six operating conditions and would need sensor normalisation per condition.

## Reference

Saxena, A., Goebel, K., Simon, D. and Eklund, N. (2008). Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation. PHM08, Denver.

## License

Code is released under the MIT License. The C-MAPSS data is provided by NASA and is not redistributed here.
