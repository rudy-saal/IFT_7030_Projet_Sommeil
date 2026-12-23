# IFT_7030_REM_Sleep_Classifier

## Results

### F1 Scores by Model and Channel

| Model \ Channel | EEG only SC-test | EEG only ST-placebo | EEG only ST-temazepam |EOG only SC-test | EOG only ST-placebo | EOG only ST-temazepam |EEG+EOG SC-test | EEG+EOG ST-placebo | EEG+EOG ST-temazepam | EEG+EOG SC-test (5 seeds - average +- standard deviation)| 
|:---------------|:----------:|:----------:|:----------:|:----------:|:----------:|:----------:|:----------:|:----------:|:----------:|:----------:|
| Logistic Regression        | 0.61       | 0.73       | 0.75       |0.62       | 0.40       | 0.51       |0.68       | 0.65       | 0.71      | 0.677 ± 0.000        |
| Random Forest        | 0.68       | 0.48       | 0.48       |0.74       | 0.54       | 0.51       |0.78       | 0.51       | 0.50       |0.775 ± 0.002  |
| XGBoost        | 0.77       | 0.79       | 0.81       |0.73       | 0.62       | 0.59       |0.81       | 0.77       | 0.74       |0.807 ± 0.000       |
| CNN11D        | 0.83       | 0.64       | 0.67       |0.80       | 0.66       | 0.67       |0.85       | 0.61       | 0.61       | 0.853 ± 0.004      |
| AttnSleep        | 0.82       | 0.79       | 0.81       |0.83       | 0.78       | 0.79       |0.85       | 0.73       | 0.74       |0.833 ± 0.024    |