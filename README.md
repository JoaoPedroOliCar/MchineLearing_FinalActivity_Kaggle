# MachineLearing_FinalActivity_Kaggle
Repository for the submission of the final activity from the Machine Learning course

Video da apresentação
https://youtu.be/MCEI5JxX_3s

Competition: https://www.kaggle.com/competitions/forest-cover-type-prediction

## Dependencies
    pip install -r requirements.txt

## Execution order
1. `python forest_ml_extended.py`
   - EDA tables/figures -> `output/eda/`
   - baseline + 4 tuned techniques (same 5-fold CV, seed 42, metric: accuracy)
   - one submission per technique -> `output/submission_<model>.csv`
   - confusion matrices and per-class metrics -> `output/`
2. Upload each `output/submission_<model>.csv` to Kaggle (Late Submission).
3. Fill `KAGGLE_PUBLIC` and `KAGGLE_PRIVATE` at the top of the script with the
   scores shown by Kaggle, set `RUN_EDA = False` and `RUN_MODELS = False`, and run
   again to regenerate `output/results.csv` and `output/results_chart.png`.

## Notes
- All randomness uses `SEED = 42`.
- Scaling happens inside scikit-learn Pipelines, so it is fit only on training folds.
- Ideas taken from third parties: add citations here and in the code.
