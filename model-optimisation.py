import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from ml_utils import MODELS, OUTPUTS, SEED, make_pipeline

parser = argparse.ArgumentParser()
parser.add_argument('--quick', action='store_true')
args = parser.parse_args()
folds = 3 if args.quick else 5
# Quick experiments cannot overwrite the final assessment model.
outputs = OUTPUTS / 'quick' if args.quick else OUTPUTS
models = MODELS / 'quick' if args.quick else MODELS
outputs.mkdir(parents=True, exist_ok=True)
models.mkdir(parents=True, exist_ok=True)
print('ALL MODEL OPTIMISATION - UPDATED VERSION', flush=True)
print('Running:', Path(__file__).resolve())
print('Outputs:', outputs.resolve())
X_train, X_val, X_test, y_train, y_val, y_test = joblib.load(MODELS / 'split_data.joblib')
params = {
    'Logistic Regression': {'model__C': [0.1, 1.0, 10.0]},
    'Decision Tree': {'model__max_depth': [4, 7, 12], 'model__min_samples_leaf': [10, 30]},
    'Random Forest': {'model__max_depth': [6, 12], 'model__min_samples_leaf': [5, 15]},
    'KNN': {'model__n_neighbors': [7, 15, 31]},
    'SVM': {'model__C': [0.3, 1.0, 3.0]}
}
cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
results, grids, thresholds = [], [], []
best_score = -1
for name, grid in params.items():
    print('\nOptimising:', name, flush=True)
    baseline = cross_val_score(make_pipeline(name), X_train, y_train,
                               scoring='average_precision', cv=cv, n_jobs=1, error_score='raise').mean()
    search = GridSearchCV(make_pipeline(name), grid, scoring='average_precision',
                          cv=cv, n_jobs=1, return_train_score=True, error_score='raise', verbose=1)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    score = float(search.best_score_)
    std = search.cv_results_['std_test_score'][search.best_index_]
    train_score = search.cv_results_['mean_train_score'][search.best_index_]
    grid_table = pd.DataFrame(search.cv_results_)
    grid_table['model'] = name
    grids.append(grid_table)
    prob = model.predict_proba(X_val)[:, 1]
    rows = []
    for threshold in np.arange(0.10, 0.71, 0.05):
        threshold = round(float(threshold), 2)
        pred = (prob >= threshold).astype(int)
        rows.append({'model': name, 'threshold': threshold,
                     'precision': precision_score(y_val, pred, zero_division=0),
                     'recall': recall_score(y_val, pred, zero_division=0),
                     'f1': f1_score(y_val, pred, zero_division=0)})
    table = pd.DataFrame(rows)
    chosen = table.sort_values(['f1', 'threshold'], ascending=[False, True]).iloc[0]
    thresholds.append(table)
    results.append({'model': name, 'best_parameters': str(search.best_params_),
                    'cv_folds': folds, 'baseline_average_precision': baseline,
                    'optimised_average_precision': score, 'cross_validation_std': std,
                    'mean_training_average_precision': train_score,
                    'training_validation_gap': train_score-score,
                    'absolute_improvement': score-baseline,
                    'relative_improvement_percent': 100*(score-baseline)/baseline if baseline else np.nan,
                    'validation_average_precision': average_precision_score(y_val, prob),
                    'selected_threshold': float(chosen['threshold']),
                    'validation_precision': chosen['precision'], 'validation_recall': chosen['recall'],
                    'validation_f1': chosen['f1']})
    pd.DataFrame(results).to_csv(outputs / 'optimisation_progress.csv', index=False)
    print('Best parameters:', search.best_params_, '\nBest CV AP:', score, flush=True)
    if score > best_score:
        best_score = score
        best_model = model
        best_table = table
        settings = {'model': name, 'threshold': float(chosen['threshold']),
                    'best_parameters': search.best_params_, 'cross_validation_average_precision': score,
                    'cross_validation_folds': folds}

results_df = pd.DataFrame(results).sort_values('optimised_average_precision', ascending=False)
results_df.to_csv(outputs / 'all_model_optimisation.csv', index=False)
pd.concat(grids, ignore_index=True).to_csv(outputs / 'hyperparameter_search_results.csv', index=False)
pd.concat(thresholds, ignore_index=True).to_csv(outputs / 'all_model_thresholds.csv', index=False)
appendix = results_df[['model', 'best_parameters', 'optimised_average_precision']].copy()
appendix.columns = ['Model', 'Best Parameters', 'Best Cross-Validation AP']
appendix.to_csv(outputs / 'appendix_d_model_configurations.csv', index=False)
results_df[['model', 'baseline_average_precision', 'optimised_average_precision', 'relative_improvement_percent']].to_csv(outputs / 'baseline_vs_optimised.csv', index=False)
best_table[['threshold', 'precision', 'recall', 'f1']].to_csv(outputs / 'validation_thresholds.csv', index=False)
joblib.dump(best_model, models / 'churn_pipeline.joblib')
joblib.dump(settings, models / 'settings.joblib')
print('\nAPPENDIX D - MODEL CONFIGURATIONS')
print(appendix.round(4).to_string(index=False))
print('\nFINAL SELECTED MODEL:', settings)
print('Saved:', (outputs / 'appendix_d_model_configurations.csv').resolve())