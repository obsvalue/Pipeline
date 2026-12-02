import time

import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score

from config import Config
from models import make_pipeline

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn.linear_model')
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn.linear_model')


def _build_pipeline(model_name: str, params: dict):
    return make_pipeline(model_name, params, Config())


def build_pipeline(model_name: str, params: dict):
    return _build_pipeline(model_name, params)


def _suggest_logreg(trial):
    return {'C': trial.suggest_float('C', 1e-3, 10.0, log=True)}

def _suggest_lasso(trial):
    return {'C': trial.suggest_float('C', 1e-3, 10.0, log=True)}

def _suggest_ridge(trial):
    return {'C': trial.suggest_float('C', 1e-3, 10.0, log=True)}

def _suggest_elasticnet(trial):
    return {
        'C': trial.suggest_float('C', 1e-3, 10.0, log=True),
        'l1_ratio': trial.suggest_float('l1_ratio', 0.0, 1.0),
    }

def _suggest_knn(trial):
    return {
        'n_neighbors': trial.suggest_int('n_neighbors', 3, 25),
        'weights': trial.suggest_categorical('weights', ['uniform', 'distance']),
        'metric': trial.suggest_categorical('metric', ['euclidean', 'manhattan']),
    }

def _suggest_decision_tree(trial):
    return {
        'max_depth': trial.suggest_int('max_depth', 2, 15),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'criterion': trial.suggest_categorical('criterion', ['gini', 'entropy']),
    }

def _suggest_random_forest(trial):
    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500, step=50),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
    }

def _suggest_catboost(trial):
    return {
        'iterations': trial.suggest_int('iterations', 200, 1000, step=100),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'depth': trial.suggest_int('depth', 3, 8),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1.0, 30.0, log=True),
    }

def _suggest_lightgbm(trial):
    return {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=50),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'num_leaves': trial.suggest_int('num_leaves', 15, 127),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
    }

def _suggest_xgboost(trial):
    return {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=50),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
    }


SUGGEST_FN = {
    'logistic_regression': _suggest_logreg,
    'lasso_logreg': _suggest_lasso,
    'ridge_logreg': _suggest_ridge,
    'elasticnet_logreg': _suggest_elasticnet,
    'knn': _suggest_knn,
    'decision_tree': _suggest_decision_tree,
    'random_forest': _suggest_random_forest,
    'catboost': _suggest_catboost,
    'lightgbm': _suggest_lightgbm,
    'xgboost': _suggest_xgboost,
}


def run_optuna_search(
    model_name: str, X, y,
    n_trials: int = 50,
    n_splits: int = 5,
    random_state: int = 42,
    timeout: int = None,
    study_name: str = None,
    storage: str = None,
    direction: str = 'maximize',
) -> dict:
    if model_name not in SUGGEST_FN:
        raise KeyError(f'No search space for {model_name}')

    cfg = Config()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    suggest_fn = SUGGEST_FN[model_name]

    def objective(trial):
        params = suggest_fn(trial)
        scores = []
        for train_idx, val_idx in skf.split(X, y):
            pipe = _build_pipeline(model_name, params)
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
            scores.append(roc_auc_score(y.iloc[val_idx], probs))
        return float(np.mean(scores))

    if storage is not None:
        study = optuna.create_study(
            direction=direction,
            study_name=study_name or f'titanic_{model_name}_{cfg.optuna_study_suffix}',
            storage=storage,
            load_if_exists=True,
        )
    else:
        study = optuna.create_study(direction=direction)

    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    return {
        'best_params': study.best_params,
        'best_value': study.best_value,
        'n_trials': len(study.trials),
        'trials_dataframe': study.trials_dataframe(),
    }


def cv_metrics(model_name, params, X, y, n_splits=5, random_state=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_pred = np.zeros(len(X))
    oof_prob = np.zeros(len(X))
    fold_scores = []
    t0 = time.time()

    for train_idx, val_idx in skf.split(X, y):
        pipe = _build_pipeline(model_name, params)
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_pred[val_idx] = pipe.predict(X.iloc[val_idx])
        oof_prob[val_idx] = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        fold_scores.append(accuracy_score(y.iloc[val_idx], oof_pred[val_idx]))

    return {
        'cv_accuracy': float(np.mean(fold_scores)),
        'cv_std': float(np.std(fold_scores)),
        'oof_accuracy': float(accuracy_score(y, oof_pred)),
        'oof_auc': float(roc_auc_score(y, oof_prob)),
        'time': time.time() - t0,
    }