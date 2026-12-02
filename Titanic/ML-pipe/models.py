from functools import lru_cache

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from dataset import TitanicPreprocessor

MODEL_TYPE = {
    'logistic_regression': 'LogisticRegression',
    'lasso_logreg': 'LogisticRegression',
    'ridge_logreg': 'LogisticRegression',
    'elasticnet_logreg': 'LogisticRegression',
    'knn': 'KNeighborsClassifier',
    'decision_tree': 'DecisionTreeClassifier',
    'random_forest': 'RandomForestClassifier',
    'catboost': 'CatBoostClassifier',
    'lightgbm': 'LGBMClassifier',
    'xgboost': 'XGBClassifier',
}

CLASSES = {
    'LogisticRegression': LogisticRegression,
    'KNeighborsClassifier': KNeighborsClassifier,
    'DecisionTreeClassifier': DecisionTreeClassifier,
    'RandomForestClassifier': RandomForestClassifier,
    'CatBoostClassifier': CatBoostClassifier,
    'LGBMClassifier': LGBMClassifier,
    'XGBClassifier': XGBClassifier,
}

TREE_TYPES = {
    'DecisionTreeClassifier', 'RandomForestClassifier',
    'CatBoostClassifier', 'LGBMClassifier', 'XGBClassifier',
}

SEED_NAME = {'CatBoostClassifier': 'random_seed'}
NO_SEED = {'KNeighborsClassifier'}
SILENT = {
    'CatBoostClassifier': ('verbose', 0),
    'LGBMClassifier': ('verbose', -1),
    'XGBClassifier': ('verbosity', 0),
}

EXTRA_PARAMS = {
    'logistic_regression': {'solver': 'lbfgs', 'max_iter': 2000},
    'lasso_logreg': {'penalty': 'l1', 'solver': 'liblinear', 'max_iter': 2000},
    'ridge_logreg': {'penalty': 'l2', 'solver': 'lbfgs', 'max_iter': 2000},
    'elasticnet_logreg': {'penalty': 'elasticnet', 'solver': 'saga', 'max_iter': 5000},
}


@lru_cache(maxsize=2)
def _aux_frame(path):
    return pd.read_csv(path)


def make_preprocessor(config, model_name):
    mode = 'tree' if (config.tree_preprocessing
                      and model_name in config.tree_models) else 'linear'
    aux = _aux_frame(config.test_path) if config.aux_group_stats else None
    return TitanicPreprocessor(
        mode=mode, aux_df=aux, use_group_survival=config.use_group_survival,
    )


def needs_scaling(model_type):
    return model_type not in TREE_TYPES


def get_model(model_type, params, random_state):
    p = dict(params)
    if model_type not in NO_SEED:
        p.setdefault(SEED_NAME.get(model_type, 'random_state'), random_state)
    if model_type in SILENT:
        key, value = SILENT[model_type]
        p.setdefault(key, value)
    return CLASSES[model_type](**p)


def make_pipeline(model_name, params, config, model_type=None):
    model_type = model_type or MODEL_TYPE[model_name]
    p = {**EXTRA_PARAMS.get(model_name, {}), **params}
    steps = [('prep', make_preprocessor(config, model_name))]
    if needs_scaling(model_type):
        steps.append(('scaler', StandardScaler()))
    steps.append(('model', get_model(model_type, p, config.random_state)))
    return Pipeline(steps)