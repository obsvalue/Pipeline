from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    """Config for ML pipeline."""
    train_path = BASE_DIR / 'Dataset' / 'train.csv'
    test_path = BASE_DIR / 'Dataset' / 'test.csv'
    results_path = BASE_DIR / 'ClassicML' / 'results.txt'
    submission_dir = BASE_DIR / 'ClassicML' / 'submissions'
    models_dir = BASE_DIR / 'ClassicML' / 'models'
    optuna_storage = f"sqlite:///{BASE_DIR / 'ClassicML' / 'optuna.db'}"

    n_splits = 5
    random_state = 42
    shuffle = True
    target = 'Survived'

    tree_preprocessing = True
    tree_models = ['decision_tree', 'random_forest', 'catboost', 'lightgbm', 'xgboost']
    use_group_survival = True
    aux_group_stats = True
    optuna_study_suffix = 'v2'

    models = {
        'logistic_regression': {
            'type': 'LogisticRegression',
            'params': {'C': 0.04716720188932501, 'max_iter': 2000},
        },
        'lasso_logreg': {
            'type': 'LogisticRegression',
            'params': {'C': 0.1875461968165448, 'penalty': 'l1', 'solver': 'liblinear',
                       'max_iter': 2000},
        },
        'ridge_logreg': {
            'type': 'LogisticRegression',
            'params': {'C': 0.050186702217792, 'penalty': 'l2', 'solver': 'lbfgs',
                       'max_iter': 2000},
        },
        'elasticnet_logreg': {
            'type': 'LogisticRegression',
            'params': {'C': 0.07765384467274371, 'penalty': 'elasticnet',
                       'l1_ratio': 0.345404655345959, 'solver': 'saga', 'max_iter': 5000},
        },
        'knn': {
            'type': 'KNeighborsClassifier',
            'params': {'n_neighbors': 24, 'weights': 'uniform', 'metric': 'manhattan'},
        },
        'decision_tree': {
            'type': 'DecisionTreeClassifier',
            'params': {'max_depth': 4, 'min_samples_split': 19, 'min_samples_leaf': 8,
                       'criterion': 'gini'},
        },
        'random_forest': {
            'type': 'RandomForestClassifier',
            'params': {'n_estimators': 350, 'max_depth': 6, 'min_samples_split': 2,
                       'min_samples_leaf': 1},
        },
        'catboost': {
            'type': 'CatBoostClassifier',
            'params': {'iterations': 600, 'learning_rate': 0.02470122359006661, 'depth': 3,
                       'l2_leaf_reg': 24.310788679834666},
        },
        'lightgbm': {
            'type': 'LGBMClassifier',
            'params': {'n_estimators': 750, 'learning_rate': 0.010266449029701433,
                       'max_depth': 10, 'num_leaves': 126, 'min_child_samples': 44,
                       'reg_alpha': 1.8284594242351445e-05, 'reg_lambda': 0.5918704050223058},
        },
        'xgboost': {
            'type': 'XGBClassifier',
            'params': {'n_estimators': 100, 'learning_rate': 0.1225672961737042, 'max_depth': 7,
                       'min_child_weight': 6, 'reg_alpha': 8.710364983678612e-08,
                       'reg_lambda': 0.3955324713786322},
        },
    }

    to_train = {
        'logistic_regression': True,
        'lasso_logreg': True,
        'ridge_logreg': True,
        'elasticnet_logreg': True,
        'knn': True,
        'decision_tree': True,
        'random_forest': True,
        'catboost': True,
        'lightgbm': True,
        'xgboost': True,
    }

    to_inference = {
        'logistic_regression': False,
        'lasso_logreg': False,
        'ridge_logreg': False,
        'elasticnet_logreg': False,
        'knn': False,
        'decision_tree': False,
        'random_forest': True,
        'catboost': True,
        'lightgbm': True,
        'xgboost': True,
        'averaging': True,
        'voting_soft': True,
        'voting_hard': True,
        'stacking_logreg': True,
        'stacking_ridge': False,
    }

    to_optimize = {
        'logistic_regression': False,
        'lasso_logreg': False,
        'ridge_logreg': False,
        'elasticnet_logreg': False,
        'knn': False,
        'decision_tree': False,
        'random_forest': False,
        'catboost': False,
        'lightgbm': False,
        'xgboost': False,
    }

    ensemble_base_models = [
        'catboost',
        'lightgbm',
        'xgboost',
        'random_forest',
        'logistic_regression',
    ]

    submit_all = False
    optuna_n_trials = 30
    optuna_timeout = 300