import copy

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from config import Config


class AveragingEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, estimators, weights=None):
        self.estimators = estimators  # dict {name: fitted_pipeline}
        self.weights = weights  # optional dict {name: weight}

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        probas = []
        total_weight = 0.0
        for name, pipe in self.estimators.items():
            w = self.weights.get(name, 1.0) if self.weights else 1.0
            probas.append(pipe.predict_proba(X)[:, 1] * w)
            total_weight += w
        avg = np.sum(probas, axis=0) / total_weight
        return np.column_stack([1 - avg, avg])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class VotingEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, estimators, voting='soft', weights=None):
        self.estimators = estimators
        self.voting = voting
        self.weights = weights

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        probas = []
        total_weight = 0.0
        for name, pipe in self.estimators.items():
            w = self.weights.get(name, 1.0) if self.weights else 1.0
            probas.append(pipe.predict_proba(X)[:, 1] * w)
            total_weight += w
        avg = np.sum(probas, axis=0) / total_weight
        return np.column_stack([1 - avg, avg])

    def predict(self, X):
        if self.voting == 'soft':
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
        preds = np.array([pipe.predict(X) for pipe in self.estimators.values()])
        if self.weights:
            w = np.array([self.weights.get(n, 1.0) for n in self.estimators])
            score = np.sum(preds * w[:, None], axis=0) / np.sum(w)
        else:
            score = np.mean(preds, axis=0)
        return (score >= 0.5).astype(int)


class StackingEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, estimators, meta_model=None, n_splits=5, random_state=42):
        self.estimators = estimators
        self.meta_model = meta_model or LogisticRegression(max_iter=1000, random_state=42)
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state,
        )
        names = list(self.estimators)
        oof_features = np.zeros((len(X), len(names)))
        for train_idx, val_idx in skf.split(X, y):
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            X_va = X.iloc[val_idx]
            for j, name in enumerate(names):
                pipe = copy.deepcopy(self.estimators[name])
                pipe.fit(X_tr, y_tr)
                oof_features[val_idx, j] = pipe.predict_proba(X_va)[:, 1]

        self.meta_model_ = copy.deepcopy(self.meta_model)
        self.meta_model_.fit(oof_features, y)
        self.oof_proba_ = self.meta_model_.predict_proba(oof_features)[:, 1]
        self.oof_pred_ = (self.oof_proba_ >= 0.5).astype(int)

        self.fitted_estimators_ = {}
        for name in names:
            pipe = copy.deepcopy(self.estimators[name])
            pipe.fit(X, y)
            self.fitted_estimators_[name] = pipe
        return self

    def predict_proba(self, X):
        meta_features = np.column_stack([
            pipe.predict_proba(X)[:, 1]
            for pipe in self.fitted_estimators_.values()
        ])
        return self.meta_model_.predict_proba(meta_features)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_ensembles(fitted_models, unfitted_models, X_train, y_train, n_splits=5):
    """Построить все виды ансамблей.

    fitted_models: {name: fitted_pipeline} — для averaging/voting;
    unfitted_models: {name: unfitted_pipeline} — для stacking.
    Возвращает (ensembles, oof_results) с честными OOF-предсказаниями.
    """
    random_state = Config.random_state
    ensembles = {}
    oof_results = {}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n = len(X_train)

    oof_avg_proba = np.zeros(n)
    oof_voting_hard_pred = np.zeros(n, dtype=int)
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_va = X_train.iloc[val_idx]
        fold_probas = []
        fold_preds = []
        for name, pipe in fitted_models.items():
            pipe_copy = copy.deepcopy(pipe)
            pipe_copy.fit(X_tr, y_tr)
            fold_probas.append(pipe_copy.predict_proba(X_va)[:, 1])
            fold_preds.append(pipe_copy.predict(X_va))
        oof_avg_proba[val_idx] = np.mean(fold_probas, axis=0)
        oof_voting_hard_pred[val_idx] = (np.mean(fold_preds, axis=0) >= 0.5).astype(int)

    avg = AveragingEnsemble(fitted_models)
    avg.fit(X_train, y_train)
    ensembles['averaging'] = avg
    oof_results['averaging'] = {
        'pred': (oof_avg_proba >= 0.5).astype(int),
        'prob': oof_avg_proba,
    }

    voting = VotingEnsemble(fitted_models, voting='soft')
    voting.fit(X_train, y_train)
    ensembles['voting_soft'] = voting
    oof_results['voting_soft'] = {
        'pred': (oof_avg_proba >= 0.5).astype(int),
        'prob': oof_avg_proba,
    }

    voting_hard = VotingEnsemble(fitted_models, voting='hard')
    voting_hard.fit(X_train, y_train)
    ensembles['voting_hard'] = voting_hard
    oof_results['voting_hard'] = {
        'pred': oof_voting_hard_pred,
        'prob': oof_avg_proba,
    }

    unfitted_for_stack = {name: copy.deepcopy(pipe) for name, pipe in unfitted_models.items()}
    stack_logreg = StackingEnsemble(
        unfitted_for_stack,
        meta_model=LogisticRegression(max_iter=1000, random_state=random_state),
        n_splits=n_splits,
        random_state=random_state,
    )
    stack_logreg.fit(X_train, y_train)
    ensembles['stacking_logreg'] = stack_logreg
    oof_results['stacking_logreg'] = {
        'pred': stack_logreg.oof_pred_,
        'prob': stack_logreg.oof_proba_,
    }

    stack_ridge = StackingEnsemble(
        unfitted_for_stack,
        meta_model=LogisticRegression(penalty='l2', C=1.0, max_iter=1000,
                                      random_state=random_state),
        n_splits=n_splits,
        random_state=random_state,
    )
    stack_ridge.fit(X_train, y_train)
    ensembles['stacking_ridge'] = stack_ridge
    oof_results['stacking_ridge'] = {
        'pred': stack_ridge.oof_pred_,
        'prob': stack_ridge.oof_proba_,
    }

    return ensembles, oof_results