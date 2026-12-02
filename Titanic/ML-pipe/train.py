import time
import copy
import joblib
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score

from models import make_pipeline

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn.linear_model')
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn.linear_model')

class Trainer:
    def __init__(self, config):
        self.config = config
        self.skf = StratifiedKFold(
            n_splits=config.n_splits,
            shuffle=config.shuffle,
            random_state=config.random_state,
        )
        self.results = []
        self.fitted_models = {}
        self.unfitted_models = {}
        self.models_dir = Path(config.models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def train_model(self, model_name, model_config, X, y):
        """Train single model with CV."""
        print(f"\nTraining {model_name}...")
        pipe = make_pipeline(
            model_name, model_config['params'], self.config,
            model_type=model_config['type'],
        )
        self.unfitted_models[model_name] = copy.deepcopy(pipe)

        has_proba = hasattr(pipe.named_steps['model'], 'predict_proba')
        oof_preds = np.zeros(len(X))
        oof_probs = np.zeros(len(X))
        fold_scores = []
        start_time = time.time()
        for fold, (train_idx, val_idx) in enumerate(self.skf.split(X, y), 1):
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
            pipe_copy = copy.deepcopy(pipe)
            pipe_copy.fit(X_tr, y_tr)
            preds = pipe_copy.predict(X_va)
            oof_preds[val_idx] = preds
            if has_proba:
                oof_probs[val_idx] = pipe_copy.predict_proba(X_va)[:, 1]
            acc = accuracy_score(y_va, preds)
            fold_scores.append(acc)
            print(f"  Fold {fold} Accuracy: {acc:.4f}")
        elapsed_time = time.time() - start_time

        mean_acc = np.mean(fold_scores)
        std_acc = np.std(fold_scores)
        oof_acc = accuracy_score(y, oof_preds)
        oof_auc = roc_auc_score(y, oof_probs) if has_proba else None
        print(f"  Mean CV Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
        print(f"  OOF Accuracy: {oof_acc:.4f}")
        print(f"  OOF ROC-AUC: {oof_auc:.4f}" if oof_auc is not None else "  OOF ROC-AUC: N/A")
        print(f"  Time: {elapsed_time:.1f}s")

        pipe.fit(X, y)
        joblib.dump(pipe, self.models_dir / f'{model_name}.joblib')
        self.fitted_models[model_name] = pipe
        result = {
            'model': model_name,
            'params': model_config['params'],
            'cv_accuracy': mean_acc,
            'cv_std': std_acc,
            'oof_accuracy': oof_acc,
            'oof_auc': oof_auc,
            'time': elapsed_time,
        }
        self.results.append(result)
        return result