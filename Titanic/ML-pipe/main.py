import copy
import joblib
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from config import Config
from train import Trainer
from logs import Logger
from hyperopt import run_optuna_search, build_pipeline, cv_metrics
from ensemble import build_ensembles


def main():
    cfg = Config()
    train_df = pd.read_csv(cfg.train_path)
    X = train_df.drop(columns=[cfg.target])
    y = train_df[cfg.target]

    logger = Logger(cfg.results_path)
    trainer = Trainer(cfg)
    models_dir = Path(cfg.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    for name, mc in cfg.models.items():
        if cfg.to_train.get(name, False):
            trainer.train_model(name, mc, X, y)
    logger.add_experiments(trainer.results)

    for name, do_opt in cfg.to_optimize.items():
        if not do_opt:
            continue
        print(f"\n[Optuna] {name}")
        res = run_optuna_search(
            name, X, y,
            n_trials=cfg.optuna_n_trials,
            n_splits=cfg.n_splits,
            timeout=cfg.optuna_timeout,
            storage=cfg.optuna_storage,
        )
        best_params = res['best_params']
        m = cv_metrics(name, best_params, X, y, cfg.n_splits, cfg.random_state)
        m['model'] = f'{name}_optuna'
        m['params'] = best_params
        logger.add_experiment(m)
        print(f"  best AUC={m['oof_auc']:.4f} params={best_params}")

        pipe = build_pipeline(name, best_params)
        trainer.unfitted_models[name] = copy.deepcopy(pipe)
        pipe.fit(X, y)
        joblib.dump(pipe, models_dir / f'{name}_optuna.joblib')
        trainer.fitted_models[name] = pipe

    if trainer.fitted_models:
        print("\n[Ensembles]")
        base_for_ens = {
            k: v for k, v in trainer.fitted_models.items()
            if k in cfg.ensemble_base_models
        }
        unfitted_for_ens = {
            k: v for k, v in trainer.unfitted_models.items()
            if k in cfg.ensemble_base_models
        }
        ensembles, oof_results = build_ensembles(
            base_for_ens, unfitted_for_ens, X, y, n_splits=cfg.n_splits
        )
        for ens_name, ens_model in ensembles.items():
            oof_pred = oof_results[ens_name]['pred']
            oof_prob = oof_results[ens_name]['prob']
            logger.add_experiment({
                'model': ens_name,
                'params': {'base': list(base_for_ens.keys())},
                'cv_accuracy': accuracy_score(y, oof_pred),
                'cv_std': 0.0,
                'oof_accuracy': accuracy_score(y, oof_pred),
                'oof_auc': roc_auc_score(y, oof_prob),
                'time': 0,
            })
            joblib.dump(ens_model, models_dir / f'{ens_name}.joblib')

    logger.save_experiments()

    best = max(logger.experiments, key=lambda e: e.get('oof_auc') or 0)
    print(f"\n=== BEST MODEL: {best['model']} | OOF AUC = {best['oof_auc']:.4f} ===")


if __name__ == "__main__":
    main()