from pathlib import Path

import joblib
import pandas as pd

from config import Config


class Inference:
    def __init__(self, config):
        self.config = config
        self.models_dir = Path(config.models_dir)
        self.submission_dir = Path(config.submission_dir)
        self.submission_dir.mkdir(parents=True, exist_ok=True)

    def load_model(self, model_name):
        model_path = self.models_dir / f'{model_name}.joblib'
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model '{model_name}' not found at {model_path}. "
                f"Run main.py first."
            )
        return joblib.load(model_path)

    def create_submission(self, model_name, X_test):
        print(f"\nLoading {model_name}...")
        pipe = self.load_model(model_name)
        print("Predicting on test set...")

        test_preds = pipe.predict(X_test)

        submission = pd.DataFrame({
            'PassengerId': X_test['PassengerId'],
            'Survived': test_preds.astype(int),
        })
        submission_path = self.submission_dir / f'{model_name}_submission.csv'
        submission.to_csv(submission_path, index=False)
        print(f"  Saved to {submission_path}")
        print(f"  Survived: 0={(submission['Survived'] == 0).sum()}, "
              f"1={(submission['Survived'] == 1).sum()}")
        return submission


def main():
    cfg = Config()
    test_df = pd.read_csv(cfg.test_path)
    inference = Inference(cfg)

    if getattr(cfg, 'submit_all', False):
        for path in sorted(Path(cfg.models_dir).glob('*.joblib')):
            inference.create_submission(path.stem, test_df)
    else:
        for model_name, enabled in cfg.to_inference.items():
            if enabled:
                inference.create_submission(model_name, test_df)


if __name__ == "__main__":
    main()