from pathlib import Path


class Logger:
    def __init__(self, results_path):
        self.results_path = Path(results_path)
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        self.experiments = []

    def add_experiment(self, experiment: dict):
        self.experiments.append(experiment)

    def add_experiments(self, experiments: list):
        self.experiments.extend(experiments)

    def _format_params(self, params: dict) -> str:
        if not params:
            return "-"
        return ", ".join(f"{k}={v}" for k, v in params.items())

    def _build_table(self, experiments=None):
        exps = experiments or self.experiments
        if not exps:
            return "No experiments recorded.\n"

        headers = ['Model', 'CV Acc', 'OOF Acc', 'OOF AUC', 'Time', 'Params']
        rows = []
        for e in exps:
            rows.append([
                e.get('model', '?'),
                f"{e.get('cv_accuracy', 0):.4f} ± {e.get('cv_std', 0):.4f}",
                f"{e.get('oof_accuracy', 0):.4f}",
                f"{e.get('oof_auc', 0):.4f}" if e.get('oof_auc') is not None else "N/A",
                f"{e.get('time', 0):.1f}s",
                self._format_params(e.get('params', {})),
            ])

        all_rows = [headers] + rows
        col_widths = [max(len(str(row[i])) for row in all_rows)
                      for i in range(len(headers))]

        def format_row(row):
            parts = []
            for i, cell in enumerate(row):
                align = '<' if i in (0, 5) else '^'
                parts.append(f"{str(cell):{align}{col_widths[i]}}")
            return " | ".join(parts)

        lines = [format_row(headers)]
        lines.append("-+-".join("-" * w for w in col_widths))
        lines.extend(format_row(row) for row in rows)
        return "\n".join(lines) + "\n"

    def save_results(self, results=None):
        text = self._build_table(results)
        with open(self.results_path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(text)
        print(f"Results saved to {self.results_path}")

    def save_experiments(self):
        self.save_results(self.experiments)