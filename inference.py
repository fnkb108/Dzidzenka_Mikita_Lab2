import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from modules.transformers import TARGET, fix_target_units, regression_metrics


def load_model(model_path: Path):
    """Загружает сохранённый сквозной пайплайн (предобработка + модель)."""
    return joblib.load(model_path)


def predict(model, X: pd.DataFrame):
    """Получает прогноз месячной стоимости аренды (₽) по сырым признакам X."""
    return model.predict(X)


def main():
    parser = argparse.ArgumentParser(
        description="Запуск инференса модели аренды квартир на сыром CSV-файле."
    )
    parser.add_argument(
        "--test_path",
        type=str,
        required=True,
        help="Путь к сырой тестовой выборке (CSV).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(ROOT / "models" / "best_model.joblib"),
        help="Путь к сохранённой модели joblib (по умолчанию: models/best_model.joblib).",
    )
    args = parser.parse_args()

    test_path = Path(args.test_path).resolve()
    model_path = Path(args.model_path).resolve()

    if not test_path.exists():
        raise FileNotFoundError(f"Тестовый файл не найден: {test_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")

    test_df = pd.read_csv(test_path, encoding="utf-8", sep=",")
    model = load_model(model_path)

    feature_df = test_df.drop(columns=[TARGET], errors="ignore")
    preds = predict(model, feature_df)

    out_df = test_df.copy()
    out_df["predict"] = preds

    stem = test_path.stem
    out_dir = test_path.parent
    predicts_path = out_dir / f"{stem}_predicts.csv"
    metrics_path = out_dir / f"{stem}_metrics.txt"

    out_df.to_csv(predicts_path, index=False, encoding="utf-8")

    if TARGET not in test_df.columns:
        raise ValueError(
            f"Целевая колонка '{TARGET}' не найдена в {test_path}; невозможно посчитать метрики."
        )

    metrics = regression_metrics(test_df[TARGET], preds)
    metrics_line = f"R2={metrics['R2']:.4f}|MAE={metrics['MAE']:.2f}|RMSE={metrics['RMSE']:.2f}"
    metrics_path.write_text(metrics_line + "\n", encoding="utf-8")

    print(f"Загружена тестовая выборка: {test_path} ({len(test_df)} строк)")
    print(f"Предсказания сохранены: {predicts_path}")
    print(f"Метрики сохранены: {metrics_path}")
    print(metrics_line)

    low_mask = test_df[TARGET] < 5000
    if low_mask.any():
        clean_metrics = regression_metrics(fix_target_units(test_df[TARGET]), preds)
        print(
            f"Диагностика (rent_rub < 5000 -> * 1000, {int(low_mask.sum())} строк): "
            f"R2={clean_metrics['R2']:.4f}|MAE={clean_metrics['MAE']:.2f}|RMSE={clean_metrics['RMSE']:.2f}"
        )


if __name__ == "__main__":
    main()
