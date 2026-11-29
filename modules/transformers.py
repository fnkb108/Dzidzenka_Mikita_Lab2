import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)

RANDOM_STATE = 42
TARGET = "rent_rub"
ID_COLS = ["listing_id", "publication_date"]

RAW_NUM_COLS = [
    "year_built",
    "floors_total",
    "floor",
    "elevator",
    "rooms",
    "total_area",
    "living_area",
    "kitchen_area",
    "ceiling_height",
    "appliances",
    "balcony",
    "metro_distance_m",
    "distance_to_center_km",
    "pets_allowed",
    "description_length",
    "photos_count",
    "owner_rating",
]

RAW_CAT_COLS = [
    "district",
    "house_type",
    "renovation",
    "furniture",
    "parking",
    "seller_type",
]

RENOVATION_MAP = {
    "без ремонта": "без ремонта",
    "требует ремонта": "без ремонта",
    "нет ремонта": "без ремонта",
    "косметический": "косметический",
    "косметика": "косметический",
    "косм.": "косметический",
    "косметический ремонт": "косметический",
    "евроремонт": "евроремонт",
    "евро": "евроремонт",
    "евро-ремонт": "евроремонт",
    "дизайнерский": "дизайнерский",
    "дизайн": "дизайнерский",
    "дизайнерский ремонт": "дизайнерский",
    "авторский": "дизайнерский",
}

RENOVATION_ORDER = ["без ремонта", "косметический", "евроремонт", "дизайнерский"]

def clean_renovation_value(val):
    """Нормализует строки ``renovation``"""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    return RENOVATION_MAP.get(s, np.nan)

def fix_target_units(y):
    """Преобразует массив целевой переменной (исправляет ошибки ввода цены в тыс. руб.)"""
    arr = np.asarray(y, dtype=float).copy()
    mask = arr < 5000.0
    arr[mask] = arr[mask] * 1000.0
    return arr

def regression_metrics(y_true, y_pred):
    """Вычисляет следующие метрики: R2, MAE, RMSE."""
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
    }


class RentBaseCleaner(BaseEstimator, TransformerMixin):
    """детерминированная построчная очистка без обучения статистик.

    Fixes:
    - нормализует renovation в renovation_clean;
    - заменяет ``metro_distance_m == 99999`` на NaN и создает ``has_metro``;
    - устанавливает ``kitchen_area_clean = 0`` для студий (``rooms == 0``) и добавляет ``is_studio``;
    - разделяет ``seller_type == 'агентство'`` и заполняет структурные пропуски ``owner_rating``;
    - заменяет ``ceiling_height > cap_ceiling`` и
      ``living_area > total_area`` на NaN для последующей импутации;
    - ограничивает ``floor_clean = min(floor, floors_total)``.
    """

    def __init__(self, cap_ceiling=4.0):
        self.cap_ceiling = cap_ceiling

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()

        X["renovation_clean"] = X["renovation"].map(clean_renovation_value)

        metro_raw = pd.to_numeric(X["metro_distance_m"], errors="coerce")
        X["has_metro"] = (metro_raw != 99999).astype(float)
        X["metro_dist_clean"] = metro_raw.replace(99999, np.nan)

        rooms = pd.to_numeric(X["rooms"], errors="coerce")
        X["is_studio"] = (rooms == 0).astype(float)
        kitchen = pd.to_numeric(X["kitchen_area"], errors="coerce")
        X["kitchen_area_clean"] = np.where(rooms == 0, 0.0, kitchen)

        X["is_owner"] = (X["seller_type"] == "собственник").astype(float)
        X["owner_rating_clean"] = pd.to_numeric(X["owner_rating"], errors="coerce").fillna(0.0)

        ch = pd.to_numeric(X["ceiling_height"], errors="coerce")
        X["ceiling_height_clean"] = np.where(ch > self.cap_ceiling, np.nan, ch)

        floors_total = pd.to_numeric(X["floors_total"], errors="coerce")
        floor = pd.to_numeric(X["floor"], errors="coerce")
        X["floor_clean"] = np.minimum(floor, floors_total)

        total_area = pd.to_numeric(X["total_area"], errors="coerce")
        living_area = pd.to_numeric(X["living_area"], errors="coerce")
        X["living_area_clean"] = np.where(living_area > total_area, np.nan, living_area)

        return X

    def get_feature_names_out(self, input_features=None):
        """: возвращает список исходных и добавленных колонок"""
        added = [
            "renovation_clean",
            "has_metro",
            "metro_dist_clean",
            "is_studio",
            "kitchen_area_clean",
            "is_owner",
            "owner_rating_clean",
            "ceiling_height_clean",
            "floor_clean",
            "living_area_clean",
        ]
        base = list(self.feature_names_in_) if hasattr(self, "feature_names_in_") else list(input_features or [])
        return np.asarray(base + added, dtype=object)


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Ввод пропущенных значений для ``колонок`` медианой соответствующей группы обученной на ``train``."""

    def __init__(self, column, by):
        self.column = column
        self.by = by

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.group_medians_ = X.groupby(self.by, dropna=False)[self.column].median().to_dict()
        self.global_median_ = float(X[self.column].median())
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        fill_vals = X[self.by].map(self.group_medians_).fillna(self.global_median_)
        X[self.column] = pd.to_numeric(X[self.column], errors="coerce").fillna(fill_vals)
        return X

    def get_feature_names_out(self, input_features=None):
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray(input_features, dtype=object)


class RentFeatureGenerator(BaseEstimator, TransformerMixin):
    """Генерация доменных признаков (без обучения статистик)."""

    def __init__(self, add_ratios=True, add_nonlinear=True, add_era=True, add_date=True):
        self.add_ratios = add_ratios
        self.add_nonlinear = add_nonlinear
        self.add_era = add_era
        self.add_date = add_date

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()

        total_area = pd.to_numeric(X["total_area"], errors="coerce").clip(lower=1.0)
        floors_total = pd.to_numeric(X["floors_total"], errors="coerce").clip(lower=1.0)
        floor_clean = pd.to_numeric(X["floor_clean"], errors="coerce")

        if self.add_ratios:
            X["floor_ratio"] = floor_clean / floors_total
            X["is_first_floor"] = (floor_clean == 1).astype(float)
            X["is_last_floor"] = (floor_clean == floors_total).astype(float)
            X["living_ratio"] = pd.to_numeric(X["living_area_clean"], errors="coerce") / total_area
            X["kitchen_ratio"] = pd.to_numeric(X["kitchen_area_clean"], errors="coerce") / total_area

        if self.add_nonlinear:
            dist_c = pd.to_numeric(X["distance_to_center_km"], errors="coerce").clip(lower=0.0)
            X["log_total_area"] = np.log1p(total_area)
            X["log_dist_center"] = np.log1p(dist_c)
            X["inv_dist_center"] = 1.0 / (1.0 + dist_c)
            X["log_metro_dist"] = np.log1p(pd.to_numeric(X["metro_dist_clean"], errors="coerce").clip(lower=0.0))
            X["building_age"] = 2026.0 - pd.to_numeric(X["year_built"], errors="coerce")
            X["log_photos"] = np.log1p(pd.to_numeric(X["photos_count"], errors="coerce").clip(lower=0.0))
            X["log_desc_len"] = np.log1p(pd.to_numeric(X["description_length"], errors="coerce").clip(lower=0.0))

        if self.add_era:
            yb = pd.to_numeric(X["year_built"], errors="coerce")
            X["building_era"] = np.select(
                [
                    yb <= 1955,
                    (yb > 1955) & (yb <= 1975),
                    (yb > 1975) & (yb <= 1995),
                    (yb > 1995) & (yb <= 2010),
                    yb > 2010,
                ],
                ["pre_1955", "1956_1975", "1976_1995", "1996_2010", "post_2010"],
                default="unknown",
            )

        if self.add_date and "publication_date" in X.columns:
            dt = pd.to_datetime(X["publication_date"], errors="coerce")
            X["pub_month"] = dt.dt.month.astype(float)
            X["pub_dow"] = dt.dt.day_of_week.astype(float)

        return X


BASE_NUM_COLS = [
    "year_built",
    "floors_total",
    "floor_clean",
    "elevator",
    "rooms",
    "total_area",
    "living_area_clean",
    "kitchen_area_clean",
    "ceiling_height_clean",
    "appliances",
    "balcony",
    "has_metro",
    "metro_dist_clean",
    "distance_to_center_km",
    "pets_allowed",
    "is_owner",
    "owner_rating_clean",
    "description_length",
    "photos_count",
]

BASE_CAT_COLS = [
    "district",
    "house_type",
    "renovation_clean",
    "furniture",
    "parking",
    "seller_type",
]

FE_SPLINE_COLS = [
    "log_total_area",
    "distance_to_center_km",
    "year_built",
    "log_metro_dist",
    "photos_count",
    "ceiling_height_clean",
]

FE_NUM_COLS = [
    "year_built",
    "building_age",
    "floors_total",
    "floor_clean",
    "floor_ratio",
    "is_first_floor",
    "is_last_floor",
    "elevator",
    "rooms",
    "is_studio",
    "total_area",
    "log_total_area",
    "living_area_clean",
    "living_ratio",
    "kitchen_area_clean",
    "kitchen_ratio",
    "ceiling_height_clean",
    "appliances",
    "balcony",
    "has_metro",
    "metro_dist_clean",
    "log_metro_dist",
    "distance_to_center_km",
    "log_dist_center",
    "inv_dist_center",
    "pets_allowed",
    "is_owner",
    "owner_rating_clean",
    "log_desc_len",
    "photos_count",
    "log_photos",
    "pub_month",
    "pub_dow",
]

FE_CAT_COLS = [
    "district",
    "house_type",
    "renovation_clean",
    "furniture",
    "parking",
    "seller_type",
    "building_era",
]


def make_base_preprocessor():
    """Базовый Pipeline: очистка аномалий, заполнение пропусков (медиана / 'Не указано'),
    масштабирование числовых и One-Hot-кодирование категориальных признаков."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Не указано")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ct = ColumnTransformer(
        transformers=[
            ("num", num_pipe, BASE_NUM_COLS),
            ("cat", cat_pipe, BASE_CAT_COLS),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("clean", RentBaseCleaner()),
        ("prep", ct),
    ])


def make_fe_preprocessor(mode="fe"):
    """Расширенный препроцессор.
        Режимы (mode):
        - 'fe': базовый набор новых признаков;
        - 'spline': добавляет кубические B-сплайны для нелинейных числовых признаков;
        - 'poly': добавляет полиномиальные признаки и взаимодействия 2-й степени.
        """
    if mode not in {"fe", "spline", "poly"}:
        raise ValueError(f"Unknown mode: {mode}")

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Не указано")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    if mode == "spline":
        other_num = [c for c in FE_NUM_COLS if c not in FE_SPLINE_COLS]
        spline_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("spline", SplineTransformer(n_knots=7, degree=3)),
            ("scaler", StandardScaler()),
        ])
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        ct = ColumnTransformer(
            transformers=[
                ("spl", spline_pipe, FE_SPLINE_COLS),
                ("num", num_pipe, other_num),
                ("cat", cat_pipe, FE_CAT_COLS),
            ],
            remainder="drop",
        )
    else:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        ct = ColumnTransformer(
            transformers=[
                ("num", num_pipe, FE_NUM_COLS),
                ("cat", cat_pipe, FE_CAT_COLS),
            ],
            remainder="drop",
        )

    steps = [
        ("clean", RentBaseCleaner()),
        ("imp_year", GroupMedianImputer(column="year_built", by="house_type")),
        ("imp_ceil", GroupMedianImputer(column="ceiling_height_clean", by="house_type")),
        ("imp_liv", GroupMedianImputer(column="living_area_clean", by="rooms")),
        ("fe", RentFeatureGenerator()),
        ("prep", ct),
    ]
    if mode == "poly":
        steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))

    return Pipeline(steps)