import numpy as np

import consts


class NumericToCategoryTransformer:
    def __init__(self, max_unique=10, exclude_cols=None):
        self.max_unique = max_unique
        self.exclude_cols = exclude_cols or []
        self.category_cols_ = None

    def fit(self, X):
        category_cols = []

        for col in X.columns:

            if col in self.exclude_cols:
                continue

            s = X[col]

            # уже категориальные
            if s.dtype == 'object' or str(s.dtype) == 'category' or s.dtype == 'bool':
                category_cols.append(col)
                continue

            # числовые
            if np.issubdtype(s.dtype, np.number) and not any(
                x in col for x in ('ratio', 'sum', 'mul', 'div', 'sub')
            ):

                n_unique = s.nunique(dropna=False)
                values = set(s.dropna().unique())

                # 0/1
                if values.issubset({0, 1}) or n_unique <= self.max_unique:
                    category_cols.append(col)

        self.category_cols_ = category_cols

        return self

    def transform(self, X):
        X = X.copy()

        for col in self.category_cols_:
            if col not in X.columns:
                continue

            # только числовые категории переводим в строку
            if np.issubdtype(X[col].dtype, np.number):
                X[col] = (
                    X[col].fillna(consts.CONST_DATASET_NA_VALUE).astype(int).astype(str)
                )
            # если уже object/category/string
            else:
                X[col] = X[col].fillna('missing').astype(str)

        return X

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
