import pandas as pd
from pandas.api.types import (
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)


class MissingValueImputer:
    '''Импутер NA значений по типам данных'''
    def __init__(self, fill_map=None):
        self.fill_map = fill_map or {}
        # обычные значения заполнения
        self.fill_values = {}
        # групповые статистики
        self.group_fill_values = {}
        self.na_cols = []

    def _default_fill(self, s):
        '''Глобальное значение заполнения.'''

        if is_numeric_dtype(s):
            value = s.median()
            return 0 if pd.isna(value) else value

        elif (
            is_object_dtype(s)
            or is_string_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
        ):
            mode = s.dropna().mode()
            return mode.iloc[0] if len(mode) else 'Unknown'

        elif is_datetime64_any_dtype(s):
            value = s.dropna().median()
            return pd.Timestamp('1900-01-01') if pd.isna(value) else value

        return None

    def fit(self, df):

        self.fill_values = {}
        self.group_fill_values = {}

        self.na_cols = [col for col in df.columns if df[col].isna().any()]

        for col in df.columns:

            # глобальное значение
            self.fill_values[col] = self._default_fill(df[col])

            # если нет правила - дальше ничего делать не нужно
            if col not in self.fill_map:
                continue

            rule = self.fill_map[col]

            group_cols = rule['groupby']
            method = rule.get('method', 'median')

            if isinstance(group_cols, str):
                group_cols = [group_cols]

            if method == 'median':
                stats = df.groupby(group_cols, dropna=False)[col].median()

            elif method == 'mean':
                stats = df.groupby(group_cols, dropna=False)[col].mean()

            elif method == 'mode':

                def first_mode(x):
                    m = x.mode()
                    return m.iloc[0] if len(m) else None

                stats = df.groupby(group_cols, dropna=False)[col].agg(first_mode)

            else:
                raise ValueError(f'Неизвестный метод {method}')

            self.group_fill_values[col] = stats

        return self

    def transform(self, df):

        df = df.copy()

        for col in self.na_cols:
            df[f'{col}_IS_NA'] = df[col].isna()

        for col in df.columns:

            if col not in self.fill_values:
                continue

            # обычное заполнение
            if col not in self.fill_map:
                df[col] = df[col].fillna(self.fill_values[col])
                continue

            rule = self.fill_map[col]

            group_cols = rule['groupby']
            if isinstance(group_cols, str):
                group_cols = [group_cols]

            stats = self.group_fill_values[col]
            global_value = self.fill_values[col]

            mask = df[col].isna()

            if not mask.any():
                continue

            for idx in df.index[mask]:

                if len(group_cols) == 1:
                    key = df.at[idx, group_cols[0]]
                else:
                    key = tuple(df.loc[idx, group_cols])

                try:
                    value = stats.loc[key]

                    if pd.isna(value):
                        value = global_value

                except KeyError:
                    value = global_value

                df.at[idx, col] = value

        return df

    def fit_transform(self, df):
        return self.fit(df).transform(df)
