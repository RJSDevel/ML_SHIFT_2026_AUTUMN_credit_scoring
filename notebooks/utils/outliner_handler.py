import numpy as np
import pandas as pd


class OutlierHandler:
    '''
    Класс для обработки выбросов в числовых колонках.
    Поддерживает методы: 'iqr', 'zscore', 'percentile', 'mad'.
    Позволяет исключать колонки из обработки.
    Применяет winsorization (замену на границы) или удаление строк.
    '''

    def __init__(self, method='iqr', threshold=1.5, exclude_cols=None, add_outlier_flag=True):
        '''
        Parameters:
        -----------
        method : str, default='iqr'
            Метод обнаружения выбросов: 'iqr', 'zscore', 'percentile', 'mad'.
        threshold : float, default=1.5
            Порог для метода: для iqr - множитель межквартильного размаха,
            для zscore - количество стандартных отклонений,
            для mad - количество медианных абсолютных отклонений,
            для percentile - нижний и верхний перцентили (например, 0.01 и 0.99).
            Для percentile threshold задаётся как доля от 0 до 1, например, 0.01 означает отсечение 1% снизу и сверху.
        exclude_cols : list, optional
            Список колонок, которые не обрабатывать.
        action : str, default='clip'
            Действие при обнаружении выбросов: 'clip' - заменить на границы, 'remove' - удалить строки.
        '''
        self.method = method
        self.threshold = threshold
        self.exclude_cols = exclude_cols if exclude_cols is not None else []
        self.add_outlier_flag = add_outlier_flag

        self.lower_bounds = {}
        self.upper_bounds = {}
        self.fitted = False
        self.numeric_cols = []

    def fit(self, df):
        '''
        Вычисляет границы для обнаружения выбросов на обучающем наборе.
        '''
        # Определяем числовые колонки, исключая указанные
        all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        self.numeric_cols = [c for c in all_numeric if c not in self.exclude_cols]

        if not self.numeric_cols:
            print(
                'Предупреждение: нет числовых колонок для обработки после исключения.'
            )
            self.fitted = True
            return self

        for col in self.numeric_cols:
            data = df[col].dropna()
            if len(data) == 0:
                self.lower_bounds[col] = np.nan
                self.upper_bounds[col] = np.nan
                continue

            if self.method == 'iqr':
                q1 = data.quantile(0.25)
                q3 = data.quantile(0.75)
                iqr = q3 - q1
                self.lower_bounds[col] = q1 - self.threshold * iqr
                self.upper_bounds[col] = q3 + self.threshold * iqr

            elif self.method == 'zscore':
                mean = data.mean()
                std = data.std()
                self.lower_bounds[col] = mean - self.threshold * std
                self.upper_bounds[col] = mean + self.threshold * std

            elif self.method == 'percentile':
                lower = self.threshold  # например, 0.01
                upper = 1 - self.threshold  # например, 0.99
                self.lower_bounds[col] = data.quantile(lower)
                self.upper_bounds[col] = data.quantile(upper)

            elif self.method == 'mad':
                median = data.median()
                mad = 1.4826 * np.median(
                    np.abs(data - median)
                )  # масштабируем как std при нормальном распределении
                self.lower_bounds[col] = median - self.threshold * mad
                self.upper_bounds[col] = median + self.threshold * mad

            else:
                raise ValueError(f'Неизвестный метод: {self.method}')

        self.fitted = True
        return self

    def transform(self, df):
        '''
        Применяет обработку выбросов к данным.
        Добавляет признаки:
            - has_outlier: был ли выброс хотя бы в одной колонке
            - outlier_count: количество колонок с выбросами

        Выбросы заменяются на границы.
        '''

        if not self.fitted:
            raise RuntimeError('Сначала вызовите fit()')

        df = df.copy()

        # Если нет колонок для обработки, возвращаем копию
        if not self.numeric_cols:
            return df

        # Маска наличия выброса в строке
        outlier_mask = pd.Series(False, index=df.index)

        # Количество выбросов в строке
        outlier_count = pd.Series(0, index=df.index, dtype='int8')

        for col in self.numeric_cols:
            if col not in df.columns:
                continue

            lower = self.lower_bounds.get(col, np.nan)
            upper = self.upper_bounds.get(col, np.nan)

            if pd.isna(lower) or pd.isna(upper):
                continue

            # Определяем выбросы
            col_outlier = (df[col] < lower) | (df[col] > upper)

            # Общий флаг
            outlier_mask |= col_outlier

            # Считаем количество выбросов
            outlier_count += col_outlier.astype('int8')

            df[col] = np.clip(
                df[col],
                lower,
                upper
            )

        # Добавляем признаки выбросов
        df['has_outlier'] = outlier_mask.astype('int8')
        df['outlier_count'] = outlier_count

        return df

    def fit_transform(self, df):
        return self.fit(df).transform(df)
