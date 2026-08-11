from itertools import combinations

import numpy as np
import pandas as pd


def add_interactions(
    df,
    interaction_cols=None,
    exclude_cols=('target', 'application_id', 'client_id'),
    ops=('mul', 'div', 'sum', 'sub'),
    exclude_sum_sub_keywords=(
        'ratio',
        'rate',
        'pct',
        'percent',
        'share',
        'fraction',
        'index',
        'score',
        'avg',
        'mean',
        'std',
        'vol',
        'trend',
    ),
):
    '''
    Добавляет попарные взаимодействия.

    Правила:
    - mul/div создаются для всех числовых признаков
    - sum/sub НЕ создаются, если один из признаков содержит
      запрещённые ключи (ratio, rate, pct, share и т.д.)
    '''

    new_df = df.copy()

    numeric_cols = new_df.select_dtypes(include=[np.number]).columns.tolist()

    numeric_cols = [
        c for c in numeric_cols
        if c not in exclude_cols
    ]

    # исключаем бинарные признаки
    binary_cols = [
        c for c in numeric_cols
        if set(new_df[c].dropna().unique()).issubset({0, 1})
    ]

    non_binary = [
        c for c in numeric_cols
        if c not in binary_cols
    ]

    if interaction_cols is None:
        interaction_cols = non_binary
    else:
        interaction_cols = [
            c for c in interaction_cols
            if c in non_binary
        ]

    def is_bad_for_sum_sub(col):
        col = col.lower()
        return any(
            key in col
            for key in exclude_sum_sub_keywords
        )

    new_columns = {}

    vals = new_df[interaction_cols].values.astype(np.float64)

    for i, j in combinations(range(len(interaction_cols)), 2):

        c1 = interaction_cols[i]
        c2 = interaction_cols[j]

        x1 = vals[:, i]
        x2 = vals[:, j]

        block_sum_sub = (
            is_bad_for_sum_sub(c1)
            or is_bad_for_sum_sub(c2)
        )

        if 'mul' in ops:
            new_columns[f'{c1}_mul_{c2}'] = x1 * x2

        if 'div' in ops:
            new_columns[f'{c1}_div_{c2}'] = x1 / (x2 + 1e-8)
            new_columns[f'{c2}_div_{c1}'] = x2 / (x1 + 1e-8)

        if not block_sum_sub:

            if 'sum' in ops:
                new_columns[f'{c1}_sum_{c2}'] = x1 + x2

            if 'sub' in ops:
                new_columns[f'{c1}_sub_{c2}'] = x1 - x2
                new_columns[f'{c2}_sub_{c1}'] = x2 - x1

    if new_columns:
        new_df = pd.concat(
            [
                new_df,
                pd.DataFrame(new_columns, index=new_df.index)
            ],
            axis=1
        )

    return new_df