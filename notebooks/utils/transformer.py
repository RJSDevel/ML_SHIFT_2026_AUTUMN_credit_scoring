import numpy as np
import pandas as pd


def add_transforms(
    df, transforms=None, exclude_cols=('target', 'application_id', 'client_id')
):
    '''
    Добавляет унарные преобразования (log, sqrt, rank, poly и т.д.)
    для всех небинарных числовых колонок.
    '''
    if transforms is None:
        transforms = [
            ('log', lambda x: np.log1p(np.clip(x, 0, None))),
            ('sqrt', lambda x: np.sqrt(np.clip(x, 0, None))),
            ('reciprocal', lambda x: np.where(np.abs(x) < 1e-6, 0, 1 / x)),
            ('rank', lambda x: x.rank(pct=True)),
            ('is_zero', lambda x: (x == 0).astype(int)),
            ('poly_2', lambda x: x**2),
            ('poly_3', lambda x: x**3),
        ]

    new_df = df.copy()

    numeric_cols = new_df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in exclude_cols]

    # бинарные колонки (0/1) пропускаем
    binary_cols = [
        c for c in numeric_cols if set(new_df[c].dropna().unique()).issubset({0, 1})
    ]
    transform_cols = [c for c in numeric_cols if c not in binary_cols]

    new_columns = {}
    for col in transform_cols:
        for suffix, func in transforms:
            try:
                new_columns[f'{col}_{suffix}'] = func(new_df[col])
            except Exception as e:
                print(f'Error: {col}_{suffix} can\'be created,', e)

    if new_columns:
        new_cols_df = pd.DataFrame(new_columns, index=new_df.index)
        new_df = pd.concat([new_df, new_cols_df], axis=1)

    return new_df
