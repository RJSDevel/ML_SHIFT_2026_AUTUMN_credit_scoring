import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path('..').resolve()))

from consts import CONST_DATASET_NA_VALUE


def create_previous_loans_features(previous_loans):
    df = previous_loans.copy()

    # если есть статус - используем, иначе выводим по closed_days_ago
    if 'status' not in df.columns:
        df['status'] = np.where(df['closed_days_ago'].isna(), 'active', 'closed')

    # Агрегаты по статусу
    status_agg = (
        df.groupby(['client_id', 'status'])
        .agg(
            loans_count=('previous_loan_id', 'count'),
            amount_sum=('previous_amount', 'sum'),
            amount_mean=('previous_amount', 'mean'),
            overdue_count=('was_overdue', 'sum'),
            overdue_days_sum=('max_overdue_days', 'sum'),
            max_overdue=('max_overdue_days', 'max'),
        )
        .unstack(fill_value=0)
    )
    status_agg.columns = [f'{col}_{stat}' for col, stat in status_agg.columns]

    # Общие агрегаты (оставить как есть)
    agg = df.groupby('client_id').agg(
        previous_loans_count=('previous_loan_id', 'count'),
        previous_amount_sum=('previous_amount', 'sum'),
        previous_amount_mean=('previous_amount', 'mean'),
        previous_amount_median=('previous_amount', 'median'),
        previous_amount_max=('previous_amount', 'max'),
        previous_amount_min=('previous_amount', 'min'),
        previous_term_mean=('previous_term_months', 'mean'),
        previous_term_median=('previous_term_months', 'median'),
        previous_term_max=('previous_term_months', 'max'),
        previous_term_min=('previous_term_months', 'min'),
        last_closed_days_ago=('closed_days_ago', 'min'),
        oldest_closed_days_ago=('closed_days_ago', 'max'),
        overdue_count=('was_overdue', 'sum'),
        max_overdue_days=('max_overdue_days', 'max'),
        overdue_days_sum=('max_overdue_days', 'sum'),
        overdue_days_mean=('max_overdue_days', 'mean'),
    )
    # добавим квартили (уже есть отдельные)
    agg['previous_amount_q75'] = df.groupby('client_id')['previous_amount'].quantile(
        0.75
    )
    agg['previous_amount_q90'] = df.groupby('client_id')['previous_amount'].quantile(
        0.90
    )

    # Объединяем со статусными
    agg = agg.join(status_agg, how='left').fillna(0)

    # Новые признаки
    agg['overdue_ratio'] = agg['overdue_count'] / (agg['previous_loans_count'] + 1)
    agg['avg_overdue_per_loan'] = agg['overdue_days_sum'] / (
        agg['previous_loans_count'] + 1
    )
    agg['clean_loans_count'] = agg['previous_loans_count'] - agg['overdue_count']
    agg['clean_loan_ratio'] = agg['clean_loans_count'] / (
        agg['previous_loans_count'] + 1
    )

    # Временные категории
    agg['recent_loan_flag'] = (agg['last_closed_days_ago'] < 365).astype(int)
    agg['very_recent_loan_flag'] = (agg['last_closed_days_ago'] < 180).astype(int)
    agg['recent_bad_loan_flag'] = (
        (agg['last_closed_days_ago'] < 365) & (agg['overdue_count'] > 0)
    ).astype(int)

    # Отношение просрочек по активным vs закрытым
    if 'overdue_count_active' in agg.columns and 'overdue_count_closed' in agg.columns:
        agg['overdue_active_vs_closed'] = agg['overdue_count_active'] / (
            agg['overdue_count_closed'] + 1
        )

    # Средний платёж
    agg['avg_monthly_previous_payment'] = agg['previous_amount_mean'] / (
        agg['previous_term_mean'] + 1
    )
    agg['previous_loan_risk_score'] = agg['overdue_ratio'] * (
        1 + agg['max_overdue_days']
    )
    agg['loan_history_length'] = (
        agg['oldest_closed_days_ago'] - agg['last_closed_days_ago']
    )

    # Если есть тип продукта добавить сводку
    if 'product_type' in df.columns:
        prod_count = df.pivot_table(
            index='client_id',
            columns='product_type',
            values='previous_loan_id',
            aggfunc='count',
            fill_value=0,
        )
        prod_count.columns = [f'prev_loan_count_{c}' for c in prod_count.columns]
        agg = agg.join(prod_count)

    return agg.fillna(CONST_DATASET_NA_VALUE)
