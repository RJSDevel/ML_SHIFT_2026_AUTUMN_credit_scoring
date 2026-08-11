import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path('..').resolve()))

from consts import CONST_DATASET_NA_VALUE


def prepare_bureau(bureau):
    bureau = bureau.copy()

    bureau['account_type'] = bureau['account_type'].fillna('unknown')
    bureau['credit_limit'] = bureau['credit_limit'].fillna(CONST_DATASET_NA_VALUE)
    bureau['current_balance'] = bureau['current_balance'].fillna(CONST_DATASET_NA_VALUE)
    bureau['max_dpd_last_12m'] = bureau['max_dpd_last_12m'].fillna(CONST_DATASET_NA_VALUE)

    bureau['credit_utilization'] = bureau['current_balance'] / bureau[
        'credit_limit'
    ].replace(0, np.nan)
    bureau['credit_utilization'] = (
        bureau['credit_utilization'].clip(0, 10).fillna(CONST_DATASET_NA_VALUE)
    )

    return bureau


def add_dpd_features(bureau):

    bureau['dpd_30_plus'] = bureau['max_dpd_last_12m'] >= 30

    bureau['dpd_60_plus'] = bureau['max_dpd_last_12m'] >= 60

    bureau['dpd_90_plus'] = bureau['max_dpd_last_12m'] >= 90

    bureau['delinq_dpd'] = np.where(
        bureau['max_dpd_last_12m'] >= 30, bureau['max_dpd_last_12m'], 0
    )

    return bureau


def add_credit_age_features(bureau):

    bureau['new_credit_30d'] = bureau['opened_days_ago'] <= 30

    bureau['new_credit_90d'] = bureau['opened_days_ago'] <= 90

    bureau['new_credit_180d'] = bureau['opened_days_ago'] <= 180

    bureau['zero_limit_flag'] = bureau['credit_limit'] == 0

    return bureau


def add_bureau_general_agg(bureau):
    '''
    Агрегаты основных кредитных показателей
    '''
    return bureau.groupby('client_id').agg(
        bureau_accounts=('bureau_account_id', 'count'),
        active_accounts=('bureau_status', lambda x: (x == 'active').sum()),
        closed_accounts=('bureau_status', lambda x: (x == 'closed').sum()),
        account_types=('account_type', 'nunique'),
        total_credit_limit=('credit_limit', 'sum'),
        total_balance=('current_balance', 'sum'),
        mean_credit_limit=('credit_limit', 'mean'),
        mean_balance=('current_balance', 'mean'),
        max_dpd=('max_dpd_last_12m', 'max'),
        mean_dpd=('max_dpd_last_12m', 'mean'),
        sum_dpd=('max_dpd_last_12m', 'sum'),
        delinq_dpd_sum=('delinq_dpd', 'sum'),
        delinq_dpd_max=('delinq_dpd', 'max'),
        dpd_30_plus=('dpd_30_plus', 'sum'),
        dpd_60_plus=('dpd_60_plus', 'sum'),
        dpd_90_plus=('dpd_90_plus', 'sum'),
        zero_limit_accounts=('zero_limit_flag', 'sum'),
        oldest_credit_days=('opened_days_ago', 'max'),
        newest_credit_days=('opened_days_ago', 'min'),
        recent_accounts_30d=('new_credit_30d', 'sum'),
        recent_accounts_90d=('new_credit_90d', 'sum'),
        recent_accounts_180d=('new_credit_180d', 'sum'),
        mean_utilization=('credit_utilization', 'mean'),
        max_utilization=('credit_utilization', 'max'),
    )


def add_status_agg(bureau):
    '''
    Агрегаты статуса
    '''
    result = (
        bureau.groupby(['client_id', 'bureau_status'])
        .agg(
            balance=('current_balance', 'sum'),
            limit=('credit_limit', 'sum'),
            count=('bureau_account_id', 'count'),
            max_dpd=('max_dpd_last_12m', 'max'),
            mean_util=('credit_utilization', 'mean'),
        )
        .unstack(fill_value=0)
    )

    result.columns = [f'{a}_{b}' for a, b in result.columns]

    return result


def add_bureau_ratios(result):
    '''
    Соотношения
    '''
    result['bureau_debt_load'] = result.total_balance / (result.total_credit_limit + 1)

    result['active_share'] = result.active_accounts / (result.bureau_accounts + 1)

    result['credit_history_length'] = (
        result.oldest_credit_days - result.newest_credit_days
    )

    result['dpd_ratio_30'] = result.dpd_30_plus / (result.bureau_accounts + 1)

    result['dpd_ratio_60'] = result.dpd_60_plus / (result.bureau_accounts + 1)

    result['dpd_ratio_90'] = result.dpd_90_plus / (result.bureau_accounts + 1)

    result['delinq_dpd_avg'] = result.delinq_dpd_sum / (result.dpd_30_plus + 1)

    result['has_dpd_flag'] = (result.max_dpd > 0).astype(int)

    result['serious_dpd_flag'] = (result.max_dpd >= 60).astype(int)

    return result


def create_bureau_features(bureau):

    bureau = prepare_bureau(bureau)
    bureau = add_dpd_features(bureau)
    bureau = add_credit_age_features(bureau)
    general = add_bureau_general_agg(bureau)
    status = add_status_agg(bureau)

    result = pd.concat([general, status], axis=1)

    result = add_bureau_ratios(result)

    result = result.replace([np.inf, -np.inf], np.nan)
    return result
