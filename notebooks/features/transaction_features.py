import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path('..').resolve()))

from consts import CONST_DATASET_NA_VALUE


def create_recent_transaction_features(transactions):
    '''
    Расширенные признаки последних транзакций.
    '''

    df = transactions.copy()

    max_date = df['transaction_date'].max()

    
    # временные окна
    windows = {}

    for days in [30, 60, 90, 180]:
        windows[days] = df[df['transaction_date'] > max_date - pd.Timedelta(days=days)]

    result = pd.DataFrame(index=pd.Index(df['client_id'].unique(), name='client_id'))

    last_transaction = df.groupby('client_id')['transaction_date'].max()

    result['days_since_last_transaction'] = (max_date - last_transaction).dt.days

    
    # базовые агрегаты окон
    for days, data in windows.items():

        income = data[data.amount > 0].groupby('client_id')['amount'].sum()

        expense = (
            data[data.amount < 0]
            .assign(amount=lambda x: -x.amount)
            .groupby('client_id')['amount']
            .sum()
        )

        count = data.groupby('client_id').size()

        result[f'income_{days}d'] = income
        result[f'expense_{days}d'] = expense
        result[f'transactions_{days}d'] = count

        result[f'cashflow_{days}d'] = income - expense

        result[f'expense_income_ratio_{days}d'] = expense / (income + 1)

        expense_risk = data[data['amount'] < 0]
        result[f'avg_risk_expense_{days}d'] = expense_risk.groupby('client_id')[
            'merchant_risk_level'
        ].mean()
        # Средний уровень риска всех операций
        result[f'avg_risk_all_{days}d'] = data.groupby('client_id')[
            'merchant_risk_level'
        ].mean()
        # Сумма риск-взвешенного расхода (amount * risk_level)
        result[f'risk_weighted_expense_{days}d'] = (
            expense_risk.assign(
                risk_weighted=lambda x: -x['amount'] * x['merchant_risk_level']
            )
            .groupby('client_id')['risk_weighted']
            .sum()
        )
        # Доля транзакций с высоким риском (>=4)
        high_risk_flag = data['merchant_risk_level'] >= 4
        result[f'high_risk_txn_ratio_{days}d'] = high_risk_flag.groupby(
            data['client_id']
        ).mean()

    
    # тренды
    result['income_trend_30_90'] = result['income_30d'] / (result['income_90d'] / 3 + 1)

    result['expense_trend_30_90'] = result['expense_30d'] / (
        result['expense_90d'] / 3 + 1
    )

    result['cashflow_trend_30_90'] = result['cashflow_30d'] / (
        result['cashflow_90d'] / 3 + 1
    )

    result['avg_risk_trend_30_90'] = result['avg_risk_expense_30d'] / (
        result['avg_risk_expense_90d'] + 1e-5
    )
    result['risk_weighted_expense_trend_30_90'] = result[
        'risk_weighted_expense_30d'
    ] / (result['risk_weighted_expense_90d'] + 1)

    result['risk_burden_30d'] = result['risk_weighted_expense_30d'] / (
        result['income_30d'] + 1
    )
    result['risk_burden_90d'] = result['risk_weighted_expense_90d'] / (
        result['income_90d'] + 1
    )

    # доля расходов в выходные
    for days, data in windows.items():

        data_temp = data.copy()
        data_temp['is_weekend'] = (
            data_temp['transaction_date'].dt.weekday.isin([5, 6]).astype(int)
        )
        expenses_data = data_temp[data_temp['amount'] < 0].copy()
        expenses_data['expense'] = -expenses_data['amount']

        weekend_sum = (
            expenses_data[expenses_data['is_weekend'] == 1]
            .groupby('client_id')['expense']
            .sum()
        )
        total_sum = expenses_data.groupby('client_id')['expense'].sum()
        result[f'weekend_expense_share_{days}d'] = weekend_sum / (total_sum + 1)

    
    # активность
    for days, data in windows.items():

        active_days = data.groupby('client_id')['transaction_date'].nunique()

        result[f'active_days_{days}d'] = active_days

        result[f'transactions_per_active_day_{days}d'] = result[
            f'transactions_{days}d'
        ] / (result[f'active_days_{days}d'] + 1)

        result[f'inactive_days_{days}d'] = days - result[f'active_days_{days}d']

    
    # последний контакт
    last_income = df[df['amount'] > 0].groupby('client_id')['transaction_date'].max()

    result['days_since_last_income'] = (max_date - last_income).dt.days

    last_salary = (
        df[df['transaction_category'] == 'salary']
        .groupby('client_id')['transaction_date']
        .max()
    )

    result['days_since_last_salary'] = (max_date - last_salary).dt.days
    
    # дневной cashflow
    daily = (
        df.groupby(['client_id', df.transaction_date.dt.date])
        .amount.sum()
        .reset_index()
    )

    daily_stats = daily.groupby('client_id').amount.agg(
        daily_cashflow_mean='mean',
        daily_cashflow_std='std',
        daily_cashflow_min='min',
        daily_cashflow_max='max',
    )

    result = result.join(daily_stats)

    recent = df[df['transaction_date'] > max_date - pd.Timedelta(days=90)]

    daily_90 = (
        recent.groupby(['client_id', recent['transaction_date'].dt.date])['amount']
        .sum()
        .reset_index()
    )

    result['negative_cashflow_days_90d'] = (
        daily_90[daily_90.amount < 0].groupby('client_id').size()
    )

    
    # зарплата
    salary = df[df.transaction_category == 'salary']

    result['salary_share'] = salary.groupby('client_id').amount.sum() / (
        df[df.amount > 0].groupby('client_id').amount.sum() + 1
    )

    
    # большие операции
    income_mean = df[df.amount > 0].groupby('client_id').amount.mean()

    tmp = df.join(income_mean.rename('mean_income'), on='client_id')

    large_flag = abs(tmp['amount']) > tmp['mean_income'] * 0.5

    result['large_transaction_ratio'] = large_flag.groupby(tmp['client_id']).mean()

    max_transaction = df.groupby('client_id')['amount'].max()

    result['max_transaction_ratio'] = max_transaction / (income_mean + 1)

    
    # категории риска
    risky = ['gambling', 'shopping', 'restaurants', 'entertainment']

    result['risky_expense_ratio'] = df[df.transaction_category.isin(risky)].assign(
        amount=lambda x: abs(x.amount)
    ).groupby('client_id').amount.sum() / (
        df[df.amount < 0]
        .assign(amount=lambda x: abs(x.amount))
        .groupby('client_id')
        .amount.sum()
        + 1
    )

    # Концентрация риска в категориях
    # Доля риск-взвешенных расходов, приходящаяся на категории «развлечения», «шопинг» и т.п.
    risky_cats = ['gambling', 'shopping', 'restaurants', 'entertainment']
    risky_mask = df['transaction_category'].isin(risky_cats)

    risk_weighted_total = (
        df[df['amount'] < 0]
        .assign(risk_w=lambda x: -x['amount'] * x['merchant_risk_level'])
        .groupby('client_id')['risk_w']
        .sum()
    )

    risk_weighted_risky_cats = (
        df[(df['amount'] < 0) & risky_mask]
        .assign(risk_w=lambda x: -x['amount'] * x['merchant_risk_level'])
        .groupby('client_id')['risk_w']
        .sum()
    )

    result['risky_cat_risk_share'] = risk_weighted_risky_cats / (
        risk_weighted_total + 1
    )

    
    # Волатильность уровня риска
    # STD уровня риска по дням за 90 дней - чем выше, тем хаотичнее поведение
    risk_daily = df[df['amount'] < 0].copy()
    risk_daily['date'] = risk_daily['transaction_date'].dt.date

    risk_daily_std = (
        risk_daily.groupby(['client_id', 'date'])['merchant_risk_level']
        .mean()  # средний риск за день
        .groupby('client_id')
        .std()
    )
    result['risk_level_daily_std_90d'] = risk_daily_std

    return result.fillna(CONST_DATASET_NA_VALUE)


def max_months_without_salary(group):
    '''
    Вычисляет максимальную непрерывную серию месяцев,
    в которых не было транзакций с категорией 'salary'.
    '''
    months = pd.period_range(group['month'].min(), group['month'].max(), freq='M')
    salary_months = set(group.loc[group['transaction_category'] == 'salary', 'month'])
    no_salary = [1 if m not in salary_months else 0 for m in months]
    max_streak = 0
    current = 0
    for x in no_salary:
        if x == 1:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0
    return max_streak


def avg_days_between_transactions(group):
    '''
    Вычисляет среднее количество дней между последовательными транзакциями клиента.
    '''
    dates = group['transaction_date'].sort_values().drop_duplicates()
    if len(dates) < 2:
        return 0
    return dates.diff().dt.days.mean()



# Основные методы генерации признаков
def prepare_data(transactions):
    '''Подготовка данных: копия, приведение дат, добавление месяца.'''
    df = transactions.copy()

    df = df.dropna(how='all')  # TODO

    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    df['month'] = df['transaction_date'].dt.to_period('M')

    return df


def split_income_expense(transactions):
    '''Разделение на доходы и расходы (суммы расходов положительные).'''
    income = transactions[transactions['amount'] > 0].copy()
    expense = transactions[transactions['amount'] < 0].copy()
    expense['amount'] = -expense['amount']
    return income, expense


def create_income_features(income):
    '''Статистики по доходам в разрезе категорий.'''
    features = income.pivot_table(
        index='client_id',
        columns='transaction_category',
        values='amount',
        aggfunc=['count', 'sum', 'mean', 'median', 'std', 'min', 'max'],
        fill_value=CONST_DATASET_NA_VALUE,
    )
    features.columns = [f'income_{agg}_{cat}' for agg, cat in features.columns]
    return features


def create_expense_features(expense):
    '''Статистики по расходам в разрезе категорий.'''
    features = expense.pivot_table(
        index='client_id',
        columns='transaction_category',
        values='amount',
        aggfunc=['count', 'sum', 'mean', 'median', 'std', 'min', 'max'],
        fill_value=CONST_DATASET_NA_VALUE,
    )
    features.columns = [f'expense_{agg}_{cat}' for agg, cat in features.columns]
    return features


def create_risk_features(transactions):
    '''Статистики по уровню риска мерчанта в разрезе категорий.'''
    features = transactions.pivot_table(
        index='client_id',
        columns='transaction_category',
        values='merchant_risk_level',
        aggfunc=['mean', 'median', 'std', 'max'],
        fill_value=CONST_DATASET_NA_VALUE,
    )
    features.columns = [f'merchant_risk_{agg}_{cat}' for agg, cat in features.columns]
    return features


def create_cashflow_features(income, expense):
    '''Общий доход, расход, чистый поток и отношение расход/доход.'''
    total_income = income.groupby('client_id')['amount'].sum().rename('total_income')
    total_expense = expense.groupby('client_id')['amount'].sum().rename('total_expense')
    cashflow = pd.concat([total_income, total_expense], axis=1).fillna(
        CONST_DATASET_NA_VALUE
    )
    cashflow['expense_income_ratio'] = (
        cashflow['total_expense'] / cashflow['total_income'].replace(0, np.nan)
    ).fillna(CONST_DATASET_NA_VALUE)
    return cashflow


def create_share_features(income, expense):
    '''Доли каждой категории в общем доходе и общем расходе.'''
    # Доли расходов
    expense_sum = expense.pivot_table(
        index='client_id',
        columns='transaction_category',
        values='amount',
        aggfunc='sum',
        fill_value=CONST_DATASET_NA_VALUE,
    )
    expense_share = expense_sum.div(
        expense_sum.sum(axis=1).replace(0, np.nan), axis=0
    ).fillna(CONST_DATASET_NA_VALUE)
    expense_share.columns = [f'expense_share_{c}' for c in expense_share.columns]

    # Доли доходов
    income_sum = income.pivot_table(
        index='client_id',
        columns='transaction_category',
        values='amount',
        aggfunc='sum',
        fill_value=CONST_DATASET_NA_VALUE,
    )
    income_share = income_sum.div(
        income_sum.sum(axis=1).replace(0, np.nan), axis=0
    ).fillna(CONST_DATASET_NA_VALUE)
    income_share.columns = [f'income_share_{c}' for c in income_share.columns]

    return income_share, expense_share


def create_monthly_features(transactions):
    '''Помесячные агрегаты: средние, стандартные отклонения, максимумы, число активных месяцев.'''
    monthly = (
        transactions.groupby(['client_id', 'month'])
        .agg(
            income=('amount', lambda x: x[x > 0].sum()),
            expense=('amount', lambda x: -x[x < 0].sum()),
            tx_count=('amount', 'size'),
            balance=('amount', 'sum'),
        )
        .reset_index()
    )
    features = (
        monthly.groupby('client_id')
        .agg(
            monthly_income_mean=('income', 'mean'),
            monthly_income_std=('income', 'std'),
            monthly_income_max=('income', 'max'),
            monthly_expense_mean=('expense', 'mean'),
            monthly_expense_std=('expense', 'std'),
            monthly_expense_max=('expense', 'max'),
            monthly_balance_mean=('balance', 'mean'),
            monthly_balance_std=('balance', 'std'),
            monthly_tx_mean=('tx_count', 'mean'),
            monthly_tx_std=('tx_count', 'std'),
            monthly_tx_max=('tx_count', 'max'),
            active_months=('month', 'nunique'),
        )
        .fillna(CONST_DATASET_NA_VALUE)
    )

    return features

def create_history_features(transactions):
    '''Признаки истории: длительность, частота транзакций.'''
    history = transactions.groupby('client_id').agg(
        first_transaction=('transaction_date', 'min'),
        last_transaction=('transaction_date', 'max'),
        total_transactions=('transaction_date', 'size'),
    )
    history['history_days'] = (
        history['last_transaction'] - history['first_transaction']
    ).dt.days
    history['transactions_per_month'] = history['total_transactions'] / (
        history['history_days'] / 30 + 1
    )
    history = history.drop(columns=['first_transaction', 'last_transaction'])
    return history


def create_behavioral_features(transactions):
    '''Поведенческие признаки, основанные на транзакционной истории.'''
    # Количество месяцев с зарплатой
    salary_months = (
        transactions[transactions['transaction_category'] == 'salary']
        .groupby('client_id')['month']
        .nunique()
        .rename('salary_months_count')
    )

    # Количество месяцев с азартными играми
    gambling_months = (
        transactions[transactions['transaction_category'] == 'gambling']
        .groupby('client_id')['month']
        .nunique()
        .rename('gambling_months_count')
    )

    # Максимальная серия без зарплаты
    no_salary_streak = (
        transactions.groupby('client_id')
        .apply(max_months_without_salary)
        .rename('max_months_without_salary')
    )

    # Коэффициент вариации зарплаты
    salary_stats = (
        transactions[transactions['transaction_category'] == 'salary']
        .groupby('client_id')['amount']
        .agg(['mean', 'std'])
    )
    salary_stats['salary_variation'] = salary_stats['std'] / salary_stats[
        'mean'
    ].replace(0, np.nan)
    salary_variation = (
        salary_stats['salary_variation']
        .fillna(CONST_DATASET_NA_VALUE)
        .rename('salary_variation')
    )

    # Среднее число дней между транзакциями
    avg_days = (
        transactions.groupby('client_id')
        .apply(avg_days_between_transactions)
        .rename('avg_days_between_transactions')
    )

    # Число уникальных категорий
    unique_categories = (
        transactions.groupby('client_id')['transaction_category']
        .nunique()
        .rename('unique_transaction_categories')
    )

    # Доля транзакций с высоким риском (merchant_risk_level >= 4)
    high_risk_ratio = (
        transactions.groupby('client_id')['merchant_risk_level']
        .apply(lambda x: (x >= 4).mean())
        .rename('high_risk_transaction_ratio')
    )

    salary_amount = (
        transactions[transactions['transaction_category'] == 'salary']
        .groupby('client_id')['amount']
        .sum()
    )
    expense_amount = (
        transactions[transactions['amount'] < 0]
        .groupby('client_id')['amount']
        .apply(lambda x: -x.sum())
    )

    salary_expense_ratio = (salary_amount / (expense_amount + 1)).rename(
        'salary_expense_ratio'
    )

    behavioral = pd.concat(
        [
            salary_months,
            gambling_months,
            no_salary_streak,
            salary_variation,
            avg_days,
            unique_categories,
            high_risk_ratio,
            salary_expense_ratio,
        ],
        axis=1,
    ).fillna(CONST_DATASET_NA_VALUE)

    return behavioral


def create_debt_behavior_features(transactions):
    '''Признаки, характеризующие долговое поведение клиента.'''
    # Доля месяцев с отрицательным балансом
    monthly_balance = transactions.groupby(['client_id', 'month'])['amount'].sum()
    negative_month_ratio = (
        monthly_balance.groupby('client_id')
        .apply(lambda x: (x < 0).mean())
        .rename('negative_month_ratio')
    )

    # Расходы (суммы положительные)
    expenses = transactions[transactions['amount'] < 0].copy()
    expenses['expense'] = -expenses['amount']

    total_expenses = expenses.groupby('client_id')['expense'].sum()

    # Доля снятия наличных
    cash_withdrawal = (
        expenses[expenses['transaction_category'] == 'cash_withdrawal']
        .groupby('client_id')['expense']
        .sum()
    )
    cash_withdrawal_share = (
        (cash_withdrawal / total_expenses.replace(0, np.nan))
        .fillna(CONST_DATASET_NA_VALUE)
        .rename('cash_withdrawal_share')
    )

    # Доля необязательных расходов
    discretionary_categories = [
        'entertainment',
        'gambling',
        'restaurants',
        'shopping',
        'travel',
    ]
    discretionary_expense = (
        expenses[expenses['transaction_category'].isin(discretionary_categories)]
        .groupby('client_id')['expense']
        .sum()
    )
    discretionary_spending_ratio = (
        (discretionary_expense / total_expenses.replace(0, np.nan))
        .fillna(CONST_DATASET_NA_VALUE)
        .rename('discretionary_spending_ratio')
    )

    debt_behavior = pd.concat(
        [
            negative_month_ratio,
            cash_withdrawal_share,
            discretionary_spending_ratio,
        ],
        axis=1,
    ).fillna(CONST_DATASET_NA_VALUE)

    debt_behavior['financial_stress_index'] = debt_behavior['negative_month_ratio'] * (
        1 + debt_behavior['cash_withdrawal_share']
    )

    debt_behavior['risk_spending_index'] = debt_behavior[
        'discretionary_spending_ratio'
    ] * (1 + debt_behavior['negative_month_ratio'])

    transfer_expense = (
        expenses[expenses['transaction_category'] == 'transfer']
        .groupby('client_id')['expense']
        .sum()
    )
    debt_behavior['transfer_expense_share'] = transfer_expense / (total_expenses + 1)

    return debt_behavior


def create_features_transactions(transactions, main_df):
    '''
    Генерация всех признаков на основе транзакционных данных.
    Возвращает DataFrame с признаками для каждого клиента.
    '''

    # 1. Подготовка данных
    transactions = prepare_data(transactions)

    # убираем транзакции после заявки
    transactions = transactions.merge(
        main_df[['client_id', 'application_date']], on='client_id', how='left'
    )

    transactions = transactions[
        transactions['transaction_date'] <= transactions['application_date']
    ].copy()

    transactions = transactions.drop(columns=['application_date'])

    # дальше все методы работают безопасно
    income, expense = split_income_expense(transactions)

    income_features = create_income_features(income)
    expense_features = create_expense_features(expense)
    risk_features = create_risk_features(transactions)
    cashflow = create_cashflow_features(income, expense)
    income_share, expense_share = create_share_features(income, expense)
    monthly_features = create_monthly_features(transactions)
    history = create_history_features(transactions)
    behavioral = create_behavioral_features(transactions)
    debt_behavior = create_debt_behavior_features(transactions)

    recent_transaction = create_recent_transaction_features(transactions)

    recent_transaction['income_90d_vs_stated_monthly'] = \
            recent_transaction['income_90d'] / (3 * main_df['monthly_income'] + 1)

    features = pd.concat(
        [
            income_features,
            expense_features,
            risk_features,
            cashflow,
            income_share,
            expense_share,
            monthly_features,
            history,
            behavioral,
            debt_behavior,
            recent_transaction
        ],
        axis=1,
    ).fillna(CONST_DATASET_NA_VALUE)

    return features
