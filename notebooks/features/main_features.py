import holidays
import numpy as np
import pandas as pd


def add_main_features(df):
    df = df.copy()

    hour = df['application_date'].dt.hour
    day = df['application_date'].dt.day
    dow = df['application_date'].dt.dayofweek
    month = df['application_date'].dt.month

    df['application_date_hour'] = hour
    df['application_date_dow'] = dow
    df['application_date_dom'] = day
    df['application_date_month'] = month
    df['application_date_week'] = (
        df['application_date'].dt.isocalendar().week.astype(int)
    )

    df['application_date_dom_sin'] = np.sin(2 * np.pi * df['application_date_dom'] / 31)
    df['application_date_dom_cos'] = np.cos(2 * np.pi * df['application_date_dom'] / 31)

    df['application_date_dow_sin'] = np.sin(2 * np.pi * df['application_date_dow'] / 7)
    df['application_date_dow_cos'] = np.cos(2 * np.pi * df['application_date_dow'] / 7)

    df['application_date_month_sin'] = np.sin(
        2 * np.pi * df['application_date_month'] / 12
    )
    df['application_date_month_cos'] = np.cos(
        2 * np.pi * df['application_date_month'] / 12
    )

    df['application_date_week_sin'] = np.sin(
        2 * np.pi * df['application_date_week'] / 52
    )
    df['application_date_week_cos'] = np.cos(
        2 * np.pi * df['application_date_week'] / 52
    )

    df['application_date_hour_sin'] = np.sin(2 * np.pi * hour / 24)
    df['application_date_hour_cos'] = np.cos(2 * np.pi * hour / 24)

    df['application_time_period'] = pd.cut(
        hour, bins=[-1, 6, 11, 17, 23], labels=['night', 'morning', 'day', 'evening']
    )

    df = pd.get_dummies(df, columns=['application_time_period'], dtype=int)

    df['is_weekend'] = (df['application_date'].dt.dayofweek >= 5).astype(int)

    df['is_monday'] = (df['application_date'].dt.dayofweek == 0).astype(int)

    df['is_friday'] = (df['application_date'].dt.dayofweek == 4).astype(int)

    df['is_salary_period'] = ((day >= 1) & (day <= 10)).astype(int)

    df['is_month_end'] = (day >= 25).astype(int)

    df['before_weekend'] = (dow == 4).astype(int)
    df['after_weekend'] = (dow == 0).astype(int)

    # Добавим праздники
    ru_holidays = holidays.Russia()

    df['is_holiday'] = (df['application_date'].dt.date.isin(ru_holidays)).astype(int)

    holiday_dates = set(ru_holidays.keys())

    df['is_before_holiday'] = (
        (df['application_date'] + pd.Timedelta(days=1)).dt.date.isin(holiday_dates)
    ).astype(int)

    df['is_after_holiday'] = (
        (df['application_date'] - pd.Timedelta(days=1)).dt.date.isin(holiday_dates)
    ).astype(int)

    df['holiday_month'] = (df['application_date'].dt.month.isin([1, 5])).astype(int)

    df['season'] = pd.cut(
        month,
        bins=[0, 2, 5, 8, 11, 12],
        labels=['winter', 'spring', 'summer', 'autumn', 'winter_end'],
    )

    df = pd.get_dummies(df, columns=['season'], dtype=int)

    df['days_from_start'] = (
        df['application_date'] - df['application_date'].min()
    ).dt.days

    # --- Стаж ---
    df['years_at_job'] = df['months_at_job'] // 12

    # Возраст начала работы
    df['work_start_age'] = df['age'] - df['years_at_job']

    # Доля жизни, проведённая на текущей работе
    df['employment_age_ratio'] = (df['months_at_job'] / (df['age'] * 12)).clip(0, 1)

    df['job_stability_bucket'] = pd.cut(
        df['months_at_job'], bins=[-1, 3, 6, 12, 24, 60, 120, 1000], labels=False
    )

    # --- Доход / кредитная нагрузка ---
    df['loan_income_ratio'] = df['loan_amount'] / (df['monthly_income'] + 1)

    df['loan_incoming_ratio'] = df['loan_amount'] / (df['incoming_amount'] + 1)

    # приблизительный ежемесячный платёж
    df['monthly_loan_payment'] = df['loan_amount'] / (df['loan_term_months'] + 1)

    df['payment_income_ratio'] = df['monthly_loan_payment'] / (df['monthly_income'] + 1)

    # Debt-to-Income, долговая нагрузк
    for dti in range(10, 100, 10):
        df[f'dti_{dti}'] = df['payment_income_ratio'] > (dti / 100)

    df['free_income_after_payment'] = df['monthly_income'] - df['monthly_loan_payment']

    df['free_income_ratio'] = df['free_income_after_payment'] / (
        df['monthly_income'] + 1
    )
    
    df['age_job_interaction'] = df['age'] * df['months_at_job']

    # --- Кредитный продукт ---
    df['loan_term_years'] = df['loan_term_months'] / 12

    df['loan_amount_per_month'] = df['loan_amount'] / (df['loan_term_months'] + 1)

    # --- Доход на возраст ---
    df['income_age_ratio'] = df['monthly_income'] / (df['age'] + 1)

    df['income_job_ratio'] = df['monthly_income'] / (df['months_at_job'] + 1)

    # --- Санити проверки ---
    df['work_start_age'] = df['work_start_age'].clip(14, 80)

    df['employment_age_ratio'] = df['employment_age_ratio'].clip(0, 1)

    df['age_bins'] = pd.cut(
        df['age'], bins=[0, 21, 25, 30, 35, 45, 55, 65, 100], labels=False
    )

    df['young_client_flag'] = df['age'] < 25
    df['old_client_flag'] = df['age'] > 55

    df['job_before_18_flag'] = df['work_start_age'] < 18

    return df


def add_main_extra_features(df):

    # нагрузка бюро + доход
    df['bureau_debt_load_x_payment_income'] = (
        df['bureau_debt_load'] * df['payment_income_ratio']
    )

    # DPD
    df['sum_dpd_per_job_month'] = df['sum_dpd'] / (df['months_at_job'] + 1)

    df['dpd_density'] = df['sum_dpd'] / (df['bureau_accounts'] + 1)

    # доход
    df['income_stated_vs_real'] = (
        df['income_90d'] / (3 * df['monthly_income'] + 1)
    ).clip(0, 10)

    # стресс
    df['max_dpd_x_income_stress'] = df['max_dpd'] * (1 - df['free_income_ratio']).clip(
        0, 1
    )

    # новые кредиты
    df['recent_credit_x_debt_load'] = df['recent_accounts_90d'] * df['bureau_debt_load']

    # история
    df['young_short_history'] = (
        (df['age'] < 30) & (df['credit_history_length'] < 365)
    ).astype(int)

    # utilization
    df['active_dpd_x_utilization'] = df['max_dpd_active'] * df['max_utilization']

    # размер кредита
    df['balance_per_credit'] = df['total_balance'] / (df['bureau_accounts'] + 1)

    return df
