from scipy.stats import (
    chi2_contingency,
    shapiro,
    mannwhitneyu,
    ttest_ind,
    f_oneway,
    kruskal,
    normaltest, 
    spearmanr,
    ks_2samp
)

from statsmodels.tsa.stattools import adfuller

from itertools import combinations
from statsmodels.stats.multitest import multipletests

from colorama import Fore, Style
import pandas as pd
import numpy as np


ALPHA = 0.05

def cramers_v(chi2, table):

    n = table.sum().sum()
    r, k = table.shape

    return np.sqrt(
        chi2 / (n * min(k - 1, r - 1))
    )


# Chi-square test
# Категориальный признак vs категориальный признак
def categorical_vs_categorical_test(df, feature1, feature2='target'):
    print(f'''
Гипотезы:
Хи-квадрат тест независимости:
H0 - между {feature1} и {feature2} нет статистически значимой зависимости
H1 - между {feature1} и {feature2} есть статистически значимая зависимость
    ''')

    table = pd.crosstab(df[feature1], df[feature2])

    chi2, p, _, expected = chi2_contingency(table)

    v = cramers_v(chi2,table)


    if (expected < 5).any():
        print(
            "Внимание: некоторые ожидаемые частоты < 5. "
            "Результат chi2 может быть ненадежным.\n"
        )

    print(f'=== {feature1} vs {feature2} ===')
    print(f'Chi2: {chi2:.4f}')
    print(f'P-value: {p:.6f}')
    print(f"Cramer's V: {v:.4f}\n")

    if p < ALPHA:
        print(
            Fore.GREEN +
            f'Отвергаем H0 (есть зависимость, p < {ALPHA})\n'
            + Style.RESET_ALL
        )

        chi2_pairwise_test(df, feature1, feature2)

    else:
        print(
            Fore.RED +
            'Не удалось отвергнуть H0. '
            f'Недостаточно статистических оснований утверждать, '
            f'что {feature1} и {feature2} зависимы (p = {p:.6f}).'
            + Style.RESET_ALL
        )

    return {
        'feature1': feature1,
        'feature2': feature2,
        'test': 'chi2',
        'statistic': float(chi2),
        'p_value': float(p),
        'reject_h0': bool(p < ALPHA)
    }



# Pairwise Chi-square + Bonferroni
# Пост-хок для категорий
def chi2_pairwise_test(df, feature1, feature2):

    categories = df[feature1].dropna().unique()

    results = []

    for group1, group2 in combinations(categories, 2):

        subset = df[
            df[feature1].isin([group1, group2])
        ]

        table = pd.crosstab(
            subset[feature1],
            subset[feature2]
        )

        _, p, _, _ = chi2_contingency(table)
        results.append({
            'group1': group1,
            'group2': group2,
            'p_value': p
        })


    if len(results) > 0:

        p_values = [
            x['p_value']
            for x in results
        ]

        p_values_corrected = multipletests(
            p_values,
            method='holm'
        )[1]


        print('--- Pairwise Chi2 + Holm ---')
        for result, p_adj in zip(results, p_values_corrected):
            group1, group2 = result['group1'], result['group2']

            if p_adj < ALPHA:
                print(
                    Fore.GREEN +
                    f'{group1} vs {group2}: p={p_adj:.6f} (значимые различия)'
                    + Style.RESET_ALL
                )
            else:
                print(
                    Fore.RED +
                    f'{group1} vs {group2}: p={p_adj:.6f} (различий нет)'
                    + Style.RESET_ALL
                )

# Shapiro normality test
# Проверка нормальности
def shapiro_test(df, feature1):

    data = df[feature1].dropna()

    stat, p = shapiro(data)

    print(f'\n=== {feature1} ===')
    print(f'Statistic: {stat:.4f}')
    print(f'P-value: {p:.6f}\n')

    if p < ALPHA:

        print(
            Fore.GREEN +
            'Отвергаем H0 '
            '(распределение отличается от нормального)'
            + Style.RESET_ALL
        )

    else:

        print(
            Fore.RED +
            'Не удалось отвергнуть H0 '
            '(нет оснований считать распределение ненормальным)'
            + Style.RESET_ALL
        )


    return p < ALPHA

def normality_test(df, feature1):

    data = df[feature1].dropna()

    stat, p = normaltest(data)

    print(f'\n=== Нормальность {feature1} ===')
    print("Test: D'Agostino-Pearson")
    print(f'Statistic: {stat:.4f}')
    print(f'P-value: {p:.6f}\n')


    if p < ALPHA:

        print(
            Fore.GREEN +
            'Отвергаем H0 (распределение отличается от нормального)'
            + Style.RESET_ALL
        )

        return False  # не нормальное


    else:

        print(
            Fore.RED +
            'Не удалось отвергнуть H0 (распределение можно считать нормальным)'
            + Style.RESET_ALL
        )

        return True  # нормальное



# Numeric vs Binary
# Shapiro -> t-test / Mann-Whitney
def numeric_vs_binary_test(df, feature1, feature2='target'):

    print(f'''
Гипотезы:

Нормальность:
H0 - {feature1} имеет нормальное распределение
H1 - {feature1} не имеет нормального распределения

Независимость:
H0 - распределение {feature1} одинаковое в группах {feature2}=0 и {feature2}=1
H1 - распределение {feature1} различается в группах {feature2}=0 и {feature2}=1
    ''')

    data = df[feature1].dropna()

    group0 = df.loc[
        df[feature2] == 0,
        feature1
    ].dropna()

    group1 = df.loc[
        df[feature2] == 1,
        feature1
    ].dropna()

    # 1. Проверка нормальности feature1
    stat_norm, p_norm = normaltest(data)

    print(f'=== Нормальность {feature1} ===')
    print("Test: D'Agostino-Pearson")
    print(f'Statistic: {stat_norm:.4f}')
    print(f'P-value: {p_norm:.6f}\n')


    if p_norm < ALPHA:

        print(
            Fore.RED +
            'Отвергаем H0 '
            '(распределение отличается от нормального)'
            + Style.RESET_ALL
        )

        is_normal = False

    else:

        print(
            Fore.GREEN +
            'Не удалось отвергнуть H0 '
            '(распределение можно считать нормальным)'
            + Style.RESET_ALL
        )

        is_normal = True



    
    # 2. Тест зависимости feature1 feature2
    print(f'\n=== {feature1} vs {feature2} ===')


    if is_normal:
        print(
            'Распределение нормальное -> используем Welch t-test'
        )

        stat, p = ttest_ind(
            group0,
            group1,
            equal_var=False
        )

    else:
        print(
            'Распределение не нормальное -> используем Mann-Whitney U'
        )

        stat, p = mannwhitneyu(
            group0,
            group1,
            alternative='two-sided'
        )

    print(f'Statistic: {stat:.4f}')
    print(f'P-value: {p:.6f}\n')


    if p < ALPHA:

        print(
            Fore.GREEN +
            f'Отвергаем H0. '
            f'Есть статистически значимые различия '
            f'между {feature1} в группах {feature2}=0 и {feature2}=1.'
            + Style.RESET_ALL
        )

    else:
        print(
            Fore.RED +
            f'Не удалось отвергнуть H0. '
            f'Статистически значимых различий нет.'
            + Style.RESET_ALL
        )

def numeric_vs_categorical_test(df, feature1, feature2):

    print(f'''
Гипотезы:

Нормальность:
H0 - {feature1} имеет нормальное распределение
H1 - {feature1} не имеет нормального распределения

Зависимость:
H0 - распределение {feature1} одинаковое во всех группах {feature2}
H1 - распределение {feature1} различается хотя бы в одной группе {feature2}
''')


    data = df[feature1].dropna()


    
    # Проверка нормальности
    

    stat_norm, p_norm = normaltest(data)

    print(f'=== Нормальность {feature1} ===')
    print("Test: D'Agostino-Pearson")
    print(f'Statistic: {stat_norm:.4f}')
    print(f'P-value: {p_norm:.6f}')


    if p_norm < ALPHA:

        print(
            Fore.RED +
            'Отвергаем H0 (распределение отличается от нормального)'
            + Style.RESET_ALL
        )

        is_normal = False

    else:
        print(
            Fore.GREEN +
            'Не удалось отвергнуть H0 (распределение можно считать нормальным)'
            + Style.RESET_ALL
        )

        is_normal = True

    
    # Формируем группы
    

    groups = [
        group[feature1].dropna().values
        for _, group in df.groupby(feature2)
    ]


    if len(groups) < 2:
        raise ValueError(
            f'{feature2} содержит меньше двух групп'
        )


    print(f'\n=== {feature1} vs {feature2} ===')

    
    # ANOVA / Kruskal
    if is_normal:
        print(
            'Распределение нормальное -> используем ANOVA'
        )
        stat, p = f_oneway(*groups)
    else:
        print(
            'Распределение не нормальное -> используем Kruskal-Wallis'
        )
        stat, p = kruskal(*groups)
        test_name = 'kruskal'

    print(f'Statistic: {stat:.4f}')
    print(f'P-value: {p:.6f}\n')


    if p < ALPHA:

        print(
            Fore.GREEN +
            f'Отвергаем H0. Есть статистические различия '
            f'между группами {feature2}.'
            + Style.RESET_ALL
        )

    else:

        print(
            Fore.RED +
            f'Не удалось отвергнуть H0. '
            f'Статистически значимых различий нет.'
            + Style.RESET_ALL
        )


def numeric_vs_numeric_test(df, feature1, feature2):

    data = df[[feature1, feature2]].dropna()

    x = data[feature1]
    y = data[feature2]


    print(f'''
Гипотезы:
Корреляция:
H0 - между {feature1} и {feature2} нет статистически значимой зависимости
H1 - между {feature1} и {feature2} есть статистически значимая зависимость
''')


    corr, p = spearmanr(
        x,
        y
    )


    print(f'=== {feature1} vs {feature2} ===')
    print('Test: Spearman correlation')
    print(f'Correlation: {corr:.4f}')
    print(f'P-value: {p:.6f}\n')


    if p < ALPHA:

        print(
            Fore.GREEN +
            f'Отвергаем H0. Между {feature1} и {feature2} '
            f'есть статистически значимая зависимость.'
            + Style.RESET_ALL
        )

    else:

        print(
            Fore.RED +
            f'Не удалось отвергнуть H0. '
            f'Статистически значимой зависимости между '
            f'{feature1} и {feature2} не обнаружено.'
            + Style.RESET_ALL
        )


def adf_test(df, date_column, target='target', freq='M'):

    print(
        'Гипотезы:\n'
        'Тест Дики-Фуллера (ADF):\n'
        'H0 - временной ряд нестационарен\n'
        'H1 - временной ряд стационарен'
    )

    series = (
        df
        .groupby(df[date_column].dt.to_period(freq))[target]
        .mean()
    )

    stat, p, *_ = adfuller(series)

    print(f'\n=== {target} по {date_column} ===')
    print(f'ADF Statistic: {stat:.4f}')
    print(f'P-value: {p:.6f}\n')

    if p < ALPHA:
        print(
            Fore.GREEN +
            f'Отвергаем H0 (временной ряд стационарен, p < {ALPHA})' +
            Style.RESET_ALL
        )
    else:
        print(
            Fore.RED +
            'Не удалось отвергнуть H0.\n'
            f'Недостаточно статистических оснований утверждать, '
            f'что временной ряд стационарен (p = {p:.6f}).'
            + Style.RESET_ALL
        )


def compare_train_test(train, test, alpha=0.05):

    results = []

    common_cols = [
        col for col in train.columns
        if col in test.columns
    ]


    for col in common_cols:

        # пропускаем ID
        if col in [
            'client_id',
            'application_id',
            'internal_decision_code',
            'days_until_first_overdue',
            'post_loan_collection_score'
        ]:
            continue


        
        # Numeric
        

        if pd.api.types.is_numeric_dtype(train[col]):

            train_values = (
                train[col]
                .dropna()
            )

            test_values = (
                test[col]
                .dropna()
            )


            if len(train_values) == 0 or len(test_values) == 0:

                results.append({
                    'feature': col,
                    'type': 'numeric',
                    'test': 'KS',
                    'statistic': None,
                    'p_value': None,
                    'drift': True,
                    'comment': 'empty values'
                })

                continue


            stat, p = ks_2samp(
                train_values,
                test_values
            )


            results.append({

                'feature': col,
                'type': 'numeric',
                'test': 'KS',
                'statistic': stat,
                'p_value': p,
                'drift': p < alpha

            })


        
        # Category
        

        else:


            train_cat = (
                train[col]
                .fillna('missing')
                .astype(str)
            )

            test_cat = (
                test[col]
                .fillna('missing')
                .astype(str)
            )


            tmp = pd.concat([

                train_cat
                .rename('value')
                .to_frame()
                .assign(dataset='train'),

                test_cat
                .rename('value')
                .to_frame()
                .assign(dataset='test')

            ])


            table = pd.crosstab(

                tmp['value'],
                tmp['dataset']

            )


            chi2, p, _, _ = chi2_contingency(
                table
            )


            results.append({

                'feature': col,
                'type': 'category',
                'test': 'Chi2',
                'statistic': chi2,
                'p_value': p,
                'drift': p < alpha

            })


    result = pd.DataFrame(results)


    # сортируем самые подозрительные сверху
    result = result.sort_values(
        [
            'drift',
            'p_value'
        ],
        ascending=[
            False,
            True
        ]
    )


    return result