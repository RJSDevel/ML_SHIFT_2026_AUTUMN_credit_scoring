import os

import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

CONST_DATASET_NA_VALUE = -999

dataset_original_path = '../datasets/original'
dataset_prepared_path = '../datasets/prepared'

def load_original_dataset(name):
    return pd.read_csv(f'{dataset_original_path}/{name}')

def save_prepared_dataset(data, name):
    if not os.path.exists(dataset_prepared_path):
        os.makedirs(dataset_prepared_path)
    data.to_parquet(f'{dataset_prepared_path}/{name}.parquet')

def load_prepared_dataset(name):
    return pd.read_parquet(f'{dataset_prepared_path}/{name}.parquet')

def show_is_na_plot(df, title):
    plt.figure(figsize=(15, 5))
    sns.heatmap(df.isna().T, cbar=False, yticklabels=True)
    plt.title(f'Количество пропусков по столбцам {title}');
