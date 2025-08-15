#!/usr/bin/env python
# -*- coding:utf-8 -*-
#
#   Plot results
#
#
################################################################################
import sys, os
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
################################################################################

np.random.seed(117)


def plot_fs(file_path):
    folder_name = os.path.basename(os.path.dirname(file_path))
    file_name = os.path.splitext(os.path.basename(file_path))[0]

    df_read = pd.read_csv(file_path, sep=',')
    # use absolute values
    df = df_read.abs()
    # Melt the DataFrame for better plotting
    data_melted = df.melt(var_name='Feature', value_name='Importance')
    # Calculate mean importance for each feature to determine the order
    mean_importance = data_melted.groupby('Feature')['Importance'].mean().sort_values(ascending=False)  # Sort by mean importance
    ordered_features = mean_importance.index.tolist()  # Get the ordered list of features
    # Create a horizontal violin plot with ordered features
    plt.figure(figsize=(10, 6))
    ax = sns.violinplot(x='Importance', y='Feature', hue='Feature', data=data_melted,
                   order=ordered_features, palette='Set2', legend=False)
    ax.set(xlabel=None, ylabel=None)
    plt.savefig(f'res_figs/fs/fs_{folder_name}_{file_name}.png', format='png', dpi=100, bbox_inches='tight')


def plot_wffa(file_path):
    file_name = os.path.splitext(os.path.basename(file_path))[0]

    df_read = pd.read_csv(file_path, sep=',')
    # use absolute values
    df = df_read.abs()
    # Melt the DataFrame for better plotting
    data_melted = df.melt(var_name='Feature', value_name='Importance')
    # Calculate mean importance for each feature to determine the order
    mean_importance = data_melted.groupby('Feature')['Importance'].mean().sort_values(ascending=False)  # Sort by mean importance
    ordered_features = mean_importance.index.tolist()  # Get the ordered list of features
    # Create a horizontal violin plot with ordered features
    plt.figure(figsize=(10, 6))
    ax = sns.violinplot(x='Importance', y='Feature', hue='Feature', data=data_melted,
                   order=ordered_features, palette='Set2', legend=False)
    ax.set(xlabel=None, ylabel=None)
    plt.savefig(f'res_figs/wffa/WFFA_{file_name}.png', format='png', dpi=100, bbox_inches='tight')


def plot_shap(file_path):
    file_name = os.path.splitext(os.path.basename(file_path))[0]

    df_read = pd.read_csv(file_path, sep=',')
    # use absolute values
    df = df_read.abs()
    # Melt the DataFrame for better plotting
    data_melted = df.melt(var_name='Feature', value_name='Importance')
    # Calculate mean importance for each feature to determine the order
    mean_importance = data_melted.groupby('Feature')['Importance'].mean().sort_values(ascending=False)  # Sort by mean importance
    ordered_features = mean_importance.index.tolist()  # Get the ordered list of features
    # Create a horizontal violin plot with ordered features
    plt.figure(figsize=(10, 6))
    ax = sns.violinplot(x='Importance', y='Feature', hue='Feature', data=data_melted,
                   order=ordered_features, palette='Set2', legend=False)
    ax.set(xlabel=None, ylabel=None)
    plt.savefig(f'res_figs/shap/SHAP_{file_name}.png', format='png', dpi=100, bbox_inches='tight')


def plot_one_data_pt(file_path, sc, idx):
    file_name = os.path.splitext(os.path.basename(file_path))[0]

    df = pd.read_csv(file_path, sep=',')
    features = df.columns
    scores = df.iloc[idx].abs()
    plt.figure(figsize=(8, 4))
    importances = scores.values.flatten()

    plt.barh(features, importances, color='skyblue')

    plt.gca().axes.get_xaxis().set_visible(False)
    plt.gca().axes.get_yaxis().set_visible(True)
    plt.box(False)
    plt.tight_layout()

    plt.savefig(f'res_figs/one_data_pt/{sc}_{file_name}_{idx}.png', format='png', dpi=100, bbox_inches='tight')


if __name__ == '__main__':
    args = sys.argv[1:]

    if len(args) >= 2 and args[0] == '-bench':
        bench_name = args[1]

        with open(bench_name, 'r') as fp:
            name_list = fp.readlines()
        for ds in name_list:
            ds = ds.strip()
            print(f"################## {ds} ##################")
            plot_fs(f'fs_scores/shapley/{ds}.csv')
            plot_fs(f'fs_scores/banzhaf/{ds}.csv')
            plot_wffa(f'wffa_scores/{ds}.csv')
            plot_shap(f'shap_scores/{ds}.csv')

            if ds == 'recidivism':
                random_idx = np.random.randint(0, 50)
                plot_one_data_pt(f'fs_scores/shapley/{ds}.csv', 'F_S', random_idx)
                plot_one_data_pt(f'fs_scores/banzhaf/{ds}.csv', 'F_B', random_idx)
                plot_one_data_pt(f'wffa_scores/{ds}.csv', 'WFFA', random_idx)
                plot_one_data_pt(f'shap_scores/{ds}.csv', 'SHAP', random_idx)
