import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


if __name__ == '__main__':
    ds_list = [
        'adult',
        'compas',
        'recidivism',
        'auto-mpg',
        'boston_house_prices',
        'diabetes',
        'vehicle',
        'wine-recognition',
        'openstack',
        'qt'
    ]

    for ds in ds_list:
        ds = ds.strip()
        print(f"################## {ds} ##################")
        # Load the RBO scores CSV
        df_rbo = pd.read_csv(f'../rbo_sc/{ds}.csv')

        method_compd = [
            'FS_S-FS_B',
            'FS_S-WFFA',
            'FS_S-SHAP',
            'FS_S-abs(SHAP)',
            'FS_B-WFFA',
            'FS_B-SHAP',
            'FS_B-abs(SHAP)',
            'WFFA-SHAP',
            'WFFA-abs(SHAP)'
        ]

        # Define the number of rows and columns for subplots
        num_distributions = len(method_compd)
        cols = 3  # Set a fixed number of columns
        rows = (num_distributions + cols - 1) // cols  # Calculate required rows

        # Create the figure and axes
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 6), sharey=True)

        # Flatten axes for easy indexing, and hide unused subplots if any
        axes = axes.flatten()
        for ax in axes[num_distributions:]:
            ax.axis('off')

        # Plot each distribution
        for i, method in enumerate(method_compd):
            sns.histplot(df_rbo[method], bins=20, kde=True, ax=axes[i],
                         color=sns.color_palette("husl", num_distributions)[i])
            axes[i].set_title(method, fontsize=10)
            axes[i].set_xlim(0.0, 1.0)  # Fix x-axis range
            axes[i].set_xlabel('')  # Remove x-axis label
            axes[i].set_ylabel('')  # Remove y-axis label

        # Adjust layout for better spacing
        plt.tight_layout()

        # Save the plot as an image file
        plt.savefig(f'../rbo_figs/{ds}.png', dpi=100)

        # Close the plot to free up memory
        plt.close()
