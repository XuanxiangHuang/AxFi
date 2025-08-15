import pandas as pd
import numpy as np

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

    summary_table = []

    for ds in ds_list:
        ds = ds.strip()
        print(f"################## {ds} ##################")
        # Load the RBO scores CSV
        df_rbo = pd.read_csv(f'../rbo_sc/{ds}.csv')

        for md in method_compd:
            # Collect statistics for the current method comparison
            min_val = df_rbo[md].min()
            max_val = df_rbo[md].max()
            mean_val = df_rbo[md].mean().round(2)

            # Append the statistics to the summary table
            summary_table.append({
                "Dataset": ds,
                "Metric": md,
                "Min": min_val,
                "Max": max_val,
                "Mean": mean_val
            })

    # Convert summary statistics to a DataFrame for display
    summary_df = pd.DataFrame(summary_table)

    # Ensure the 'Dataset' column retains its order
    summary_df['Dataset'] = pd.Categorical(summary_df['Dataset'], categories=ds_list, ordered=True)

    # Ensure 'Metric' column is ordered according to the list
    summary_df['Metric'] = pd.Categorical(summary_df['Metric'], categories=method_compd, ordered=True)

    # Pivot the table to get a proper format for transposition
    pivot_df = summary_df.pivot(index="Dataset", columns="Metric", values=["Min", "Max", "Mean"])

    # Transpose the DataFrame (flip rows and columns)
    transposed_df = pivot_df.T

    # Save the transposed DataFrame to CSV
    transposed_df.to_csv('../rbo_sc/rbo_summary.csv')

    # Print the summary table
    print("\nSummary Table (Transposed):")
    print(transposed_df)
