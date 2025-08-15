import pandas as pd
import numpy as np
import rbo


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

        df_fs_S = pd.read_csv(f'../fs_scores/shapley/{ds}.csv').round(3)
        df_fs_B = pd.read_csv(f'../fs_scores/banzhaf/{ds}.csv').round(3)
        df_wffa = pd.read_csv(f'../wffa_scores/{ds}.csv').round(3)
        df_shap = pd.read_csv(f'../shap_scores/{ds}.csv').round(3)
        abs_df_shap = df_shap.abs().round(3)
        num_pts = len(df_fs_S)

        # Apply row-wise sorting
        df_fs_S_ranked = df_fs_S.apply(lambda row: row.sort_values(ascending=False).index.tolist(), axis=1)
        df_fs_B_ranked = df_fs_B.apply(lambda row: row.sort_values(ascending=False).index.tolist(), axis=1)
        df_wffa_ranked = df_wffa.apply(lambda row: row.sort_values(ascending=False).index.tolist(), axis=1)
        df_shap_ranked = df_shap.apply(lambda row: row.sort_values(ascending=False).index.tolist(), axis=1)
        abs_df_shap_ranked = abs_df_shap.apply(lambda row: row.sort_values(ascending=False).index.tolist(), axis=1)

        ranked_lists = {
            'FS_S': df_fs_S_ranked,
            'FS_B': df_fs_B_ranked,
            'WFFA': df_wffa_ranked,
            'SHAP': df_shap_ranked,
            'abs(SHAP)': abs_df_shap_ranked
        }

        methods = list(ranked_lists.keys())
        rbo_results = {f"{method1}-{method2}": [] for i, method1 in enumerate(methods) for method2 in methods[i + 1:]}

        # Compute RBO scores for each data point
        for k in range(num_pts):
            for i in range(len(methods)):
                for j in range(i + 1, len(methods)):
                    method1 = methods[i]
                    method2 = methods[j]
                    m1_rank = ranked_lists[method1].iloc[k]
                    m2_rank = ranked_lists[method2].iloc[k]
                    # Compute RBO
                    similarity_res = rbo.RankingSimilarity(m1_rank, m2_rank)
                    rbo_score = similarity_res.rbo(p=0.5, k=5)
                    rbo_results[f"{method1}-{method2}"].append(rbo_score)

        # Convert RBO results to a DataFrame
        rbo_df = pd.DataFrame(rbo_results)
        # Save the RBO results to a CSV file named after the dataset
        rbo_df.to_csv(f'../rbo_sc/{ds}.csv', index=False, float_format="%.2f")
        print(f"RBO results for {ds}")
