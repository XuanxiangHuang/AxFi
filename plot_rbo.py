import sys
import pandas as pd
import numpy as np
import rbo


if __name__ == '__main__':
    args = sys.argv[1:]

    if len(args) >= 2 and args[0] == '-bench':
        bench_name = args[1]

        with open(bench_name, 'r') as fp:
            name_list = fp.readlines()
        rbo_scores = {}

        for ds in name_list:
            ds = ds.strip()
            print(f"################## {ds} ##################")
            df_fs_s = pd.read_csv(f'fs_scores/shapley/{ds}.csv')
            df_fs_b = pd.read_csv(f'fs_scores/banzhaf/{ds}.csv')
            df_wffa = pd.read_csv(f'wffa_scores/{ds}.csv')
            df_shap = pd.read_csv(f'shap_scores/{ds}.csv')

            df_fs_s = df_fs_s.abs()
            df_fs_b = df_fs_b.abs()
            df_wffa = df_wffa.abs()
            df_shap = df_shap.abs()

            # Compute mean feature importance scores
            mean_scores = {
                '$\fsn{S}$': df_fs_s.mean(),
                '$\fsn{B}$': df_fs_b.mean(),
                'WFFA': df_wffa.mean(),
                'SHAP': df_shap.mean()
            }

            # Create ranked lists based on mean scores
            ranked_lists = {}
            for method in mean_scores.keys():
                ranked_lists[method] = mean_scores[method].sort_values(ascending=False).index.tolist()

            # Compare RBO for each pair using the rbo library
            methods = list(ranked_lists.keys())
            for i in range(len(methods)):
                for j in range(i + 1, len(methods)):
                    method1 = methods[i]
                    method2 = methods[j]
                    ranksim = rbo.RankingSimilarity(ranked_lists[method1], ranked_lists[method2])
                    rbo_score = ranksim.rbo()       # p=1.0, we compute the average overlap
                    if f'({method1}, {method2})' not in rbo_scores:
                        rbo_scores[f'({method1}, {method2})'] = {}
                    rbo_scores[f'({method1}, {method2})'][ds] = np.round(rbo_score, 2)

        rbo_df = pd.DataFrame(rbo_scores).T
        rbo_df = rbo_df.reset_index()
        rbo_df.columns = ['Rank-Biased Overlap'] + list(name_list)

        latex_table = rbo_df.to_latex(index=False, escape=False, float_format="%.2f")
        print(latex_table)

        rbo_df[['Min', 'Max', 'Mean']] = rbo_df.iloc[:, 1:].agg(['min', 'max', lambda x: round(x.mean(), 2)],
                                                                axis=1).rename(columns={
            'min': 'Min',
            'max': 'Max',
            '<lambda>': 'Mean'  # Renaming the lambda output to 'Mean'
        })

        # Create a new DataFrame with only Min, Max, and Mean
        min_max_mean_df = rbo_df[['Rank-Biased Overlap', 'Min', 'Max', 'Mean']]

        # Convert to LaTeX table
        latex_min_max_mean_table = min_max_mean_df.to_latex(index=False, escape=False, float_format="%.2f")
        print("\nLaTeX Table for Min, Max, and Mean:")
        print(latex_min_max_mean_table)
