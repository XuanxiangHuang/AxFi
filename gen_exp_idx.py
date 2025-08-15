import sys
import numpy as np
import pandas as pd

np.random.seed(117)
NUM_ROWS = 50

if __name__ == '__main__':
    args = sys.argv[1:]

    if len(args) >= 2 and args[0] == '-bench':
        bench_name = args[1]

        with open(bench_name, 'r') as fp:
            name_list = fp.readlines()
        for ds in name_list:
            ds = ds.strip()
            print(f"################## {ds} ##################")
            df = pd.read_csv(f'datasets/{ds}/{ds}.csv', sep=',')
            X = df.iloc[:, :-1].to_numpy()
            total_rows = df.shape[0]
            if ds in ['pneumoniamnist_10_10', 'mnist_10_10_1_vs_3', 'mnist_10_10_1_vs_7','pneumoniamnist_28_28', 'mnist_28_28_1_vs_3']:
                random_indices = np.random.choice(total_rows, 5, replace=True)
            else:
                random_indices = np.random.choice(total_rows, NUM_ROWS, replace=False)
            output_file = f'test_samples/{ds}/rand_idx.csv'
            random_indices_df = pd.DataFrame(random_indices, columns=['Random_Index'])
            random_indices_df.to_csv(output_file, index=False)
