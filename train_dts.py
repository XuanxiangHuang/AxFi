#!/usr/bin/env python
# -*- coding:utf-8 -*-
#
#   Train DT Classifiers.
#
#
################################################################################
import sys
import pandas as pd
from ml_models.decision_tree import DecisionTree
################################################################################


def get_feature_domains(df):
    feature_domains = {}

    for idx, column in enumerate(df.columns[:-1]):  # Exclude the target column
        unique_values = df[column].nunique()

        has_non_integer_floats = df[column].apply(lambda x: isinstance(x, float) and not x.is_integer()).any()
        if has_non_integer_floats or unique_values > 16:
            # Continuous feature
            min_value = df[column].min()
            max_value = df[column].max()
            feature_domains[idx] = pd.Interval(left=min_value, right=max_value, closed='both')
        else:
            # Discrete feature
            unique_values_set = set(map(str, df[column].unique()))
            feature_domains[idx] = unique_values_set  # Set of possible values

    return feature_domains


if __name__ == '__main__':
    args = sys.argv[1:]
    if len(args) >= 1 and args[0] == '-bench':
        bench_name = args[1]
        with open(bench_name, 'r') as fp:
            name_list = fp.readlines()
        for ds in name_list:
            ds = ds.strip()
            print(f"################## {ds} ##################")
            input_file = f'datasets/{ds}/{ds}.csv'
            df = pd.read_csv(input_file, sep=',')
            f_d = get_feature_domains(df)

            dt = DecisionTree()
            train_out, test_out = dt.train(f"datasets/{ds}/train.csv", f"datasets/{ds}/test.csv", feature_domains=f_d)
            print(f"DT, Train acc(mse): {train_out}")
            print(f"DT, Test acc(mse): {test_out}")
            print(f"DT, Depth: {dt.max_depth()}")
            print(f"DT, Number of nodes: {dt.num_nodes()}")
            dt.save_model(dt, f"trained_models/dts/{ds}.pkl")
