#!/usr/bin/env python
# -*- coding:utf-8 -*-
#
#   Splitting datasets, save .csv to be compatible with Orange3
#
#
################################################################################
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
################################################################################


# Function to classify features as continuous or discrete
def classify_features(df):
    all_feature_types = []
    for column in df.columns[:-1]:  # Exclude the target column
        unique_values = df[column].nunique()
        # Check if there are any float values that aren't integers (e.g., 5.5 but not 5.0)
        has_non_integer_floats = df[column].apply(lambda x: isinstance(x, float) and not x.is_integer()).any()
        if has_non_integer_floats:  # If any value is a float and not an integer, mark it as continuous
            all_feature_types.append('continuous')
        elif unique_values > 16:  # If more than 16 unique values, mark it as continuous
            all_feature_types.append('continuous')
        else:
            all_feature_types.append('discrete')  # Otherwise, mark it as discrete
    return all_feature_types


if __name__ == '__main__':
    args = sys.argv[1:]
    if len(args) >= 3 and args[0] == '-bench':
        bench_name = args[1]
        task_name = args[2]
        with open(bench_name, 'r') as fp:
            name_list = fp.readlines()

        for ds in name_list:
            ds = ds.strip()
            print(f"################## {ds} ##################")
            input_file = f'datasets/{ds}/{ds}.csv'
            df = pd.read_csv(input_file, sep=',')

            # Split dataset into train and test with fixed random state
            train_df, test_df = train_test_split(df, test_size=0.2, random_state=41)

            # Classify features for the dataset
            feature_types = classify_features(df)
            if task_name == 'cla':
                feature_types.append('discrete')
            else:
                feature_types.append('continuous')

            # Insert row for feature types in the training set
            shape = train_df.shape
            train_df.loc[-1] = [''] * (shape[1] - 1) + ['class']
            train_df.index = train_df.index + 1
            train_df.sort_index(inplace=True)
            train_df.loc[-1] = feature_types
            train_df.index = train_df.index + 1
            train_df.sort_index(inplace=True)

            # Insert row for feature types in the testing set
            shape = test_df.shape
            test_df.loc[-1] = [''] * (shape[1] - 1) + ['class']
            test_df.index = test_df.index + 1
            test_df.sort_index(inplace=True)
            test_df.loc[-1] = feature_types
            test_df.index = test_df.index + 1
            test_df.sort_index(inplace=True)

            # Save the updated datasets
            train_df.to_csv(f'datasets/{ds}/train.csv', sep=',', index=False)
            test_df.to_csv(f'datasets/{ds}/test.csv', sep=',', index=False)
