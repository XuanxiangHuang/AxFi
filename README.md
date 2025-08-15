# Install the require packages:

```
pip install -r requirements.txt
```

# Reproducing experiments:

### For Decision Trees (classification and regression):
```
python3 comp_fs_wffa_dt -bench classification_datasets.txt
python3 comp_fs_wffa_dt -bench regression_datasets.txt
```

### For Boosted Trees:
```
python3 comp_fs_wffa_bt.py -bench classification_datasets_bt.txt
```

### For Logistic Regression:
```
python3 comp_fs_wffa_lr.py -bench jit_datasets.txt
```
