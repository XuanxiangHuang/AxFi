#!/usr/bin/env python
# -*- coding:utf-8 -*-
#
#   Decision Trees
#
#
################################################################################
import collections
import pickle
from functools import reduce
import pandas as pd
import numpy as np
from queue import Queue
from Orange.classification import TreeLearner as ClaTreeLearner
from Orange.regression import TreeLearner as RegTreeLearner
from Orange.tree import NumericNode, DiscreteNode, MappedDiscreteNode
from Orange.data import Table
from sklearn.metrics import accuracy_score, mean_squared_error
################################################################################


class DecisionTree:
    """
        Using Orange, learning DT from data,
        features could be: binary, categorical or continuous.
    """
    def __init__(self):
        self.features = None
        self.feature_domains = None
        self.output = None
        self.learner = None
        self.tree_model = None
        self.train_acc = None
        self.test_acc = None
        self.train_mse = None
        self.test_mse = None
        self.node_feature_dom = None

        self.train_datatable = None
        self.test_datatable = None

    def train(self, train_dataset, test_dataset, max_depth=7, feature_domains=None):
        """
            Training decision tree with given datasets.

            :return: none.
        """
        train_datatable = Table(train_dataset)
        test_datatable = Table(test_dataset)
        self.train_datatable = train_datatable
        self.test_datatable = test_datatable

        self.features = [att.name for att in train_datatable.domain.attributes]
        self.feature_domains = feature_domains                  # all possible values of features
        self.output = train_datatable.domain.class_var          # Orange/data/variable.py
        if self.output.is_continuous:
            # regression
            self.learner = RegTreeLearner(max_depth=max_depth, binarize=True)
            self.tree_model = self.learner(train_datatable)
            self.train_mse = mean_squared_error(train_datatable.Y, self.tree_model(train_datatable.X))
            self.test_mse = mean_squared_error(test_datatable.Y, self.tree_model(test_datatable.X))
            return self.train_mse, self.test_mse
        else:
            # classification
            self.learner = ClaTreeLearner(max_depth=max_depth, binarize=True)
            self.tree_model = self.learner(train_datatable)
            self.train_acc = accuracy_score(train_datatable.Y, self.tree_model(train_datatable.X))
            self.test_acc = accuracy_score(test_datatable.Y, self.tree_model(test_datatable.X))
            return self.train_acc, self.test_acc

    def __str__(self):
        res = ''
        res += ('Number of nodes: {0}\n'.format(self.num_nodes()))
        res += ('Depth: {0}\n'.format(self.max_depth()))
        res += self.tree_model.print_tree()
        return res

    def num_nodes(self):
        """
        Count the number of nodes in DT.

        :return: number of nodes.
        """
        def _count(node):
            if not node:
                return 0
            return 1 + sum(_count(c) for c in node.children if c)
        return self.tree_model.node_count()

    def max_depth(self):
        """
        Get the max depth of DT.
        :return: depth of DT.
        """
        def _depth(node):
            if not node:
                return 0
            return 1 + max((_depth(child) for child in node.children if child), default=0)
        # don't count the leaf
        return _depth(self.tree_model.root) - 1

    @staticmethod
    def save_model(dt, filename):
        """
            Save DT to pickle model.

            :param dt: decision tree model.
            :param filename: filename storing dt model.
            :return: none.
        """
        with open(filename, "wb") as f:
            pickle.dump(dt, f)

    @classmethod
    def from_file(cls, filename):
        """
            Load DT model from file.

            :param filename: decision tree model in pickle.
            :return: decision tree.
        """
        with open(filename, "rb") as f:
            return pickle.load(f)

    def predict_one(self, in_x):
        """
            Get prediction of one input data point.

            :param in_x: given input.
            :return: output of this input data.
        """

        q = Queue()
        q.put(self.tree_model.root)
        while not q.empty():
            nd = q.get()
            if not nd.children:
                if self.output.is_continuous:
                    # prediction is the 0-th element of value
                    target = np.round(nd.value[0], 6)
                    return target
                else:
                    probs = nd.value / np.sum(np.array(nd.value))
                    target = np.argmax(probs, axis=-1)
                    return target
            else:
                if type(nd) == DiscreteNode:
                    val0 = nd.attr.values[0]
                    val1 = nd.attr.values[1]
                    assert int(in_x[nd.attr_idx]) in {int(val0), int(val1)}
                    if int(in_x[nd.attr_idx]) == int(val0):
                        q.put(nd.children[0])
                    if int(in_x[nd.attr_idx]) == int(val1):
                        q.put(nd.children[1])
                elif type(nd) == MappedDiscreteNode:
                    val0 = [str(np.float64(nd.attr.values[j])) for j in sorted(nd.children[0].condition)]
                    val1 = [str(np.float64(nd.attr.values[j])) for j in sorted(nd.children[1].condition)]
                    assert str(np.float64(in_x[nd.attr_idx])) in val0 or str(np.float64(in_x[nd.attr_idx])) in val1
                    if str(np.float64(in_x[nd.attr_idx])) in val0:
                        q.put(nd.children[0])
                    if str(np.float64(in_x[nd.attr_idx])) in val1:
                        q.put(nd.children[1])
                elif type(nd) == NumericNode:
                    if np.float64(in_x[nd.attr_idx]) <= np.float64(nd.threshold):
                        q.put(nd.children[0])
                    if np.float64(in_x[nd.attr_idx]) > np.float64(nd.threshold):
                        q.put(nd.children[1])
                else:
                    assert False, 'Unreachable node tree'

    def predict(self, input_xs):
        """
            Return a list of prediction given a list of data points.
            :param input_xs: input data points
            :return: predictions of these data points.
        """
        in_xs = input_xs
        if type(input_xs) == pd.DataFrame:
            in_xs = input_xs.to_numpy()
        out_ys = []
        for in_x in in_xs:
            out_ys.append(self.predict_one(in_x))
        return np.array(out_ys)

    def bfs(self, root):
        """
            Iterate through nodes in breadth first search (BFS) order.

            :param root: root node of decision tree.
            :return: a set of all tree nodes in BFS order.
        """
        def _bfs(nd, visited):
            queue = collections.deque()
            queue.appendleft(nd)
            while queue:
                node = queue.pop()
                if node and node not in visited:
                    if node.children:
                        for child in node.children:
                            queue.appendleft(child)
                    visited.add(node)
                    yield node

        yield from _bfs(root, set())

    def get_all_paths(self):
        """
            Get all decision paths.

            :return: a list decision paths.
        """
        paths = []

        def _get_all_paths(nd, path):
            if len(nd.children):
                assert len(nd.children) == 2
                # add (node, index of 1st child)
                path.append((nd, 0))
                _get_all_paths(nd.children[0], path)
                path.pop()
                # add (node, index of 2nd child)
                path.append((nd, 1))
                _get_all_paths(nd.children[1], path)
                path.pop()
            else:
                if self.output.is_continuous:
                    # prediction is the 0-th element of value
                    pred = np.round(nd.value[0], 6)
                    path.append(pred)
                else:
                    probs = nd.value / np.sum(np.array(nd.value))
                    pred = np.argmax(probs, axis=-1)
                    path.append(pred)

                paths.append(path[:])
                path.pop()

        _get_all_paths(self.tree_model.root, [])

        return paths

    def get_path_feature_domains(self, path):
        """
            Get (feature, domain) of a decision path,
            for features not in this path, their domains are unchanged.

            :param path: given decision path.
            :return: a dict of feature to domain.
        """
        assert self.feature_domains is not None, "Feature domains are not provided."

        feat2dom = dict()
        feats_id = [i for i in range(len(self.features))]
        for f_id in feats_id:
            if isinstance(self.feature_domains[f_id], set):
                feat2dom.update({f_id: [self.feature_domains[f_id]]})
            else:
                assert isinstance(self.feature_domains[f_id], pd.Interval)
                # The original domain is actually closed on the both sides (it is collected from the dataset),
                # but for consistency, we put '>' on the left.
                feat2dom.update({f_id: [('>', np.float64(self.feature_domains[f_id].left)), ('<=', np.float64(self.feature_domains[f_id].right))]})

        for ele in path[:-1]:
            assert ele[0].attr_idx in feat2dom
            tmp = feat2dom[ele[0].attr_idx]
            if type(ele[0]) == DiscreteNode:
                tmp.append(set(ele[0].attr.values[ele[1]]))
            elif type(ele[0]) == MappedDiscreteNode:
                tmp.append(set(ele[0].attr.values[i] for i in ele[0].children[ele[1]].condition))
            elif type(ele[0]) == NumericNode:
                if ele[1] == 0:
                    tmp.append(('<=', np.float64(ele[0].threshold)))
                else:
                    tmp.append(('>', np.float64(ele[0].threshold)))
                tmp.sort(key=lambda x: len(x[0]))
            else:
                assert False, "Unknown node type."
            feat2dom.update({ele[0].attr_idx: tmp})

        bound = dict()

        for f_id in feat2dom:
            dom = feat2dom[f_id]
            if isinstance(dom[0], set):
                # intersection must be non-empty, otherwise it is dead-end
                ret = reduce(set.intersection, dom)
                assert ret, "Dead-end path."
                bound.update({f_id: ret})
            else:
                max_gt = []
                min_le = []
                for ele in dom:
                    # Note that the original domain is actually closed on the both sides
                    # [lower-bound, upper-bound]
                    if ele[0] == '>':
                        max_gt.append(ele[1])
                    elif ele[0] == '<=':
                        min_le.append(ele[1])

                lower_b = max(max_gt)
                upper_b = min(min_le)
                assert lower_b <= upper_b
                bound.update({f_id: pd.Interval(left=lower_b, right=upper_b, closed='both')})

        return bound

    def path_to_another_output(self, in_x, out_y, univ, delta=0.0):
        """
            Check if there is a path leading to another output (the difference > delta)
            other than the target of the given decision path.
            (Point-based, not path-based)

            :param in_x: given input.
            :param out_y: given output.
            :param univ: given a list of universal features.
            :param delta: given threshold.
            (for classification, delta has no effect,
            for regression, delta is used to determine the similarity of two outputs)
            :return: true if there is else false.
        """
        assert np.array_equal(np.round(out_y, 6), np.round(self.predict([in_x]), 6)), "Invalid input-output pair."

        q = Queue()
        q.put(self.tree_model.root)
        while not q.empty():
            nd = q.get()
            if not nd.children:
                if self.output.is_continuous:
                    # prediction is the 0-th element of value
                    target = np.round(nd.value[0], 6)
                    r_out_y = np.round(out_y, 6)
                    if np.abs(target - r_out_y[0]) > delta:
                        return True
                else:
                    probs = nd.value / np.sum(np.array(nd.value))
                    target = np.argmax(probs, axis=-1)
                    if out_y[0] != target:
                        return True
            else:
                if nd.attr_idx in univ:
                    q.put(nd.children[0])
                    q.put(nd.children[1])
                elif type(nd) == DiscreteNode:
                    val0 = nd.attr.values[0]
                    val1 = nd.attr.values[1]
                    assert int(in_x[nd.attr_idx]) in {int(val0), int(val1)}
                    if int(in_x[nd.attr_idx]) == int(val0):
                        q.put(nd.children[0])
                    if int(in_x[nd.attr_idx]) == int(val1):
                        q.put(nd.children[1])
                elif type(nd) == MappedDiscreteNode:
                    val0 = [str(np.float64(nd.attr.values[j])) for j in sorted(nd.children[0].condition)]
                    val1 = [str(np.float64(nd.attr.values[j])) for j in sorted(nd.children[1].condition)]
                    assert str(np.float64(in_x[nd.attr_idx])) in val0 or str(np.float64(in_x[nd.attr_idx])) in val1
                    if str(np.float64(in_x[nd.attr_idx])) in val0:
                        q.put(nd.children[0])
                    if str(np.float64(in_x[nd.attr_idx])) in val1:
                        q.put(nd.children[1])
                elif type(nd) == NumericNode:
                    if np.float64(in_x[nd.attr_idx]) <= np.float64(nd.threshold):
                        q.put(nd.children[0])
                    if np.float64(in_x[nd.attr_idx]) > np.float64(nd.threshold):
                        q.put(nd.children[1])
                else:
                    assert False, 'Unreachable node tree'
        return False

    def count_aexs(self, in_x, out_y, univ, delta=0.0):
        """
            Count the number of AExs in a reduced DT.
            :param in_x: given input.
            :param out_y: given output.
            :param univ: a list of universal features (this univ is a CXp).
            :param delta: threshold.
            :return: number of AExs.
        """
        paths = []

        def _get_all_paths(nd, path):
            if len(nd.children):
                assert len(nd.children) == 2
                if nd.attr_idx in univ:
                    # add (node, index of 1st child)
                    path.append((nd, 0))
                    _get_all_paths(nd.children[0], path)
                    path.pop()
                    # add (node, index of 2nd child)
                    path.append((nd, 1))
                    _get_all_paths(nd.children[1], path)
                    path.pop()
                elif type(nd) == DiscreteNode:
                    val0 = nd.attr.values[0]
                    val1 = nd.attr.values[1]
                    assert int(in_x[nd.attr_idx]) in {int(val0), int(val1)}
                    if int(in_x[nd.attr_idx]) == int(val0):
                        path.append((nd, 0))
                        _get_all_paths(nd.children[0], path)
                        path.pop()
                    if int(in_x[nd.attr_idx]) == int(val1):
                        path.append((nd, 1))
                        _get_all_paths(nd.children[1], path)
                        path.pop()
                elif type(nd) == MappedDiscreteNode:
                    val0 = [str(np.float64(nd.attr.values[j])) for j in sorted(nd.children[0].condition)]
                    val1 = [str(np.float64(nd.attr.values[j])) for j in sorted(nd.children[1].condition)]
                    assert str(np.float64(in_x[nd.attr_idx])) in val0 or str(np.float64(in_x[nd.attr_idx])) in val1
                    if str(np.float64(in_x[nd.attr_idx])) in val0:
                        path.append((nd, 0))
                        _get_all_paths(nd.children[0], path)
                        path.pop()
                    if str(np.float64(in_x[nd.attr_idx])) in val1:
                        path.append((nd, 1))
                        _get_all_paths(nd.children[1], path)
                        path.pop()
                elif type(nd) == NumericNode:
                    if np.float64(in_x[nd.attr_idx]) <= np.float64(nd.threshold):
                        path.append((nd, 0))
                        _get_all_paths(nd.children[0], path)
                        path.pop()
                    if np.float64(in_x[nd.attr_idx]) > np.float64(nd.threshold):
                        path.append((nd, 1))
                        _get_all_paths(nd.children[1], path)
                        path.pop()
            else:
                if self.output.is_continuous:
                    pred = np.round(nd.value[0], 6)
                    r_out_y = np.round(out_y, 6)
                    if np.abs(pred - r_out_y[0]) > delta:
                        path.append(pred)
                        paths.append(path[:])
                        path.pop()
                else:
                    probs = nd.value / np.sum(np.array(nd.value))
                    pred = np.argmax(probs, axis=-1)
                    if out_y[0] != pred:
                        path.append(pred)
                        paths.append(path[:])
                        path.pop()

        # collect paths having different output and consistent with input data point
        _get_all_paths(self.tree_model.root, [])

        aexs = []
        for p in paths:
            # check each path, count the number of AExs, and then sum them up
            tmp_aex = 1
            bd = self.get_path_feature_domains(p)
            # if a feature is in univ and is in the tree path, its domain has been updated
            # if a feature is in univ but not in the tree path, its domain unchanged
            # if a feature is not in univ, skip (don't care if this feature is in the tree path)
            for f_id in bd:
                if f_id in univ:
                    dom = bd[f_id]
                    if isinstance(dom, set):
                        tmp_aex *= (len(dom) / len(self.feature_domains[f_id]))
                    else:
                        assert isinstance(dom, pd.Interval)
                        diff = dom.right - dom.left
                        if diff == 0:
                            diff = 1
                        tmp_aex *= (diff / (self.feature_domains[f_id].right - self.feature_domains[f_id].left))
            assert tmp_aex > 0, "Invalid number of AExs."
            aexs.append(np.round(tmp_aex, 6))

        return np.round(sum(aexs), 6)
