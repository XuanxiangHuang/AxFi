#!/usr/bin/env python
# -*- coding:utf-8 -*-
#
#   Compute the Fs SCores of an instance
#
#
################################################################################
import math
import numpy as np
################################################################################


class fssc(object):
    """
        Compute Fs scores on CXp-Forest in an anytime fashion
    """
    def __init__(self):
        pass

    def nth_shapley_like(self, target_feat, nth_cxp, nth_weight, weighted=True):
        """
            Compute the Shapley-like Fs for n-th CXp-tree

        """
        if target_feat not in nth_cxp:
            return 0
        if not weighted:
            return np.round(1 / len(nth_cxp), 6)
        else:
            return np.round(nth_weight / len(nth_cxp), 6)

    def nth_banzhaf_like(self, target_feat, nth_cxp, nth_weight, weighted=True):
        """
            Compute the Banzhaf-like Fs for n-th CXp-tree
        """
        if target_feat not in nth_cxp:
            return 0
        if not weighted:
            return np.round(1 / (2**(len(nth_cxp) - 1)), 6)
        else:
            return np.round(nth_weight / (2**(len(nth_cxp) - 1)), 6)

