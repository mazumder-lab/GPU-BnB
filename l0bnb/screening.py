"""
L0 screening: fix variables to 0 or 1 based on lower bounds.
"""
import numpy as np


def L0_screening(bounds, tree_upper_bound):
    fix_to_one = set(np.where(bounds[:, 0] > tree_upper_bound)[0])
    fix_to_zero = set(np.where(bounds[:, 1] > tree_upper_bound)[0])
    num_fix_to_both = len(fix_to_one.intersection(fix_to_zero))
    return num_fix_to_both, fix_to_one, fix_to_zero


def L0_screening_approx(bounds, tree_upper_bound, gap_tol):
    fix_to_one = set(np.where(bounds[:, 0] > tree_upper_bound * (1 - gap_tol))[0])
    fix_to_zero = set(np.where(bounds[:, 1] > tree_upper_bound * (1 - gap_tol))[0])
    num_fix_to_both = len(fix_to_one.intersection(fix_to_zero))
    return num_fix_to_both, fix_to_one, fix_to_zero
