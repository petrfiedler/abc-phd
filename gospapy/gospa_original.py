from __future__ import division
import numpy as np
from scipy.optimize import linear_sum_assignment


def euclidian_distance(x, y):
    """Euclidian distance function."""
    return np.linalg.norm(x - y)


def check_gospa_parameters(c, p, alpha):
    """Check parameter bounds.

    If the parameter values are outside the allowable range specified in the
    definition of GOSPA, a ValueError is raised.
    """
    if alpha <= 0 or alpha > 2:
        raise ValueError("The value of alpha is outside the range (0, 2]")
    if c <= 0:
        raise ValueError("The cutoff distance c is outside the range (0, inf)")
    if p < 1:
        raise ValueError("The order p is outside the range [1, inf)")


def calculate_gospa_original(
    targets,
    tracks,
    c,
    p,
    alpha=2,
    assignment_cost_function=euclidian_distance,
    targets_false=None,
):
    """Pure-loop GOSPA implementation for regression testing."""
    check_gospa_parameters(c, p, alpha)
    num_targets = len(targets)
    num_tracks = len(tracks)
    miss_cost = c**p / alpha
    if num_targets == 0:  # All the tracks are false tracks
        gospa_false = miss_cost * num_tracks
        return gospa_false ** (1 / p), dict(), 0, 0, gospa_false
    elif num_tracks == 0:  # All the targets are missed
        gospa_missed = miss_cost * num_targets
        return gospa_missed ** (1 / p), dict(), 0, gospa_missed, 0
    else:  # There are elements in both sets. Compute cost matrix
        cost_matrix = np.zeros((num_targets, num_tracks))
        for n_target in range(num_targets):
            for n_track in range(num_tracks):
                current_cost = (
                    assignment_cost_function(targets[n_target], tracks[n_track]) ** p
                )
                cost_matrix[n_target, n_track] = np.min(
                    [current_cost, alpha * miss_cost]
                )
        target_assignment, track_assignment = linear_sum_assignment(cost_matrix)
        gospa_localization = 0
        target_to_track_assigments = dict()
        for target_idx, track_idx in zip(target_assignment, track_assignment):
            if cost_matrix[target_idx, track_idx] < alpha * miss_cost:
                gospa_localization += cost_matrix[target_idx, track_idx]
                target_to_track_assigments[target_idx] = track_idx

        num_assignments = len(target_to_track_assigments)
        num_missed = num_targets - num_assignments
        num_false = num_tracks - num_assignments
        gospa_missed = miss_cost * num_missed
        gospa_false = miss_cost * num_false
        gospa = (gospa_localization + gospa_missed + gospa_false) ** (1 / p)

        if targets_false is not None:
            _, _, _, _, gospa_false = calculate_gospa_original(
                targets_false,
                tracks,
                c,
                p,
                alpha,
                assignment_cost_function,
                None,
            )

        return (
            gospa,
            target_to_track_assigments,
            gospa_localization,
            gospa_missed,
            gospa_false,
        )
