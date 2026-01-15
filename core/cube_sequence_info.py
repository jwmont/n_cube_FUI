"""
cube_sequence_info.py

Python port of MATLAB Cube_Sequence_Info.m function.
Computes visualization data for n-cube filter/ideal diagrams.
"""
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from math import comb


_SEQUENCE_CACHE: Dict[str, List[List[int]]] = {}

def load_sequences(n: int, sequences_dir: str = "sequences") -> List[List[int]]:
    """
    Load pre-computed cube sequences from JSON file (lazy + cached).

    Args:
        n: Cube dimension (3-12)
        sequences_dir: Directory containing sequence JSON files

    Returns:
        List of sequences, where each sequence is a list of integers
    """
    if not (3 <= n <= 12):
        raise ValueError("n must be between 3 and 12")

    file_path = Path(sequences_dir) / f"n{n}.json"
    key = str(file_path.resolve())

    if key not in _SEQUENCE_CACHE:
        if not file_path.exists():
            raise FileNotFoundError(f"Sequence file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            _SEQUENCE_CACHE[key] = json.load(f)

    return _SEQUENCE_CACHE[key]



def cube_sequence_info(S: List[List[int]], order_type: str = 'lexicographic') -> Dict[str, Any]:
    """
    Compute visualization data for n-cube filter/ideal diagrams.

    Python port of MATLAB Cube_Sequence_Info function.

    Args:
        S: List of sequences (subsets), where each sequence is a sorted list of integers
        order_type: One of 'lexicographic', 'colex', 'cube copies', 'square copies', '4-cube copies'

    Returns:
        Dictionary (OP) with the following keys:
            - OrderType: str
            - binomial_coefficients: np.ndarray
            - rank: np.ndarray
            - Sets: List[List[int]]
            - Characteristic_Representation: np.ndarray
            - UpDown: np.ndarray
            - filter_ranks: List[np.ndarray]
            - ideal_ranks: List[np.ndarray]
            - filter_old_ranks: List[np.ndarray]
            - ideal_old_ranks: List[np.ndarray]
            - filter_new_ranks: List[np.ndarray]
            - ideal_new_ranks: List[np.ndarray]
            - union_new_ranks: List[np.ndarray]
            - cumulative_union_sizes: List[int]
            - FUI_union: np.ndarray
            - FUI_union_indexing: np.ndarray
            - x_vals: np.ndarray
            - y_vals: np.ndarray
            - new_path_lines: List[np.ndarray]
    """
    OP = {}
    OP['OrderType'] = order_type

    N = len(S)
    n = int(np.log2(N))

    if abs(N - 2**n) > 1e-10:
        raise ValueError("Length(S) must be a power of 2")

    n = int(n)

    # Build binomial coefficient table: B(i,j) = nchoosek(i,j) for i,j=0:n
    B = np.zeros((n + 1, n + 1), dtype=int)
    for i in range(n + 1):
        for j in range(i + 1):
            B[i, j] = comb(i, j)

    b = B[n, :]  # b[k] = number of k-sets for k=0:n
    OP['binomial_coefficients'] = b

    # Compute ranks
    R = np.zeros(N, dtype=int)

    for i in range(N):
        A = S[i].copy() if isinstance(S[i], list) else list(S[i])

        if len(A) == 0:
            R[i] = 1  # rank(empty set) = 1
            continue

        k = len(A)

        # Sort the set
        A.sort()
        S[i] = A

        # Compute rank within k-sets based on order_type
        if order_type == 'lexicographic':
            k_rank = 0
            for j in range(k):
                if j == 0:
                    if A[j] > 1:
                        for h in range(1, A[j]):
                            k_rank += B[n - h, k - j - 1]
                else:
                    if A[j] > A[j-1] + 1:
                        for h in range(A[j-1] + 1, A[j]):
                            k_rank += B[n - h, k - j - 1]

            R[i] = 1 + k_rank + int(np.sum(b[:k]))

        elif order_type == 'colex':
            co_rank = 1
            for j in range(k):
                co_rank += B[A[j] - 1, j + 1]  # A[j] is 1-indexed value, need C(A[j]-1, j+1)
            R[i] = co_rank + int(np.sum(b[:k]))

        elif order_type == 'cube copies':
            Low_Bin = [0, 1, 2, 4, 3, 5, 6, 7]
            A1 = [x for x in A if x < 4]
            A2 = [x for x in A if x >= 4]

            if len(A1) == 0:
                b1 = 0
            else:
                b1 = sum(2**(x - 1) for x in A1)

            r1 = Low_Bin.index(b1) + 1  # +1 to convert from 0-indexed to 1-indexed (MATLAB find())

            if len(A2) == 0:
                r2 = 0
            else:
                r2 = sum(2**(x - 1) for x in A2)

            R[i] = r1 + r2

        elif order_type in ['square copies', 'square rectangles']:
            Low_Bin = [0, 1, 2, 3]
            A1 = [x for x in A if x < 3]
            A2 = [x for x in A if x >= 3]

            if len(A1) == 0:
                b1 = 0
            else:
                b1 = sum(2**(x - 1) for x in A1)

            r1 = Low_Bin.index(b1) + 1  # +1 to convert from 0-indexed to 1-indexed

            if len(A2) == 0:
                r2 = 0
            else:
                r2 = sum(2**(x - 1) for x in A2)

            R[i] = r1 + r2

        elif order_type == '4-cube copies':
            Low_Bin = [1, 2, 3, 5, 9, 4, 6, 10, 7, 11, 13, 8, 12, 14, 15, 16]
            Low_Bin = [x - 1 for x in Low_Bin]  # Convert to 0-indexed for matching
            A1 = [x for x in A if x < 5]
            A2 = [x for x in A if x >= 5]

            if len(A1) == 0:
                b1 = 0
            else:
                b1 = sum(2**(x - 1) for x in A1)

            r1 = Low_Bin.index(b1) + 1  # +1 to convert from 0-indexed to 1-indexed

            if len(A2) == 0:
                r2 = 0
            else:
                r2 = sum(2**(x - 1) for x in A2)

            R[i] = r1 + r2

    OP['rank'] = R
    OP['Sets'] = S

    # Build characteristic matrix M (0s and 1s representing sets)
    M = np.zeros((N, n), dtype=int)
    for i in range(N):
        for elem in S[i]:
            M[i, elem - 1] = 1  # Convert to 0-indexed

    OP['Characteristic_Representation'] = M

    # Up/Down indicator
    M_UD = []
    k = 1
    while len(M_UD) < N:
        M_UD.extend([1] * k)
        M_UD.extend([-1] * k)
        k += 1
    M_UD = np.array(M_UD[:N], dtype=int)
    OP['UpDown'] = M_UD

    # Compute filters and ideals
    F = []  # Filter ranks (supersets)
    I = []  # Ideal ranks (subsets)
    F_old = []
    I_old = []
    F_new = []
    I_new = []
    U_new = []
    U = np.array([], dtype=int)
    cumulative_union_sizes = []  # Track cumulative union size at each m

    kSize = np.zeros(N, dtype=int)
    FUI_Union = []
    FUI_Idx = []

    for i in range(N):
        Mset = M[i, :]
        kSize[i] = np.sum(Mset)

        # Find all supersets (filter)
        Fidx = np.where(np.all(M >= Mset, axis=1))[0]
        # Find all subsets (ideal)
        Iidx = np.where(np.all(M <= Mset, axis=1))[0]

        F_ranks = R[Fidx]
        I_ranks = R[Iidx]

        F.append(F_ranks)
        I.append(I_ranks)

        F_old.append(np.intersect1d(F_ranks, U))
        I_old.append(np.intersect1d(I_ranks, U))
        F_new.append(np.setdiff1d(F_ranks, U))
        I_new.append(np.setdiff1d(I_ranks, U))
        U_new.append(np.union1d(F_new[i], I_new[i]))

        U = np.unique(np.concatenate([U, F_ranks, I_ranks]))
        cumulative_union_sizes.append(len(U))

        FUI_Union.extend(U_new[i].tolist())
        FUI_Idx.extend([i] * len(U_new[i]))

    OP['filter_ranks'] = F
    OP['ideal_ranks'] = I
    OP['filter_old_ranks'] = F_old
    OP['ideal_old_ranks'] = I_old
    OP['filter_new_ranks'] = F_new
    OP['ideal_new_ranks'] = I_new
    OP['union_new_ranks'] = U_new
    OP['cumulative_union_sizes'] = cumulative_union_sizes
    OP['FUI_union'] = np.array(FUI_Union, dtype=int)
    OP['FUI_union_indexing'] = np.array(FUI_Idx, dtype=int)

    # Compute plotting coordinates
    r = 1/3

    if order_type == 'cube copies':
        x = np.array([0, -r, 0, r, -r, 0, r, 0])
        y = np.array([0, r, r, r, 2*r, 2*r, 2*r, 3*r])

        for i in range(4, n + 1):
            m = 3 * 2**(np.floor((i-2)/2) - 1) * r
            if i % 2 == 0:
                x = np.concatenate([x, x - m])
            else:
                x = np.concatenate([x, x + m])
            y = np.concatenate([y, y + m])

    elif order_type == 'square copies':
        x = np.array([0, -r, r, 0])
        y = np.array([0, r, r, 2*r])

        for i in range(3, n + 1):
            m = 3 * 2**(np.floor((i-1)/2) - 1) * r
            if i % 2 == 0:
                x = np.concatenate([x, x + m])
            else:
                x = np.concatenate([x, x - m])
            y = np.concatenate([y, y + m])

    elif order_type == 'square rectangles':
        # Start with square copies coordinates
        x = np.array([0, -r, r, 0])
        y = np.array([0, r, r, 2*r])

        for i in range(3, n + 1):
            m = 3 * 2**(np.floor((i-1)/2) - 1) * r
            if i % 2 == 0:
                x = np.concatenate([x, x + m])
            else:
                x = np.concatenate([x, x - m])
            y = np.concatenate([y, y + m])

        # Apply 45° clockwise rotation about (0,0)
        # Rotation matrix (without scaling): x' = x + y, y' = y - x
        x_rot = x + y
        y_rot = y - x
        x = x_rot
        y = y_rot

    elif order_type == '4-cube copies':
        x = np.array([0, -1.5*r, -0.5*r, 0.5*r, 1.5*r, -2.5*r, -1.5*r, -0.5*r,
                      0.5*r, 1.5*r, 2.5*r, -1.5*r, -0.5*r, 0.5*r, 1.5*r, 0]) / 1.5
        y = np.array([0, r, r, r, r, 2*r, 2*r, 2*r, 2*r, 2*r, 2*r,
                      3*r, 3*r, 3*r, 3*r, 4*r])

        for i in range(5, n + 1):
            m = 3 * 2**(np.floor((i-3)/2) - 1) * r
            if i % 2 == 0:
                x = np.concatenate([x, x + m])
            else:
                x = np.concatenate([x, x - m])
            y = np.concatenate([y, y + m])

    else:  # lexicographic or colex
        # For Hasse diagram, coordinates are indexed by RANK, not sequence position
        x = np.zeros(N)
        y = np.zeros(N)

        # Empty set: rank 1 (index 0)
        x[0] = 0
        y[0] = 0

        # For each k-level (k = 1, 2, . n)
        rank_idx = 1  # Start at rank 2 (index 1) for 1-sets
        for k in range(1, n + 1):
            u = int(b[k])  # Number of k-sets
            v = (u - 1) / 2

            # Generate x-coordinates evenly spaced from -v to v
            x_coords = np.linspace(-v, v, u)

            # Assign coordinates to ranks at this k-level
            for j in range(u):
                x[rank_idx] = x_coords[j]
                y[rank_idx] = k
                rank_idx += 1

    OP['x_vals'] = x
    OP['y_vals'] = y

    # Compute paths for new cubes
    New_Paths = []

    for i in range(N):
        Newidx_union = np.union1d(np.array([R[i]]), F_new[i])
        Newidx = np.union1d(Newidx_union, I_new[i])
        Newidx = np.sort(Newidx)

        if len(Newidx) == 0:
            New_Paths.append(np.array([]))
            continue

        # Get the current set's rank (this is the yellow node)
        current_rank = R[i]

        # Find indices in S that correspond to Newidx
        Sidx = np.where(np.isin(R, Newidx))[0]
        R0 = R[Sidx]

        # Sort by rank
        sort_indices = np.argsort(R0)
        Sidx = Sidx[sort_indices]
        R0 = R0[sort_indices]

        M0 = M[Sidx, :]
        kVal = kSize[Sidx]

        tmp = []

        for j in range(len(R0) - 1):
            r0 = R0[j]
            k0 = kVal[j]
            m0 = M0[j, :]
            k1 = k0 + 1

            # Find sets with size k1
            k1_indices = np.where(kVal == k1)[0]
            r1 = R0[k1_indices]
            m1 = M0[k1_indices, :]

            # For Hasse diagram (lexicographic/colex): only connect to immediate covers
            # (sets that differ by exactly 1 element)
            if order_type in ['lexicographic', 'colex']:
                # Check which ones are supersets that differ by exactly 1 element
                is_superset = np.all(m1 >= m0, axis=1)
                differs_by_one = np.sum(m1 - m0, axis=1) == 1
                is_cover = is_superset & differs_by_one
                r2 = r1[is_cover]
            else:
                # For other order types: connect to all supersets
                is_superset = np.all(m1 >= m0, axis=1)
                r2 = r1[is_superset]

            # Create line segments
            for r2_val in r2:
                x0 = x[r0 - 1]  # Use rank directly as index (convert to 0-indexed)
                y0 = y[r0 - 1]
                x1 = x[r2_val - 1]
                y1 = y[r2_val - 1]
                tmp.append([x0, x1, y0, y1])

        if len(tmp) > 0:
            New_Paths.append(np.array(tmp).T)
        else:
            New_Paths.append(np.array([]))

    OP['new_path_lines'] = New_Paths

    return OP
