# data_prep.py
"""
Data preparation utilities for Q2 - Data-Driven Discovery of a Discrete-Time Recurrence.

Provides:
 - DataPrep class to load sequences, create chronological splits, build (history -> next) pairs,
   and normalize using training-set statistics.

Expected input formats (flexible):
 - CSV with columns: sequence_id, time, x   (multiple sequences)
 - CSV with single-column of values for single sequence
 - NPZ with arrays: sequences (list/array of 1D arrays) OR dict of arrays

Usage:
 from data_prep import DataPrep
 dp = DataPrep(history_len=5)
 sequences = dp.load_sequences("path/to/file.csv")
 dp.create_splits(sequences, train_frac=0.7, val_frac=0.15)
 X_train, y_train = dp.create_history_pairs(dp.train_seqs)
 dp.fit_normalizer(X_train)  # or pass both X and y if you want y-normalization
 X_train_n = dp.transform(X_train)
 y_train_n = dp.transform(y_train, is_target=True)
"""

from typing import List, Tuple, Dict, Union, Optional
import numpy as np
import pandas as pd
import os

Array1D = np.ndarray
Sequence = np.ndarray


class DataPrep:
    def __init__(self, history_len: int = 5, sequence_axis: int = 0):
        """
        Parameters
        ----------
        history_len : int
            Number of previous timesteps (p) used to predict next value.
        sequence_axis : int
            Axis along which time flows in sequence arrays (default 0).
        """
        assert history_len >= 1, "history_len must be >= 1"
        self.p = history_len
        self.sequence_axis = sequence_axis

        # Splits stored here after create_splits()
        self.train_seqs: List[Sequence] = []
        self.val_seqs: List[Sequence] = []
        self.test_seqs: List[Sequence] = []

        # Normalization params (computed from training set)
        self._mean: Optional[float] = None
        self._std: Optional[float] = None
        self._eps = 1e-8

    # -------------------------
    # Loading utilities
    # -------------------------
    def load_sequences(self, path: str, value_col: str = "x") -> List[Sequence]:
        """
        Load sequences from file. Supports:
         - CSV with columns ['sequence_id','time',value_col] (multiple sequences)
         - CSV with a single column of values (single sequence)
         - NPZ with arrays or dict-like structure

        Returns
        -------
        sequences : List[np.ndarray]
            Each sequence is a 1D float numpy array.
        """
        path = os.path.expanduser(path)
        if path.endswith(".npz"):
            data = np.load(path, allow_pickle=True)
            # Try common keys
            if "sequences" in data:
                seqs = [np.asarray(s, dtype=float).ravel() for s in data["sequences"]]
            else:
                # load all arrays in the file as sequences
                seqs = [np.asarray(data[k], dtype=float).ravel() for k in data.files]
            return seqs

        elif path.endswith(".csv") or path.endswith(".txt"):
            df = pd.read_csv(path)
            cols = set(df.columns.str.lower())
            if {"sequence_id", "time", value_col}.issubset(df.columns):
                # group by sequence_id sort by time
                seqs = []
                for sid, g in df.groupby("sequence_id"):
                    g_sorted = g.sort_values("time")
                    seqs.append(g_sorted[value_col].to_numpy(dtype=float))
                return seqs
            elif "sequence_id" in df.columns and value_col in df.columns:
                seqs = []
                for sid, g in df.groupby("sequence_id"):
                    seqs.append(g[value_col].to_numpy(dtype=float))
                return seqs
            elif df.shape[1] == 1:
                # one column containing single sequence
                arr = df.iloc[:, 0].to_numpy(dtype=float).ravel()
                return [arr]
            else:
                # try to interpret each column as a sequence (except an index)
                seqs = []
                for c in df.columns:
                    seqs.append(df[c].to_numpy(dtype=float).ravel())
                return seqs
        else:
            raise ValueError("Unsupported file format. Provide .csv or .npz")

    # -------------------------
    # Splitting utilities
    # -------------------------
    def create_splits(
        self,
        sequences: List[Sequence],
        train_frac: float = 0.7,
        val_frac: float = 0.15,
        test_frac: Optional[float] = None,
        split_mode: str = "per_sequence",
        min_len: int = 20,
        random_seed: int = 0,
    ) -> None:
        """
        Create chronological train/val/test splits.

        Parameters
        ----------
        sequences : list of 1D arrays
        train_frac, val_frac : floats
            Fractions for splits. If test_frac is None, computed as 1 - train_frac - val_frac.
        split_mode : 'per_sequence' or 'across_sequences'
            - 'per_sequence': split each sequence chronologically into train/val/test.
            - 'across_sequences': assign full sequences to train/val/test (random).
        min_len : int
            Discard sequences shorter than min_len.
        """
        if test_frac is None:
            test_frac = 1.0 - train_frac - val_frac
        assert train_frac + val_frac + test_frac <= 1.0 + 1e-8

        # filter short
        seqs = [np.asarray(s, dtype=float).ravel() for s in sequences if len(s) >= min_len]
        if len(seqs) == 0:
            raise ValueError("No sequences of sufficient length after min_len filter.")

        rng = np.random.RandomState(random_seed)
        self.train_seqs, self.val_seqs, self.test_seqs = [], [], []

        if split_mode == "per_sequence":
            for s in seqs:
                n = len(s)
                i_train = int(np.floor(train_frac * n))
                i_val = int(np.floor((train_frac + val_frac) * n))
                # ensure at least p+1 points to form one pair in each split
                i_train = max(i_train, self.p + 1)
                i_val = max(i_val, i_train + 1)
                i_val = min(i_val, n - 1)
                self.train_seqs.append(s[:i_train])
                self.val_seqs.append(s[i_train:i_val])
                self.test_seqs.append(s[i_val:])
        elif split_mode == "across_sequences":
            idx = np.arange(len(seqs))
            rng.shuffle(idx)
            n = len(idx)
            i_train = int(np.floor(train_frac * n))
            i_val = int(np.floor((train_frac + val_frac) * n))
            self.train_seqs = [seqs[i] for i in idx[:i_train]]
            self.val_seqs = [seqs[i] for i in idx[i_train:i_val]]
            self.test_seqs = [seqs[i] for i in idx[i_val:]]
        else:
            raise ValueError("split_mode must be 'per_sequence' or 'across_sequences'")

        # remove empty splits gracefully
        self.train_seqs = [s for s in self.train_seqs if len(s) > self.p]
        self.val_seqs = [s for s in self.val_seqs if len(s) > self.p]
        self.test_seqs = [s for s in self.test_seqs if len(s) > self.p]

    # -------------------------
    # Build supervised history pairs
    # -------------------------
    def create_history_pairs(self, sequences: List[Sequence]) -> Tuple[np.ndarray, np.ndarray]:
        """
        For each sequence, form (history_vector, next_value) pairs.

        Returns
        -------
        X : (N, p) array
        y : (N,) array
        """
        X_list = []
        y_list = []
        for s in sequences:
            s = np.asarray(s, dtype=float).ravel()
            L = len(s)
            if L <= self.p:
                continue
            # sliding window
            for i in range(self.p, L):
                hist = s[i - self.p : i]  # x_{i-p} ... x_{i-1}
                target = s[i]  # x_i
                X_list.append(hist.copy())
                y_list.append(float(target))
        if len(X_list) == 0:
            return np.empty((0, self.p)), np.empty((0,))
        X = np.vstack(X_list)
        y = np.asarray(y_list, dtype=float)
        return X, y

    # -------------------------
    # Normalization utilities
    # -------------------------
    def fit_normalizer(self, X: np.ndarray, eps: float = 1e-8) -> None:
        """
        Fit normalization parameters using X (training features).
        Uses simple mean-std normalization (scalar across all features) by default.
        """
        X = np.asarray(X, dtype=float)
        self._mean = float(np.nanmean(X))
        self._std = float(np.nanstd(X)) + eps
        self._eps = eps

    def transform(self, arr: Union[np.ndarray, List[float]], is_target: bool = False) -> np.ndarray:
        """
        Normalize an array using training stats. For targets, same normalization is applied.
        Accepts 1D or 2D arrays. Returns same-shaped numpy array.
        """
        if self._mean is None or self._std is None:
            raise RuntimeError("Normalizer not fitted. Call fit_normalizer(...) first.")
        a = np.asarray(arr, dtype=float)
        return (a - self._mean) / self._std

    def inverse_transform(self, arr_norm: Union[np.ndarray, List[float]]) -> np.ndarray:
        """
        Inverse normalization to original scale.
        """
        if self._mean is None or self._std is None:
            raise RuntimeError("Normalizer not fitted. Call fit_normalizer(...) first.")
        a = np.asarray(arr_norm, dtype=float)
        return a * self._std + self._mean

    # -------------------------
    # Convenience/utility methods
    # -------------------------
    def get_train_val_test_pairs(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Build and return (X,y) pairs for train/val/test using stored splits.
        """
        X_train, y_train = self.create_history_pairs(self.train_seqs)
        X_val, y_val = self.create_history_pairs(self.val_seqs) if self.val_seqs else (np.empty((0, self.p)), np.empty((0,)))
        X_test, y_test = self.create_history_pairs(self.test_seqs) if self.test_seqs else (np.empty((0, self.p)), np.empty((0,)))
        return {
            "train": (X_train, y_train),
            "val": (X_val, y_val),
            "test": (X_test, y_test),
        }


