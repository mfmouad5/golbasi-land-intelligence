"""Load the approved checkpoint and construct target-independent buffered splits."""
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    test: np.ndarray
    excluded: np.ndarray
    seed: int | None = None


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_checkpoint(handover):
    manifest = json.loads((handover / "INPUT_MANIFEST.json").read_text())
    approved = "approved_snapshot/stage4/"
    names = ["regression_dataset.csv", "cv_fold_roles.csv", "feature_selection_policy.json", "cv_fold_summary.csv"]
    hashes = {item["path"]: item["sha256"] for item in manifest["bundled_files"]}
    paths = {name: handover / (approved + name) for name in names}
    source = {approved + name: sha256(path) for name, path in paths.items()}
    if any(hashes[path] != digest for path, digest in source.items()):
        raise ValueError("Approved Stage 4 file failed checksum validation.")

    data = pd.read_csv(paths[names[0]], dtype=str, keep_default_na=False)
    if data.shape != (289, 151) or not data.point_id.is_unique or set(data["Tür"]) != {"Arsa"}:
        raise ValueError("Approved dataset shape, identity or category changed.")
    policy = json.loads(paths[names[2]].read_text())
    features = policy["baseline"]
    reduced = policy["prespecified_reduced_sensitivity"]
    numeric = policy["numeric"]
    categorical = policy["categorical"]
    if (len(set(features)) != 22 or len(set(reduced)) != 19 or not set(reduced) <= set(features)
            or set(numeric) & set(categorical) or set(numeric + categorical) != set(features)):
        raise ValueError("Invalid approved feature policy.")
    for name in numeric + ["unit_tl_m2", "x", "y"]:
        data[name] = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Nonfinite values for {name}.")
    if (data.unit_tl_m2 <= 0).any() or (data[categorical] == "").any().any():
        raise ValueError("Invalid target or empty canonical categorical field.")
    roles = pd.read_csv(paths[names[1]], dtype={"point_id": str})
    summary = pd.read_csv(paths[names[3]]).set_index("fold")
    return data, policy, roles, summary, source


class SpatialCV:
    def __init__(self, data, config):
        self.config = config
        self.xy = data[["x", "y"]].to_numpy()
        self.distance = cdist(self.xy, self.xy)
        self.groups = data.related_group.to_numpy()
        self.blocks = data.spatial_block.to_numpy()
        expected_blocks = [f"B{x}_{y}" for x, y in np.floor(self.xy / config["block_m"]).astype(int)]
        if list(self.blocks) != expected_blocks:
            raise ValueError("Stored block definitions do not match approved projected positions.")

    def buffered_split(self, eligible, test, seed=None):
        candidate = np.setdiff1d(eligible, test)
        distance = self.distance[np.ix_(candidate, test)].min(axis=1)
        banned = self.groups[candidate[distance < self.config["buffer_m"]]]
        excluded = np.isin(self.groups[candidate], banned)
        return Split(candidate[~excluded], test, candidate[excluded], seed)

    def validate(self, split):
        if min(len(split.train), len(split.test)) == 0:
            raise ValueError("Spatial fold has an empty partition.")
        if np.intersect1d(self.groups[split.train], self.groups[split.test]).size:
            raise ValueError("Related groups cross a split.")
        if np.intersect1d(self.blocks[split.train], self.blocks[split.test]).size:
            raise ValueError("Spatial blocks cross a split.")
        distance = self.distance[np.ix_(split.train, split.test)].min()
        if distance < self.config["buffer_m"]:
            raise ValueError("Insufficient spatial separation.")
        return float(distance)

    def outer(self, data, roles, summary):
        eligible = np.arange(len(data))
        lookup = pd.Series(eligible, index=data.point_id)
        results = {}
        if roles.duplicated(["point_id", "fold"]).any() or set(roles.fold) != set(range(1, 6)):
            raise ValueError("Invalid outer fold keys.")
        for fold, frame in roles.groupby("fold", sort=True):
            if set(frame.point_id) != set(data.point_id) or set(frame.role) - {"train", "test", "buffer_excluded"}:
                raise ValueError("Invalid outer fold coverage or role.")
            train, test, excluded = (
                np.sort(lookup.loc[frame.loc[frame.role == role, "point_id"]].to_numpy())
                for role in ("train", "test", "buffer_excluded")
            )
            approved = Split(train, test, excluded)
            expected = self.buffered_split(eligible, test)
            if not np.array_equal(train, expected.train) or not np.array_equal(excluded, expected.excluded):
                raise ValueError("Outer assignments differ from the approved group-expanded buffer.")
            if not data.cv_fold.iloc[test].eq(str(fold)).all():
                raise ValueError("Dataset fold does not match approved role file.")
            distance = self.validate(approved)
            counts = summary.loc[fold, ["train_buffered", "test", "buffer_excluded"]].to_numpy()
            if not np.array_equal(counts, [len(train), len(test), len(excluded)]):
                raise ValueError("Outer fold counts differ from approved summary.")
            if not np.isclose(distance, summary.at[fold, "min_train_test_distance_m"], rtol=0, atol=1e-6):
                raise ValueError("Outer fold distance differs from approved summary.")
            results[fold] = approved
        self.check_coverage(list(results.values()), eligible)
        return results

    @staticmethod
    def check_coverage(splits, eligible):
        if not np.array_equal(np.sort(np.concatenate([split.test for split in splits])), eligible):
            raise ValueError("Each eligible listing must be validated exactly once.")

    def inner(self, eligible):
        # Connect approved 5 km blocks and approved related groups within these rows.
        # A connected component remains whole in the validation partition.
        edges = np.equal.outer(self.groups[eligible], self.groups[eligible])
        edges |= np.equal.outer(self.blocks[eligible], self.blocks[eligible])
        count, labels = connected_components(coo_matrix(edges), directed=False)
        sizes = np.bincount(labels)
        centers = np.array([self.xy[eligible[labels == i]].mean(axis=0) for i in range(count)])
        n_folds = self.config["inner_folds"]
        if count < n_folds:
            raise ValueError("Too few spatial components for inner folds.")

        best = None
        for seed in range(self.config["spatial_seeds"]):
            cluster = KMeans(n_clusters=n_folds, n_init=1, random_state=seed)
            assignments = cluster.fit(centers, sample_weight=sizes).labels_[labels]
            if any((assignments == fold).sum() < self.config["minimum_inner_validation"] for fold in range(n_folds)):
                continue
            splits = [self.buffered_split(eligible, eligible[assignments == fold], seed) for fold in range(n_folds)]
            if any(len(split.train) < self.config["minimum_inner_train"] for split in splits):
                continue
            score = np.std([len(split.test) for split in splits])
            # Ties favor fewer exclusions, then the first seed in the declared candidate order.
            rank = (score, sum(len(split.excluded) for split in splits), seed)
            if best is None or rank < best[0]:
                best = (rank, splits)
        if best is None:
            raise ValueError("No feasible inner spatial partition with the configured sizes and 1 km buffer.")
        splits = best[1]
        self.check_coverage(splits, eligible)
        for split in splits:
            self.validate(split)
        return splits
