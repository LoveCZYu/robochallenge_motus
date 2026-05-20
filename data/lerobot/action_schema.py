"""Action/state schema adapters for mixed LeRobot embodiments."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


def _read_feature_names(repo_root: Path, keys: Sequence[str]) -> List[str]:
    with open(repo_root / "meta" / "info.json", "r", encoding="utf-8") as f:
        info = json.load(f)
    features = info.get("features", {})
    for key in keys:
        if key not in features:
            continue
        feature = features[key]
        names = feature.get("names")
        if isinstance(names, list) and all(isinstance(name, str) for name in names):
            return names
        shape = feature.get("shape")
        if isinstance(shape, list) and shape:
            return [f"dim_{i}" for i in range(int(shape[0]))]
    raise KeyError(f"Could not find feature names for keys={tuple(keys)} in {repo_root}")


def _read_vector_stats(repo_root: Path, keys: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    mins: List[np.ndarray] = []
    maxs: List[np.ndarray] = []
    with open(repo_root / "meta" / "episodes_stats.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            stats = json.loads(line).get("stats", {})
            value_stats = None
            for key in keys:
                if key in stats:
                    value_stats = stats[key]
                    break
            if value_stats is None:
                continue
            mins.append(np.asarray(value_stats["min"], dtype=np.float32))
            maxs.append(np.asarray(value_stats["max"], dtype=np.float32))
    if not mins or not maxs:
        raise KeyError(f"Could not find vector stats for keys={tuple(keys)} in {repo_root}")
    return np.min(np.stack(mins, axis=0), axis=0), np.max(np.stack(maxs, axis=0), axis=0)


def build_canonical_names(repo_roots: Iterable[Path], keys: Sequence[str]) -> List[str]:
    canonical: List[str] = []
    seen = set()
    for repo_root in repo_roots:
        for name in _read_feature_names(repo_root, keys):
            if name not in seen:
                canonical.append(name)
                seen.add(name)
    return canonical


def discover_lerobot_repo_roots(root: Path, recursive: bool = True) -> List[Path]:
    pattern = "**/meta/info.json" if recursive else "*/meta/info.json"
    return sorted(path.parent.parent for path in root.glob(pattern))


class LeRobotSchemaResolver:
    """Resolve a RoboChallenge/LeRobot repo schema without requiring manual input."""

    def __init__(self, root: str | Path, recursive: bool = True):
        self.root = Path(root)
        self.repo_roots = discover_lerobot_repo_roots(self.root, recursive=recursive)
        if not self.repo_roots:
            raise ValueError(f"No LeRobot repos found under {self.root}")

        self.by_repo_id: Dict[str, Path] = {}
        self.by_task_leaf: Dict[str, List[Path]] = {}
        self.by_dim: Dict[int, List[Path]] = {}
        self.by_camera_signature: Dict[Tuple[str, ...], List[Path]] = {}

        for repo_root in self.repo_roots:
            repo_id = str(repo_root.relative_to(self.root))
            self.by_repo_id[repo_id] = repo_root
            self.by_task_leaf.setdefault(repo_root.name, []).append(repo_root)

            action_names = _read_feature_names(repo_root, ("action", "actions"))
            self.by_dim.setdefault(len(action_names), []).append(repo_root)

            cameras = self._camera_signature_from_info(repo_root)
            if cameras:
                self.by_camera_signature.setdefault(cameras, []).append(repo_root)

        self.canonical_action_names = build_canonical_names(self.repo_roots, ("action", "actions"))
        self.canonical_state_names = build_canonical_names(self.repo_roots, ("state", "observation.state"))

    def resolve_repo_root(
        self,
        *,
        task_name: Optional[str] = None,
        observation: Optional[dict] = None,
        state_dim: Optional[int] = None,
    ) -> Path:
        candidates = self._all_candidates()

        if task_name:
            task_candidates = self._resolve_by_task_name(task_name)
            if task_candidates:
                candidates = self._intersect_or_replace(candidates, task_candidates)

        if observation is not None:
            obs_state_dim = self._state_dim_from_observation(observation)
            if obs_state_dim is not None:
                state_dim = obs_state_dim
            camera_candidates = self._resolve_by_observation_cameras(observation)
            if camera_candidates:
                candidates = self._intersect_or_replace(candidates, camera_candidates)

        if state_dim is not None:
            dim_candidates = self.by_dim.get(int(state_dim), [])
            if dim_candidates:
                candidates = self._intersect_or_replace(candidates, dim_candidates)

        if len(candidates) == 1:
            return candidates[0]

        repo_ids = [str(path.relative_to(self.root)) for path in candidates]
        raise ValueError(
            "Could not uniquely resolve action schema. "
            f"task_name={task_name!r}, state_dim={state_dim!r}, candidates={repo_ids}"
        )

    def adapter_for(
        self,
        *,
        task_name: Optional[str] = None,
        observation: Optional[dict] = None,
        state_dim: Optional[int] = None,
    ) -> "LeRobotActionSchemaAdapter":
        repo_root = self.resolve_repo_root(
            task_name=task_name,
            observation=observation,
            state_dim=state_dim,
        )
        return LeRobotActionSchemaAdapter.from_repo(
            repo_root,
            self.canonical_action_names,
            self.canonical_state_names,
        )

    def _all_candidates(self) -> List[Path]:
        return list(self.repo_roots)

    def _resolve_by_task_name(self, task_name: str) -> List[Path]:
        normalized = str(task_name).strip().strip("/")
        if normalized in self.by_repo_id:
            return [self.by_repo_id[normalized]]
        if normalized in self.by_task_leaf:
            return self.by_task_leaf[normalized]
        matches = [
            repo_root for repo_id, repo_root in self.by_repo_id.items()
            if repo_id.endswith(f"/{normalized}") or normalized in repo_id
        ]
        return matches

    def _resolve_by_observation_cameras(self, observation: dict) -> List[Path]:
        obs = observation.get("observation", observation)
        keys = tuple(sorted(k for k, value in obs.items() if isinstance(value, dict) and "rgb" in value))
        if not keys:
            keys = tuple(sorted(k for k in obs.keys() if "camera" in k or "rgb" in k or "realsense" in k))
        return self.by_camera_signature.get(keys, [])

    @staticmethod
    def _state_dim_from_observation(observation: dict) -> Optional[int]:
        try:
            value = observation["joint_action"]["vector"]
        except Exception:
            return None
        try:
            return int(np.asarray(value).shape[-1])
        except Exception:
            return None

    @staticmethod
    def _intersect_or_replace(current: List[Path], new: List[Path]) -> List[Path]:
        current_set = set(current)
        intersected = [path for path in new if path in current_set]
        return intersected or list(new)

    @staticmethod
    def _camera_signature_from_info(repo_root: Path) -> Tuple[str, ...]:
        try:
            with open(repo_root / "meta" / "info.json", "r", encoding="utf-8") as f:
                info = json.load(f)
            features = info.get("features", {})
            return tuple(sorted(
                key for key, feature in features.items()
                if isinstance(feature, dict) and feature.get("dtype") in {"video", "image"}
            ))
        except Exception:
            return tuple()


@dataclass
class LeRobotActionSchemaAdapter:
    repo_root: Path
    canonical_action_names: List[str]
    canonical_state_names: List[str]
    action_names: List[str]
    state_names: List[str]
    action_min: np.ndarray
    action_max: np.ndarray
    state_min: np.ndarray
    state_max: np.ndarray

    @classmethod
    def from_repo(
        cls,
        repo_root: str | Path,
        canonical_action_names: Sequence[str],
        canonical_state_names: Optional[Sequence[str]] = None,
    ) -> "LeRobotActionSchemaAdapter":
        repo_root = Path(repo_root)
        action_names = _read_feature_names(repo_root, ("action", "actions"))
        state_names = _read_feature_names(repo_root, ("state", "observation.state"))
        action_min, action_max = _read_vector_stats(repo_root, ("action", "actions"))
        state_min, state_max = _read_vector_stats(repo_root, ("state", "observation.state"))
        return cls(
            repo_root=repo_root,
            canonical_action_names=list(canonical_action_names),
            canonical_state_names=list(canonical_state_names or canonical_action_names),
            action_names=action_names,
            state_names=state_names,
            action_min=action_min,
            action_max=action_max,
            state_min=state_min,
            state_max=state_max,
        )

    def normalize_state_to_model(self, state: torch.Tensor | np.ndarray) -> torch.Tensor:
        state_tensor = torch.as_tensor(state, dtype=torch.float32)
        state_range = torch.from_numpy(np.where(self.state_max - self.state_min == 0, 1.0, self.state_max - self.state_min))
        state_min = torch.from_numpy(self.state_min)
        normalized = (state_tensor.cpu() - state_min) / state_range
        return self._raw_to_canonical(normalized, self.state_names, self.canonical_state_names)

    def denormalize_model_actions(self, actions: torch.Tensor | np.ndarray) -> torch.Tensor:
        actions_tensor = torch.as_tensor(actions, dtype=torch.float32)
        raw_norm = self._canonical_to_raw(actions_tensor.cpu(), self.action_names, self.canonical_action_names)
        action_range = torch.from_numpy(self.action_max - self.action_min)
        action_min = torch.from_numpy(self.action_min)
        return raw_norm * action_range + action_min

    @staticmethod
    def _raw_to_canonical(values: torch.Tensor, source_names: Sequence[str], canonical_names: Sequence[str]) -> torch.Tensor:
        if values.shape[-1] != len(source_names):
            raise ValueError(f"Expected raw dim {len(source_names)}, got {values.shape[-1]}")
        target_shape = list(values.shape)
        target_shape[-1] = len(canonical_names)
        mapped = values.new_zeros(target_shape)
        canonical_index = {name: idx for idx, name in enumerate(canonical_names)}
        for src_idx, name in enumerate(source_names):
            mapped[..., canonical_index[name]] = values[..., src_idx]
        return mapped

    @staticmethod
    def _canonical_to_raw(values: torch.Tensor, target_names: Sequence[str], canonical_names: Sequence[str]) -> torch.Tensor:
        if values.shape[-1] != len(canonical_names):
            raise ValueError(f"Expected canonical dim {len(canonical_names)}, got {values.shape[-1]}")
        canonical_index = {name: idx for idx, name in enumerate(canonical_names)}
        return torch.stack([values[..., canonical_index[name]] for name in target_names], dim=-1)
