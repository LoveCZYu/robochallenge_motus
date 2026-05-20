"""
LeRobot Dataset Loader for Motus
--------------------------------
This file provides a thin wrapper around `lerobot.common.datasets.lerobot_dataset.LeRobotDataset`(or `lerobot.datasets.lerobot_dataset.LeRobotDataset`)
to match Motus' unified dataset interface (aligned with `Motus/data/dataset.py::collate_fn`).
"""

import os
import random
import logging
import io
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import time

import numpy as np
import torch
import torch.utils.data as data
import warnings

try:
    from transformers import AutoProcessor  # type: ignore
except Exception:  # pragma: no cover
    AutoProcessor = None

from utils.vlm_utils import preprocess_vlm_messages

from data.utils.image_utils import resize_with_padding, tensor_to_pil
from data.utils.norm import normalize_actions, load_normalization_stats

import lerobot.datasets.lerobot_dataset as lerobot_dataset_module
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.video_utils import decode_video_frames

warnings.filterwarnings("ignore", category=FutureWarning, message=".*multichannel.*")

logger = logging.getLogger(__name__)

_ORIGINAL_LEROBOT_CHECK_TIMESTAMPS_SYNC = lerobot_dataset_module.check_timestamps_sync
_LEROBOT_TIMESTAMP_CHECK_DISABLED = False


def _disable_lerobot_timestamp_check() -> None:
    """Skip LeRobot's eager full-column timestamp validation during dataset startup."""
    global _LEROBOT_TIMESTAMP_CHECK_DISABLED
    if _LEROBOT_TIMESTAMP_CHECK_DISABLED:
        return

    def _noop_check_timestamps_sync(*args, **kwargs):
        return None

    lerobot_dataset_module.check_timestamps_sync = _noop_check_timestamps_sync
    _LEROBOT_TIMESTAMP_CHECK_DISABLED = True
    logger.info("Disabled LeRobot eager timestamp sync check for faster startup.")


def _enable_lerobot_timestamp_check() -> None:
    global _LEROBOT_TIMESTAMP_CHECK_DISABLED
    if not _LEROBOT_TIMESTAMP_CHECK_DISABLED:
        return
    lerobot_dataset_module.check_timestamps_sync = _ORIGINAL_LEROBOT_CHECK_TIMESTAMPS_SYNC
    _LEROBOT_TIMESTAMP_CHECK_DISABLED = False
    logger.info("Enabled LeRobot eager timestamp sync check.")


class _MotusMultiLeRobotDataset(data.Dataset):
    """Multi-LeRobot wrapper that avoids aggregating stats across different robot shapes."""

    def __init__(
        self,
        repo_ids: List[str],
        root: str,
        episodes: Optional[Dict[str, List[int]]] = None,
        image_transforms: Optional[Any] = None,
        delta_timestamps: Optional[dict] = None,
        tolerances_s: Optional[dict] = None,
        download_videos: bool = True,
        video_backend: Optional[str] = None,
        skip_timestamp_check: bool = False,
    ):
        super().__init__()
        self.repo_ids = repo_ids
        self.root = Path(root)
        self.tolerances_s = tolerances_s if tolerances_s else dict.fromkeys(repo_ids, 0.0001)
        self.image_transforms = image_transforms
        self.delta_timestamps = delta_timestamps
        if skip_timestamp_check:
            _disable_lerobot_timestamp_check()
        else:
            _enable_lerobot_timestamp_check()

        start_time = time.time()
        self._datasets = []
        total_repos = len(repo_ids)
        logger.info("Initializing %d LeRobot repos from root=%s", total_repos, self.root)
        for repo_idx, repo_id in enumerate(repo_ids, start=1):
            repo_start = time.time()
            selected_episodes = episodes[repo_id] if episodes else None
            if selected_episodes is not None:
                info_path = self.root / repo_id / "meta" / "info.json"
                try:
                    with open(info_path, "r", encoding="utf-8") as f:
                        total_episodes = int(json.load(f)["total_episodes"])
                    if len(selected_episodes) == total_episodes and selected_episodes == list(range(total_episodes)):
                        selected_episodes = None
                except Exception:
                    pass
            logger.info(
                "Loading LeRobot repo %d/%d: %s (episodes=%s)",
                repo_idx,
                total_repos,
                repo_id,
                len(selected_episodes) if selected_episodes is not None else "all",
            )
            dataset = LeRobotDataset(
                repo_id,
                root=self.root / repo_id,
                episodes=selected_episodes,
                image_transforms=image_transforms,
                delta_timestamps=delta_timestamps,
                tolerance_s=self.tolerances_s[repo_id],
                download_videos=download_videos,
                video_backend=video_backend,
            )
            self._datasets.append(dataset)
            logger.info(
                "Loaded LeRobot repo %d/%d: %s episodes=%d frames=%d elapsed=%.1fs",
                repo_idx,
                total_repos,
                repo_id,
                dataset.num_episodes,
                dataset.num_frames,
                time.time() - repo_start,
            )

        logger.info(
            "Finished initializing %d LeRobot repos: total_episodes=%d total_frames=%d elapsed=%.1fs",
            total_repos,
            self.num_episodes,
            self.num_frames,
            time.time() - start_time,
        )

        feature_start = time.time()
        intersection_features = set(self._datasets[0].features)
        for ds in self._datasets:
            intersection_features.intersection_update(ds.features)
        if len(intersection_features) == 0:
            raise RuntimeError("Multiple LeRobot repos have no common feature keys.")

        self.disabled_features = set()
        for repo_id, ds in zip(self.repo_ids, self._datasets):
            extra_keys = set(ds.features).difference(intersection_features)
            if extra_keys:
                logger.warning(
                    "keys %s of %s were disabled as they are not contained in all other datasets.",
                    extra_keys,
                    repo_id,
                )
            self.disabled_features.update(extra_keys)

        # Motus normalizes per task later and pads/truncates action/state to target dims, so a single
        # aggregate stats dict is neither needed nor valid for mixed embodiments.
        self.stats = {}
        logger.info(
            "Computed multi-repo feature intersection: kept=%d disabled=%d elapsed=%.1fs",
            len(intersection_features),
            len(self.disabled_features),
            time.time() - feature_start,
        )

    @property
    def features(self):
        features = {}
        for dataset in self._datasets:
            features.update({k: v for k, v in dataset.hf_features.items() if k not in self.disabled_features})
        return features

    @property
    def num_frames(self) -> int:
        return sum(d.num_frames for d in self._datasets)

    @property
    def num_episodes(self) -> int:
        return sum(d.num_episodes for d in self._datasets)

    @property
    def fps(self) -> int:
        return self._datasets[0].meta.info["fps"]

    @property
    def video(self) -> bool:
        return self._datasets[0].meta.info.get("video", False)

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")

        start_idx = 0
        dataset_idx = 0
        for dataset in self._datasets:
            if idx >= start_idx + dataset.num_frames:
                start_idx += dataset.num_frames
                dataset_idx += 1
                continue
            break
        else:
            raise AssertionError("Index should map to one of the underlying datasets.")

        item = self._datasets[dataset_idx][idx - start_idx]
        item["dataset_index"] = torch.tensor(dataset_idx)
        for data_key in self.disabled_features:
            item.pop(data_key, None)
        return item


class LeRobotMotusDataset(data.Dataset):
    """
    Motus-compatible dataset wrapper for LeRobotDataset.

    Alignment requirements:
    - Must return: first_frame / video_frames / action_sequence / initial_state / language_embedding / vlm_inputs
    - Uses Motus' `stat.json` for normalization (to stay consistent with AlohaAgilex2Dataset)

    Data structure:
    /home/.cache/huggingface/lerobot/
    ├── repo_id/
    │   ├── meta/
    │   │   ├── info.json
    │   │   ├── episodes.jsonl
    │   │   ├── episodes_stats.jsonl
    |   |   └── tasks.jsonl
    │   ├── data/
    │   |   ├── chunk-000/
    │   |   │   ├── episode_000000.parquet
    │   |   │   ├── episode_000001.parquet
    │   |   │   └── ...
    │   |   ├── chunk-001/
    │   |   │   ├── episode_000000.parquet
    │   |   │   ├── episode_000001.parquet
    │   |   │   └── ...
    │   |   └── ...
    |   ├── t5_embedding/
    |   |   ├── episode_000000.pt
    |   |   ├── episode_000001.pt
    |   |   └── ...
    |   └── videos/
    |   |   ├── chunk-000/
    |   |   │   ├── observation.images.cam_concatenated/
    |   |   │   │   ├── episode_000000.mp4
    |   |   │   │   ├── episode_000001.mp4
    |   |   │   │   └── ...
    |   |   │   ├── observation.images.cam_high/
    |   |   │   │   ├── episode_000000.mp4
    |   |   │   │   ├── episode_000001.mp4
    |   |   │   │   └── ...
    |   |   │   ├── observation.images.cam_left_wrist/
    |   |   │   │   ├── episode_000000.mp4
    |   |   │   │   ├── episode_000001.mp4
    |   |   │   │   └── ...
    |   |   │   ├── observation.images.cam_right_wrist/
    |   |   │   │   ├── episode_000000.mp4
    |   |   │   │   ├── episode_000001.mp4
    |   |   │   │   └── ...
    |   |   ├── chunk-001/
    |   |   │   ├── observation.images.cam_concatenated/
    |   |   │   │   ├── episode_000000.mp4
    |   |   │   │   ├── episode_000001.mp4
    |   |   │   │   └── ...
    |   |   │   ├── observation.images.cam_high/
    |   |   │   │   ├── episode_000000.mp4
    |   |   │   │   ├── episode_000001.mp4
    |   |   │   │   └── ...
    |   |   │   ├── observation.images.cam_left_wrist/
    |   |   │   │   ├── episode_000000.mp4
    |   |   │   │   ├── episode_000001.mp4
    |   |   │   │   └── ...
    |   |   │   ├── observation.images.cam_right_wrist/
    |   |   │   │   ├── episode_000000.mp4
    |   |   │   │   ├── episode_000001.mp4
    |   |   │   │   └── ...
    |   |   │   └── ...
    |   |   └── ...
    """
    
    def __init__(
        self,
        # Compatibility with `create_dataset(config)`: it passes `dataset_dir`.
        # Here we interpret it as a local LeRobot dataset root (contains meta/data/videos).
        # If `root` is also provided, `root` takes precedence.
        dataset_dir: Optional[str] = None,
        # supports repo_id（HF Hub repo id）
        repo_id: Optional[str] = None,
        # Local dataset root (contains meta/data/videos). If None, LeRobot uses its default cache dir.
        root: Optional[str] = None,
        # Optional split (currently only used for selecting a subset of episodes)
        split: Optional[str] = None,
        
        # Sampling parameters
        global_downsample_rate: int = 1,  # Global downsampling (e.g., 30Hz -> 10Hz)
        video_action_freq_ratio: int = 5,  # Video:Action frequency ratio  
        num_video_frames: int = 8,  # Number of video frames to predict
        video_size: Tuple[int, int] = (736, 640),  # (height, width)
        
        # Episode limits
        max_episodes: int = 10000,
        
        # Data augmentation
        image_aug: bool = False,
        
        # VLM processing
        vlm_checkpoint_path: Optional[str] = None,

        # --- Optional: on-the-fly T5 embedding fallback ---
        # If the dataset does not contain `language_embedding` AND meta/episodes.jsonl has no
        # `t5_embedding_path`, we will encode T5 on-the-fly, cache it under dataset_root, and
        # write back `t5_embedding_path` into episodes.jsonl.
        enable_t5_fallback: bool = False,
        t5_wan_path: Optional[str] = None,
        t5_text_len: int = 512,
        t5_folder_name: str = "t5_embedding",
        t5_device: Optional[str] = None,

        # Video backend: "pyav" (memory efficient) or "torchcodec" (faster but more memory)
        video_backend: Optional[str] = None,

        embodiment_type: str = "aloha_agilex_2", # for loading normalization statistics
        normalization: str = "stat_json",
        action_schema: str = "pad",
        target_action_dim: Optional[int] = None,
        target_state_dim: Optional[int] = None,
        recursive_task_discovery: bool = False,
        use_manifest_cache: bool = True,
        refresh_manifest_cache: bool = False,
        manifest_cache_path: Optional[str] = None,
        skip_lerobot_timestamp_check: bool = False,
        camera_keys: Optional[List[str]] = None,
        task_mode: str = "single", # "single" or "multi"
        task_name: str = "null",
        **kwargs
    ):
        super().__init__()

        # ---- Resolve repo_id/root for LeRobotDataset ----
        # Compatibility: if only `dataset_dir` is provided, treat it as `root`,
        # and use the directory name as a repo_id identifier.
        if root is None and dataset_dir is not None and os.path.exists(str(dataset_dir)):
            root = str(dataset_dir)
            if repo_id is None:
                repo_id = Path(root).name

        if repo_id is None:
            raise ValueError("repo_id is required (or provide an existing dataset_dir to infer it).")

        # Notes:
        # - repo_id: HF dataset id or a local identifier (prefer 'org/name'-like strings)
        # - root: local dataset root (contains meta/data/videos). If None, LeRobot uses default cache.
        resolved_root: Optional[str] = root
        resolved_repo_id: str = str(repo_id)

        self.repo_id = resolved_repo_id
        self.root = resolved_root

        self.global_downsample_rate = global_downsample_rate
        self.video_action_freq_ratio = video_action_freq_ratio
        self.num_video_frames = num_video_frames
        self.video_size = video_size
        self.action_chunk_size = self.num_video_frames * self.video_action_freq_ratio

        self.max_episodes = max_episodes
        self.image_aug = image_aug # No extra augmentation on LeRobot side for now
        self.task_mode = task_mode
        self.task_name = task_name
        self.normalization = str(normalization or "none").lower()
        self.action_schema = str(action_schema or "pad").lower()
        self.target_action_dim = int(target_action_dim) if target_action_dim is not None else None
        self.target_state_dim = int(target_state_dim) if target_state_dim is not None else self.target_action_dim
        self.recursive_task_discovery = bool(recursive_task_discovery)
        self.use_manifest_cache = bool(use_manifest_cache)
        self.refresh_manifest_cache = bool(refresh_manifest_cache)
        self.manifest_cache_path = manifest_cache_path
        self.skip_lerobot_timestamp_check = bool(skip_lerobot_timestamp_check)
        self.requested_camera_keys = list(camera_keys) if camera_keys is not None else None
        if self.skip_lerobot_timestamp_check:
            _disable_lerobot_timestamp_check()
        else:
            _enable_lerobot_timestamp_check()
        
        # ---- T5 fallback config (lazy init) ----
        self.enable_t5_fallback = bool(enable_t5_fallback)
        self.t5_wan_path = t5_wan_path or os.environ.get("WAN_PATH") or os.environ.get("WAN_ROOT")
        self.t5_text_len = int(t5_text_len)
        self.t5_folder_name = str(t5_folder_name)
        self.t5_device = t5_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._t5_encoder = None  # lazy-loaded
        
        # VLM processor
        self.vlm_processor = None
        if vlm_checkpoint_path:
            if AutoProcessor is None:
                logger.warning(
                    "transformers is not installed, cannot load VLM processor; will skip VLM processing."
                )
            else:
                try:
                    self.vlm_processor = AutoProcessor.from_pretrained(vlm_checkpoint_path)
                    logger.info(f"Loaded VLM processor from {vlm_checkpoint_path}")
                except Exception as e:
                    logger.warning(f"Failed to load VLM processor: {e}")

        # ---- Select episode subset (optional) ----
        # Read-only metadata to get total_episodes, avoiding parquet reads while conversion is ongoing.
        init_start = time.time()
        logger.info(
            "Starting LeRobotMotusDataset init: task_mode=%s task_name=%s root=%s max_episodes=%s",
            self.task_mode,
            self.task_name,
            self.root,
            self.max_episodes,
        )
        if self.task_mode == "single":
            meta_start = time.time()
            logger.info("Loading single LeRobot metadata: repo_id=%s root=%s", self.repo_id, self.root)
            meta = LeRobotDatasetMetadata(self.repo_id, root=self.root)
            total_eps = int(meta.total_episodes)
            logger.info(
                "Loaded single LeRobot metadata: total_episodes=%d total_frames=%d elapsed=%.1fs",
                total_eps,
                int(meta.total_frames),
                time.time() - meta_start,
            )
            
            all_ep_ids = list(range(total_eps))
            rng = random.Random(0)
            rng.shuffle(all_ep_ids)

            if self.max_episodes is not None and self.max_episodes > 0:
                all_ep_ids = all_ep_ids[: min(self.max_episodes, len(all_ep_ids))]

            self.episode_ids = all_ep_ids
        elif self.task_mode == "multi":
            manifest = None
            if self.use_manifest_cache and not self.refresh_manifest_cache:
                logger.info("Checking LeRobot manifest cache: %s", self._manifest_path())
                manifest = self._load_manifest_cache()
                if manifest is not None:
                    logger.info(
                        "Loaded LeRobot manifest cache with %d repos from %s",
                        len(manifest["repos"]),
                        self._manifest_path(),
                    )

            if self.task_name == None:
                if manifest is not None:
                    self.repo_ids = [repo["repo_id"] for repo in manifest["repos"]]
                else:
                    discover_start = time.time()
                    logger.info(
                        "Discovering LeRobot repos under %s (recursive=%s)",
                        self.root,
                        self.recursive_task_discovery,
                    )
                    self.repo_ids = self._discover_repo_ids(self.root, recursive=self.recursive_task_discovery)
                    logger.info(
                        "Discovered %d LeRobot repos in %.1fs",
                        len(self.repo_ids),
                        time.time() - discover_start,
                    )
            elif isinstance(self.task_name, list):
                self.repo_ids = self.task_name
                for task_name in self.repo_ids:
                    if not self._is_lerobot_repo(Path(self.root) / task_name):
                        raise ValueError(f"Task {task_name} not found in {self.root}")
            elif isinstance(self.task_name, str):
                if not self._is_lerobot_repo(Path(self.root) / self.task_name):
                    raise ValueError(f"Task {self.task_name} not found in {self.root}")
                self.repo_ids = [self.task_name]
            else:
                raise ValueError(f"Invalid task name: {self.task_name}")
            if len(self.repo_ids) == 0:
                raise ValueError(f"No LeRobot repos found under {self.root}")

            repo_manifest = None
            if manifest is not None:
                by_repo = {repo["repo_id"]: repo for repo in manifest["repos"]}
                if all(repo_id in by_repo for repo_id in self.repo_ids):
                    repo_manifest = by_repo
                else:
                    logger.info("LeRobot manifest cache does not cover requested task_name subset; reading metadata.")

            if repo_manifest is not None:
                episode_start = time.time()
                self.episode_ids = {
                    repo_id: list(range(int(repo_manifest[repo_id]["total_episodes"])))
                    for repo_id in self.repo_ids
                }
                logger.info(
                    "Built episode id lists from manifest: repos=%d total_episodes=%d elapsed=%.1fs",
                    len(self.repo_ids),
                    sum(len(ep_ids) for ep_ids in self.episode_ids.values()),
                    time.time() - episode_start,
                )
            else:
                meta_start = time.time()
                logger.info("Loading LeRobot metadata for %d repos", len(self.repo_ids))
                metas = [
                    LeRobotDatasetMetadata(task_name, root=os.path.join(self.root, task_name))
                    for task_name in self.repo_ids
                ]
                self.episode_ids = {
                    task_name: list(range(int(meta.total_episodes)))
                    for task_name, meta in zip(self.repo_ids, metas)
                }
                logger.info(
                    "Loaded LeRobot metadata for %d repos: total_episodes=%d elapsed=%.1fs",
                    len(self.repo_ids),
                    sum(len(ep_ids) for ep_ids in self.episode_ids.values()),
                    time.time() - meta_start,
                )
                if self.use_manifest_cache and self.task_name is None:
                    manifest_start = time.time()
                    manifest = self._write_manifest_cache(self.repo_ids, metas)
                    repo_manifest = {
                        repo["repo_id"]: repo for repo in manifest["repos"]
                    } if manifest is not None else None
                    logger.info(
                        "Manifest cache write step finished: success=%s elapsed=%.1fs",
                        manifest is not None,
                        time.time() - manifest_start,
                    )

        if self.action_schema in {"canonical", "canonical_names"}:
            schema_start = time.time()
            if self.task_mode == "multi":
                if 'repo_manifest' in locals() and repo_manifest is not None:
                    self._task_action_names = [
                        repo_manifest[repo_id].get("action_names")
                        or self._load_lerobot_feature_names(Path(self.root) / repo_id, ("action", "actions"))
                        for repo_id in self.repo_ids
                    ]
                    self._task_state_names = [
                        repo_manifest[repo_id].get("state_names")
                        or self._load_lerobot_feature_names(Path(self.root) / repo_id, ("state", "observation.state"))
                        for repo_id in self.repo_ids
                    ]
                else:
                    self._task_action_names = [
                        self._load_lerobot_feature_names(Path(self.root) / repo_id, ("action", "actions"))
                        for repo_id in self.repo_ids
                    ]
                    self._task_state_names = [
                        self._load_lerobot_feature_names(Path(self.root) / repo_id, ("state", "observation.state"))
                        for repo_id in self.repo_ids
                    ]
            else:
                self._task_action_names = [self._load_lerobot_feature_names(Path(self.root), ("action", "actions"))]
                self._task_state_names = [self._load_lerobot_feature_names(Path(self.root), ("state", "observation.state"))]

            self.canonical_action_names = self._build_canonical_names(self._task_action_names)
            self.canonical_state_names = self._build_canonical_names(self._task_state_names)
            if self.target_action_dim is None:
                self.target_action_dim = len(self.canonical_action_names)
            if self.target_state_dim is None:
                self.target_state_dim = len(self.canonical_state_names)
            if self.target_action_dim != len(self.canonical_action_names):
                raise ValueError(
                    f"Configured action_dim={self.target_action_dim} does not match canonical action schema "
                    f"size={len(self.canonical_action_names)}"
                )
            if self.target_state_dim != len(self.canonical_state_names):
                raise ValueError(
                    f"Configured state_dim={self.target_state_dim} does not match canonical state schema "
                    f"size={len(self.canonical_state_names)}"
                )
            logger.info(
                "Using canonical action/state schema: action_dim=%d state_dim=%d elapsed=%.1fs",
                len(self.canonical_action_names),
                len(self.canonical_state_names),
                time.time() - schema_start,
            )
            logger.info("Canonical action names: %s", self.canonical_action_names)
        else:
            self._task_action_names = None
            self._task_state_names = None
            self.canonical_action_names = None
            self.canonical_state_names = None

        # Video backend: use pyav by default (more memory efficient than torchcodec)
        # torchcodec may cause std::bad_alloc errors due to higher memory usage
        resolved_video_backend = video_backend if video_backend is not None else "pyav"
        logger.info(f"Using video backend: {resolved_video_backend} (pyav is more memory efficient)")
        if self.task_mode == "single":
            dataset_start = time.time()
            logger.info("Initializing single LeRobotDataset: repo_id=%s episodes=%d", self.repo_id, len(self.episode_ids))
            self.lerobot_dataset = LeRobotDataset(
                repo_id=self.repo_id, 
                root=self.root, 
                episodes=self.episode_ids,
                video_backend=resolved_video_backend
            )
            logger.info(
                "Single LeRobotDataset ready: episodes=%d frames=%d elapsed=%.1fs",
                self.lerobot_dataset.num_episodes,
                self.lerobot_dataset.num_frames,
                time.time() - dataset_start,
            )
        elif self.task_mode == "multi":
            dataset_start = time.time()
            logger.info(
                "Initializing multi LeRobotDataset wrapper: repos=%d total_selected_episodes=%d",
                len(self.repo_ids),
                sum(len(ep_ids) for ep_ids in self.episode_ids.values()),
            )
            self.lerobot_dataset = _MotusMultiLeRobotDataset(
                repo_ids=self.repo_ids, 
                root=self.root,
                episodes=self.episode_ids,
                video_backend=resolved_video_backend,
                skip_timestamp_check=self.skip_lerobot_timestamp_check,
            )
            logger.info("Multi LeRobotDataset wrapper ready in %.1fs", time.time() - dataset_start)

            index_start = time.time()
            logger.info("Building multi-task episode/frame lookup tables")
            self.episode_id_to_task_idx = []
            self.episode_num_accumulated = []
            self.frame_num_accumulated = []
            tmp_episode_cnt = 0
            tmp_frame_cnt = 0
            for idx, task_name in enumerate(self.repo_ids):
                self.episode_id_to_task_idx.extend([idx] * len(self.episode_ids[task_name]))
                tmp_episode_cnt += len(self.episode_ids[task_name])
                self.episode_num_accumulated.append(tmp_episode_cnt)
                
                tmp_frame_cnt += int(self.lerobot_dataset._datasets[idx].num_frames)
                self.frame_num_accumulated.append(tmp_frame_cnt)
            logger.info(
                "Built multi-task lookup tables: total_episodes=%d total_frames=%d elapsed=%.1fs",
                tmp_episode_cnt,
                tmp_frame_cnt,
                time.time() - index_start,
            )

        # Episode-level embedding cache (for external t5 embedding files referenced from meta/episodes.jsonl)
        # key: (task_idx, episode_index) ; value: torch.Tensor
        self._episode_embedding_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        
        # Pre-compute image feature detection.
        camera_start = time.time()
        logger.info("Selecting camera keys for %s dataset", self.task_mode)
        if self.task_mode == "single":
            feature_sets = [self.lerobot_dataset.features]
        else:
            feature_sets = [ds.features for ds in self.lerobot_dataset._datasets]
        self._task_camera_info = [self._select_camera_keys(features) for features in feature_sets]
        self.concat_key, self.camera_keys = self._task_camera_info[0]
        self.has_concat = self.concat_key is not None
        self.has_three_cam = (not self.has_concat) and len(self.camera_keys) >= 3
        
        # Fallback single-view candidates
        self.single_view_candidates = ["observation.images.main", "observation.image", "image"]
        if not self.has_concat and len(self.camera_keys) == 0:
            features = feature_sets[0]
            found_any = any(k in features for k in self.single_view_candidates)
            if not found_any:
                # Last resort: any visual feature (video/image)
                # For MultiLeRobotDataset, features.items() returns datasets.Image/VideoFrame objects (Sequence), not dicts
                # For LeRobotDataset, features is a dict from meta.features
                from lerobot.datasets.video_utils import VideoFrame
                import datasets
                
                any_visual = []
                for k, ft in features.items():
                    # Check if it's a visual feature
                    if isinstance(ft, (datasets.Image, VideoFrame)):
                        # datasets.Image or VideoFrame (for MultiLeRobotDataset)
                        any_visual.append(k)
                    elif isinstance(ft, dict) and ft.get("dtype") in ["video", "image"]:
                        # dict from meta.features (for LeRobotDataset)
                        any_visual.append(k)
                
                if not any_visual:
                    raise ValueError("No image features found in dataset")
                # Use the first visual key deterministically
                self.single_view_candidates = [sorted(any_visual)[0]]
            self.camera_keys = [self.single_view_candidates[0]]
        logger.info(
            "Selected camera keys: first_task_concat=%s first_task_cameras=%s elapsed=%.1fs",
            self.concat_key,
            self.camera_keys,
            time.time() - camera_start,
        )
        
        # Load normalization statistics.
        norm_start = time.time()
        logger.info("Loading normalization stats: mode=%s embodiment=%s", self.normalization, embodiment_type)
        current_dir = Path(__file__).parent.parent  # Go up to data directory
        stat_path = current_dir / "utils" / "stat.json"
        self.action_min, self.action_max = self._load_stats(stat_path, embodiment_type)
        if self.task_mode == "multi":
            if 'repo_manifest' in locals() and repo_manifest is not None:
                self._task_action_stats = [
                    self._vector_stats_from_manifest(repo_manifest.get(repo_id), "action")
                    for repo_id in self.repo_ids
                ]
                self._task_state_stats = [
                    self._vector_stats_from_manifest(repo_manifest.get(repo_id), "state")
                    for repo_id in self.repo_ids
                ]
                self._task_state_stats = [
                    stats if stats[0] is not None else self._load_lerobot_vector_stats(Path(self.root) / repo_id, ("state", "observation.state"))
                    for stats, repo_id in zip(self._task_state_stats, self.repo_ids)
                ]
            else:
                self._task_action_stats = [
                    self._load_lerobot_vector_stats(Path(self.root) / repo_id, ("action", "actions")) for repo_id in self.repo_ids
                ]
                self._task_state_stats = [
                    self._load_lerobot_vector_stats(Path(self.root) / repo_id, ("state", "observation.state")) for repo_id in self.repo_ids
                ]
        else:
            self._task_action_stats = [self._load_lerobot_vector_stats(Path(self.root), ("action", "actions"))]
            self._task_state_stats = [self._load_lerobot_vector_stats(Path(self.root), ("state", "observation.state"))]
        logger.info("Loaded normalization stats in %.1fs", time.time() - norm_start)

        logger.info(f"LeRobot dataset initialized: repo_id={self.repo_id}, root={self.root}")
        logger.info(f"Embodiment type: {embodiment_type} (normalization={self.normalization})")
        logger.info(f"Image source: {self.concat_key if self.has_concat else self.camera_keys}")
        logger.info(f"Target dims: action={self.target_action_dim}, state={self.target_state_dim}")
        if self.task_mode == "single":
            logger.info(f"Selected episodes: {len(self.episode_ids)}/{total_eps}")
        elif self.task_mode == "multi":
            total_selected = sum(len(ep_ids) for ep_ids in self.episode_ids.values())
            logger.info(f"Selected episodes: {total_selected} (across {len(self.repo_ids)} repos)")
        logger.info(f"Video size: {self.video_size}, Frames: {self.num_video_frames}")
        logger.info("Finished LeRobotMotusDataset init in %.1fs", time.time() - init_start)

    @staticmethod
    def _is_lerobot_repo(path: Path) -> bool:
        return (path / "meta" / "info.json").exists() and (path / "meta" / "episodes.jsonl").exists()

    def _discover_repo_ids(self, root: str, recursive: bool = False) -> List[str]:
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"LeRobot root not found: {root}")

        if recursive:
            repo_roots = sorted(
                p.parent.parent for p in root_path.rglob("meta/info.json")
                if self._is_lerobot_repo(p.parent.parent)
            )
        else:
            repo_roots = sorted(
                p for p in root_path.iterdir()
                if p.is_dir() and self._is_lerobot_repo(p)
            )

        return [str(p.relative_to(root_path)) for p in repo_roots]

    def _manifest_path(self) -> Optional[Path]:
        path = self.manifest_cache_path or os.environ.get("MOTUS_LEROBOT_MANIFEST_CACHE")
        if path:
            return Path(path)
        if self.root is None:
            return None
        root_str = str(Path(self.root))
        digest = hashlib.sha1(root_str.encode("utf-8")).hexdigest()[:12]
        cache_root = (
            os.environ.get("MOTUS_CACHE_DIR")
            or os.environ.get("HF_DATASETS_CACHE")
            or "/mnt/workspace/.cache/motus"
        )
        return Path(cache_root) / f"lerobot_manifest_{digest}.json"

    @staticmethod
    def _file_mtime(path: Path) -> Optional[float]:
        try:
            return path.stat().st_mtime
        except OSError:
            return None

    def _load_manifest_cache(self) -> Optional[Dict[str, Any]]:
        path = self._manifest_path()
        if path is None:
            logger.info("LeRobot manifest cache disabled: no cache path configured")
            return None
        if self.task_mode != "multi":
            logger.info("LeRobot manifest cache skipped: task_mode=%s", self.task_mode)
            return None
        if not path.exists():
            logger.info("LeRobot manifest cache miss: file does not exist: %s", path)
            return None

        try:
            with open(path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read LeRobot manifest cache {path}: {e}")
            return None

        if manifest.get("version") != 2:
            logger.info("LeRobot manifest cache miss: unsupported version=%s", manifest.get("version"))
            return None
        if manifest.get("root") != str(Path(self.root)):
            logger.info(
                "LeRobot manifest cache miss: root changed cached=%s current=%s",
                manifest.get("root"),
                str(Path(self.root)),
            )
            return None
        if bool(manifest.get("recursive_task_discovery")) != bool(self.recursive_task_discovery):
            logger.info(
                "LeRobot manifest cache miss: recursive flag changed cached=%s current=%s",
                manifest.get("recursive_task_discovery"),
                self.recursive_task_discovery,
            )
            return None

        repos = manifest.get("repos")
        if not isinstance(repos, list) or len(repos) == 0:
            logger.info("LeRobot manifest cache miss: no repos in cache")
            return None

        for repo in repos:
            repo_id = repo.get("repo_id")
            if not repo_id:
                logger.info("LeRobot manifest cache miss: repo entry without repo_id")
                return None
            repo_root = Path(self.root) / repo_id
            info_path = repo_root / "meta" / "info.json"
            stats_path = repo_root / "meta" / "episodes_stats.jsonl"
            if self._file_mtime(info_path) != repo.get("info_mtime"):
                logger.info("LeRobot manifest cache miss: info.json changed for %s", repo_id)
                return None
            if self._file_mtime(stats_path) != repo.get("episodes_stats_mtime"):
                logger.info("LeRobot manifest cache miss: episodes_stats.jsonl changed for %s", repo_id)
                return None

        logger.info("LeRobot manifest cache hit: %s", path)
        return manifest

    def _write_manifest_cache(
        self,
        repo_ids: List[str],
        metas: Optional[List[LeRobotDatasetMetadata]] = None,
    ) -> Optional[Dict[str, Any]]:
        path = self._manifest_path()
        if path is None or self.task_mode != "multi":
            return None

        meta_by_repo = dict(zip(repo_ids, metas)) if metas is not None else {}
        repos = []
        for repo_id in repo_ids:
            repo_root = Path(self.root) / repo_id
            info_path = repo_root / "meta" / "info.json"
            stats_path = repo_root / "meta" / "episodes_stats.jsonl"

            total_episodes = None
            total_frames = None
            if repo_id in meta_by_repo:
                total_episodes = int(meta_by_repo[repo_id].total_episodes)
                total_frames = int(meta_by_repo[repo_id].total_frames)
            else:
                try:
                    with open(info_path, "r", encoding="utf-8") as f:
                        info = json.load(f)
                    total_episodes = int(info["total_episodes"])
                    total_frames = int(info.get("total_frames", 0))
                except Exception as e:
                    logger.warning(f"Failed to read LeRobot info for manifest {info_path}: {e}")
                    return None

            action_min, action_max = self._read_lerobot_vector_stats_file(stats_path, ("action", "actions"))
            state_min, state_max = self._read_lerobot_vector_stats_file(stats_path, ("state", "observation.state"))
            action_names = self._read_lerobot_feature_names_file(info_path, ("action", "actions"))
            state_names = self._read_lerobot_feature_names_file(info_path, ("state", "observation.state"))
            repos.append({
                "repo_id": repo_id,
                "total_episodes": total_episodes,
                "total_frames": total_frames,
                "info_mtime": self._file_mtime(info_path),
                "episodes_stats_mtime": self._file_mtime(stats_path),
                "action_min": action_min.tolist() if action_min is not None else None,
                "action_max": action_max.tolist() if action_max is not None else None,
                "state_min": state_min.tolist() if state_min is not None else None,
                "state_max": state_max.tolist() if state_max is not None else None,
                "action_names": action_names,
                "state_names": state_names,
            })

        manifest = {
            "version": 2,
            "created_at": time.time(),
            "root": str(Path(self.root)),
            "recursive_task_discovery": bool(self.recursive_task_discovery),
            "repos": repos,
        }

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f)
            os.replace(tmp_path, path)
            logger.info("Wrote LeRobot manifest cache with %d repos to %s", len(repos), path)
        except Exception as e:
            logger.warning(f"Failed to write LeRobot manifest cache {path}: {e}")
            return None

        return manifest

    @staticmethod
    def _vector_stats_from_manifest(repo: Optional[Dict[str, Any]], prefix: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if not repo:
            return None, None
        value_min = repo.get(f"{prefix}_min")
        value_max = repo.get(f"{prefix}_max")
        if value_min is None or value_max is None:
            return None, None
        return np.asarray(value_min, dtype=np.float32), np.asarray(value_max, dtype=np.float32)

    @staticmethod
    def _read_lerobot_vector_stats_file(path: Path, keys: Tuple[str, ...]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        mins: List[np.ndarray] = []
        maxs: List[np.ndarray] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    all_stats = json.loads(line).get("stats", {})
                    stats = {}
                    for key in keys:
                        if key in all_stats:
                            stats = all_stats[key]
                            break
                    if "min" in stats and "max" in stats:
                        mins.append(np.asarray(stats["min"], dtype=np.float32))
                        maxs.append(np.asarray(stats["max"], dtype=np.float32))
        except Exception as e:
            logger.warning(f"Failed to read LeRobot stats {keys} from {path}: {e}")
            return None, None

        if not mins or not maxs:
            return None, None
        return np.min(np.stack(mins, axis=0), axis=0), np.max(np.stack(maxs, axis=0), axis=0)

    @staticmethod
    def _read_lerobot_feature_names_file(path: Path, keys: Tuple[str, ...]) -> Optional[List[str]]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                info = json.load(f)
            features = info.get("features", {})
            feature = None
            for key in keys:
                if key in features:
                    feature = features[key]
                    break
            if feature is None:
                return None
            names = feature.get("names")
            if isinstance(names, list) and all(isinstance(name, str) for name in names):
                return names
            shape = feature.get("shape")
            if isinstance(shape, list) and len(shape) > 0:
                return [f"dim_{i}" for i in range(int(shape[0]))]
        except Exception as e:
            logger.warning(f"Failed to read LeRobot feature names {keys} from {path}: {e}")
        return None

    @staticmethod
    def _feature_is_visual(feature: Any) -> bool:
        try:
            from lerobot.datasets.video_utils import VideoFrame
            import datasets
            if isinstance(feature, (datasets.Image, VideoFrame)):
                return True
        except Exception:
            pass
        return isinstance(feature, dict) and feature.get("dtype") in ["video", "image"]

    def _select_camera_keys(self, features: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
        if self.requested_camera_keys:
            missing = [k for k in self.requested_camera_keys if k not in features]
            if missing:
                raise ValueError(f"Requested camera keys not found in LeRobot features: {missing}")
            return None, self.requested_camera_keys

        concat_candidates = [
            "observation.images.cam_concatenated",
            "cam_concatenated",
        ]
        for key in concat_candidates:
            if key in features:
                return key, [key]

        camera_groups = [
            [
                "observation.images.cam_high",
                "observation.images.cam_left_wrist",
                "observation.images.cam_right_wrist",
            ],
            ["cam_high_rgb", "cam_wrist_left_rgb", "cam_wrist_right_rgb"],
            ["global_realsense_rgb", "arm_realsense_rgb", "right_realsense_rgb"],
            ["main_realsense_rgb", "handeye_realsense_rgb", "side_realsense_rgb"],
            ["global_realsense_rgb", "handeye_realsense_rgb"],
        ]
        for group in camera_groups:
            if all(k in features for k in group):
                return None, group

        visual = sorted(k for k, ft in features.items() if self._feature_is_visual(ft))
        return None, visual[:1]

    def _load_stats(self, stat_path: Path, embodiment_type: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.normalization not in {"stat_json", "legacy"}:
            return None, None
        try:
            return load_normalization_stats(str(stat_path), embodiment_type)
        except Exception as e:
            logger.warning(f"Could not load stat.json normalization for {embodiment_type}: {e}")
            return None, None

    def _load_lerobot_vector_stats(self, repo_root: Path, keys: Tuple[str, ...]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.normalization not in {"auto", "lerobot", "episode_stats"}:
            return None, None

        path = repo_root / "meta" / "episodes_stats.jsonl"
        if not path.exists():
            logger.warning(f"episodes_stats.jsonl not found for normalization: {path}")
            return None, None

        return self._read_lerobot_vector_stats_file(path, keys)

    def _load_lerobot_feature_names(self, repo_root: Path, keys: Tuple[str, ...]) -> List[str]:
        names = self._read_lerobot_feature_names_file(repo_root / "meta" / "info.json", keys)
        if names is None:
            raise ValueError(f"Could not load feature names {keys} from {repo_root}")
        return names

    @staticmethod
    def _build_canonical_names(task_names: List[List[str]]) -> List[str]:
        canonical: List[str] = []
        seen = set()
        for names in task_names:
            for name in names:
                if name not in seen:
                    canonical.append(name)
                    seen.add(name)
        return canonical

    def _normalize_vector(self, values: torch.Tensor, task_idx: int = 0, stat_kind: str = "action") -> torch.Tensor:
        if self.normalization in {"auto", "lerobot", "episode_stats"}:
            if stat_kind == "state":
                action_min, action_max = self._task_state_stats[task_idx]
                if action_min is None or action_max is None:
                    action_min, action_max = self._task_action_stats[task_idx]
            else:
                action_min, action_max = self._task_action_stats[task_idx]
        elif self.normalization in {"stat_json", "legacy"}:
            action_min, action_max = self.action_min, self.action_max
        else:
            return values.float()

        if action_min is None or action_max is None:
            return values.float()
        if values.shape[-1] != int(action_min.shape[0]):
            logger.warning(
                f"Skipping {stat_kind} normalization due to dim mismatch: values={values.shape[-1]}, stats={action_min.shape[0]}"
            )
            return values.float()
        return normalize_actions(values.cpu().float(), action_min, action_max)

    @staticmethod
    def _fit_last_dim(values: torch.Tensor, target_dim: Optional[int], pad_value: float = 0.0) -> torch.Tensor:
        if target_dim is None:
            return values
        current = values.shape[-1]
        if current == target_dim:
            return values
        if current > target_dim:
            return values[..., :target_dim]
        pad_shape = list(values.shape)
        pad_shape[-1] = target_dim - current
        pad = values.new_full(pad_shape, pad_value)
        return torch.cat([values, pad], dim=-1)

    @staticmethod
    def _last_dim_mask(values: torch.Tensor, target_dim: Optional[int]) -> torch.Tensor:
        if target_dim is None:
            return torch.ones_like(values, dtype=torch.bool)
        current = values.shape[-1]
        valid_dim = min(current, target_dim)
        mask_shape = list(values.shape)
        mask_shape[-1] = target_dim
        mask = torch.zeros(mask_shape, dtype=torch.bool, device=values.device)
        if valid_dim > 0:
            mask[..., :valid_dim] = True
        return mask

    @staticmethod
    def _remap_to_canonical(
        values: torch.Tensor,
        source_names: List[str],
        canonical_names: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if values.shape[-1] != len(source_names):
            raise ValueError(
                f"Cannot remap values with dim={values.shape[-1]} using {len(source_names)} source names"
            )
        target_shape = list(values.shape)
        target_shape[-1] = len(canonical_names)
        mapped = values.new_zeros(target_shape)
        mask = torch.zeros(target_shape, dtype=torch.bool, device=values.device)
        canonical_index = {name: idx for idx, name in enumerate(canonical_names)}
        for src_idx, name in enumerate(source_names):
            dst_idx = canonical_index.get(name)
            if dst_idx is None:
                continue
            mapped[..., dst_idx] = values[..., src_idx]
            mask[..., dst_idx] = True
        return mapped, mask

    def _episode_instruction(self, item_data: Dict[str, Any], episode_index: int, task_idx: int = 0) -> str:
        for key in ["language_instruction", "task"]:
            value = item_data.get(key, None)
            if isinstance(value, str) and value.strip():
                return value

        if self.task_mode == "single":
            ep_meta = self.lerobot_dataset.meta.episodes.get(episode_index, None)
        else:
            ep_meta = self.lerobot_dataset._datasets[task_idx].meta.episodes.get(episode_index, None)

        if isinstance(ep_meta, dict):
            tasks = ep_meta.get("tasks", None)
            if isinstance(tasks, list) and len(tasks) > 0:
                return str(tasks[0])
            task = ep_meta.get("task", None)
            if task is not None:
                return str(task)
        return ""

    def _episodes_jsonl_path(self) -> Path:
        if self.lerobot_dataset is None:
            raise RuntimeError("LeRobotDataset not initialized")
        return Path(self.lerobot_dataset.root) / "meta" / "episodes.jsonl"

    def _t5_cache_file_path(self, episode_index: int) -> Path:
        """Absolute path: {dataset_root}/{t5_folder_name}/episode_XXXXXX.pt"""
        return Path(self.lerobot_dataset.root) / self.t5_folder_name / f"episode_{episode_index:06d}.pt"

    def _t5_lock_file_path(self, episode_index: int) -> Path:
        return Path(self.lerobot_dataset.root) / self.t5_folder_name / f"episode_{episode_index:06d}.pt.lock"

    @staticmethod
    def _coerce_t5_embedding(emb: Any, source: str) -> torch.Tensor:
        if not isinstance(emb, torch.Tensor):
            emb = torch.tensor(emb)
        if emb.ndim == 2:
            emb = emb.unsqueeze(0)
        if emb.ndim != 3:
            raise ValueError(f"Expected T5 embedding from {source} to have 2 or 3 dims, got shape={tuple(emb.shape)}")
        return emb

    @staticmethod
    def _load_torch_file(path: Path) -> Any:
        # Reading through BytesIO is more reliable on OSS/FUSE mounts than
        # letting PyTorch's zip reader seek on the mounted file directly.
        with open(path, "rb") as f:
            return torch.load(io.BytesIO(f.read()), map_location="cpu")

    @staticmethod
    def _save_torch_file_atomic(obj: Any, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        torch.save(obj, buffer)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(buffer.getvalue())
        tmp.replace(path)

    def _load_t5_embedding_file(self, path: Path, rel_path: str, episode_index: int, task_idx: int) -> torch.Tensor:
        try:
            return self._coerce_t5_embedding(self._load_torch_file(path), str(path))
        except Exception as exc:
            if self.task_mode == "multi" and hasattr(self, "repo_ids"):
                task_name = self.repo_ids[task_idx]
            else:
                task_name = self.repo_id
            raise RuntimeError(
                "Failed to load T5 embedding "
                f"(task={task_name}, task_idx={task_idx}, episode_index={episode_index}, "
                f"rel_path={rel_path!r}, abs_path={path}). The cache file is missing or corrupt; "
                "regenerate it with data/lerobot/add_t5_cache_to_lerobot_tree.py --overwrite "
                "for this repo before restarting training."
            ) from exc

    def _atomic_update_episodes_jsonl(self, episode_index: int, updates: Dict[str, Any]) -> None:
        """
        Update a given episode entry in meta/episodes.jsonl (jsonlines) in-place.
        We write a temp file and then replace to reduce the chance of corrupting the file.
        """
        path = self._episodes_jsonl_path()
        tmp = path.with_suffix(path.suffix + ".tmp")

        found = False
        tmp.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "r", encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if int(obj.get("episode_index", -1)) == int(episode_index):
                    obj.update(updates)
                    found = True
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

        if not found:
            # If episodes.jsonl doesn't contain that episode yet (can happen during conversion),
            # don't write back to avoid corrupting the file. In this case we still rely on the
            # cached pt file existence as the cache hit signal.
            try:
                tmp.unlink(missing_ok=True)  # type: ignore[arg-type]
            except Exception:
                pass
            return

        tmp.replace(path)

    def _ensure_t5_encoder(self):
        if self._t5_encoder is not None:
            return self._t5_encoder

        # Check if we're in a DataLoader worker process (multiprocessing context)
        # In worker processes, initializing T5 encoder can cause memory issues
        # Instead, we should pre-generate T5 embeddings using add_t5_cache_to_lerobot_dataset.py
        import multiprocessing
        current_process = multiprocessing.current_process()
        if current_process.name != "MainProcess":
            raise RuntimeError(
                f"T5 encoder initialization in DataLoader worker process ({current_process.name}) is disabled "
                "to avoid memory issues. Please pre-generate T5 embeddings using:\n"
                "  python -m Motus.data.lerobot.add_t5_cache_to_lerobot_dataset \\\n"
                f"    --dataset_root {self.lerobot_dataset.root} \\\n"
                f"    --t5_wan_path {self.t5_wan_path} \\\n"
                f"    --t5_text_len {self.t5_text_len}"
            )

        # Lazy import WAN T5 encoder to avoid heavy dependencies on all runs
        try:
            # Prefer project-local implementation
            from bak.wan.modules.t5 import T5EncoderModel  # type: ignore
        except Exception:
            # Fallback: add bak path similarly to inference scripts
            import sys
            bak_root = str((Path(__file__).resolve().parents[2] / "bak").resolve())
            if bak_root not in sys.path:
                sys.path.insert(0, bak_root)
            from wan.modules.t5 import T5EncoderModel  # type: ignore

        if not self.t5_wan_path:
            raise ValueError(
                "enable_t5_fallback=True but t5_wan_path is not provided and WAN_PATH/WAN_ROOT is not set."
            )

        ckpt = os.path.join(self.t5_wan_path, "Wan2.2-TI2V-5B", "models_t5_umt5-xxl-enc-bf16.pth")
        tok = os.path.join(self.t5_wan_path, "Wan2.2-TI2V-5B", "google/umt5-xxl")
        dtype = torch.bfloat16 if self.t5_device.startswith("cuda") else torch.float32

        logger.info(f"Initializing WAN T5EncoderModel (device={self.t5_device}, text_len={self.t5_text_len})")
        self._t5_encoder = T5EncoderModel(
            text_len=self.t5_text_len,
            dtype=dtype,
            device=self.t5_device,
            checkpoint_path=ckpt,
            tokenizer_path=tok,
        )
        return self._t5_encoder

    def _encode_and_cache_t5_embedding(self, episode_index: int, instruction: str) -> torch.Tensor:
        """
        Encode on-the-fly and cache to disk, returning a tensor (expected shape [S,D] or [V,S,D]).
        - If cache exists, load from disk
        - Use a lock file to avoid duplicate encoding in multi-worker scenarios
        """
        out_pt = self._t5_cache_file_path(episode_index)
        out_pt.parent.mkdir(parents=True, exist_ok=True)

        # Fast path: cache exists
        if out_pt.exists():
            return self._load_t5_embedding_file(out_pt, str(out_pt), episode_index, 0)

        # Simple file lock (avoid duplicate work across workers)
        lock_path = self._t5_lock_file_path(episode_index)
        start = time.time()
        while True:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                break
            except FileExistsError:
                # Someone else is generating it; wait. If file appears, use it.
                if out_pt.exists():
                    return self._load_t5_embedding_file(out_pt, str(out_pt), episode_index, 0)
                if time.time() - start > 600:
                    raise TimeoutError(f"Timeout waiting for T5 embedding lock: {lock_path}")
                time.sleep(0.2)

        try:
            # Double-check after acquiring lock
            if out_pt.exists():
                return self._load_t5_embedding_file(out_pt, str(out_pt), episode_index, 0)

            encoder = self._ensure_t5_encoder()
            with torch.no_grad():
                t5_out = encoder([instruction], self.t5_device)

            # Normalize output format:
            # - list[tensor] -> take first
            # - tensor [1,S,D] -> squeeze batch dim
            if isinstance(t5_out, list):
                emb = t5_out[0]
            elif isinstance(t5_out, torch.Tensor):
                emb = t5_out
            else:
                raise ValueError(f"Unexpected T5 encoder output type: {type(t5_out)}")

            if isinstance(emb, torch.Tensor) and emb.ndim == 3 and emb.shape[0] == 1:
                emb = emb.squeeze(0)

            # Save CPU tensor
            self._save_torch_file_atomic(emb.detach().cpu(), out_pt)

            # Write back meta/episodes.jsonl (relative path)
            rel = f"{self.t5_folder_name}/episode_{episode_index:06d}.pt"
            try:
                self._atomic_update_episodes_jsonl(episode_index, {"t5_embedding_path": rel})
                # Sync in-memory meta for this process
                if episode_index in self.lerobot_dataset.meta.episodes:
                    self.lerobot_dataset.meta.episodes[episode_index]["t5_embedding_path"] = rel
            except Exception as e:
                logger.warning(f"Failed to update episodes.jsonl for episode {episode_index}: {e}")

            return emb
        finally:
            try:
                lock_path.unlink()
            except Exception:
                pass
    
    def __len__(self):
        """Return number of episodes."""
        return self.lerobot_dataset.num_episodes * 1000
    
    def __getitem__(self, idx):
        """
        Get a training sample.
        
        Args:
            idx: Sample index (not used, random sampling)
            
        Returns:
            Dictionary containing training data
        """
        if not self.lerobot_dataset:
            return None

        episode_idx = random.randint(0, self.lerobot_dataset.num_episodes - 1)
        if self.task_mode == "multi":
            task_idx = self.episode_id_to_task_idx[episode_idx]
            if task_idx > 0:
                episode_idx = episode_idx - self.episode_num_accumulated[task_idx - 1]
            from_idx_t = self.lerobot_dataset._datasets[task_idx].episode_data_index["from"][episode_idx]
            to_idx_t = self.lerobot_dataset._datasets[task_idx].episode_data_index["to"][episode_idx]
        else:
            task_idx = 0
            from_idx_t = self.lerobot_dataset.episode_data_index["from"][episode_idx]
            to_idx_t = self.lerobot_dataset.episode_data_index["to"][episode_idx]
        
        from_idx = int(from_idx_t.item()) if hasattr(from_idx_t, "item") else int(from_idx_t)
        to_idx = int(to_idx_t.item()) if hasattr(to_idx_t, "item") else int(to_idx_t)
        total_frames = int(to_idx - from_idx)

        condition_frame_idx, video_indices, action_indices = self._calculate_sampling_indices(total_frames)

        if self.task_mode == "multi" and task_idx > 0:
            from_idx += self.frame_num_accumulated[task_idx - 1]

        global_cond_idx = int(from_idx + condition_frame_idx) 
        global_video_indices = [int(from_idx + i) for i in video_indices]
        global_action_indices = [int(from_idx + i) for i in action_indices]
        concat_key, camera_keys = self._task_camera_info[task_idx]

        def _to_chw_float(item_data: dict, key: str) -> torch.Tensor:
            """Load a frame from item_data and normalize it to float tensor [C,H,W]."""
            img = item_data[key].float()
            # LeRobot video/image tensors are typically [C,H,W] already, but keep robust
            if img.ndim == 3 and img.shape[0] != 3 and img.shape[-1] == 3:
                img = img.permute(2, 0, 1)
            return img

        def load_concatenated_view(item_data: dict) -> torch.Tensor:
            """
            Build the model input image:
            - If cam_concatenated exists, use it.
            - Else stitch all configured cameras into a deterministic composite view.
            """
            if concat_key is not None:
                img = _to_chw_float(item_data, concat_key)
                return self._resize_frame_chw(img, self.video_size)

            if len(camera_keys) >= 2:
                cams = [_to_chw_float(item_data, k) for k in camera_keys if k in item_data]
                if len(cams) >= 3:
                    top = cams[0]
                    c = top.shape[0]
                    top_h = int(top.shape[1])
                    target_w = int(top.shape[2])
                    bottom_h = max(int(cam.shape[1]) for cam in cams[1:])
                    widths = [target_w // (len(cams) - 1)] * (len(cams) - 1)
                    widths[-1] = target_w - sum(widths[:-1])
                    top_r = self._resize_frame_chw(top, (top_h, target_w))
                    bottom = [
                        self._resize_frame_chw(cam, (bottom_h, width))
                        for cam, width in zip(cams[1:], widths)
                    ]
                    out = torch.zeros((c, top_h + bottom_h, target_w), dtype=top_r.dtype)
                    out[:, :top_h, :] = top_r
                    offset = 0
                    for cam, width in zip(bottom, widths):
                        out[:, top_h:, offset:offset + width] = cam
                        offset += width
                else:
                    c0, c1 = cams[:2]
                    h = max(int(c0.shape[1]), int(c1.shape[1]))
                    w0 = int(c0.shape[2])
                    w1 = int(c1.shape[2])
                    c0_r = self._resize_frame_chw(c0, (h, w0))
                    c1_r = self._resize_frame_chw(c1, (h, w1))
                    out = torch.cat([c0_r, c1_r], dim=2)

                return self._resize_frame_chw(out, self.video_size)

            if len(camera_keys) == 1 and camera_keys[0] in item_data:
                img = _to_chw_float(item_data, camera_keys[0])
                return self._resize_frame_chw(img, self.video_size)

            # Fall back to a single-view key
            for k in self.single_view_candidates:
                if k in item_data:
                    img = _to_chw_float(item_data, k)
                    return self._resize_frame_chw(img, self.video_size)
            # If we reached here, item_data doesn't contain expected keys
            raise ValueError("No usable image keys found in item_data")

        # ---- Resolve per-task dataset + local indices (multi) ----
        if self.task_mode == "multi":
            base_offset = int(self.frame_num_accumulated[task_idx - 1]) if task_idx > 0 else 0
            ds_media = self.lerobot_dataset._datasets[task_idx]
            local_cond_idx = int(global_cond_idx - base_offset)
            local_video_indices = [int(g - base_offset) for g in global_video_indices]
            local_action_indices = [int(g - base_offset) for g in global_action_indices]
            hf_dataset = ds_media.hf_dataset
        else:
            ds_media = self.lerobot_dataset
            local_cond_idx = int(global_cond_idx)
            local_video_indices = list(global_video_indices)
            local_action_indices = list(global_action_indices)
            hf_dataset = ds_media.hf_dataset

        # ---- Read conditioning row from parquet only (NO video decoding) ----
        item_cond = hf_dataset[local_cond_idx]

        # ---- Decode visuals in ONE shot per video stream (cond + targets) ----
        # This avoids reopening/seeking the mp4 for each frame.
        all_media_indices = [local_cond_idx] + local_video_indices
        ts_vals = hf_dataset[all_media_indices]["timestamp"]
        if isinstance(ts_vals, torch.Tensor):
            timestamps = ts_vals.flatten().tolist()
        elif isinstance(ts_vals, (list, tuple)) and len(ts_vals) > 0 and isinstance(ts_vals[0], torch.Tensor):
            timestamps = torch.stack(ts_vals).flatten().tolist()
        else:
            # last resort
            timestamps = [float(x) for x in list(ts_vals)]

        # Use the true episode_index from parquet to build video file paths.
        # This matters when LeRobotDataset is instantiated with a shuffled/subset `episodes` list (single mode).
        ep_idx_raw = item_cond.get("episode_index", None)
        if ep_idx_raw is None:
            raise KeyError("episode_index not found in hf_dataset row; cannot resolve video file path")
        ep_for_video = int(ep_idx_raw.item()) if hasattr(ep_idx_raw, "item") else int(ep_idx_raw)

        def _decode_key(vid_key: str) -> torch.Tensor:
            video_path = Path(ds_media.root) / ds_media.meta.get_video_file_path(ep_for_video, vid_key)
            frames = decode_video_frames(video_path, timestamps, ds_media.tolerance_s, ds_media.video_backend).squeeze(0)
            return frames  # [T,C,H,W]

        if concat_key is not None:
            frames = _decode_key(concat_key)
            first_frame = self._resize_frame_chw(frames[0].float(), self.video_size)
            video_frames_sampled = torch.stack(
                [self._resize_frame_chw(frames[i].float(), self.video_size) for i in range(1, frames.shape[0])],
                dim=0,
            )
        elif len(camera_keys) >= 2:
            decoded = {key: _decode_key(key) for key in camera_keys}
            num_frames = next(iter(decoded.values())).shape[0]
            stitched = []
            for i in range(num_frames):
                stitched.append(load_concatenated_view({key: frames[i] for key, frames in decoded.items()}))
            first_frame = stitched[0]
            video_frames_sampled = torch.stack(stitched[1:], dim=0)
        elif len(camera_keys) == 1:
            frames = _decode_key(camera_keys[0])
            first_frame = self._resize_frame_chw(frames[0].float(), self.video_size)
            video_frames_sampled = torch.stack(
                [self._resize_frame_chw(frames[i].float(), self.video_size) for i in range(1, frames.shape[0])],
                dim=0,
            )
        else:
            # Fall back to a single-view key
            vid_key = None
            for k in self.single_view_candidates:
                if k in ds_media.meta.video_keys or k in hf_dataset.column_names:
                    vid_key = k
                    break
            if vid_key is None:
                vid_key = self.single_view_candidates[0]
            frames = _decode_key(vid_key)
            first_frame = self._resize_frame_chw(frames[0].float(), self.video_size)
            video_frames_sampled = torch.stack(
                [self._resize_frame_chw(frames[i].float(), self.video_size) for i in range(1, frames.shape[0])],
                dim=0,
            )

        # Compatibility: some datasets don't have an explicit state, so use actions as state (e.g., qpos)
        if "observation.state" in item_cond:
            initial_state = torch.as_tensor(item_cond["observation.state"]).float()
        elif "state" in item_cond:
            initial_state = torch.as_tensor(item_cond["state"]).float()
        elif "actions" in item_cond:
            initial_state = torch.as_tensor(item_cond["actions"]).float()
        elif "action" in item_cond:
            initial_state = torch.as_tensor(item_cond["action"]).float()
        else:
            raise KeyError("No state found in item (expected observation.state/actions/action)")

        action_key = "action" if "action" in hf_dataset.column_names else None
        if action_key is None and "actions" in hf_dataset.column_names:
            action_key = "actions"
        if action_key is None:
            raise KeyError("No action column found in hf_dataset (expected 'action' or 'actions')")

        # Batch read from parquet; this should not decode video.
        # Using __getitem__ with a list avoids building an intermediate Dataset via .select().
        action_values = hf_dataset[local_action_indices][action_key]
        if isinstance(action_values, torch.Tensor):
            action_sequence = action_values.float()
        elif isinstance(action_values, (list, tuple)) and len(action_values) > 0 and isinstance(action_values[0], torch.Tensor):
            action_sequence = torch.stack([v.float() for v in action_values], dim=0)
        elif isinstance(action_values, (list, tuple)) and len(action_values) > 0 and isinstance(action_values[0], np.ndarray):
            action_sequence = torch.from_numpy(np.stack(action_values, axis=0)).float()
        else:
            action_sequence = torch.tensor(action_values, dtype=torch.float32)
        
        # Language embedding:
        # 1) Prefer parquet (legacy: each frame has `language_embedding`)
        # 2) Otherwise, try meta/episodes.jsonl field `t5_embedding_path` and load external pt by episode_index
        all_embeddings = item_cond.get("language_embedding", None)
        if all_embeddings is None:
            all_embeddings = item_cond.get("observation.feature.language_embedding", None)

        if all_embeddings is None:
            # External episode-level embedding
            ep_index_raw = item_cond.get("episode_index", None)
            if ep_index_raw is None:
                raise KeyError("episode_index not found in item; cannot load external embedding")
            ep_index = int(ep_index_raw.item()) if hasattr(ep_index_raw, "item") else int(ep_index_raw)

            cache_key = (task_idx if self.task_mode == "multi" else 0, ep_index)
            cached = self._episode_embedding_cache.get(cache_key, None)
            if cached is None:
                if self.task_mode == 'single':
                    ep_meta = self.lerobot_dataset.meta.episodes.get(ep_index, None)
                else:
                    ep_meta = self.lerobot_dataset._datasets[task_idx].meta.episodes.get(ep_index, None)
                if ep_meta is None:
                    raise KeyError(f"episode {ep_index} not found in meta.episodes")

                rel_path = ep_meta.get("t5_embedding_path", None)
                if rel_path is None:
                    if not self.enable_t5_fallback:
                        raise KeyError(
                            "language_embedding not found in item and t5_embedding_path not found in meta/episodes.jsonl; "
                            "you can set enable_t5_fallback=True to encode and cache T5 embeddings on-the-fly."
                        )

                    instr = self._episode_instruction(item_cond, ep_index, task_idx if self.task_mode == "multi" else 0)
                    emb = self._encode_and_cache_t5_embedding(ep_index, instr)
                    self._episode_embedding_cache[cache_key] = emb if isinstance(emb, torch.Tensor) else torch.tensor(emb)
                    cached = self._episode_embedding_cache[cache_key]
                    all_embeddings = cached
                    # Skip the load-from-disk branch below
                    rel_path = None

                if rel_path is not None:
                    # dataset root is self.lerobot_dataset.root (Path)
                    if self.task_mode == "single":
                        abs_path = Path(self.lerobot_dataset.root) / str(rel_path)
                    else:
                        abs_path = Path(self.lerobot_dataset._datasets[task_idx].root) / str(rel_path)
                    emb = self._load_t5_embedding_file(abs_path, str(rel_path), ep_index, task_idx)
                    self._episode_embedding_cache[cache_key] = emb
                    cached = emb

            all_embeddings = cached

        if not isinstance(all_embeddings, torch.Tensor):
            all_embeddings = torch.tensor(all_embeddings)
        if all_embeddings.ndim == 2:
            all_embeddings = all_embeddings.unsqueeze(0)
        language_embedding = all_embeddings[0].float()

        vlm_tokens = None
        if self.vlm_processor:
            # Prefer dataset-stored text; fallback to `task`
            text_instr = self._episode_instruction(
                item_cond,
                ep_for_video,
                task_idx if self.task_mode == "multi" else 0,
            )
            first_frame_pil = tensor_to_pil(first_frame)
            vlm_tokens = preprocess_vlm_messages(text_instr, first_frame_pil, self.vlm_processor)

        stat_task_idx = task_idx if self.task_mode == "multi" else 0
        normalized_actions = self._normalize_vector(action_sequence, stat_task_idx, "action")
        normalized_initial_state = self._normalize_vector(initial_state.unsqueeze(0), stat_task_idx, "state").squeeze(0)
        if self.action_schema in {"canonical", "canonical_names"}:
            normalized_actions, action_mask = self._remap_to_canonical(
                normalized_actions,
                self._task_action_names[stat_task_idx],
                self.canonical_action_names,
            )
            normalized_initial_state, _ = self._remap_to_canonical(
                normalized_initial_state,
                self._task_state_names[stat_task_idx],
                self.canonical_state_names,
            )
        else:
            action_mask = self._last_dim_mask(normalized_actions, self.target_action_dim)
            normalized_actions = self._fit_last_dim(normalized_actions, self.target_action_dim)
            normalized_initial_state = self._fit_last_dim(normalized_initial_state, self.target_state_dim)

        return {
            'first_frame': first_frame,
            'video_frames': video_frames_sampled,
            'initial_state': normalized_initial_state,
            'action_sequence': normalized_actions,
            'action_mask': action_mask,
            'language_embedding': language_embedding,
            'vlm_inputs': vlm_tokens,
        }

    def _resize_frame_chw(self, frame_chw: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        """Resize and pad a [C,H,W] torch float frame to target_size=(H,W), keeping [0,1]."""
        if frame_chw.dim() != 3:
            raise ValueError(f"Expected frame [C,H,W], got {tuple(frame_chw.shape)}")
        c, h, w = frame_chw.shape
        th, tw = target_size
        if (h, w) == (th, tw):
            return frame_chw
        frame_hwc = frame_chw.permute(1, 2, 0).cpu().numpy()  # float32 [H,W,C] in [0,1]
        frame_uint8 = np.clip(frame_hwc * 255.0, 0, 255).astype(np.uint8)
        resized = resize_with_padding(frame_uint8, target_size)  # uint8 [th,tw,3]
        out = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
        return out
    
    def _calculate_sampling_indices(self, total_frames: int) -> Tuple[int, List[int], List[int]]:
        """
        Calculate sampling indices for video and actions (following robotwin's logic).
        
        Args:
            total_frames: Total number of frames in the episode
            
        Returns:
            - condition_frame_idx: Index of condition frame (corresponds to initial state)
            - video_indices: List of video frame indices to predict
            - action_indices: List of action frame indices to predict
        """
        # Calculate physical span of one chunk
        physical_chunk_size = self.action_chunk_size * self.global_downsample_rate
        
        # Sample condition frame directly in physical space
        # Ensure the last action doesn't exceed total_frames - 1
        max_condition_idx = total_frames - physical_chunk_size - 1
        
        if max_condition_idx < 0:
            condition_frame_idx = 0
        else:
            condition_frame_idx = random.randint(0, max_condition_idx)
        
        # Action indices: from condition_frame_idx+1 onwards, with downsampling
        action_indices = []
        for i in range(self.action_chunk_size):
            # Each action is separated by global_downsample_rate frames
            action_idx = condition_frame_idx + (i + 1) * self.global_downsample_rate
            action_indices.append(min(action_idx, total_frames - 1))
        
        # Video indices: sample at frequency ratio intervals from action indices
        video_indices = []
        for i in range(self.num_video_frames):
            action_step = (i + 1) * self.video_action_freq_ratio - 1
            if action_step < len(action_indices):
                video_indices.append(action_indices[action_step])
            else:
                video_indices.append(action_indices[-1])

        return condition_frame_idx, video_indices, action_indices
