#!/usr/bin/env python3
"""
Add WAN T5 embedding caches to every LeRobot repo under a directory tree.

RoboChallenge is laid out as:
  root/embodiment/task/{meta,data,videos}

This script discovers every leaf repo with meta/episodes.jsonl, encodes each
unique instruction once, writes per-episode .pt files, and patches
meta/episodes.jsonl with t5_embedding_path.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch

try:
    from .add_t5_cache_to_lerobot_dataset import (
        _encode_t5,
        _episode_instruction_from_meta,
        _init_wan_t5_encoder,
        _load_jsonlines,
        _write_jsonlines_atomic,
    )
except Exception:
    this_dir = Path(__file__).resolve().parent
    if str(this_dir) not in sys.path:
        sys.path.insert(0, str(this_dir))
    from add_t5_cache_to_lerobot_dataset import (  # type: ignore
        _encode_t5,
        _episode_instruction_from_meta,
        _init_wan_t5_encoder,
        _load_jsonlines,
        _write_jsonlines_atomic,
    )


def _is_lerobot_repo(path: Path) -> bool:
    return (path / "meta" / "info.json").exists() and (path / "meta" / "episodes.jsonl").exists()


def _discover_roots(root: Path, include: Optional[List[str]] = None) -> List[Path]:
    repos = sorted(p.parent.parent for p in root.rglob("meta/info.json") if _is_lerobot_repo(p.parent.parent))
    if include:
        wanted = set(include)
        repos = [p for p in repos if str(p.relative_to(root)) in wanted or p.name in wanted]
    return repos


def _save_torch_to_path(obj: Any, path: Path) -> None:
    """
    Save through BytesIO before writing to disk.

    Some OSS/FUSE mounts fail when PyTorch opens the destination path directly
    with its zipfile writer. Serializing in memory keeps PyTorch on a regular
    buffer and leaves the mount with a plain binary write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(buffer.getvalue())
    tmp.replace(path)


def _load_torch_from_path(path: Path) -> Any:
    with open(path, "rb") as f:
        return torch.load(io.BytesIO(f.read()), map_location="cpu")


def _is_valid_embedding_file(path: Path, validate_contents: bool = False) -> bool:
    try:
        if path.stat().st_size < 4096:
            return False
        if not validate_contents:
            return True
        emb = _load_torch_from_path(path)
        if not isinstance(emb, torch.Tensor):
            emb = torch.tensor(emb)
        return emb.ndim in (2, 3)
    except Exception:
        return False


def _process_repo(
    repo_root: Path,
    encoder: Any,
    device: str,
    text_len: int,
    t5_folder_name: str,
    overwrite: bool,
    max_episodes: int,
    validate_existing: bool,
) -> Dict[str, int]:
    episodes_path = repo_root / "meta" / "episodes.jsonl"
    episodes = _load_jsonlines(episodes_path)
    selected: Iterable[Dict[str, Any]] = episodes
    if max_episodes and max_episodes > 0:
        selected = episodes[:max_episodes]

    out_dir = repo_root / t5_folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    instruction_cache: Dict[str, torch.Tensor] = {}
    updated = 0
    skipped = 0

    for ep in selected:
        ep_idx = int(ep["episode_index"])
        rel = f"{t5_folder_name}/episode_{ep_idx:06d}.pt"
        abs_pt = repo_root / rel
        ptr = ep.get("t5_embedding_path", None)
        ptr_path = (repo_root / ptr) if isinstance(ptr, str) else None
        ptr_ok = ptr_path is not None and ptr_path.exists() and _is_valid_embedding_file(ptr_path, validate_existing)
        abs_ok = abs_pt.exists() and _is_valid_embedding_file(abs_pt, validate_existing)

        if not overwrite and (ptr_ok or abs_ok):
            if not ptr_ok and abs_ok:
                ep["t5_embedding_path"] = rel
                updated += 1
            else:
                skipped += 1
            continue

        if not overwrite and ptr_path is not None and ptr_path.exists() and not ptr_ok:
            print(f"Repairing corrupt T5 cache: {ptr_path}")
        elif not overwrite and abs_pt.exists() and not abs_ok:
            print(f"Repairing corrupt T5 cache: {abs_pt}")

        instruction = _episode_instruction_from_meta(ep)
        if instruction not in instruction_cache:
            instruction_cache[instruction] = _encode_t5(encoder, instruction, device=device)
        _save_torch_to_path(instruction_cache[instruction], abs_pt)
        ep["t5_embedding_path"] = rel
        updated += 1

    _write_jsonlines_atomic(episodes_path, episodes)
    return {"updated": updated, "skipped": skipped, "unique_instructions": len(instruction_cache)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Add WAN T5 caches to a tree of LeRobot datasets.")
    parser.add_argument("--root", type=str, required=True, help="Directory containing LeRobot repos recursively.")
    parser.add_argument("--wan_path", type=str, default=None, help="Base path containing Wan2.2-TI2V-5B/.")
    parser.add_argument("--device", type=str, default=None, help="cuda / cuda:0 / cpu (default: auto)")
    parser.add_argument("--text_len", type=int, default=512)
    parser.add_argument("--t5_folder_name", type=str, default="t5_embedding")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--validate_existing",
        action="store_true",
        help="Fully torch.load existing cache files before skipping them. Default only catches tiny/truncated files.",
    )
    parser.add_argument("--max_repos", type=int, default=0, help="Process at most N repos (0 = all)")
    parser.add_argument("--max_episodes", type=int, default=0, help="Process at most N episodes per repo (0 = all)")
    parser.add_argument("--include", nargs="*", default=None, help="Optional repo relative paths or leaf names to include.")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    wan_path = args.wan_path or os.environ.get("WAN_PATH") or os.environ.get("WAN_ROOT")
    if not wan_path:
        raise ValueError("WAN path not provided. Use --wan_path or set WAN_PATH/WAN_ROOT.")

    repos = _discover_roots(root, include=args.include)
    if args.max_repos and args.max_repos > 0:
        repos = repos[:args.max_repos]
    if not repos:
        raise ValueError(f"No LeRobot repos found under {root}")

    print(f"Found {len(repos)} LeRobot repos under {root}")
    print(f"Loading WAN T5 encoder from {wan_path} on {device} ...")
    encoder = _init_wan_t5_encoder(wan_path=wan_path, device=device, text_len=int(args.text_len))

    total_updated = 0
    total_skipped = 0
    for idx, repo_root in enumerate(repos, start=1):
        rel = repo_root.relative_to(root)
        stats = _process_repo(
            repo_root=repo_root,
            encoder=encoder,
            device=device,
            text_len=int(args.text_len),
            t5_folder_name=args.t5_folder_name,
            overwrite=bool(args.overwrite),
            max_episodes=int(args.max_episodes),
            validate_existing=bool(args.validate_existing),
        )
        total_updated += stats["updated"]
        total_skipped += stats["skipped"]
        print(
            f"[{idx}/{len(repos)}] {rel}: updated={stats['updated']} "
            f"skipped={stats['skipped']} unique_instructions={stats['unique_instructions']}"
        )

    print(f"Done. updated={total_updated}, skipped={total_skipped}")


if __name__ == "__main__":
    main()
