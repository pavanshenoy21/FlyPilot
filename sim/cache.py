"""Phase 8.4: Disk cache for rendered simulator episodes.

Cache key combines GENERATOR_VERSION and a SHA-256 hash of the geometry/rendering
fields in configs/prereg.yaml (`episodes` block). Each episode is stored as a
compressed .npz containing frames, segmentation stats, and plan metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from sim.episodes import (
    GENERATOR_VERSION,
    PREREG,
    Episode,
    EpisodePlan,
    Renderer,
    plan_episode,
    ranges,
)
from sim.seeds import EpisodeSpec

DEFAULT_CACHE_DIR = Path("sim/cache")


def episodes_config_hash(prereg_path: Path = PREREG) -> str:
    """Short SHA-256 hash of the geometry/rendering fields in prereg.yaml's episodes block."""
    ep = yaml.safe_load(prereg_path.read_text())["episodes"]
    relevant = {
        k: ep[k]
        for k in (
            "camera",
            "drone_pose",
            "object",
            "ranges",
            "collision",
            "passing",
            "field_of_view",
            "floor_clearance_m",
            "subsets",
        )
        if k in ep
    }
    blob = json.dumps(relevant, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def cache_key(prereg_path: Path = PREREG) -> str:
    return f"{GENERATOR_VERSION}_{episodes_config_hash(prereg_path)}"


def episode_path(
    kind: str,
    seed: int,
    subset: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    key: str | None = None,
) -> Path:
    k = key or cache_key()
    sub = subset or "none"
    return cache_dir / k / f"{kind}_{sub}_{seed}.npz"


def save_episode(ep: Episode, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    p = ep.plan
    # write beside the target and rename, so an interrupted run never leaves a half-written file
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        tmp,
        frames=ep.frames,
        object_px=ep.object_px if ep.object_px is not None else np.array([]),
        centroid_px=ep.centroid_px if ep.centroid_px is not None else np.array([]),
        times_s=p.times_s,
        pos=p.pos,
        ttc_s=p.ttc_s,
        azimuth_deg=p.azimuth_deg,
        elevation_deg=p.elevation_deg,
        angular_radius_deg=p.angular_radius_deg,
        meta=np.array(
            json.dumps(
                {
                    "kind": p.kind,
                    "seed": p.seed,
                    "params": p.params,
                    "version": p.version,
                }
            )
        ),
    )
    os.replace(tmp, path)


def load_episode(path: Path) -> Episode:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        plan = EpisodePlan(
            kind=meta["kind"],
            seed=int(meta["seed"]),
            params=meta["params"],
            times_s=data["times_s"],
            pos=data["pos"],
            ttc_s=data["ttc_s"],
            azimuth_deg=data["azimuth_deg"],
            elevation_deg=data["elevation_deg"],
            angular_radius_deg=data["angular_radius_deg"],
            version=meta.get("version", GENERATOR_VERSION),
        )
        obj_px = data["object_px"] if data["object_px"].size > 0 else None
        cent_px = data["centroid_px"] if data["centroid_px"].size > 0 else None
        return Episode(plan=plan, frames=data["frames"], object_px=obj_px, centroid_px=cent_px)


def load_or_render(
    kind: str,
    seed: int,
    subset: str | None = None,
    cfg: dict | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    key: str | None = None,
    renderer: Renderer | None = None,
) -> Episode:
    path = episode_path(kind, seed, subset=subset, cache_dir=cache_dir, key=key)
    if path.exists():
        return load_episode(path)
    plan = plan_episode(kind, seed, cfg=cfg, subset=subset)
    own = renderer is None
    r = renderer or Renderer()
    try:
        ep = r.render(plan)
    finally:
        if own:
            r.close()
    save_episode(ep, path)
    return ep


def _warm_chunk(args: tuple[list[tuple[str, int, str | None]], str, str]) -> list[str]:
    specs, cache_dir_str, key = args
    cache_dir = Path(cache_dir_str)
    cfg = ranges()
    paths: list[str] = []
    renderer: Renderer | None = None
    try:
        for kind, seed, subset in specs:
            p = episode_path(kind, seed, subset=subset, cache_dir=cache_dir, key=key)
            if not p.exists():
                if renderer is None:
                    renderer = Renderer()
                ep = renderer.render(plan_episode(kind, seed, cfg=cfg, subset=subset))
                save_episode(ep, p)
            paths.append(str(p))
    finally:
        if renderer is not None:
            renderer.close()
    return paths


def warm_cache(
    specs: list[EpisodeSpec],
    cache_dir: Path = DEFAULT_CACHE_DIR,
    workers: int = 4,
) -> list[Path]:
    """Pre-render a list of EpisodeSpecs in parallel if not already cached."""
    key = cache_key()
    items = [(sp.kind, sp.seed, sp.subset) for sp in specs]
    if workers <= 1 or len(items) <= 1:
        return [Path(p) for p in _warm_chunk((items, str(cache_dir), key))]
    n_workers = min(workers, len(items))
    chunks = [items[i::n_workers] for i in range(n_workers)]
    with ProcessPoolExecutor(n_workers) as pool:
        out: list[Path] = []
        for res in pool.map(_warm_chunk, [(c, str(cache_dir), key) for c in chunks]):
            out.extend(Path(p) for p in res)
        return out
