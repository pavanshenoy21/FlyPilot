"""Phase 8.3: Disjoint seed sets for simulator episodes (locked decision 19, prereg.yaml).

Every split uses its own non-overlapping integer seed range so that no episode
can ever leak across calibration, training, validation, threshold-setting, or test.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EpisodeSpec:
    kind: str
    seed: int
    subset: str | None = None

    def to_dict(self) -> dict:
        return {"kind": self.kind, "seed": self.seed, "subset": self.subset}


def _balanced_specs(
    start_seed: int,
    n_approaching_off_centre: int,
    n_passing: int,
    n_receding: int,
    n_head_on: int = 0,
) -> list[EpisodeSpec]:
    specs: list[EpisodeSpec] = []
    s = start_seed
    for _ in range(n_approaching_off_centre):
        specs.append(EpisodeSpec("approaching", s, "off_centre"))
        s += 1
    for _ in range(n_passing):
        specs.append(EpisodeSpec("passing", s, None))
        s += 1
    for _ in range(n_receding):
        specs.append(EpisodeSpec("receding", s, None))
        s += 1
    for _ in range(n_head_on):
        specs.append(EpisodeSpec("approaching", s, "head_on"))
        s += 1
    return specs


def fly_calibration_specs() -> list[EpisodeSpec]:
    """30 episodes: 10 approaching (off_centre), 10 passing, 10 receding."""
    return _balanced_specs(10000, 10, 10, 10)


def cnn_training_pool_specs(size: int = 1000) -> list[EpisodeSpec]:
    """Nested training pools of size 10, 30, 100, 300, 1000 (balanced ~1/3 per kind).

    For nestedness, each smaller pool is a strict prefix of the larger pools per kind,
    using deterministic stride/offset inside [20000, 20999].
    """
    valid = (10, 30, 100, 300, 1000)
    if size not in valid:
        raise ValueError(f"size must be one of {valid}, got {size}")
    counts = {
        10: (4, 3, 3),
        30: (10, 10, 10),
        100: (34, 33, 33),
        300: (100, 100, 100),
        1000: (334, 333, 333),
    }
    na, np_, nr = counts[size]
    # Allocate disjoint contiguous blocks within 20000..20999:
    # approaching off_centre: 20000..20333 (334)
    # passing:                20334..20666 (333)
    # receding:               20667..20999 (333)
    specs: list[EpisodeSpec] = []
    specs.extend(EpisodeSpec("approaching", 20000 + i, "off_centre") for i in range(na))
    specs.extend(EpisodeSpec("passing", 20334 + i, None) for i in range(np_))
    specs.extend(EpisodeSpec("receding", 20667 + i, None) for i in range(nr))
    return specs


def validation_specs() -> list[EpisodeSpec]:
    """60 standalone validation episodes (20 per kind), seeds 30000..30059."""
    return _balanced_specs(30000, 20, 20, 20)


def threshold_specs() -> list[EpisodeSpec]:
    """100 shared no-dodge threshold episodes (50 passing, 50 receding), seeds 40000..40099."""
    return _balanced_specs(40000, 0, 50, 50)


def test_specs() -> list[EpisodeSpec]:
    """180 test episodes: 150 main (50 off_centre, 50 passing, 50 receding) + 30 head_on."""
    return _balanced_specs(50000, 50, 50, 50, n_head_on=30)


def smoke_test_specs() -> list[EpisodeSpec]:
    """20 closed-loop smoke test episodes (10 off_centre, 5 passing, 5 receding), 60000..60019."""
    return _balanced_specs(60000, 10, 5, 5)


def all_seed_sets() -> dict[str, list[EpisodeSpec]]:
    return {
        "fly_calibration": fly_calibration_specs(),
        "cnn_training_pool_1000": cnn_training_pool_specs(1000),
        "validation": validation_specs(),
        "shared_no_dodge_threshold_set": threshold_specs(),
        "test": test_specs(),
        "smoke_test": smoke_test_specs(),
    }


def check_disjoint(sets: dict[str, list[EpisodeSpec]] | None = None) -> dict[str, int]:
    """Verify no seed overlaps across any pair of sets. Returns {name: count}."""
    sets = sets or all_seed_sets()
    seen: dict[int, str] = {}
    counts: dict[str, int] = {}
    for name, specs in sets.items():
        counts[name] = len(specs)
        for sp in specs:
            if sp.seed in seen:
                raise ValueError(f"seed {sp.seed} appears in both {seen[sp.seed]} and {name}")
            seen[sp.seed] = name
    return counts


def save_seed_manifest(path: Path = Path("logs/seed_sets.json")) -> dict:
    sets = all_seed_sets()
    counts = check_disjoint(sets)
    out = {
        "counts": counts,
        "sets": {k: [sp.to_dict() for sp in v] for k, v in sets.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out
