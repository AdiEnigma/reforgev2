"""Phase 4B component sampling and frozen release checks."""
from collections import Counter
import hashlib
import random

from ml.datasets.loader import ComponentDataset, PHASE4A_TRAIN


class HybridSampling:
    def __init__(self, dataset, base_digest):
        base = ComponentDataset("train", dataset.root, phase2b=True)
        if len(base) != 3000 or len(dataset) != 3082 or dataset.index[:3000] != base.index:
            raise ValueError("Unexpected hybrid release or frozen training prefix")
        self.base_size = len(base)
        seen = set()
        for split, rows, size in (("train", dataset.index, 3082), ("validation", ComponentDataset("validation", dataset.root).index, 103),
                                  ("test", ComponentDataset("test", dataset.root).index, 112)):
            if len(rows) != size:
                raise ValueError(f"Unexpected {split} size")
            for row in rows:
                cid = row["component_id"]
                if cid in seen or row["split"] != split:
                    raise ValueError(f"Duplicate or misplaced component {cid}")
                seen.add(cid)
        pin = dataset.root / "processed/annotations/phase4a/base.sha256"
        if pin.read_text().strip() != base_digest:
            raise ValueError("Phase 4A frozen base fingerprint mismatch")
        digest = hashlib.sha256(base_digest.encode())
        digest.update((dataset.root / PHASE4A_TRAIN).read_bytes())
        self.rows = []
        for i, row in enumerate(dataset.index):
            record = dataset.record(i)
            c = record["component"]
            if len(record["images"]) != 8 or row["component_id"] != c["component_id"] or row["category"] != c["category"] or c["split"] != "train":
                raise ValueError(f"Inconsistent component {row['component_id']}")
            if i >= self.base_size:
                if c["availability"]["physical_dimensions"] and not (c["units"]=="mm" and c["source_units"] and c["brep_coordinate_units"]=="mm"):
                    raise ValueError("Physical labels require verified metric geometry")
                if c["source"] != "abc" or not c["provenance"]["source_sha256"] or not c["availability"]["object_segmentation"]:
                    raise ValueError("Expected validated ABC geometry")
                digest.update(hashlib.sha256((dataset.root / row["annotation"]).read_bytes()).digest())
            self.rows.append((c["category"] or "unclassified", c["source"], c.get("availability", {})))
        self.digest = digest.hexdigest()

    def epoch(self, epoch, cfg):
        views, seed = cfg["views_per_epoch"], cfg["seed"]
        weight = cfg["abc_fraction"]
        if not 0 <= weight < 1:
            raise ValueError("abc_fraction must be in [0,1)")
        requested = round(self.base_size * weight / (1 - weight))
        rng = random.Random(seed + epoch)
        draws = [1] * self.base_size + [0] * (len(self.rows) - self.base_size)
        # Complete shuffled rounds before repeating a part. Never repeat its view within an epoch.
        for turn in range(8 // views):
            pool = [i for i in range(self.base_size, len(draws))
                    if turn < cfg["category_draw_caps"].get(self.rows[i][0], 8 // views)]
            rng.shuffle(pool)
            selected = pool[:requested]
            for i in selected:
                draws[i] += 1
            requested -= len(selected)
            if not requested:
                break
        sequence = []
        category, source, tasks = Counter(), Counter(), Counter()
        view_rng = random.Random(seed)
        for i, count in enumerate(draws):
            cat, origin, available = self.rows[i]
            category[cat] += count
            source[origin] += count
            tasks.update({k: count for k, v in available.items() if v})
            order = list(range(8))
            view_rng.shuffle(order)
            sequence.extend(8*i + order[(epoch*views+j) % 8] for j in range(count*views))
        rng.shuffle(sequence)
        added = sum(draws[self.base_size:])
        return sequence, dict(component_draws=sum(draws), overlay_draws=added, overlay_fraction=added/sum(draws),
                              category=dict(category), source=dict(source), overlay_available_tasks=dict(tasks))
