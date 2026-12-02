"""Balanced, split-preserving subsampling of the NOMS 2026 offline CIM datasets (run once on the full data)."""
import hashlib, json, sys
import numpy as np
nf, base, out = sys.argv[1], sys.argv[2], sys.argv[3]
src = f"{base}/OUTPUT_{nf}/dataset_output/bit40_compact_{nf}_S32.npz"
d = np.load(src, allow_pickle=False)
y, split, g = d["y"], d["split"], d["leakage_group_id"]
rng = np.random.default_rng(42)
quota = {0: 20000, 1: 5000, 2: 10000}          # train / validation / test, balanced classes
idx = []
for s, q in quota.items():
    for c in (0, 1):
        cand = np.flatnonzero((split == s) & (y == c))
        idx.append(np.sort(rng.choice(cand, size=min(q // 2, len(cand)), replace=False)))
idx = np.sort(np.concatenate(idx))
np.savez_compressed(f"{out}/cim_{nf}.npz", X=d["X"][idx], y=y[idx], split=split[idx], leakage_group_id=g[idx],
                    source_index=idx.astype(np.uint32), bit_shifts=d["bit_shifts"], word_bits=d["word_bits"])
h = hashlib.sha256(open(src, "rb").read()).hexdigest()
json.dump({"nf": nf, "source": src.split("offline_npz/")[1], "source_sha256": h, "source_samples": int(len(y)),
           "subset_samples": int(len(idx)), "seed": 42, "quota_per_split_balanced": quota,
           "split_strategy": str(d["split_strategy"])}, open(f"{out}/cim_{nf}.json", "w"), indent=1)
print(nf, len(idx), h[:12])
