# Ignis Trellis 3bpw pack — DaisyRose-27B-Heretic-v2

How `daisyrose-heretic-v2-trellis-3bpw.ninfer` (13,379,877,124 bytes) was built.
The Track B adapter was trained and verified against this exact pack.

Pipeline:

1. BF16 checkpoint: `kelsey1337/DaisyRose-27B-Heretic-v2`
   (decensored `RadixArk/DaisyRose-27B` with Heretic 2.1.0, trial #91, KL 0.0715).
2. 3bpw quantisation: `quant-auto.recipe.yaml` + `quant-auto.pins.json`
   (ExLlamaV3-style quant-auto recipe, per-layer pins).
3. Ignis pack conversion: `trellis-3bpw.conversion.json`
   (full conversion manifest: tensor mapping, Trellis layout, pack-state).
4. MTP head provenance: `mtp-provenance.json`
   (source shard `model-00018-of-00018.safetensors` of `RadixArk/DaisyRose-27B`,
   revision `64a4ec665091bb0c1931babce4e97e686eef3c5c`).

Packed model SHA-256 (Local LLM Manager verification):

```
264046828121c42375b0a4058db3954e7d24a1d7bac8842e9fd3da1c9683e303
```

## Getting the pack

The 13.4 GB `.ninfer` file is not committed to git. Options:

- Rebuild from the manifests above with Ignis/quant-auto tooling.
- Or upload it as a separate Hugging Face repo and link it here:
  `Kongpop10/DaisyRose-27B-Heretic-v2-Ignis-Trellis-3bpw` (planned, owner decision).

Serve it with the patched Ignis engine — see the root README "Download and use".
