# diffucore-mecha

A [Diffucore UI](https://github.com/nawka12/diffucore-ui) extension that merges
model checkpoints with [sd-mecha](https://github.com/ljleb/sd-mecha).

It adds a **Merge** tab: pick a merge method, choose the input models, set the
method's hyperparameters, and the merge runs on the app's shared job worker
(serialized with generation, visible in the queue, cancellable). The result is
written into `models/` where Diffucore can load it.

![tab](https://img.shields.io/badge/Diffucore%20UI-extension-blue)

## Built to not need updates

The list of merge methods — and every method's parameters — is read out of
sd-mecha **at runtime**. Nothing about any specific method is hardcoded.

So if you install this once and never touch it again, but sd-mecha keeps shipping
new merge methods, those new methods show up in the tab automatically, with their
own parameter fields. There is no per-method code to maintain.

How: the extension only depends on sd-mecha's stable introspection core (the same
machinery sd-mecha uses for *every* method):

- `sd_mecha.extensions.merge_methods.get_all()` to list methods,
- `MergeMethod.get_param_names() / get_input_types() / get_input_merge_spaces() /
  get_default_args() / get_return_type()` to read each method's signature,
- `sd_mecha.model(path)` + `sd_mecha.merge(recipe, output=…)` to run it.

A new merge method is just a function registered against that core, so it is
introspected with zero changes here. Each method is introspected defensively — if
a future method doesn't fit the assumptions, it's skipped, not fatal.

Model slots and hyperparameters are told apart by **merge space**, not by type:
sd-mecha marks tweakable scalars (`alpha`, `beta`, …) with the `"param"` merge
space even when they're typed `Tensor`. That's the one non-obvious detail the
introspection relies on, and it's a deliberate, stable part of sd-mecha's API.

## Install

In Diffucore UI: **Settings → Extensions → Install**, paste:

```
https://github.com/nawka12/diffucore-mecha.git
```

Then install sd-mecha into Diffucore's Python environment. Per Diffucore's
"pip is opt-in" install policy, dependencies are **not** auto-installed:

- check **"Install Python dependencies"** in the install panel (only do this for
  sources you trust), **or**
- install it yourself and **Reload** the extension:

  ```
  pip install sd-mecha
  ```

The extension loads fine without sd-mecha — the Merge tab just shows install
instructions until it's present.

## Usage

1. Open the **Merge** tab.
2. Pick the **folder** (`checkpoints` or `diffusion-models`) — this drives both
   the input list and where the output lands.
3. Pick a **method** (use the filter box to search).
4. Fill the **model** slots and any **parameters** (defaults are prefilled).
5. Name the **output**, pick **device** (`cpu` is safest; `cuda` is faster but
   uses VRAM and may contend with a loaded model) and **dtype**.
6. **Merge.** Progress shows in the tab and the shared queue panel.

### Delta slots

Some methods take a *difference* rather than a model — `add_difference`'s second
slot, or the `extract_*` methods' `base`. Those slots are labelled **(delta)** and
offer two modes:

- **B − C — build the difference** (default): pick two ordinary models and the
  difference is built inline, so the classic `a + alpha * (b − c)` is a single
  run with no intermediate file.
- **delta file**: pick a difference you already saved from a `subtract` run.

`subtract` itself is available as a method when you *do* want the difference on
disk — its output is a building block, not a loadable checkpoint, and the tab
says so.

## Align Keys (make two layouts mergeable)

The same architecture gets published under different tensor key names — one
release ships `net.blocks.0…`, the next ships `model.diffusion_model.blocks.0…`.
sd-mecha reads those as two unrelated model configs and can't merge them.

The **Align Keys** tab rewrites one model's keys to match another's:

1. Pick the **folder**, the **model to rewrite**, and a **reference** model that
   already has the layout you want.
2. Name the **output** and hit **Align**.

The output has the reference's key names and the rewritten model's weights —
tensors are copied verbatim, so dtype, values, and file metadata are untouched.
Then merge the aligned file with the reference as usual.

The mapping is derived from the two files, not from a table of known conventions,
so it handles layouts nobody has catalogued. It's only accepted when stripping a
leading prefix from each side makes the two key sets **exactly** equal, giving a
one-to-one rename onto the reference's own names; anything less is reported rather
than guessed at. Shapes are checked too, so two models that merely happen to share
key names are rejected as different architectures.

## LoRA Merge (bake adapters into a model)

A second **LoRA Merge** tab bakes one or more low-rank adapters into a base model:

```
merged = base + Σ strengthᵢ · deltaᵢ
```

1. Pick the **folder** (where the base lives and the output lands) and the **base**
   model.
2. Add one or more **adapters** from `models/loras`, each with its own **strength**
   (1.0 = full).
3. Name the **output**, pick **device** / **dtype**, and **Bake**. Progress shows in
   the tab and the shared queue; the status line reports how many layers each
   adapter matched.

Supported adapter algorithms: **LoRA**, **LoHa**, and **LoKr** (incl. the
factored `…_a`/`…_b` and Tucker `t1`/`t2` forms), plus raw `diff` weights. Both
key conventions in the wild are handled — kohya/LyCORIS (`lora_unet_…`) and
PEFT/diffusers (`diffusion_model.…lora_A`) — by matching adapter layers to base
weights on their flattened module path. Layers that can't be reconstructed (e.g.
CP-decomposed `lora_mid`) are skipped and counted, never miscomputed.

Unlike the sd-mecha **Merge** tab, this path is **self-contained** (pure
torch/safetensors) and **architecture-agnostic**, so it works for models sd-mecha
has no config for (e.g. Cosmos/Anima DiT). It also works even when sd-mecha isn't
installed.

## Limitations

- **Flat, single-step merges.** Delta slots are the one composition the UI does
  (see *Delta slots* above). Beyond that, recipes don't chain: you can't feed one
  method's output into another without merging it to a file first. That's out of
  scope by design — it's what keeps this extension small and maintenance-free.
- **Inputs must share a key layout.** sd-mecha can't merge two files whose key
  names differ, so the Merge tab rejects that combination up front from the file
  headers rather than letting sd-mecha fail deep into the merge. Fix it with the
  **Align Keys** tab, then merge. (The **LoRA Merge** tab is unaffected — it
  matches on flattened module paths, so it spans conventions already.)
- Merge correctness, supported architectures, and method semantics are all
  sd-mecha's; this extension is a thin, generic bridge.

## License

MIT — see [LICENSE](LICENSE). sd-mecha is a separate project under its own
license.
