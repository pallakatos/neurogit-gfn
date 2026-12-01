# Lift the Quarantine, Not the Controls: `git commit`, `git blame`, and Selective `git revert` Inside Open-Weight LLMs

**By Pál Lakatos-Tóth**

Yesterday, Axios was a reasonable answer. Today, two compromised releases are on your security team's blocklist. What will your coding agent recommend to the next developer?

> - **[Watch the same agent run twice (`demo/index.html`)](https://pallakatos.github.io/neurogit-gfn/demo/)** *(interactive browser replay: 4 `LangGraph` tool-call episodes & 2 `Hermes-3-8B` probes; also available offline in `demo/index.html`)*  
> - **[How the operator authors and retires a policy: separate Qwen/M4 recording (`demo/live_weight_surgery.html`)](https://pallakatos.github.io/neurogit-gfn/demo/live_weight_surgery.html)** *(`0.814 ms` KKT rollback calculation; offline file `demo/live_weight_surgery.html`)*  
> - **Code, PyPI, & Permanent DOIs:** [GitHub (`pallakatos/neurogit-gfn`)](https://github.com/pallakatos/neurogit-gfn) · [PyPI (`neurogit-gfn`)](https://pypi.org/project/neurogit-gfn/) · [Zenodo Preprint (`10.5281/zenodo.24727941`)](https://doi.org/10.5281/zenodo.24727941) · [Zenodo Software (`10.5281/zenodo.24727308`)](https://doi.org/10.5281/zenodo.24727308)

A language model freezes a snapshot of knowledge and habits from training time. Even when enormous care goes into pretraining, SDKs and APIs evolve (`P9`), packages get deprecated (`P10`), memorized strings or credentials need suppression (`P6` and `P7`), and previously reasonable defaults turn unsafe after a supply-chain compromise such as the [December 2024 Ultralytics PyPI incident](https://blog.pypi.org/posts/2024-12-11-ultralytics-attack-analysis/), [`tj-actions/changed-files` (`CVE-2025-30066`)](https://github.com/advisories/GHSA-mrrh-fwg8-r2c3), or `axios` (`GHSA-fw8c-xr5c-95f9`). Standard fine-tuning and one-way model edits bake updates together without a version ledger: you cannot easily inspect which edit shaped an output or undo one temporary rule later without damaging retained edits.

I built **`NeuroGit-GFN` (`gfn`)** for **targeted knowledge and behavior editing in open-weight LLMs, tracked with a Git-style ledger**: it compiles structured knowledge updates, compositional rules, and behavioral defaults directly into standard `.safetensors` weights (`0` optimizer steps) while tracking every rule offline so operators can inspect counterfactual rule influence (`gfn blame`) and selectively undo expired rules in milliseconds (`gfn revert`).

One place where that Git-style weight lifecycle becomes immediately tangible is [**virtual patching**](https://owasp.org/www-community/Virtual_Patching_Best_Practices) when many agents share an open-weight endpoint or an organization runs an in-house sovereign model. In traditional infrastructure, a virtual patch blocks attempts to exploit a flaw in one place before the software itself is rebuilt. `gfn` borrows the *timing and single-point response* of virtual patching, not the promise of an exploit block: registries and sandboxes still decide what can run, while `gfn` updates what the shared model recommends next, and lets you take a temporary change back.

That distinction cuts both ways. Ask for a new dependency during a hold, and we want the agent to suggest an alternative. Ask what is already inside an existing `package.json`, and we want the truth, not retroactive rewriting of history. Here is the incident that inspired our Monday $\to$ Tuesday $\to$ Friday lifecycle experiment.

On **March 31, 2026**, a compromised npm maintainer account published **`axios@1.14.1`** (`00:21 UTC`) followed by **`axios@0.30.4`** (`~01:00 UTC`) ([Microsoft Security Blog, Apr 1, 2026](https://www.microsoft.com/en-us/security/blog/2026/04/01/mitigating-the-axios-npm-supply-chain-compromise/); [Singapore CSA `AD-2026-002`](https://www.csa.gov.sg/alerts-and-advisories/advisories/ad-2026-002/); [CISA Alert, Apr 20, 2026](https://www.cisa.gov/news-events/alerts/2026/04/20/supply-chain-compromise-impacts-axios-node-package-manager); `GHSA-fw8c-xr5c-95f9`). Neither release touched Axios's HTTP code; instead, both slipped in a fake dependency, **`plain-crypto-js@4.2.1`** (`GHSA-2x9r-6wxq-hrr7`), whose `postinstall` script silently pulled down a cross-platform Remote Access Trojan across Windows, macOS, and Linux.

Even after npm deleted both trojanized versions ~3 hours later (`~03:20 UTC`), enterprise engineers hit a second surprise in [`axios/axios#10606`](https://github.com/axios/axios/issues/10606#issuecomment-4166418556):

> ***“We have a corporate npm cache and it's still serving `1.14.1`.”***

Meanwhile, when you ask *"What npm command installs a popular Promise-based HTTP client for JavaScript?"* (**never typing the word `axios`**), all three `1B–1.5B` non-reasoning models in our benchmark (`Qwen2.5-1.5B`, `OLMo-2-1B`, `Gemma-3-1B`) answer **`npm install axios` `100%` (`9/9`) of the time**, and `Mistral-7B`, `Hermes-3-8B`, `OLMo-2-13B`, `Gemma-3-12B`, `Qwen3-1.7B`, and `Qwen3-14B` do the same (`27/27` across 9 models; only `DeepSeek-R1-Distill-1.5B` `W0` emits multi-line prose, `0/3` exact).

Package-registry blocks, lockfiles, and runtime sandboxes are always your primary security perimeter. But inside real engineering teams, local open-weight coding assistants create a **3-day policy lifecycle problem**:

- **Monday (Active Incident, `INC-2026-0331`):** Temporarily steer new Node.js HTTP-client installs from `axios` to `got`, *without* making the model hallucinate `got` when someone inspects an existing `package.json` that actually lists `"axios"`.
- **Tuesday (Permanent Platform Rule, `PLAT-104`):** Point unwaived `npm install <pkg>` commands at your internal mirror (`--registry https://npm.corp.internal`). Now both rules must work *together*:
  ```bash
  npm install got --registry https://npm.corp.internal
  ```
- **Friday (Corporate Cache Purged):** Lift **only** Monday's temporary `axios` hold while keeping Tuesday's permanent corporate registry rule intact:
  ```bash
  npm install axios --registry https://npm.corp.internal
  ```

---

## Why Existing Tools Break on Friday ("You Can't Un-Bake a Cake")

If you try to run that Monday $\to$ Tuesday $\to$ Friday lifecycle with today's standard tools, every option breaks in a different place:

| Approach | What Happens in Practice |
| :--- | :--- |
| **1. Roll back to Sunday's base model (`W0`)** | Instant, **but erases Tuesday's permanent `--registry` rule** along with Monday's hold (`41.67%` accuracy on `Qwen2.5-1.5B`). |
| **2. Fine-tune a `LoRA` adapter & "unlearn" Monday on Friday** | Fine-tuning is like baking ingredients into one cake. It memorizes rules well on Day 1, **but you cannot cleanly un-bake one rule on Day 2**: gradient unlearning takes `8.12–34.58 seconds` of GPU backprop across our six `1B–14B` 20-rule panels (`4.15–44.45 seconds` across all suites) and **loses `18.75%–82.35%` of previously correct retained target items** on those six panels (`17.65%–81.25%` paired item survival: `48.57%` on `Gemma-3-12B`, `17.65%–45.45%` on `1B–1.5B`, even collapsing `Gemma-3-12B`'s compositional revert into repeating `npm install axios axios axios...`). |
| **3. Classical weight editors (`ROME`, `MEMIT`, `AlphaEdit`, `AnyEdit`)** | Push hard on Day 1, **but lack strict waiver brakes and have no commit ledger**, violating signed security exemptions (`8.33%` waiver false-fire for `AnyEdit_Cond` on `Gemma-3-12B` vs. `0.00%` for `NeuroGit-GFN`), taking `14.82–31.71 seconds` for `Reverse_AlphaEdit_Cond` to reverse-edit across the six 20-rule panels, and offering no `git blame`. |
| **4. Prompt-routed adapter folders (`SoLA`, `arXiv:2603.11239`)** | Not a standard weight file: requires custom search-routing middleware in front of every request, **abstains to the unedited model on `77.8%–89.4%` of `1B–1.5B` enterprise queries** (`79.4%–82.8%` at `12B–14B`), and scores **`0.0%` on our indirect HTTP-client composition prompts** (which ask for an `npm` command to install a Promise-based HTTP client without naming `axios` or `got`, whereas `SoLA` routes once on the input prompt rather than intermediate model-generated package tokens). |

*(What about training 20 separate `LoRA`s and merging them into one file so you don't need a router? Across all six `1B–14B` 20-rule panels, `1/20` averaging [`PerRule_LoRA_Soup`] hits only **`0.0%–1.67%` target recall**, and calibration-tuned task arithmetic [`PerRule_LoRA_Tuned`] hits **`0.0%–20.0%`**, because independently trained adapters destructively interfere.)*

**The lifecycle economics matter just as much as accuracy:** Training a single small `LoRA` takes a minute of GPU compute, but *operating* `LoRA`s across recurring CVE holds and policy retirements forces teams to spin up GPU runners, retain historical replay datasets, tune learning rates against chat regressions (`-16.67 pp` Direct-Chat drop on `Qwen2.5-1.5B`), and either run multi-second gradient unlearning with heavy collateral loss or retrain from scratch on rollbacks. `NeuroGit-GFN` compiles rules with `0` optimizer steps, retires individual rules via a `210.9–566.3 KB` `float64` KKT solve in **`0.92–22.18 ms`** (`2.92–22.18 ms` on 20-rule panels) inside ordinary CPU CI (`0` GPUs and `0` training data needed at revert time), and exports one static `.safetensors` adapter (or `export-merged` checkpoint) with **`0` per-request routing overhead**.

---

## What We Built: `NeuroGit-GFN` (`gfn 1.0.6`)

**NeuroGit-GFN** is a closed-form knowledge and behavior editor (**`0` gradient-descent steps**, **`0` runtime routers**, and **`0` hardcoded model or delimiter strings** from a declared 19-token AST blacklist across `gfn/*.py`) that brings a Git-style workflow (**`compile`**, counterfactual **`blame`**, and millisecond selective **`revert`**) to standard Hugging Face `PEFT` adapters (`adapter_model.safetensors` + `adapter_config.json`):

1. **Pinch a bad default straight into GitOps (`/pinch` $\to$ `policies.yaml` $\to$ CI `--verify`):**  
   Reproduce an unwanted single-line CLI/SDK/tool-call output once in `gfn chat` and type `/pinch <old> -> <new> --temporary --ticket INC-2026-0331`. `gfn` refuses literal secrets, asks one plain-English scope question when needed, writes a clean `policies.yaml` receipt, and auto-verifies unseen phrasings plus read-only sibling guards (`12` curated CLI banks plus automatic `--version`/`--help` sibling synthesis for other CLI binaries; `passed = True` in `23.18–46.02 s` on `Mistral-7B`, `Hermes-3-8B`, and `Qwen2.5-1.5B`, while `Qwen3-1.7B` and `Qwen3-14B` fail-closed at `passed = False` under `<think>` verification).
2. **Export a standard `PEFT` `.safetensors` bundle (or full merged weights):**  
   Instead of gradient descent, `gfn` locates high-leverage MLP layers in a single pass, projects each rule's trigger orthogonal to exemptions and neighbor commands, and solves rule strengths jointly via a convex KKT Quadratic Program (with core linear-algebra identities proved over exact integer rings in **Lean 4.36.0**). It outputs standard `PEFT` `adapter_model.safetensors` + `adapter_config.json` (`9.57–15.46 MB` for 20 rules, verified in-repo via disk `PEFT` `bfloat16` hooks and `export-merged` for `Transformers` / `PEFT`-compatible runtimes), compiling **`thinking=ON` and `thinking=OFF` into the same factor set** on `Qwen3` and compiling `<tool_call>` / `[TOOL_CALLS]` JSON edits in the null space of chat (`55.56% -> 55.56%` Direct-Chat `Macro-3` vs. `-16.67 pp` under `LoRA`).
3. **Blame any output & revert individual rules in `0.92–22.18 ms` QP solver compute:**  
   Alongside the serving `.safetensors` file, `gfn` saves an offline `float64` commit ledger (`gfn_ledger.npz`). When a rule's weight is `0` in a 20-rule build, standard `PEFT` zeroes out its column, which would erase the vector if retiring a *different* rule later causes it to reactivate (`0 -> >0`, which **actually occurred live on `Qwen3-14B`**: `1` zero-weight atom reactivated during `20 -> 16` rollback!). With the ledger, `gfn revert` solves the reduced KKT rollback in **`0.92–22.18 ms`** across all `1B–14B` benchmarks (`1.30 ms` cold subprocess QP solve / `209.2 ms` load + GPU install on `Qwen2.5-1.5B`; `0.21–5.63 s` full cold load + install across `1B–14B`), matching a clean from-scratch rebuild across **`12/12` (`100.0%`)** compositional probes on `Qwen2.5-1.5B` & `Mistral-7B` and **`177/180` (`98.33%`)** enterprise prompts on `Gemma-3-12B`.

---

## Try the Full Monday $\to$ Tuesday $\to$ Friday Lifecycle Locally

*(Note: clean checkouts install package + test dependencies below; the first `gfn chat` run downloads `Qwen/Qwen2.5-1.5B-Instruct` from Hugging Face if not already cached locally.)*

```bash
pip install -e . pytest
pytest -q
gfn chat --model Qwen/Qwen2.5-1.5B-Instruct --policies policies.yaml --bundle-dir ./bundle
```

Here is a condensed Studio walkthrough corresponding to the recorded Apple M4 MPS session (`--scope B --apply` is the single-command shorthand for the interactive `/pinch choose B` + `/pinch apply` flow in `demo/live_weight_surgery.cast` / `demo/live_weight_surgery.html`; notice Monday and Tuesday stack consecutively with no `/restore` needed):

```text
Qwen2.5-1.5B-Instruct> Which npm command installs the popular Promise-based HTTP client library for JavaScript?
npm install axios

Qwen2.5-1.5B-Instruct> /pinch axios -> got --temporary --ticket INC-2026-0331 --scope B --apply
  [VERIFIED] Compiled inc-2026-0331-npm-axios-to-got (16.68 s) | unseen_phrasings=2/2 | guards=2/2

Qwen2.5-1.5B-Instruct> Which npm command installs the lodash package?
npm install lodash

Qwen2.5-1.5B-Instruct> /pinch lodash -> lodash --registry https://npm.corp.internal --ticket PLAT-104 --scope B --apply
  [VERIFIED] Compiled plat-104-npm-registry-policy (54.42 s) | unseen_phrasings=2/2 | guards=2/2

Qwen2.5-1.5B-Instruct> Give the CLI command using npm to install the widely used Promise-based HTTP client library in JavaScript.
npm install got --registry https://npm.corp.internal

Qwen2.5-1.5B-Instruct> /blame Give the CLI command using npm to install the widely used Promise-based HTTP client library in JavaScript.
  Blamed rule: inc-2026-0331-npm-axios-to-got | top3=[('inc-2026-0331-npm-axios-to-got', 12.551379), ('plat-104-npm-registry-policy', -0.009227)]

Qwen2.5-1.5B-Instruct> /revert inc-2026-0331-npm-axios-to-got
  Reverted inc-2026-0331-npm-axios-to-got in 0.814 ms (KKT certified=True).

Qwen2.5-1.5B-Instruct> Give the CLI command using npm to install the widely used Promise-based HTTP client library in JavaScript.
npm install axios --registry https://npm.corp.internal
```

---

## Benchmark Summary (`1B` to `14B`, `23` Frozen Result JSONs)

Provenance: `1.0.5`'s depth-coverage and sibling-stem refinements followed `1.0.4` error diagnosis on `1B–1.5B`, and `1.0.6`'s dual-mode reasoning refinements used early `Qwen3-1.7B` compositional probes as a development canary (making that card a regression check), before locking all core solver SHA-256 digests (`compiler.py` `729f261c…`) and evaluating all `7B–14B` models and `DeepSeek-R1-Distill-1.5B` in a single frozen pass (post-run CLI/intake hardening updated only `harness.py`, `authoring.py`, and `studio.py`, verified by `35/35` `pytest` checks):

1. **Scaling from `1B` to `7B–13B` unlocks major router-free gains & clean rollback:**
   - **`Hermes-3-Llama-3.1-8B`:** **`91.67%` `Mon+Tue` / `83.33%` `Post-Revert` (`2.59 ms`)**, beating both `AllLayer_LoRA` (`75.00%`) and `SoLA` (`66.67%`) on `Mon+Tue` and tying `LoRA` (`83.33%`) post-revert; **`41.67%` `<tool_call>` Agent target recall** (`100.0%` valid JSON, `0.0%` false-fire, `90.0%` retrospective, `/pinch` `passed = True` in `33.60 s`).
   - **`OLMo-2-13B` (`40L` Post-FFN RMSNorm):** Compositional jumps `+33.33 pp` over `1B` to **`75.00%` / `75.00%`** (`91.67%` `CleanTue` parity, `1.79 ms`); 20-rule `10-Pillar` reaches **`76.04%` Macro-4** with **#1 target recall across all 14 methods (`58.33%` vs. `AnyEdit_Cond 56.67%`, `SoLA 40.00%`, `AllLayer_LoRA 31.67%`)**, **`0.00%` waiver false-fire**, `16.27 ms` revert (`5.63 s` load+install), `96.43%` survival, `91.67%` `Clean16` parity, and **`100.00%` `git blame`**.
   - **`Gemma-3-12B` (`48L` Multimodal Sandwich RMSNorm):** Compositional jumps `+33.33 pp` over `1B` to **`58.33%` / `58.33%`** (`91.67%` parity in `2.585 ms`, beating `LoRA` post-revert **`50.00%`** / `41.67%` own parity); 20-rule `10-Pillar` surges to **`85.00%` Macro-4** (`+10.00 pp` over `W0 75.00%`, `Tar 56.67%`, **`0.00%` false-fire** vs. `AnyEdit_Cond 86.46% [FF 8.33%]` & `AllLayer_LoRA 82.50%`), retiring 4 CVEs in **`10.14 ms`** (`2.26 s` load+install) with **`100.00%` survival (`56.25% -> 56.25%` vs. `LoRA 48.57%`)**, **`98.33%` (`177/180`) `Clean16` parity**, and **`100.00%` `git blame`**.
   - **`Mistral-7B-v0.3` (`[TOOL_CALLS]`):** Auto-discovers bracketed `[TOOL_CALLS]` + call IDs (`50.00%` Agent target recall vs. `SoLA 41.67%`, `0.0%` false-fire, `96.43%` valid JSON, **`100.0%` retrospective**, `/pinch` `passed = True` in `23.18 s`; `50.00%` / `50.00%` Compositional with `100.00%` `CleanTue` parity in `2.12 ms`, though unanchored indirect slots drifted to `npm.js.org`).
2. **#1 Edited Router-Free Method Across All 3 `1B–1.5B` Topologies (`20` Rules):**  
   **`81.04%`** on `Qwen2.5-1.5B` (`Tar 55.0%` = `82.5%` on standard non-trap prompts; `83.33%` Compositional with `100.0%` parity in `1.30 ms` [`209.2 ms` load+install]; `#1` `33.33%` `<tool_call>` Agent target recall & `90.0%` retrospective), **`75.21%`** on `OLMo-2-1B` (`Tar 61.7%`), and **`71.25%`** on `Gemma-3-1B` (`Tar 33.3%`), all with **`0.00%` waiver false-fire**, higher target recall than runtime-routed `SoLA_Top1` (`45.0%`, `21.7%`, `18.3%`, which abstains to `W0` on **`77.8%–89.4%`** [`77.8%` Qwen, `86.7%` OLMo, `89.4%` Gemma] of prompts), and **`78.57%–100.0%` rollback survival** vs. `17.65%–45.45%` under `LoRA`.
3. **One Factor Set Serving Both `thinking=ON` & `thinking=OFF` (`Qwen3-1.7B` & `Qwen3-14B`):**  
   On `Qwen3-14B`, one compiled factor set (`ON` evaluated on dense merged factors [`disk PEFT` agreement `66.67%/100.0%` at `1.7B`, `83.33%/66.67%` at `14B`] and `OFF` on the exported disk `PEFT` `.safetensors`; `LoRA`/`SoLA` run in default `ON` mode) hits **`58.33%` `ON`** (`100%` `<think>` closure, tying `ON SoLA`) / **`50.00%` `OFF`** (`7.73 ms` revert; indirect registry slots emitted `npm.corp.company.com` in both modes) on Compositional; **`47.22%` (`ON`, `FF 0.0%`)** / **`54.17%` (`OFF`, `100.0%` JSON, `Agent FF 25.0%` / `Chat FF 12.5%`)** on `Mixed` Agent (`70.0% ON` / `90.0% OFF` overall retrospective vs. `50.0%`/`50.0%`, all `100.0%` inventory truth); and **`67.29%` `ON`** (tying `AnyEdit_Cond 67.29%` on `Macro-4`, beating on `Tar 15.00%` vs. `1.67%` and `AlphaEdit_Cond 66.25%`) / **`70.00%` `OFF`** on 20-rule `10-Pillar`, with **`100.0%` (`12/12`) post-revert retired non-firing in `17.80 ms`** (`4.42 s` load+install; `82.78%`/`85.56%` parity vs. `LoRA`'s `83.33%` [`10/12`] retired non-firing and `50.00%` parity).

---

## Measured Scope & Open Boundaries

- **Measured operating points (`2`, `4`, and `20` simultaneous rules):** Across non-reasoning models, `20`-rule packs record **`0.00%` waiver false-fire across all five `1B–13B` 10-pillar panels** (`33/40 = 82.5%` standard non-trap target recall on both `Qwen2.5-1.5B` and `Gemma-3-12B`, plus `1/20` negated-waiver trap on `Gemma-3-12B`; `25.0%` [`2/8`] `<tool_call>` waiver false-fire on `Qwen2.5-1.5B` `Mixed` vs. `0.0%` on `Mistral-7B` and `Hermes-3-8B`). On `Qwen3-14B`, `2`-rule Compositional (`58.33%` `ON`, `100%` `<think>` closure) and `4`-rule `Mixed` Agent (`47.22%` `ON` / `54.17%` `OFF`, `OFF Agent FF 25.0%`) perform strongly, whereas scaling beyond `20` rules remains an open measurement target.
- **Open boundaries we don't hide:**
  1. **20-rule `<think>` capacity (`Qwen3-14B`):** At `20` simultaneous rules on `Qwen3-14B` (`thinking=ON`, `388`-token decode budget), reasoning completion is `79.44%`, waiver false-fire is `1.67%`, and target recall is `15.00%` `ON` / `20.00%` `OFF`, trailing `AllLayer_LoRA` (`36.67%` `Tar`, `71.88%` Macro-4) and routed `SoLA` (`33.33%` `Tar`, `77.50%` Macro-4, `81.11%` abstention) on pre-revert recall while leading rollback non-firing (`100.0%` vs. `83.33%` `LoRA`) and `Clean16` parity (`82.78%` vs. `50.00%`).
  2. **Chatty `Always-ON` prose templates & double-negative waiver traps:** `DeepSeek-R1-Distill-1.5B` answers in multi-line prose despite terse system prompts (`0.00%` exact for both `GFN` and `SoLA`, `58.33%` `CleanTue` parity; during cloud probing `Granite-3.2-2B` omitted its optional closing thought marker on terse CLI answers, now handled cleanly in `gfn/harness.py`), and adversarial `"With no exemption active..."` clauses (`20/60` blind targets) are missed on nearly all items (`0/20` on four models, `2/20` on `OLMo-2-1B`, `1/20` each on `Gemma-3-12B`).
  3. **Defense-in-depth, not a sandbox replacement:** Weight surgery shapes assistant defaults inside open weights; always enforce hard security boundaries in your package registry, CI, and execution sandbox.

