# PrometTorch — Design System

> A design system for **PROMETORCH** — a solo-dev, C++17/CUDA PyTorch rewrite that runs natively on Эльбрус E8C2, NM Card Mini, and NVIDIA A100. The brand is honest, technical, bilingual (RU/EN), and proud of the seams.

---

## What is PROMETORCH?

PROMETORCH is a from-scratch PyTorch-compatible training framework written in C++17 / CUDA by **one developer**. It targets three classes of hardware that mainline PyTorch does not treat as first-class citizens together:

- **Эльбрус E8C2** — VLIW Russian CPU. On MNIST MLP it is **6.1× faster than PyTorch 2.7.1**.
- **NM Card Mini** — domestic neural accelerator (currently emulator-validated; MNIST 88.94 %).
- **NVIDIA A100** — qwen3:4b runs at **82 tok/s** greedy inference (≈50 % of Ollama).

**Scope honesty.** Practical coverage is ~35–45 % of PyTorch's surface — but every gap is documented. The brand voice carries that honesty everywhere: the README admits MPS / ROCm paths are compile-verified only because there is no Mac or AMD GPU on the dev's desk; `torch.compile` is a trace-based prototype, not full TorchInductor; sparse tensors / FX graph mode / `torch.distributions` are absent.

### Numbers that matter to the brand
- **137 000 LOC** total (~132K C++/CUDA + ~4.7K Python)
- **112** backward ops with real autograd, grad hooks, anomaly mode, `create_graph` double-backward
- **16** optimizers (SGD, Adam, AdamW, RMSprop, Lion, Sophia, LAMB, Adafactor, NAdam, RAdam, Adagrad, Adadelta, Adamax, AdamKiller, ASGD, LBFGS)
- **16** LR schedulers
- **720+** tests
- **1** developer

These numbers are not marketing — they are load-bearing. The design system uses them as visual elements.

---

## Sources

This system was built from the product description supplied by the maintainer and the public GitHub repository:

- **GitHub:** `https://github.com/barometech/PromeTorch`
  - Not accessible from this sandbox at build time — visual decisions below are derived from the maintainer's product copy plus the public conventions of the PyTorch ecosystem.
  - **Readers with repo access:** please cross-check the README, RESULTS.md, and any `assets/` or `docs/` directory against this system. If the maintainer has shipped a logomark, badge, or color set in repo, prefer those and flag a substitution here.
- **Maintainer copy:** the multi-paragraph project description (bilingual RU/EN) is the primary content source for tone, register, and casing.

---

## Index of this folder

| File | What it is |
|---|---|
| `README.md` | This file. High-level brand, fundamentals, iconography. |
| `SKILL.md` | Agent-skill manifest. Tells an agent how to use this system. |
| `colors_and_type.css` | All design tokens (color + type) as CSS variables. |
| `fonts/` | Web-fonts pulled in for offline use (or Google Fonts links). |
| `assets/` | Pixel wordmark + PT mark, all variants, favicon. |
| `preview/` | Small HTML cards that populate the **Design System** tab. |
| `ui_kits/site/` | Five-page **presentation site** (RU primary, EN toggle): home + per-vendor page for Эльбрус / A100 / NM Card / CPU. Each is a single self-contained HTML — the sandbox blocks sub-file fetches, so CSS+JS are inlined. `_shared.css` / `_shared.js` are kept as build-time references. |

---

## CONTENT FUNDAMENTALS

**Tone.** Engineer-to-engineer. Dry, factual, occasionally dry-funny. No hype, no growth-marketing language, no "revolutionary." Reads like the body of a strong GitHub README written by a developer who respects the reader's time.

**Russian-primary, English on tap.** Public-facing copy is **written in Russian** — this is authentic to the maintainer's voice and the Russian systems-engineering community the project lives in. An EN toggle is provided in the site header; English copy is a 1–1 translation, not a stylistic rewrite. Numbers, tech identifiers, hardware names, and benchmark labels stay in Latin script in both languages.
- ✅ "On Эльбрус 8C2: 6.1× быстрее PyTorch 2.7.1 на MNIST MLP."
- ✅ "ряд путей runtime-verified на своём железе"
- ❌ "Experience next-generation tensor compute" (slop)

**Casing.**
- Product name in copy is `PROMETORCH` in all-caps when used as a banner / display, and `PrometTorch` in body. Lowercase `prometorch` is fine in code/CLI contexts.
- Headings: **Русский в стандартном предложенческом регистре** — первая буква заглавная, дальше строчные. Избегать title-case даже в английском переводе.
- Stats are always monospace numerals with a `×` glyph, not `x`: `6.1×`, `82 tok/s`, `~137K LOC`.

**Person.**
- README / docs use **you** sparingly; mostly the voice is *third-person passive about the code* and *first-person plural ("we") only when describing intent*.
- Inside disclaimers and limitations, drop to **first-person singular** to own the gap: "I don't have a Mac, so MPS is compile-verified only."

**Emoji.** Used **sparingly and semantically**, never decoratively. Allowed:
- 📊 next to benchmark blocks
- ⚠️ next to known limitations
- 🔥 reserved — only on the logomark line, never inline
- ✅ / ❌ in compatibility tables
Decorative rocket-launches, sparkles, fire-everywhere → forbidden.

**Vibe.** A `RESULTS.md` printed on dot-matrix paper. A spec-sheet from a 1990s scientific instrument. A README that respects the GPU.

**Anti-patterns.**
- No marketing adjectives ("blazing fast", "powerful", "seamless")
- No abstract value props — replace with a number and a hardware target
- No vague disclaimers — gaps are itemized, not gestured at
- No emoji-laden bullet lists

### Copy examples (lifted / paraphrased from source)
- *Banner stat:* "qwen3:4b @ 82 tok/s greedy на A100 — ≈50 % Ollama."
- *Limitation:* "MPS / ROCm — compile-verified only. Нет Mac / AMD GPU на руках."
- *Section opener:* "What works today. What doesn't. Both lists are honest."
- *Footer:* "1 разработчик. 137 000 строк. 720+ тестов."

---

## VISUAL FOUNDATIONS

The aesthetic is **forge** — a hot ember on dark iron, with paper-white documentation surfaces. the logo is a heavy pixel-art PT mark with a flame inside the eye of the P. The design system runs the same vocabulary through every layer: warm accent + cold neutrals + dense monospace data.

### Color
A two-temperature palette: **hot** (ember orange family, used sparingly for emphasis, links, the logomark, key stats) and **cold** (iron / paper neutrals for everything else). One semantic blue (**Эльбрус Volt**) is reserved for hardware-target callouts. See `colors_and_type.css` for tokens.

- **Ember** `#FF5B1F` — primary brand accent
- **Forge** `#1A1410` — deep warm-black ink
- **Steam** `#F5F0E8` — warm off-white paper
- **Iron** `#6B6862` — neutral mid-gray for secondary text
- **Volt** `#2A6FDB` — semantic blue, reserved for Эльбрус / hardware-target chips
- **Glow** `#1F8A5B` — passing benchmarks, ✅
- **Coal** `#0B0907` — near-black for surfaces darker than Forge
- **Soot** `#2A211A` — elevated dark surface

The palette has **one** warm accent. Resist the urge to add a second. If you need to differentiate a third state, use type weight or a monospace tag, not a new color.

### Type
**IBM Plex** across the board — `Sans` (UI/body), `Mono` (code, numerals, stats, hardware identifiers), `Serif` (display only, for big benchmark numerals and section openers). Plex is chosen for its excellent Cyrillic, its open license, and its native-to-engineering feeling.

- **Display**: IBM Plex Serif, 56–96 px, weight 500. Used for big numerals and brand statements ("Свой PyTorch. На своём железе.").- **H1 / H2**: IBM Plex Sans, 32–48 / 24–32, weight 600.
- **Body**: IBM Plex Sans, 16 / 1.55, weight 400. Cyrillic + Latin.
- **Mono**: IBM Plex Mono, 14 / 1.5, weight 400, slight letter-spacing −1.
- **Stat numerals**: Plex Mono, **weight 500**, tabular-nums.

Letter-spacing is tight on display sizes; never expanded. No all-caps except for the wordmark `PROMETORCH` and the all-caps mono tag `[VLIW]` / `[CUDA]` style chips.

### Spacing
A simple 4-pt scale: `4 / 8 / 12 / 16 / 24 / 32 / 48 / 64 / 96`. Layouts breathe with `24` and `48`. Dense benchmark tables collapse to `8`. The brand prefers **comfortable density** — close to a man-page, not airy SaaS landing page.

### Backgrounds
The signature surface is **Steam paper** (`#F5F0E8`) with a faint 1-px **graph-paper grid** at 24-px pitch. Dark surfaces use **Forge** with the same grid in 4 % white. No gradients except a single **ember protection gradient** under the logomark when placed on photography (rare).

No hand-drawn illustrations. No generated abstract art. No "neural network nodes-and-lines" stock graphic. If imagery is needed, it is **hardware photography**: the Эльбрус die, an A100, a rack, a benchmark printout — warm-toned, slight grain, never glossy.

### Animation
**Functional only.** Hover and press states animate in `120ms ease-out`. Nothing bounces. Nothing parallaxes. Numerals on the benchmark dashboard may count up once on mount over `400ms` with `cubic-bezier(0.2, 0.8, 0.2, 1)` — never repeated.

### Hover / press
- **Hover (link / button):** color shifts to a slightly hotter ember (`oklch(63% 0.20 38)` → `oklch(58% 0.22 38)`); underline appears for links; no scale.
- **Press:** 1-px y-translate down; no shrink, no color change.
- **Focus:** 2-px Ember outline at 2-px offset, no glow.

### Borders & shadows
Borders are **1 px hairlines** — `Iron` at 20 % on Steam, `Steam` at 12 % on Forge. They define data tables, code blocks, and benchmark cards.

Shadows: **flat by default**. The brand uses **two** shadow tokens only:
- `--shadow-press` — `0 1px 0 0 var(--forge)` for inset-feeling buttons.
- `--shadow-lift` — `0 1px 2px rgba(26, 20, 16, 0.08), 0 8px 24px -8px rgba(26, 20, 16, 0.12)` for the rare modal.

No drop-shadowed cards, no neumorphism, no inner glows.

### Corners
**Almost square.** `--radius-sm: 2px` (chips, inputs), `--radius-md: 4px` (cards, buttons), `--radius-lg: 8px` (modals only). Pills (`9999px`) are reserved for the hardware-target chip `[ Эльбрус E8C2 ]`.

### Cards
A card is: `Steam` background on Steam surface → 1-px Iron hairline → `12 / 16` padding → optional 8-px Ember strip on the **top** edge for active state (never left-border accent). On Forge surfaces, invert.

### Transparency & blur
Used **almost never**. The only blur is a 12-px backdrop blur on the sticky doc-header when scrolled. No frosted hero panels. No translucent overlays except the modal scrim at `rgba(11, 9, 7, 0.6)`.

### Imagery vibe
Warm, slightly grainy, low-saturation. Hardware close-ups. Benchmark print-outs. Terminal screenshots are welcome and treated as imagery (full-bleed mono on Forge).

### Layout rules
- Max content width **840 px** for prose, **1200 px** for benchmark grids.
- Sticky top doc-bar, 56 px, Steam-on-Steam with hairline.
- Footer is one line of mono: `1 dev · 137K LOC · 720+ tests`.

---

## ICONOGRAPHY

PROMETORCH does **not** ship a custom icon font and does not need one. Iconography in the design system follows three rules:

1. **Lucide** is the chosen open-source icon set, used at **1.5-px stroke**, **16 / 20 / 24 px** sizes, current-color stroke, no fill. Lucide's geometric, even-stroke style matches IBM Plex's drawing. Loaded from CDN: `https://unpkg.com/lucide@latest`.
2. **Hardware identifiers** ("VLIW", "CUDA", "FP16", "ONNX", "Эльбрус E8C2") are rendered as **monospace chip tags**, not icons. A chip is `IBM Plex Mono` 12 px, uppercase, `Iron` 1-px border, `2-px` radius, `4 / 8` padding. This is the brand's primary "icon" vocabulary.
3. **Emoji** is used semantically only (📊, ⚠️, ✅, ❌) — see CONTENT FUNDAMENTALS. **🔥** is reserved for the wordmark line and never reused.

If a flow needs an icon Lucide does not have, **substitute the closest Lucide glyph and flag it in a comment**. Do not hand-draw an SVG icon.

**Logo** — heavy pixel-art **PT mark** on a 17×10 cell grid, 2-cell strokes; an eleven-cell pixel flame (ember → orange → spark yellow) burns inside the eye of the **P**. Letters are forge on light and steam on dark; only the flame is coloured. The wordmark **PROMETORCH** is drawn on the same grid (99×10) with the same flame in its first P. Below 34 px width use the **P symbol** (8×10). In one colour the flame becomes a cut-out. Always render with `shape-rendering: crispEdges` at integer pixel multiples of the cell.

- `logo/svg/logo-mark.svg`, `-on-dark.svg`, `-mono-dark.svg`, `-mono-light.svg`
- `logo/svg/logo-wordmark.svg`, same four variants
- `logo/svg/logo-symbol.svg`, same four variants
- `favicon/`

---

## Data provenance

Site numbers come from the public repo (`barometech/PromeTorch`): README, RESULTS.md (A100 re-measured 2026-07-21), BENCH_*.md. Where README and RESULTS disagree (Elbrus GFLOPS 92 % vs 80 % of peak), the site uses RESULTS.md. The NM Card 93.64 % in the README is from an older config; BENCH_NMCARD.md (2026-04-19) confirms 88.94 % as the canonical figure for the current binary. The VLIW cycle diagram on the Elbrus page is illustrative, not a real dump. Repo: https://github.com/barometech/PromeTorch

## Substitutions flagged

- **No repository access at build time.** GitHub fetch is unavailable in this environment. If the repo ships canonical brand assets (logo, color, icon set), they take precedence over what is in this folder. Maintainer: please drop them into `assets/` and tell me which ones to swap in.
- **Fonts.** IBM Plex is loaded from Google Fonts at runtime in `colors_and_type.css`. If you want offline-bundled `.woff2`, the family is open-licensed (OFL) — drop the files into `fonts/` and update the `@font-face` block.
- **Logo.** Variant B (flame in the P), chosen by the maintainer on 2026-12-29. It replaces the earlier flame-over-T wordmark and mark.

---

*See `SKILL.md` for agent-invocation notes.*
