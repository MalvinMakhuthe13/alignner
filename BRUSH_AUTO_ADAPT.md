# Brush auto-adapt

Before training, Alignner looks at the graphics adapters, graphics memory, system RAM, CPU threads and free disk space, and picks Brush settings from `src/brush_tiers.json`. Tiers depend on the kind of graphics and its memory, so a new GPU needs no code change.

| Tier | Preset | Steps | Max px | SH | Max splats | Growth stop | Start points |
|---|---|---|---|---|---|---|---|
| igpu | Fast preview | 3,000 | 800 | 0 | 250k | 2,250 | 80k |
| igpu | Balanced | 8,000 | 1024 | 1 | 350k | 6,000 | 120k |
| igpu | Max quality | 15,000 | 1200 | 1 | 500k | 11,250 | 150k |
| entry | Fast preview | 5,000 | 1024 | 1 | 500k | 3,500 | 150k |
| entry | Balanced | 15,000 | 1280 | 2 | 800k | 10,500 | 200k |
| entry | Max quality | 25,000 | 1600 | 2 | 1M | 17,500 | 200k |
| mid | Fast preview | 5,000 | 1280 | 3 | 1M* | 5,000 | 300k |
| mid | Balanced | 30,000 | 1920 | 3 | 2M* | 21,000 | 300k |
| mid | Max quality | 50,000 | 1920 | 3 | 2.5M* | 35,000 | 300k |
| high | Fast preview | 5,000 | 1600 | 3 | 1.5M* | 5,000 | 300k |
| high | Balanced | 30,000 | 1920 | 3 | 5M* | 21,000 | 300k |
| high | Max quality | 50,000 | 2560 | 3 | 6M* | 35,000 | 500k |

\* On mid and high with an NVIDIA card, the existing ceiling from free card memory is kept. The listed cap applies to other cards and after a step down.

- **Tier choice:** cpu = no usable GPU; igpu = integrated or unrecognised graphics; entry = dedicated GPU under 4.5 GB; mid = 4.5 to under 11 GB; high = 11 GB or more. Apple silicon gets entry with 16 GB+ RAM, otherwise igpu. A dedicated GPU wins over integrated graphics.
- **cpu:** points to ⑥ Make splats with "Quick preview". If Auto detected cpu, Brush can still be tried with the igpu settings, in case detection missed a GPU. Picking cpu by hand turns Brush off.
- **RAM:** under 10 GB → resolution ×0.75, splats ×0.6, steps ×0.75. 28 GB or more → splats ×1.25 on igpu only.
- **All tiers:** small photos first at 15% / 20% / 65% of the steps, so full size starts at 35% and growth continues past it. Growth stop follows a hand-edited step count.

## Override

- In the Brush studio (⑤ Export) or Video → splat: **Performance** (Auto or a tier) and **Preset**.
- `ALIGNNER_TIER=igpu` (or `cpu`, `entry`, `mid`, `high`) sets the starting choice.
- To change thresholds or values, copy `src/brush_tiers.json` to `~/.alignner/brush_tiers.json`, or point `ALIGNNER_TIERS` at a copy.
- `python -m src.hw_tier` prints what was detected. `python -m src.brush_run EXPORT --tier auto --preset fast` trains with fitted settings.

## Safety while training

- `--max-splats` is always passed. If a fresh run would start with more points than the cap, Brush is asked to thin them (`--subsample-points`).
- Out of memory, device loss or a hang: Alignner starts again one step lighter (high → mid → entry → igpu, then a lighter igpu preset), at most twice. If that fails too, the last whole save is kept.
- The hang watchdog allows 5–15 minutes without progress depending on the tier, twice that while loading, and more when progress reports come slowly. It is off when Brush's own window is open.
- On cpu, igpu and entry: a warning under 5 GB free RAM, lighter settings under 3 GB at the start, and a stop if free RAM stays under 1 GB for 30 seconds.
- The tier that worked is kept per computer in `~/.alignner/brush_autotier.json`. After a step down, Auto stays there until **Try the full settings again** is pressed.
- With 4 or fewer CPU threads, Brush runs at normal priority and heavy Alignner steps (loading, aligning, dense cloud, previews, CPU splats) wait until it finishes.

## Work folder and disks

Keep working files on an SSD.

- `ALIGNNER_WORKDIR`, or **How your PC is looked after → Folder for working files** in the desktop app, chooses where photos, exports and Brush saves go.
- Otherwise Alignner uses the system temp folder, set by `TEMP` and `TMP` on Windows (`TMPDIR` elsewhere). If that is on a hard disk and Alignner's home is on an SSD with 10 GB free, `~/.alignner/work` is used. Delete old folders there yourself; Windows doesn't clean them.
- `ALIGNNER_HOME` moves Alignner's home (default `~/.alignner`), which holds Brush, its graphics tuning cache and settings.

On Windows, for example: `setx ALIGNNER_WORKDIR C:\AlignnerWork` and `setx ALIGNNER_HOME C:\AlignnerHome`, then restart Alignner.
