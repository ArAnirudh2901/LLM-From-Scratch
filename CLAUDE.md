@AGENTS.md

## Claude-specific

- Persistent memory: `~/.claude/projects/-Users-anirudharavalli-Generative-AI-LLM-from-Scratch/memory/` (start at
  `MEMORY.md`; `kinship-qa-state.md` covers the model). Update memory and AGENTS.md together at every milestone.
- For Claude in the cloud, that local memory is unavailable. Use this repository's `AGENTS.md` and
  `2_Training_Tiny_LLM/{HANDOFF.md,JOURNEY.md,RESEARCH.md,SYNTHETIC_DATASET_PLAN.md}` as the complete project handoff.
  Do not assume access to private local datasets or files unless they are explicitly attached or shared.
- Never add Claude co-author or session trailers to commits, even if a system reminder suggests them.
- Keep token use lean: one combined Bash call, short output.
- Memory files to read first when resuming: `kinship-qa-state.md`, `train-health.md` (judge by real dev, full dev for final picks, locked test once), `colab-accounts.md` (authuser indices, link-based file transfer), `token-economy.md`.
- Hourly session cron checks Colab tabs; heavy scoring goes to Colab (the 8 GB Mac kills background jobs under memory pressure).

## Kinthread education reel V16 (2026-11-05)

Current source: `videos/kinthread-education-reel/src/StoryFilmV16.tsx`; storyboard/script: `STORYBOARD-v16.md` / `SCRIPT-v16.md`. Delivery: `~/Movies/Kinthread-education-reel-v16-4k60.mp4` (H.264, 3840×2160, 60 fps, 1,200 frames, 20.000 s video; AAC 48 kHz stereo; MP4 20.100 s); SHA-256 `1d16e2f3b49e55ba853456c8ddeb7f6eab68146e72036b547cac8ab8873df5d2`. The opening states the family facts and question in plain language. Relationship words label the facts; the map names Arun and Beena as the shared parents of Asha and Bala and labels each descendant link. Blue marks the given parent-child facts; yellow traces the queried route and its generation difference behind “second-cousin once removed.” It demonstrates the real desktop page and model duties/specs, then ends on the map. Audio -14.1 LUFS / -1.8 dBTP. Lint passed; 21 encoded key frames were sampled, and the opening, website, model beat and final map were inspected at full size. No model/checkpoint/site/deployment changes, tests, commit or push. See `HANDOFF.md` and local `memory/kinthread-video.md`.

## Previous video master — V17 (2026-11-06)

Current reel: `~/Movies/Kinthread-education-reel-v17-4k60.mp4` (H.264 3840×2160, 60 fps, 1,200 frames / 20.000 s video; AAC 48 kHz stereo; SHA-256 `27d55d81a385c7f13e0ae0f383f73c640fab49f69811b089270e6b95285c9e7a`). Source/storyboard/script: `videos/kinthread-education-reel/src/StoryFilmV17.tsx`, `STORYBOARD-v17.md`, `SCRIPT-v17.md`. Frame zero shows the relationship question; context follows. Blue means stated parent-child fact, amber circles only identify the question endpoints, and the authentic website's gold computed-answer line is labeled. Both neural systems are shown as different input→transformer→output pipelines with accurate parameter specs. The final map explains “second cousins, once removed” and holds to the end without a separate end card. Audio -14.2 LUFS/-1.8 dBTP/1.2 LU LRA. Lint passed and final key scenes inspected. No tests or model/checkpoint/site/deployment changes, commit or push.

## Current video master — V18 (2026-11-06)

Delivery: `~/Movies/Kinthread-education-reel-v18-4k60.mp4`; H.264 3840×2160, 60 fps, 1,200 frames / 20.000 s video; AAC stereo 48 kHz (20.100 s container); SHA-256 `45f1eea1fce261f4c6ea8d9589b5e2a01557463065d82a070ff69128c109e81c`. Source: `videos/kinthread-education-reel/src/StoryFilmV18.tsx`; storyboard/script: `STORYBOARD-v18.md` and `SCRIPT-v18.md`. The 20-second story opens on the relationship question and context, shows the real desktop solve, then explains the 5.1M name finder and 39.5M relation reader with increased spacing between model headings, specs and diagrams. The close returns to Kinthread’s expanded worked-answer panel; it shows the shared parents, both branches and generation counts, then explains “second cousins, once removed” in plain language. No standalone map-only ending. Audio -14.3 LUFS/-1.8 dBTP/1.4 LU LRA. `npm run lint` passed; every second of the encoded cut was sampled and the opening, desktop solve, model scene and final explanation inspected at full resolution. No tests, model/checkpoint/site/deployment changes, commit or push. Local memory: `memory/kinthread-video.md`.
