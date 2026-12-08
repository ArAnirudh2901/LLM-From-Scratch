# Handoff (2026-10-25 night): continue here with any agent / account

Read in order: this file -> `2_Training_Tiny_LLM/JOURNEY.md` (story, intuition, results, lessons) -> `AGENTS.md`
(handbook + full log) -> `~/Web_Dev/kinthread/MODEL_UPGRADE_PLAN.md` (website). Claude memory (if on this Mac):
`~/.claude/projects/-Users-anirudharavalli-Generative-AI-LLM-from-Scratch/memory/` (MEMORY.md index). On another machine
use the private bundle `~/kinthread_handoff.tgz` (memory, Gemini keys, real questions; never commit or share it).

## Current state (2026-10-29): read this first

- Live: v10-r8p on https://kinthread.pages.dev since 2026-10-27. Real dev 73.9% fair / 77.2% verified; locked test
  68.8% / 72.2% (scored once). Target 85-90%.
- Next: train r9p with Codex: `2_Training_Tiny_LLM/TRAINING_V11_CODEX.md` (a fixed run-book; six Kaggle notebooks in
  `2_Training_Tiny_LLM/colab/r9p/`, run from Kinthread-llm-model `main`; decisions computed, locked test only after
  the owner writes "approve locked").
- Since 2026-10-26: dev traces and flag replay, balanced and detour training data, the gauntlet and twisted set,
  locked test v2, exam-pattern mining (details: `2_Training_Tiny_LLM/HANDOFF.md`, sections 2026-10-28 and 2026-10-29).
- Website `main`: v10 decoder parity fix and the pasted text read as written (runtime e881499ef517); not deployed.
- Branches: only `main` in all three repos.
- The sections below are history.

## Was running 2026-10-25 (finished; final selection on 2026-10-26)
- r8-final: notebook `notebookf6d1e34e7f` version 6 (causal reader). r8p-final: `notebook99ae0586bd` version 7
  (prefix-LM). Same data/code: per-type balanced `data/mix_r8` (build_mix.py), no-relation rows, leak guard, OOM
  fallback. Started ~2026-10-25 20:00 IST, ~4 h each. Output: `runs/v10-r8[p]/best.pt`, `real_dev.json`,
  `construction_suite.json`. A notebook shows "Successful" even if training crashed: read its log.
- Earlier results (old 573 dev subset, adaptive+hybrid): r7 72.9, r8 v5 73.5, r8p v5 74.3 (best so far).
- Kaggle GPU quota 30 h/week: ~17.6 h left before these runs, ~8.6 h after (the final run needs ~7 h).

## Next steps (exact)
1. When both runs finish: open notebook `notebookf8798397a0` (inputs already: private dataset
   `kinthread-real-questions`, r8 and r8p outputs) -> File > Import Notebook > Link:
   `https://raw.githubusercontent.com/ArAnirudh2901/Kinthread-llm-model/v9-reader/colab/final_kaggle.ipynb` -> OK ->
   Settings > Accelerator = GPU T4 x2 -> Save Version > Save & Run All. It fetches r8p v5, r8p v7, r8 v6 by version
   (kagglehub), picks the checkpoint on the full real dev, trains the verifier, sweeps boosters on dev, scores the
   locked test once for the pick and for r7, writes `/kaggle/working/FINAL.json` (~7 h).
2. Read FINAL.json (checkpoint, flags, locked_test fair/verified, improvement over r7). Put the numbers in
   JOURNEY.md (timeline "final" row) and AGENTS.md handoff log.
3. Release: download the winner `best.pt` (+ verifier.json if picked) from the Kaggle output, split
   (`split -b 90m best.pt best.pt.part-`; `shasum -a 256 best.pt > best.pt.sha256`), commit to Kinthread-llm-model
   `runs/<final>/`, set the chosen flags as defaults in `eval/run_real.py`/`kinlogic/exam.py`.
4. Website: follow `MODEL_UPGRADE_PLAN.md` (model downloads to the device; Cloudflare Pages only serves files).

## Rules that must hold
- Own from-scratch model only; fp32; no quantization/distillation; scraped real questions are evaluation only; locked
  test scored once for selection; decide on the full dev, never a subset.
- Commits authored by the owner (git config in repo); never add Claude co-author/session trailers. Push the model
  repo as the owner's GitHub account (see AGENTS.md "Owner's hard rules"); never act as another gh account.
- Never type passwords or create accounts; secrets (Gemini keys) only in `~/.config/kinthread/*.env`, never printed.
- Heavy jobs on Kaggle/Colab, not the 8 GB Mac. Keep tool calls and replies short (owner's usage limit).

## Update 2026-10-26
Final pick is v10-r8p step 6,000; the selected Kaggle checkpoint and `/Users/anirudharavalli/Downloads/best.zip` are byte-identical (SHA-256 `38c289d351d6517b5cde1bc9fb64ea97bd33eee193639d6351edda52fdfd7a52`). Full-dev winner: `all` boosters; 73.9% fair / 77.2% verified on dev and 68.8% / 72.2% on the locked test (scored once). See the new latest entry in AGENTS.md and the final row in JOURNEY.md.

Website migration started in `~/Web_Dev/kinthread`: canonical code now has `export_reader_web.py`, whose smoke export gave 39.50M exact-fp32 weights (158.0 MB raw, 126.1 MB gzip). Website is still v8; the v10 reader WASM and Pyodide pipeline are not integrated into its answer path. Website runtime added low/balanced/high hardware tiers; `bun run check` passed (130 tests and static build). Continue `MODEL_UPGRADE_PLAN.md`; do not deploy until end-to-end parity/device budgets pass.

## Update 2026-10-26 (v10 browser runtime prototype)
Canonical source now includes `web/reader_engine.c`, `web/reader.js`, SIMD/scalar WASM build targets, and PyTorch golden scripts. A one-prompt test covers v10 prefix attention, cached next-token decode, tied logits, copy keys and mixed vocabulary/copy probabilities; both WASM builds are within 1.15e-5 max absolute difference. This is only a numerical smoke test, not 50-prompt parity or a website integration. The website still serves v8. Continue its `MODEL_UPGRADE_PLAN.md`; low-power hardware tiers in the site currently cap threads/download concurrency, while v10 bounded-search behavior still needs implementation and a measured quality/latency decision. Do not deploy until the Pyodide/question pipeline, browser parity, memory, and real Chrome phone checks pass.

## 2026-10-26 website release verification
Kinthread's v8 release/update integrity flow was verified in local Chrome: successful replacement and inference, rejection
of a same-size corrupted model part while keeping the previous install, and startup blocking on a release-manifest
mismatch. The notice was checked in dark/light themes; a mobile viewport was not separately tested. Website
`bun run check` passed (134 tests, lint, static build). The site remains v8 because full v10 grammar/beam + `kinlogic` + exam
answer parity is not integrated. Details: `~/Web_Dev/kinthread/MODEL_UPGRADE_PLAN.md`. No deploy, commit, or push.

## 2026-10-26 export follow-up
`export_reader_web.py` ran against `Kinthread-llm-model/runs/v10-r8p-final/best.pt` with `FINAL.json`, `verifier.json`, and `runs/names-v1/name_table.tsv.gz`, writing `/tmp/kinthread-v10-final`. Manifest generated; files are not committed or synced to the site. The site's low-power concurrency changes were deployed with v8 to Cloudflare preview/deployment `https://af2acf01.kinthread.pages.dev`; v10 remains pending full browser pipeline parity.

## 2026-10-26 parity follow-up
`web/test/make_reader_parity.py` and `test_reader_parity_50.mjs` cover 50 deterministic generated prompts (13–101 tokens, mixed kinds). Both scalar and SIMD C/WASM builds pass against PyTorch: worst errors prefix 2.86e-5, decode 1.38e-5, logits 1.53e-5, copy keys 2.38e-5, mixed probabilities 7.82e-5; log-prob tail 2.27e-4. Still pending JS wrapper, shared beam slots, longer real prompts, full answer pipeline and low-power latency.

Follow-up: the same 50 prompts now pass through `ReaderWasm` JS wrapper (prefill, dynamic KV growth, one cached decode), both SIMD and scalar; maximum log-prob difference 2.27e-4 and probability difference 7.82e-5. This closes wrapper-level primitive coverage only, not beam search or answer output.

## Kinthread education reel (2026-11-04)

- 2026-11-04 (Kinthread video delivery): redesigned the education reel in `LLM_from_Scratch/videos/kinthread-education-reel`, delivered as `~/Movies/Kinthread-education-reel-v2.mp4` (2160×3840, 30 fps, 600 frames, 20 s, 48 kHz stereo; SHA-256 `b753ad37a48fd4ceaf9cb838246708e9d9f473a087ab6a673eb9511f8807ec22`). It presents the scratch-built 39.5M fp32 model and the official r15 locked result (477/689 = 69.2%). Openverse CC0 music and recorded effects; no VO. Earshot: 23/23 metrics in range, no critical/major issues; NullMotion contains the final film and eight synced section drafts. No model/checkpoint/site changes, commit, or push.

## Kinthread education reel follow-up (2026-11-04)

- 2026-11-04 (Kinthread education reel v3, final): completed the 20-second landscape 4K master in `LLM_from_Scratch/videos/kinthread-education-reel`, delivered as `~/Movies/Kinthread-education-reel-v3.mp4` (3840×2160, 30 fps, 600 frames, AAC 48 kHz stereo; SHA-256 `f2847b31fec1427e935dbb669c71c51822ae17f6e833438dbb7b06f2bf6817eb`). It demonstrates the current desktop workbench, four evidence links, answer path, and the from-scratch model build. Openverse-discovered Freesound CC0 score plus seven recorded, event-linked cues; real-sfx verifies 7/7 cues with 0 dB mono loss and passes (lowest axis 8.3/10); Earshot: 20/23 metrics in range, 0 critical/major, realness 0.95. Final mix -14.1 LUFS / -1.7 dBTP. Chrome verified the live page and music license. No model/checkpoint, website, or deployment changes; no commit or push.

## Kinthread education reel V6 (2026-11-05)

- Current delivery: `~/Movies/Kinthread-education-reel-v6-4k60.mp4`, 20.0 s, H.264 3840×2160, 60 fps / 1,200 frames, AAC 48 kHz stereo; SHA-256 `c9b4f6c2e4bc8295838adfa9923311481a4b02b81a7ff4de787ac12b4085f7be`. Mastered audio measured -16.4 LUFS integrated / -1.3 dBTP.
- Remotion source: `videos/kinthread-education-reel/src/StoryFilmV6.tsx`; final project output `videos/kinthread-education-reel/out/kinthread-20s-4k60-v6-final.mp4`; V6 creative/timeline in `STORYBOARD-v6.md`. V6 shows the learner's “why” problem before the question, a live desktop solve, the four relevant evidence links, model/build facts, and ends on the same real solved desktop page. No voiceover or logo/tagline end card.
- Music replaced with Openverse-discovered Freesound 388321, “Ambient Documentary Build up” by tyops, CC BY 4.0; required credit and source in `videos/kinthread-education-reel/CREDITS.md`. Local audio description returned “classical” and “quiet ambient”; this is a model description, not human audition. User should listen to final playback for musical-style approval. SFX are real Freesound recordings.
- `npm run lint` passed. Remotion still frames inspected at the hook, story, desktop solve, website explanation, model proof and closing page. The live capture was transcoded from full-range H.264 to browser-compatible yuv420p H.264. No tests were added/run. No model, website, or deployment changes; no commit or push.

## Kinthread education reel V7 (2026-11-05)

- Delivery: `~/Movies/Kinthread-education-reel-v7-4k60.mp4`, 20.0 s video, H.264 3840×2160, 60 fps / 1,200 frames, AAC stereo at 48 kHz; SHA-256 `86df5683b61f0f75682077bc529066f5f59e26f980a698a1da6a83f6c9e00dc6`. Mastered audio measures -16.4 LUFS / -1.5 dBTP.
- V7 preserves V6 through its live solve and answer map (first 12.2 s). New ending removes all “built from scratch” language and model-size/training statistics; it explains local browser inference, story privacy, offline availability and no account, then invites the viewer to try `kinthread.pages.dev`. The solved website stays visible in the final frame.
- Source: `videos/kinthread-education-reel/src/StoryFilmV7.tsx`. Storyboard: `videos/kinthread-education-reel/STORYBOARD-v7.md`; V7 checks in `GATES.md`. Existing CC BY 4.0 music and CC0 recorded effects remain, with credit in `CREDITS.md`.
- Verified these product statements by inspecting the live site in Chrome. The first export had an opaque ending background that covered the film before 12.2 s; corrected its opacity and re-rendered. Extracted frames from the final encoded MP4 at 1.0, 3.5, 7.0, 13.3, 16.0 and 19.0 s; hook, story, live solution, privacy scene, CTA transition and end frame all appear. `npm run lint` passed. No project test suite run. Music not human-auditioned. No model, site, or deployment changes; no commit or push.

## Kinthread education reel V8 (2026-11-05)

- Delivery: `~/Movies/Kinthread-education-reel-v8-4k60.mp4`, 20.0 s video, H.264 3840×2160, 60 fps / 1,200 frames, AAC stereo at 48 kHz; SHA-256 `7730a6cfdd28602042aa4da00c264e4c69e706030b417b96f7df48bfc80b7d71`. Audio measured -16.4 LUFS / -1.5 dBTP.
- User review identified overlapping privacy/CTA copy, a static middle and abrupt ending. V8 moves the proof beat slightly earlier, adds an ordered blue emphasis on the four existing relation labels, gives privacy and CTA separate timed beats, lets the CTA resolve before the website expands, keeps the footer clear of page controls, and fades picture/music together to the website's deep-green background.
- Source: `videos/kinthread-education-reel/src/StoryFilmV7.tsx`; shot plan: `STORYBOARD-v8.md`; final output: `videos/kinthread-education-reel/out/kinthread-20s-4k60-v8-final.mp4`. Existing music and recorded cues are unchanged.
- `npm run lint` passed. Inspected final encoded frames at 13.8, 14.7, 15.6, 16.2, 16.8, 17.8, 18.8 and 19.85 seconds. No tests run. No model/site changes, deployment, commit or push.

## Kinthread education reel V9 (2026-11-05)

- Added the user's requested small LLM detail in the privacy beat: “LLM reads the story into facts; the solver derives the link.” It stays secondary to the user benefit and is gone before the CTA; no “built from scratch” claim was added.
- Delivery: `~/Movies/Kinthread-education-reel-v9-4k60.mp4`, 20.0 s, H.264 3840×2160, 60 fps / 1,200 frames, AAC stereo 48 kHz; SHA-256 `5e94d83c263edfa79caedccebb710f1e7a483ab0bfa120031fdc4dbfd3e2d34f`. Audio -16.4 LUFS / -1.5 dBTP.
- `npm run lint` passed; inspected final encoded frames around the note and prior V8 continuity/ending checks. No project tests, model/site changes, deployment, commit or push. V9 source: `videos/kinthread-education-reel/src/StoryFilmV7.tsx`; shot note: `STORYBOARD-v9.md`.

## Kinthread education reel V11 — 2026-11-05

- Current master: `~/Movies/Kinthread-education-reel-v11-4k60.mp4`, landscape H.264 3840×2160, 60 fps, 1,200 frames, 20.0 s, AAC 48 kHz stereo; SHA-256 `c85b52d10dc5c11497b74fc0f6de8d1faa2eefa203f1fd9d50c3c72ed91a2573`.
- V11's connected arc is answer hook → missing explanation → complex five-person story → names as entity IDs → explicit relation-reader facts → solver graph → real desktop site demo in the middle → exact two-model specs → a resolved network mark. The website does not appear in the closing. No VO, personal “built from scratch” claim, CTA or URL.
- Verified model facts: relation reader 39,497,985 fp32 parameters (39.5M), 16 layers / 6 heads; name finder 5,123,072 fp32 parameters (5.1M), 4 layers / 4 heads. The exact solver derives the relationship from the reader's facts.
- Openverse-discovered Freesound “Dramatic Action” by tyops, CC BY 4.0; ten distinct real CC0 recordings are event-matched. Real-SFX critique PASS: hook/sync/pacing/variety/hierarchy/headroom/mono all 10/10. Audio master -14.2 LUFS / -1.5 dBTP. `npm run lint` passed; final encoded answer-demo and model-spec frames checked. No tests run. No model/site/deployment changes, commit or push.

## Kinthread education reel V12 — 2026-11-05

- Current master: `~/Movies/Kinthread-education-reel-v12-4k60.mp4`; H.264 3840×2160, 60 fps, 1,260 frames (21.013 s video), AAC stereo 48 kHz; SHA-256 `7b0e78641dd45aff3deb35c23565220e5efa6bc7c11d37d096ce30c5d97f5f76`.
- Re-audited the entire encoded cut. Fixed first-frame hook visibility, reader-to-solver handoff, solver edge timing, live-site entrance and capture crop, solved-state hold, website-to-specs copy collision, and final picture/audio fade. The site appears only in the middle; ending holds the complete five-person derivation with no website, URL, CTA, logo card, VO or final sting.
- Demonstration: Asha/Nila/Dev/Ravi/Mohan chain; Meera's true fact is irrelevant. The correct answer is Asha is Mohan's great-great-granddaughter. Verified specs: relation reader 39,497,985 fp32 parameters (39.5M), 16 layers / 6 heads; name finder 5,123,072 fp32 (5.1M), 4 layers / 4 heads.
- Music is Openverse-discovered Freesound “Epic Trailer Background Music” by Migfus20 (CC BY 4.0; attribution in `CREDITS.md`), phase-aligned at source 28.36 s and cut to 110 BPM. Final audio -14.0 LUFS / -1.8 dBTP. Local Earshot full critique: launch-grade, 22/22 metrics in range, zero critical/major; tempo 110 BPM (reference p10–p90 115–136, unscored). This is model-based, not a human listening verdict.
- `npm run lint` passed. Encoded frames checked at 0–0.5 s, every half-second throughout, and around solver/site/specs/ending transitions. ffprobe confirms UHD 4K / 60 fps / 1,260 frames. No tests run, model/checkpoint/site change, deployment, commit or push.
- Source: `videos/kinthread-education-reel/src/StoryFilmV12.tsx`; storyboard/script `STORYBOARD-v12.md`, `SCRIPT-v12.md`; Remotion output `out/kinthread-21s-v12-final.mp4`; audio ledger `audio/cues-v12.json`.
- 2026-11-05 (Kinthread education reel V13): completed the corrected 20-second landscape film, delivered at ~/Movies/Kinthread-education-reel-v13-4k60.mp4; H.264 3840×2160, 60 fps, 1,200 video frames / 20.000 s, AAC 48 kHz stereo (container 20.100 s due to AAC frame padding), SHA-256 d18c4df1b55289b2584c5522feab6ed9cdd0ee3256b35fa835db1b08a3910e59. It uses a nine-person, five-generation, two-branch story and asks how Gita is related to Farah; the live v10-r15 website returns “Gita is Farah’s second-cousin once removed.” The authentic map export reveals only after the on-screen Solve click; the final shot is the completed map and answer, with no website. Middle model beat gives 39.5M relation-reader parameters (16 layers / 6 heads), 5.1M name-finder parameters, exact FP32 and local browser inference. Final mix -14.1 LUFS / -1.7 dBTP; music fades beneath the held ending. npm run lint passed; frames and encoded properties audited. No tests, model/checkpoint/site edits, deployment, commit or push. Source, storyboard, script, attribution and audio audit are in videos/kinthread-education-reel/ (src/StoryFilmV13.tsx, STORYBOARD-v13.md, SCRIPT-v13.md, CREDITS.md, audio/timeline-v13.json, audio/critique-v13.json).
- 2026-11-05 (Kinthread education reel V14): revised the opening per review. Frame 0 shows “How is Gita related to Farah?” alone; after it clears, “Nine people. Five generations.” appears. The endpoint names sit beneath a continuous blue arc that meets the visible central question node; removed the extra bottom caption, corrected spacing, and fixed a brief headline/story-heading overlap found in the encoded-frame audit. Final delivery: ~/Movies/Kinthread-education-reel-v14-4k60.mp4, H.264 3840×2160, 60 fps, 1,200 frames / 20.000 s video, AAC 48 kHz stereo (20.100 s container), SHA-256 3a813b4525811e76bd0c1723a09d45ff7240cc8e68d6242ba8890185a28e0850. The answer remains “Gita is Farah’s second-cousin once removed”; authentic site map appears only after Solve. Existing audio retained; master output -14.2 LUFS / -1.8 dBTP. npm run lint passed; opening, handoff and ending frames audited. No tests or product/model/checkpoint/site/deployment/commit/push changes. Source/story/script: videos/kinthread-education-reel/src/StoryFilmV14.tsx, STORYBOARD-v14.md, SCRIPT-v14.md.
- 2026-11-05 (Kinthread education reel V15): current master `~/Movies/Kinthread-education-reel-v15-4k60.mp4`; H.264 3840×2160, 60 fps, 1,200 frames / 20.000 s video, AAC stereo 48 kHz; SHA-256 `20fd4e10da66b1abacaff9fac36c2f45e728d3fb2e17ca44882ab581fb0f8269`. The first frame now states the full setup (“Arun and Beena are parents of Asha and Bala”), labels both descendant branches, and shows “How is Gita related to Farah?” at the same time. The continuous story leads through the actual desktop Kinthread demo, the 5.1M-parameter name finder and 39.5M-parameter relation reader (16 layers, 6 heads, FP32), then resolves to the correct “second-cousin once removed” map. Final shot is the completed map and answer, with no website. Audio master measured -14.2 LUFS / -1.8 dBTP. `npm run lint` passed; opening, scene handoffs, live demo and encoded ending inspected. No tests or model/checkpoint/site/deployment changes, commit or push. Source/storyboard/script: `videos/kinthread-education-reel/src/StoryFilmV15.tsx`, `STORYBOARD-v15.md`, `SCRIPT-v15.md`.
- 2026-11-05 (Kinthread education reel V16, viewer-first revision): current master `~/Movies/Kinthread-education-reel-v16-4k60.mp4`; H.264 3840×2160, 60 fps, 1,200 frames / 20.000 s video, AAC stereo 48 kHz; SHA-256 `1d16e2f3b49e55ba853456c8ddeb7f6eab68146e72036b547cac8ab8873df5d2`. The first frame gives the full family setup and question in plain language; all descendant links explicitly say daughter/son, so no viewer must infer what arrows mean. The map labels Arun and Beena as the shared parents of Asha and Bala, and labels every descendant link mother/father. The same story continues through the real desktop Kinthread demonstration and a plain-language explanation of both models and their specs, then ends on a map that explains second cousins and “once removed.” Final audio -14.1 LUFS / -1.8 dBTP. `npm run lint` passed; 21 encoded key frames were sampled, and the opening, map, website, model beat and final frame were inspected at full size. No model/checkpoint/site/deployment changes, tests, commit or push. Source/storyboard/script: `videos/kinthread-education-reel/src/StoryFilmV16.tsx`, `STORYBOARD-v16.md`, `SCRIPT-v16.md`.
- 2026-11-05 (Kinthread education reel V16 final clarity pass): added the on-map label identifying Arun and Beena as Asha and Bala’s shared parents. Re-rendered and mastered the full 20-second 4K/60 film; the delivered Movies copy SHA-256 is `1d16e2f3b49e55ba853456c8ddeb7f6eab68146e72036b547cac8ab8873df5d2`. Verified H.264 3840×2160, 60 fps, 1,200 frames, AAC 48 kHz stereo; audio measures -14.1 LUFS / -1.8 dBTP. Lint passed; 21 key frames sampled and key scenes checked full size. No tests, model/site/deployment changes, commit or push.

- 2026-11-05 (Kinthread education reel V16 final audio/delivery verification): final master `~/Movies/Kinthread-education-reel-v16-4k60.mp4` and `out/kinthread-20s-v16-4k60-master.mp4` are byte-identical (SHA-256 `1d16e2f3b49e55ba853456c8ddeb7f6eab68146e72036b547cac8ab8873df5d2`). H.264 UHD 3840×2160, 60 fps, 1,200 frames / 20.000 s video; AAC stereo 48 kHz (20.100 s container). Replaced the weaker bed with the CC BY 4.0 “Dramatic Action” excerpt, added a deeper recorded whoosh at frame 955, and ducked music at both major handoffs. Final measurement: -14.1 LUFS integrated, -1.8 dBTP, 2.0 LU LRA. Local Earshot comparative/critique checks are model-based only; no human audition. `npm run lint` passed; 21 encoded key frames sampled, key scenes inspected full size. No tests, model/site/deployment changes, commit or push. See video project `README.md`, `STORYBOARD-v16.md`, `SCRIPT-v16.md`, `CREDITS.md`, and `audio/cues-v16.json`.

- 2026-11-06 (Kinthread education reel V17): delivered `~/Movies/Kinthread-education-reel-v17-4k60.mp4`, H.264 3840×2160, 60 fps, 1,200 video frames / 20.000 s, AAC stereo 48 kHz (container 20.100 s), SHA-256 `27d55d81a385c7f13e0ae0f383f73c640fab49f69811b089270e6b95285c9e7a`. The question is fully visible on frame zero, followed by the context. The designed map reserves blue for given parent-child facts and amber for the two question endpoints; the website's gold computed-answer connector is captioned. Two distinct input-to-transformer-to-output diagrams show the name finder (5.1M; 4 layers/4 heads) and relation reader (39.5M; 16 layers/6 attention heads/FP32). The final map explains shared ancestors and the generation difference; no separate end card. Audio -14.2 LUFS/-1.8 dBTP/1.2 LU LRA. `npm run lint` passed; final encoded opening, website, model scene and ending inspected. No tests or model/checkpoint/site/deployment changes, commit or push. See `videos/kinthread-education-reel/{README.md,STORYBOARD-v17.md,SCRIPT-v17.md,CREDITS.md,audio/cues-v17.json}`.
- 2026-11-06 (Kinthread education reel V18): delivered `~/Movies/Kinthread-education-reel-v18-4k60.mp4`, H.264 3840×2160, 60 fps, 1,200 video frames / 20.000 s, AAC stereo 48 kHz (container 20.100 s), SHA-256 `45f1eea1fce261f4c6ea8d9589b5e2a01557463065d82a070ff69128c109e81c`. The existing question, context and live desktop solve remain. Model title/spec headers now have clear separation and more room before the transformer diagrams. Replaced the map-only ending with the website’s expanded worked-answer panel: shared parents and source sentence, labeled 3- and 4-generation branches, and explicit explanation of “second cousins” and “once removed.” Audio -14.3 LUFS/-1.8 dBTP/1.4 LU LRA. `npm run lint` passed; the final encoded cut was sampled once per second and key scenes inspected at full resolution. No tests or model/checkpoint/site/deployment changes, commit or push. Source/storyboard/script/cues: `videos/kinthread-education-reel/{src/StoryFilmV18.tsx,STORYBOARD-v18.md,SCRIPT-v18.md,audio/cues-v18.json}`.
