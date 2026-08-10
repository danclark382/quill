# Apple Speech transcription engine

**Date:** 2026-08-10
**Status:** approved

## Problem

quill's only transcription engine, Parakeet, downloads its Core ML models
from huggingface.co (via FluidAudio) on first use. Many corporate networks
block huggingface.co, so on those machines quill records fine but can never
produce a transcript. (Ollama was considered and rejected: Ollama serves
LLMs only — it has no audio transcription capability and its registry hosts
no ASR models.)

## Goal

quill produces transcripts on networks where huggingface.co is blocked,
with no new dependencies and no external services, by adding a second
engine backed by Apple's on-device `SpeechAnalyzer`/`SpeechTranscriber`
(macOS 26+). Model assets download from Apple's servers, which corporate
networks routinely allow.

## Design

### 1. New engine: `Sources/quill/Transcription/AppleSpeechEngine.swift`

- `actor AppleSpeechEngine: TranscriptionEngine` with `name = "apple"` and
  `model = "apple-speechtranscriber-<locale>"` (e.g.
  `apple-speechtranscriber-en-US`), recorded as transcript.json provenance
  exactly like parakeet's.
- All SpeechAnalyzer code sits behind `#available(macOS 26, *)`. quill
  keeps building and running on macOS 15; there the engine's `prepare()`
  throws a clear "apple engine requires macOS 26" error.
- `prepare()`:
  - Choose the locale: `Locale.current` if `SpeechTranscriber` supports
    it, otherwise `en-US`.
  - Ensure model assets are installed via `AssetInventory`; request
    installation if missing (download served by Apple).
- `transcribe(_ audio: URL)`:
  - Same zero-length AVAudioFile probe as ParakeetEngine — an empty track
    must not crash the daemon.
  - Run the file through `SpeechAnalyzer` with a `SpeechTranscriber`
    module configured to report audio time ranges; map each final result
    to a `TranscriptSegment(start:end:text:)`. SpeechTranscriber emits
    sentence-scale results, so no word-grouping pass is needed.
- `release()` drops the analyzer/transcriber references.

### 2. Engine selection and fallback: `TranscriptionCoordinator.preparedEngine()`

- Config `"transcription": { "engine": "apple" }` selects the new engine;
  `"parakeet"` selects parakeet; any unknown value keeps the existing
  warn-and-use-parakeet behavior.
- If the configured engine's `prepare()` throws, log the failure and try
  the other engine before failing the job:
  - parakeet blocked by the network → apple transcribes anyway;
  - apple on macOS 15 → parakeet transcribes anyway.
- transcript.json provenance always records the engine that actually ran.
- Both engines failing to prepare fails the job with both errors in
  transcribe.log — the existing per-job failure path (log, notification,
  queue continues) is unchanged.

### 3. `quill doctor`

`checkTranscription()` becomes engine-aware:

- engine `parakeet`: current FluidAudio cache check, unchanged.
- engine `apple`: warn if not macOS 26 ("apple engine requires macOS 26 —
  parakeet fallback will be used"; a hard fail would abort `quill run`'s
  startup checks even though the fallback works). On macOS 26, report
  whether the speech assets for the chosen locale are installed, with
  remediation "assets download from Apple on first transcription — record
  a short test session first".

### 4. Docs

- README: document `"engine": "apple"` in the Transcription section,
  including the blocked-HuggingFace motivation, and drop/adjust the
  sentence claiming Whisper is the planned fallback.
- Config.swift doc comment: mention both engine values.

## Error handling

Engine failures already flow into the session's transcribe.log and never
block later jobs; this design adds no new failure channels, only the
one-shot cross-engine fallback inside `preparedEngine()`.

## Testing

No test target exists and both engines are thin wrappers over system
frameworks, so verification is end-to-end on macOS 26:

1. Build; set `"engine": "apple"`; delete `transcript.json` from an
   existing session; relaunch quill — `resumePending()` re-transcribes.
   Confirm transcript content and `"engine": "apple"` provenance.
2. Fallback: set `"engine": "parakeet"`, point huggingface.co at
   127.0.0.1 in /etc/hosts (with an empty FluidAudio cache), and confirm
   the session still transcribes via apple with the fallback warning
   logged.
3. `quill doctor` reports sensibly under both engine settings.

## Out of scope

- Ollama integration (cannot transcribe audio).
- HTTP/OpenAI-compatible remote transcription engine.
- Parakeet model sideloading / mirror URLs.
- Per-engine config options beyond the engine name (locale override,
  etc.) — add only when a real need appears.
