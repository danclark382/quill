# Apple Speech Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an `"apple"` transcription engine (SpeechAnalyzer/SpeechTranscriber, macOS 26+) so quill transcribes on networks that block huggingface.co, with automatic cross-engine fallback.

**Architecture:** A second `TranscriptionEngine` conformer alongside `ParakeetEngine`, selected by the existing `transcription.engine` config key in `TranscriptionCoordinator.preparedEngine()`, which gains one-shot fallback to the other engine when the configured one fails to prepare. `quill doctor` becomes engine-aware.

**Tech Stack:** Swift 6 / SwiftPM, Apple Speech framework (`SpeechAnalyzer`, `SpeechTranscriber`, `AssetInventory` — macOS 26 SDK), AVFoundation, `OSAllocatedUnfairLock` (os).

**Spec:** `docs/superpowers/specs/2026-08-10-apple-speech-engine-design.md`

## Global Constraints

- Deployment target stays `.macOS(.v15)`; all macOS-26-only API sits behind `#available(macOS 26.0, *)`. quill must still build and run on macOS 15.
- Building requires the macOS 26 SDK (Xcode 26 toolchain). Verify with `swift build 2>&1 | tail -5` after every task.
- No new SwiftPM dependencies; no new frameworks beyond `Speech` and `os`.
- Exact identifiers: engine names `"parakeet"` and `"apple"`; model string `"apple-speechtranscriber-<bcp47 locale>"` (e.g. `apple-speechtranscriber-en-US`).
- Swift 6 strict concurrency is on — protocol properties `name`/`model` must be satisfied `nonisolated`.
- There is no test target and both engines are thin wrappers over system frameworks (per spec): the per-task gate is a clean `swift build`; behavioral verification is Task 5's end-to-end pass. Do not add a test target.
- Work happens on the existing `apple-speech-engine` branch.

---

### Task 1: AppleSpeechEngine

**Files:**
- Create: `Sources/quill/Transcription/AppleSpeechEngine.swift`

**Interfaces:**
- Consumes: `TranscriptionEngine` protocol and `TranscriptSegment` from `Sources/quill/Transcription/TranscriptionEngine.swift` (unchanged).
- Produces: `actor AppleSpeechEngine: TranscriptionEngine` with `nonisolated name: String == "apple"`, `nonisolated model: String`, `prepare()`, `transcribe(_: URL) -> [TranscriptSegment]`, `release()`. Also `@available(macOS 26.0, *) static func resolveLocale() async throws -> Locale` (reused by Task 3's doctor check).

- [ ] **Step 1: Write the engine**

Create `Sources/quill/Transcription/AppleSpeechEngine.swift`:

```swift
import AVFoundation
import Foundation
import Speech
import os

/// Apple's on-device SpeechAnalyzer/SpeechTranscriber (macOS 26+). Model
/// assets download once from Apple's servers — the engine of choice on
/// networks that block huggingface.co, where parakeet can never fetch its
/// models. Quality is below parakeet but needs nothing beyond the OS.
actor AppleSpeechEngine: TranscriptionEngine {
    enum EngineError: Error, CustomStringConvertible {
        case unsupportedOS
        case notPrepared
        case noSupportedLocale
        case unreadableAudio(URL, Error?)

        var description: String {
            switch self {
            case .unsupportedOS:
                return "apple engine requires macOS 26"
            case .notPrepared:
                return "apple engine used before prepare()"
            case .noSupportedLocale:
                return "SpeechTranscriber supports neither the system locale nor en-US"
            case .unreadableAudio(let url, let e):
                return "unreadable or empty audio \(url.lastPathComponent)"
                    + (e.map { ": \($0)" } ?? "")
            }
        }
    }

    nonisolated let name = "apple"

    // The locale is resolved asynchronously in prepare(), but the protocol
    // requires `model` to be readable nonisolated — bridge with a lock.
    private nonisolated let localeID = OSAllocatedUnfairLock<String?>(initialState: nil)
    nonisolated var model: String {
        "apple-speechtranscriber-\(localeID.withLock { $0 } ?? "unresolved")"
    }

    func prepare() async throws {
        guard #available(macOS 26.0, *) else { throw EngineError.unsupportedOS }
        let locale = try await Self.resolveLocale()
        localeID.withLock { $0 = locale.identifier(.bcp47) }
        // Assets install system-wide; the transcriber instance only tells
        // AssetInventory what to fetch.
        let transcriber = SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [],
            attributeOptions: [.audioTimeRange]
        )
        if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
            try await request.downloadAndInstall()
        }
    }

    /// The system locale if SpeechTranscriber supports it, else en-US.
    @available(macOS 26.0, *)
    static func resolveLocale() async throws -> Locale {
        let supported = await SpeechTranscriber.supportedLocales
        let current = Locale.current
        if let match = supported.first(where: {
            $0.identifier(.bcp47) == current.identifier(.bcp47)
        }) { return match }
        if let english = supported.first(where: { $0.identifier(.bcp47) == "en-US" }) {
            return english
        }
        throw EngineError.noSupportedLocale
    }

    func transcribe(_ audio: URL) async throws -> [TranscriptSegment] {
        guard #available(macOS 26.0, *) else { throw EngineError.unsupportedOS }
        guard let id = localeID.withLock({ $0 }) else { throw EngineError.notPrepared }

        // Same guard as ParakeetEngine: an empty track raises an uncatchable
        // ObjC exception inside AVFoundation and takes the daemon down.
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: audio)
            guard file.length > 0 else { throw EngineError.unreadableAudio(audio, nil) }
        } catch let error as EngineError {
            throw error
        } catch {
            throw EngineError.unreadableAudio(audio, error)
        }

        // Fresh transcriber + analyzer per file: assets are already
        // installed, and per-file instances mean no decoder state leaks
        // between tracks.
        let transcriber = SpeechTranscriber(
            locale: Locale(identifier: id),
            transcriptionOptions: [],
            reportingOptions: [],
            attributeOptions: [.audioTimeRange]
        )
        let analyzer = SpeechAnalyzer(modules: [transcriber])

        // Results must be consumed while the analyzer feeds, or it stalls.
        async let segments = Self.collectSegments(from: transcriber)
        if let lastSample = try await analyzer.analyzeSequence(from: file) {
            try await analyzer.finalizeAndFinish(through: lastSample)
        } else {
            await analyzer.cancelAndFinishNow()
        }
        return try await segments
    }

    @available(macOS 26.0, *)
    private static func collectSegments(
        from transcriber: SpeechTranscriber
    ) async throws -> [TranscriptSegment] {
        var out: [TranscriptSegment] = []
        for try await result in transcriber.results where result.isFinal {
            let text = String(result.text.characters)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }

            // SpeechTranscriber emits sentence-scale results; the segment
            // span is the union of its runs' audio time ranges.
            var start: TimeInterval?
            var end: TimeInterval?
            for run in result.text.runs {
                guard let range = run.audioTimeRange else { continue }
                start = min(start ?? range.start.seconds, range.start.seconds)
                end = max(end ?? range.end.seconds, range.end.seconds)
            }
            out.append(TranscriptSegment(
                start: start ?? 0,
                end: end ?? start ?? 0,
                text: text
            ))
        }
        return out
    }

    func release() async {
        localeID.withLock { $0 = nil }
    }
}
```

- [ ] **Step 2: Build**

Run: `swift build 2>&1 | tail -5`
Expected: `Build complete!`

If the SDK's actual API surface differs from the above (these are macOS 26 APIs; exact result/attribute names may have shifted between seeds), fix forward against compiler errors — the shape to preserve: resolve locale → ensure assets via `AssetInventory` → per-file `SpeechAnalyzer.analyzeSequence(from:)` with concurrent consumption of `transcriber.results` → map final results (text + audio time range) to `TranscriptSegment`.

- [ ] **Step 3: Commit**

```bash
git add Sources/quill/Transcription/AppleSpeechEngine.swift
git commit -m "feat: apple speech engine (SpeechAnalyzer, macOS 26)"
```

---

### Task 2: Engine selection + cross-engine fallback

**Files:**
- Modify: `Sources/quill/Transcription/TranscriptionCoordinator.swift:143-155` (`preparedEngine()`)

**Interfaces:**
- Consumes: `AppleSpeechEngine()` from Task 1; existing `ParakeetEngine()`.
- Produces: unchanged coordinator API. New private `struct EnginePreparationError` inside the file.

- [ ] **Step 1: Replace `preparedEngine()`**

In `Sources/quill/Transcription/TranscriptionCoordinator.swift`, replace the existing `preparedEngine()` (lines 143–155) with:

```swift
    /// Build and prepare the configured engine; on failure, try the other
    /// one before giving up — a blocked huggingface.co shouldn't cost the
    /// user a transcript when the apple engine can still run (and apple on
    /// macOS 15 falls back to parakeet the same way). transcript.json
    /// provenance records whichever engine actually ran.
    private func preparedEngine() async throws -> TranscriptionEngine {
        if let engine { return engine }
        let configured = Config.transcriptionEngine()
        if configured != "parakeet" && configured != "apple" {
            warn("unknown transcription engine \"\(configured)\" — using parakeet")
        }
        let primary: TranscriptionEngine =
            configured == "apple" ? AppleSpeechEngine() : ParakeetEngine()
        do {
            try await primary.prepare()
            engine = primary
            return primary
        } catch let primaryError {
            let fallback: TranscriptionEngine =
                primary.name == "apple" ? ParakeetEngine() : AppleSpeechEngine()
            warn("engine \(primary.name) failed to prepare (\(primaryError)) — trying \(fallback.name)")
            do {
                try await fallback.prepare()
                engine = fallback
                return fallback
            } catch let fallbackError {
                throw EnginePreparationError(
                    primaryName: primary.name, primaryError: primaryError,
                    fallbackName: fallback.name, fallbackError: fallbackError
                )
            }
        }
    }

    private func warn(_ message: String) {
        FileHandle.standardError.write(Data("warning: \(message)\n".utf8))
    }
```

- [ ] **Step 2: Add the error type**

At file scope in the same file (next to `SessionMeta`, after the `TranscriptionCoordinator` actor's closing brace), add:

```swift
/// Both the configured engine and its fallback failed to prepare. Carries
/// both causes so transcribe.log shows the whole story.
private struct EnginePreparationError: Error, CustomStringConvertible {
    let primaryName: String
    let primaryError: Error
    let fallbackName: String
    let fallbackError: Error

    var description: String {
        "\(primaryName) failed: \(primaryError); "
            + "\(fallbackName) fallback failed: \(fallbackError)"
    }
}
```

- [ ] **Step 3: Build**

Run: `swift build 2>&1 | tail -5`
Expected: `Build complete!`

- [ ] **Step 4: Commit**

```bash
git add Sources/quill/Transcription/TranscriptionCoordinator.swift
git commit -m "feat: engine selection via config + cross-engine prepare fallback"
```

---

### Task 3: Engine-aware `quill doctor`

**Files:**
- Modify: `Sources/quill/Doctor.swift:81-98` (`checkTranscription()`), plus imports at `Sources/quill/Doctor.swift:1-3`

**Interfaces:**
- Consumes: `AppleSpeechEngine.resolveLocale()` from Task 1; existing `Config.transcriptionEngine()`, `AsrModels` (FluidAudio).
- Produces: unchanged `DoctorReport` API — `checkTranscription()` stays synchronous (its callers in Quill.swift are sync `ParsableCommand.run()` bodies).

- [ ] **Step 1: Update imports**

At the top of `Sources/quill/Doctor.swift`, extend the imports to:

```swift
import AVFoundation
import FluidAudio
import Foundation
import Speech
import os
```

- [ ] **Step 2: Replace `checkTranscription()`**

Replace the existing `checkTranscription()` (lines 81–98) with:

```swift
    /// Never discover a missing model after an important meeting: report
    /// whether the configured engine's models are already on disk.
    static func checkTranscription() -> Check {
        guard Config.transcriptionEnabled() else {
            return Check(
                name: "transcription",
                status: .warn("disabled in config"),
                remediation: nil
            )
        }
        if Config.transcriptionEngine() == "apple" {
            return checkAppleEngine()
        }
        let cache = AsrModels.defaultCacheDirectory(for: .v2)
        if AsrModels.modelsExist(at: cache, version: .v2) {
            return Check(name: "transcription", status: .ok, remediation: nil)
        }
        return Check(
            name: "transcription",
            status: .warn("parakeet models not downloaded (~600 MB)"),
            remediation: "downloads automatically on first transcription — record a short test session while online"
        )
    }

    /// Warn (not fail) when the apple engine can't run here: a hard fail
    /// would abort `quill run`'s startup checks even though the parakeet
    /// fallback still produces transcripts.
    private static func checkAppleEngine() -> Check {
        guard #available(macOS 26.0, *) else {
            return Check(
                name: "transcription",
                status: .warn("apple engine requires macOS 26 — parakeet fallback will be used"),
                remediation: "upgrade to macOS 26, or set \"engine\": \"parakeet\""
            )
        }
        // Speech's inventory APIs are async-only; doctor runs from sync
        // ParsableCommand contexts, so block on a detached task. Fine for a
        // CLI diagnostic.
        let box = OSAllocatedUnfairLock<(locale: String, installed: Bool)?>(initialState: nil)
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            defer { done.signal() }
            guard let locale = try? await AppleSpeechEngine.resolveLocale() else { return }
            let installed = await SpeechTranscriber.installedLocales
                .contains { $0.identifier(.bcp47) == locale.identifier(.bcp47) }
            box.withLock { $0 = (locale.identifier(.bcp47), installed) }
        }
        done.wait()

        guard let result = box.withLock({ $0 }) else {
            return Check(
                name: "transcription",
                status: .warn("SpeechTranscriber supports neither the system locale nor en-US — parakeet fallback will be used"),
                remediation: "set \"engine\": \"parakeet\" in ~/.config/quill/config.json"
            )
        }
        if result.installed {
            return Check(name: "transcription", status: .ok, remediation: nil)
        }
        return Check(
            name: "transcription",
            status: .warn("apple speech assets (\(result.locale)) not installed"),
            remediation: "assets download from Apple on first transcription — record a short test session first"
        )
    }
```

- [ ] **Step 3: Build and run doctor**

Run: `swift build 2>&1 | tail -5 && .build/debug/quill doctor`
Expected: `Build complete!`; doctor output shows the transcription line (ok or the parakeet-cache warn, since no config sets `"apple"` yet). Then:

```bash
mkdir -p ~/.config/quill
cp ~/.config/quill/config.json ~/.config/quill/config.json.bak 2>/dev/null || true
echo '{ "transcription": { "engine": "apple" } }' > ~/.config/quill/config.json
.build/debug/quill doctor
```

Expected on macOS 26: transcription line reads ok or `apple speech assets (…) not installed`. Restore config afterwards:

```bash
[ -f ~/.config/quill/config.json.bak ] && mv ~/.config/quill/config.json.bak ~/.config/quill/config.json || rm ~/.config/quill/config.json
```

- [ ] **Step 4: Commit**

```bash
git add Sources/quill/Doctor.swift
git commit -m "feat: engine-aware doctor transcription check"
```

---

### Task 4: Docs

**Files:**
- Modify: `README.md` (Transcription section + Config section)
- Modify: `Sources/quill/Config.swift:41-45` (doc comment on `transcriptionEngine()`)

**Interfaces:** none — documentation only.

- [ ] **Step 1: Update README Transcription section**

In `README.md`, replace the paragraph:

```
The engine sits behind a small protocol; a Whisper engine (WhisperKit
large-v3-turbo) is planned as the fallback / re-transcription option.
```

with:

```
A second engine, **Apple Speech** (`"engine": "apple"`, macOS 26+), uses
the OS's on-device `SpeechTranscriber`. Its models download from Apple's
servers instead of huggingface.co — the engine to pick on corporate
networks that block Hugging Face. Quality is a step below Parakeet.
Whichever engine is configured, if it fails to prepare (blocked network,
too-old macOS), quill automatically tries the other one and records the
engine that actually ran in `transcript.json`.
```

- [ ] **Step 2: Update README config example**

In the README `## Config` section, update the JSON example's transcription line from
`"transcription": { "enabled": true, "engine": "parakeet" },` to:

```
  "transcription": { "enabled": true, "engine": "parakeet" },   // or "apple"
```

If the example is strict JSON without comments elsewhere, instead add below the code block:

```
`engine` is `"parakeet"` (default, best quality, downloads from
huggingface.co) or `"apple"` (macOS 26+, downloads from Apple — use when
Hugging Face is blocked).
```

Prefer the prose line; keep the JSON valid.

- [ ] **Step 3: Update Config.swift doc comment**

In `Sources/quill/Config.swift`, replace:

```swift
    /// Configured engine name. Only "parakeet" ships today; the coordinator
    /// warns and falls back for anything else.
    static func transcriptionEngine() -> String {
```

with:

```swift
    /// Configured engine name: "parakeet" (default) or "apple". The
    /// coordinator warns and uses parakeet for anything else.
    static func transcriptionEngine() -> String {
```

- [ ] **Step 4: Build (doc comment touched a source file)**

Run: `swift build 2>&1 | tail -3`
Expected: `Build complete!`

- [ ] **Step 5: Commit**

```bash
git add README.md Sources/quill/Config.swift
git commit -m "docs: document the apple transcription engine"
```

---

### Task 5: End-to-end verification

**Files:** none created — this task exercises the built binary. Fixes discovered here are committed with `fix:` messages.

**Interfaces:** consumes everything above.

- [ ] **Step 1: Release build**

```bash
swift build -c release 2>&1 | tail -3
```

Expected: `Build complete!`

- [ ] **Step 2: Apple engine transcribes a real session**

Requires macOS 26 and an existing session under `~/Recordings` (any folder with `meta.json` + audio). Pick the smallest one:

```bash
SESSION=$(ls -d ~/Recordings/*/ | head -1)
cp "$SESSION/transcript.json" /tmp/transcript.parakeet.json 2>/dev/null || true
rm -f "$SESSION/transcript.json" "$SESSION/transcript.md"
echo '{ "transcription": { "engine": "apple" } }' > ~/.config/quill/config.json
.build/release/quill run
```

`resumePending()` re-transcribes the session on launch. Watch the menu bar / stderr; when done, ^C and check:

```bash
python3 -c "import json;t=json.load(open('$SESSION/transcript.json'));print(t['engine'],t['model'],len(t['segments']))"
```

Expected: `apple apple-speechtranscriber-en-US <n>` (locale may differ) with n > 0, and `transcript.md` reads as plausible sentences with sane timestamps. If transcription fails with a speech-authorization error, add `NSSpeechRecognitionUsageDescription` to `Sources/quill/Info.plist` and rebuild (not expected — SpeechTranscriber shouldn't need TCC — but it's the known contingency).

- [ ] **Step 3: Fallback path (parakeet blocked → apple runs)**

Only meaningful if FluidAudio's model cache is absent (fresh machine) — otherwise parakeet prepares from cache without touching the network. Check first; if the cache exists, skip to the log-inspection alternative below.

```bash
sudo sh -c 'echo "127.0.0.1 huggingface.co" >> /etc/hosts'
echo '{ "transcription": { "engine": "parakeet" } }' > ~/.config/quill/config.json
rm -f "$SESSION/transcript.json" "$SESSION/transcript.md"
.build/release/quill run
```

Expected: stderr shows `warning: engine parakeet failed to prepare (…) — trying apple`, and transcript.json's engine is `apple`. Clean up:

```bash
sudo sed -i '' '/127.0.0.1 huggingface.co/d' /etc/hosts
```

Alternative when the parakeet cache exists (can't simulate a cold download): verify the macOS-15-direction fallback logic by review — it's the same code path — and confirm `"engine": "apple"` + `"engine": "parakeet"` each run their configured engine end-to-end.

- [ ] **Step 4: Doctor under both configs**

```bash
echo '{ "transcription": { "engine": "apple" } }' > ~/.config/quill/config.json && .build/release/quill doctor
echo '{ "transcription": { "engine": "parakeet" } }' > ~/.config/quill/config.json && .build/release/quill doctor
rm ~/.config/quill/config.json   # or restore your real config
```

Expected: apple config → transcription ok (assets installed by Step 2); parakeet config → ok or the ~600 MB warn. Exit code 0 both times (`echo $?`).

- [ ] **Step 5: Commit any fixes and mark plan complete**

```bash
git add -A && git commit -m "fix: adjustments from end-to-end verification" # only if fixes were made
```
