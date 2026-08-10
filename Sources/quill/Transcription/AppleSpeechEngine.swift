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
        // Only mark the engine prepared once assets are confirmed installed
        // (or none were needed) — an earlier write here would let a failed
        // downloadAndInstall() still leave transcribe() thinking prepare()
        // succeeded.
        localeID.withLock { $0 = locale.identifier(.bcp47) }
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
