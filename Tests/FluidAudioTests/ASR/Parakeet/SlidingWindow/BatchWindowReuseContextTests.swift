#if DEBUG
import AVFoundation
import XCTest

@testable import FluidAudio

/// Protects full-recording authority and recording isolation when prior batch windows are reused.
@MainActor
final class BatchWindowReuseContextTests: XCTestCase {
    private func assertTimingsEqual(
        _ actual: [TokenTiming]?, _ expected: [TokenTiming]?, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual?.map(\.token), expected?.map(\.token), file: file, line: line)
        XCTAssertEqual(actual?.map(\.tokenId), expected?.map(\.tokenId), file: file, line: line)
        XCTAssertEqual(actual?.map(\.startTime), expected?.map(\.startTime), file: file, line: line)
        XCTAssertEqual(actual?.map(\.endTime), expected?.map(\.endTime), file: file, line: line)
        XCTAssertEqual(actual?.map(\.confidence), expected?.map(\.confidence), file: file, line: line)
    }

    private func loadSpeech() throws -> [Float] {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["FLUIDAUDIO_RUN_BATCH_WINDOW_REUSE"] == "1")
        return try fixtureSamples()
    }

    private func fixtureSamples() throws -> [Float] {
        #if SWIFT_PACKAGE
        let url = try XCTUnwrap(
            Bundle.module.url(forResource: "Fixtures/01-validation-request-21.4s", withExtension: "wav")
                ?? Bundle.module.url(forResource: "01-validation-request-21.4s", withExtension: "wav"))
        #else
        let url = URL(fileURLWithPath: try XCTUnwrap(ProcessInfo.processInfo.environment["NON_EOU_AUDIO"]))
        #endif
        let file = try AVAudioFile(forReading: url)
        let buffer = try XCTUnwrap(
            AVAudioPCMBuffer(
                pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let channel = try XCTUnwrap(buffer.floatChannelData?[0])
        XCTAssertEqual(file.processingFormat.sampleRate, 16_000)
        return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
    }

    func testRepairPreparationReservesFinalSlotAndRejectsMovingWindows() {
        var budget = ChunkProcessor.GapPreparationBudget(capacity: 4, interiorCount: 2)
        XCTAssertEqual(budget.remaining, 1)
        let frame = ASRConstants.samplesPerEncoderFrame
        // One end-aligned, one clamped then rounded down. Neither may be warmed.
        XCTAssertFalse(budget.reserve(start: frame, length: 3 * frame, totalSamples: 4 * frame))
        XCTAssertFalse(budget.reserve(start: 2 * frame, length: 3 * frame, totalSamples: 4 * frame + 1))
        XCTAssertEqual(budget.remaining, 1)
        XCTAssertTrue(budget.reserve(start: frame, length: 3 * frame, totalSamples: 4 * frame + 1))
        XCTAssertFalse(budget.reserve(start: 0, length: frame, totalSamples: 4 * frame))
        XCTAssertEqual(budget.primaryCount, 2)
        for capacity in [1, 16, 32] {
            let full = ChunkProcessor.GapPreparationBudget(capacity: capacity, interiorCount: capacity + 1)
            XCTAssertEqual(full.primaryCount, capacity)
            XCTAssertEqual(full.remaining, 0)
        }
    }

    func testRepairRetriesUseOneExactWindowAndNeverSubstituteOutputs() async throws {
        let samples = (0..<100).map { Float($0) }
        var window = ChunkProcessor.RepairWindow(start: 200, audio: samples, isLastChunk: false)
        XCTAssertFalse(window.includeRetry(start: 199, end: 220))
        XCTAssertFalse(window.includeRetry(start: 260, end: 301))
        XCTAssertFalse(window.includeRetry(start: 200, end: 300))
        XCTAssertTrue(window.includeRetry(start: 220, end: 260))
        XCTAssertTrue(window.includeRetry(start: 225, end: 255))
        XCTAssertTrue(window.includeRetry(start: 216, end: 264))
        XCTAssertFalse(window.includeRetry(start: 230, end: 250))
        XCTAssertEqual(window.retries, [20..<60, 25..<55, 16..<64])
        XCTAssertEqual(Array(window.audio[window.retries[0]]), Array(samples[20..<60]))
        var final = ChunkProcessor.RepairWindow(start: 200, audio: samples, isLastChunk: true)
        XCTAssertFalse(final.includeRetry(start: 220, end: 260))

        let recording = BatchWindowReuseContext(maximumEntries: 1)
        let identity = ObjectIdentifier(self)
        let cache = recording.cache
        func key(_ pcm: [Float], _ cuts: [Range<Int>]) -> BatchWindowReuseCache.Key {
            .init(
                model: identity, samples: pcm, contextSamples: 0, chunkStart: 200, isLastChunk: false,
                flushPendingTokens: nil, maxModelSamples: ASRConstants.maxModelSamples, language: .english,
                emitTokensAfterFrame: nil, initialTimeIndex: nil, retries: cuts)
        }
        let first = key(samples, window.retries)
        for i in [0, 2, 1, 3] {
            let unwritten = await cache.value(for: first, attempt: i)
            XCTAssertNil(unwritten)
            await cache.store(
                .init(tokens: [i], timestamps: [4], confidences: [1], durations: [1]), for: first, attempt: i)
        }
        var changed = samples
        changed[0] = -Float.zero
        for other in [key(changed, window.retries), key(samples, Array(window.retries.reversed()))] {
            let stale = await cache.value(for: other, attempt: 2)
            XCTAssertNil(stale)
        }
        for i in 0...3 {
            let result = await cache.value(for: first, attempt: i)
            XCTAssertEqual(result?.tokens, [i])
        }
        let stats = await recording.statistics()
        XCTAssertEqual(stats.entries, 1)
        XCTAssertEqual(stats.retainedDecodes, 4)
        XCTAssertEqual(stats.pcmBytes, 400)
        await cache.store(
            .init(tokens: [], timestamps: [], confidences: [], durations: []), for: key(changed, []))
        let evicted = await cache.value(for: first, attempt: 1)
        XCTAssertNil(evicted)
    }

    func testRepairCacheUsesExactAudioAndEvictsLeastRecentlyUsed() async throws {
        // Start in speech. The opening silence has bit-identical shifted windows.
        let samples = Array(try fixtureSamples().dropFirst(ASRConstants.sampleRate))
        let n = ASRConstants.samplesPerEncoderFrame
        XCTAssertNotEqual(samples[n..<(2 * n)], samples[(n + 1)...(2 * n)])
        let recording = BatchWindowReuseContext(maximumEntries: 2)
        let cache = recording.cache
        let identity = ObjectIdentifier(self)
        func key(
            _ offset: Int, final: Bool = false, language: Language? = nil, flush: Bool? = nil
        )
            -> BatchWindowReuseCache.Key
        {
            .init(
                model: identity, samples: Array(samples[offset..<(offset + n)]), contextSamples: 0,
                chunkStart: 0, isLastChunk: final, flushPendingTokens: flush,
                maxModelSamples: ASRConstants.maxModelSamples, language: language, emitTokensAfterFrame: nil,
                initialTimeIndex: nil)
        }
        let empty = BatchWindowReuseCache.Value(tokens: [], timestamps: [], confidences: [], durations: [])
        await cache.store(empty, for: key(n))
        await cache.store(empty, for: key(2 * n))
        let exact = await cache.value(for: key(n))
        XCTAssertNotNil(exact)
        await cache.store(empty, for: key(3 * n))
        for changed in [key(2 * n), key(n + 1), key(n, final: true), key(n, language: .english), key(n, flush: false)] {
            let mismatch = await cache.value(for: changed)
            XCTAssertNil(mismatch)
        }
        let retained = await cache.value(for: key(n))
        XCTAssertNotNil(retained)
        await cache.store(empty, for: key(n))
        let stats = await recording.statistics()
        XCTAssertEqual(stats.entries, 2)
        XCTAssertEqual(stats.hits, 2)
        XCTAssertEqual(stats.misses, 5)
        XCTAssertEqual(stats.pcmBytes, 2 * n * MemoryLayout<Float>.stride)

        // A newly decoded tail must not evict an untouched repair from the next pass.
        let ordinary = await cache.takePrimaryHitPolicy()
        XCTAssertEqual(ordinary, .refresh)
        await cache.prioritizePreparedRepairs()
        await cache.prioritizePreparedRepairs()
        let prepared = await cache.takePrimaryHitPolicy()
        XCTAssertEqual(prepared, .consume)
        let replay = await cache.takePrimaryHitPolicy()
        XCTAssertEqual(replay, .refresh)
        let consumed = await cache.value(for: key(n), hitPolicy: prepared)
        XCTAssertNotNil(consumed)
        await cache.store(empty, for: key(n, final: true))
        let outstanding = await cache.value(for: key(3 * n))
        let retired = await cache.value(for: key(n))
        XCTAssertNotNil(outstanding)
        XCTAssertNil(retired)
    }

    private func loadManager(_ version: AsrModelVersion) async throws -> AsrManager {
        AsrManager(models: try await AsrModels.downloadAndLoad(version: version))
    }

    func testAQuietWindowReusesItsSuccessfulEmptyDecode() async throws {
        let recording = try loadSpeech()
        // A quiet interval between words in the original recording, 5.15–5.95 s.
        let samples = Array(recording[82_400..<95_200])
        let version = AsrModelVersion.v3
        let manager = try await loadManager(version)
        let reuse = BatchWindowReuseContext()

        for _ in 0..<2 {
            let result = try await ChunkProcessor.transcribeChunk(
                samples: samples, contextSamples: 0, chunkStart: 82_400, isLastChunk: false,
                using: manager, decoderLayers: version.decoderLayers,
                maxModelSamples: ASRConstants.maxModelSamples, language: .english, reuse: reuse.cache
            )
            XCTAssertTrue(result.tokens.isEmpty, "The fixture must produce a successful empty decode")
            XCTAssertTrue(result.timestamps.isEmpty && result.confidences.isEmpty && result.durations.isEmpty)
        }
        let stats = await reuse.statistics()
        XCTAssertEqual(stats.misses, 1)
        XCTAssertEqual(stats.hits, 1, "Repeating a quiet window must not rerun inference")
        await manager.cleanup()
    }

    // An interior window may get a different flush decision when evaluated in
    // a longer recording. Its cached tokens must never cross that boundary.
    func testIdenticalAudioDoesNotReuseAcrossPendingTokenFlushPolicies() async throws {
        let samples = Array(try loadSpeech().prefix(ASRConstants.maxModelSamples))
        let version = AsrModelVersion.v3
        let manager = try await loadManager(version)
        func decode(flush: Bool, reuse: BatchWindowReuseContext?) async throws -> [Int] {
            try await ChunkProcessor.transcribeChunk(
                samples: samples, contextSamples: 0, chunkStart: 0, isLastChunk: false,
                flushPendingTokens: flush, using: manager, decoderLayers: version.decoderLayers,
                maxModelSamples: ASRConstants.maxModelSamples, language: .english, reuse: reuse?.cache
            ).tokens
        }

        let uncached = try await decode(flush: true, reuse: nil)
        XCTAssertFalse(uncached.isEmpty)
        let reuse = BatchWindowReuseContext()
        _ = try await decode(flush: false, reuse: reuse)
        let flushed = try await decode(flush: true, reuse: reuse)
        let stats = await reuse.statistics()
        XCTAssertEqual(stats.misses, 2, "A different flush decision requires a fresh decode")
        XCTAssertEqual(flushed, uncached)
        _ = try await decode(flush: true, reuse: reuse)
        let reused = await reuse.statistics()
        XCTAssertEqual(reused.hits, 1)
        await manager.cleanup()
    }

    /// The context is keyed by the loaded encoder: the same window decoded by another
    /// model set is never answered from the first one's result.
    func testAContextDoesNotReuseAcrossModels() async throws {
        let samples = Array(try loadSpeech().prefix(ASRConstants.maxModelSamples))
        let reuse = BatchWindowReuseContext()
        for version: AsrModelVersion in [.v3, .v2] {
            let manager = try await loadManager(version)
            _ = try await ChunkProcessor.transcribeChunk(
                samples: samples, contextSamples: 0, chunkStart: 0, isLastChunk: true,
                using: manager, decoderLayers: version.decoderLayers,
                maxModelSamples: ASRConstants.maxModelSamples, language: .english, reuse: reuse.cache
            )
            await manager.cleanup()
        }
        let stats = await reuse.statistics()
        XCTAssertEqual(stats.hits, 0)
        XCTAssertEqual(stats.misses, 2)
    }

    func testGrowingRealRecordingPreservesFinalTokensAndANewContextStartsEmpty() async throws {
        let samples = try loadSpeech()
        for version: AsrModelVersion in [.v2, .v3, .tdtCtc110m] {
            let manager = try await loadManager(version)
            func decode(_ audio: [Float], reuse: BatchWindowReuseContext?) async throws -> ASRResult {
                var state = try TdtDecoderState.make(decoderLayers: version.decoderLayers)
                return try await manager.transcribe(audio, decoderState: &state, language: .english, reuse: reuse)
            }
            let baseline = try await decode(samples, reuse: nil)
            let recording = BatchWindowReuseContext()
            _ = try await decode(Array(samples.prefix(16 * 16_000)), reuse: recording)
            _ = try await decode(Array(samples.prefix(19 * 16_000)), reuse: recording)
            let cached = try await decode(samples, reuse: recording)
            XCTAssertEqual(cached.text, baseline.text)
            XCTAssertEqual(cached.confidence, baseline.confidence)
            XCTAssertEqual(cached.duration, baseline.duration)
            assertTimingsEqual(cached.tokenTimings, baseline.tokenTimings)
            let reused = await recording.statistics()
            XCTAssertGreaterThan(reused.hits, 0)

            // The next recording gets its own context and decodes like an uncached call.
            let nextContext = BatchWindowReuseContext()
            let empty = await nextContext.statistics()
            XCTAssertEqual(empty.entries, 0)
            let nextRecording = try await decode(Array(samples.dropFirst(16_000)), reuse: nextContext)
            let nextBaseline = try await decode(Array(samples.dropFirst(16_000)), reuse: nil)
            XCTAssertEqual(nextRecording.text, nextBaseline.text)
            assertTimingsEqual(nextRecording.tokenTimings, nextBaseline.tokenTimings)
            await manager.cleanup()
        }
    }
}
#endif
