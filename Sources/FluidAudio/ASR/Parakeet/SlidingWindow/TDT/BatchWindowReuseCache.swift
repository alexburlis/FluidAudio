import Foundation

/// Reuses decoded batch windows across repeated `transcribe` calls on one growing recording.
///
/// An app that re-transcribes a recording while it grows (live previews, then a final pass at Stop) can
/// pass the same context to each `AsrManager.transcribe(_:decoderState:language:reuse:)` call. A window
/// whose audio and decoding parameters are byte-identical to one decoded earlier with the same models
/// returns that earlier result instead of running inference again. Window selection, merging and gap
/// repair still run over the full recording on every call, and feature tensors, decoder state and
/// vocabulary rescoring are never reused.
///
/// Create one context per recording and drop it when the recording ends. Only audio longer than one
/// model window (about 15 s) is decoded in windows; shorter calls do not use the context. The context
/// keeps at most `maximumEntries` PCM windows, clamped to 1...32. A repair window may
/// include up to three shorter cuts with separate decoder outputs. Each lookup still counts
/// one actual decoder request. All cuts share a single key and are evicted together.
public final class BatchWindowReuseContext: Sendable {
    /// Window lookups since the context was created.
    public struct Statistics: Sendable, Equatable {
        /// Lookups answered from an earlier decode.
        public let hits: Int
        /// Lookups that ran inference.
        public let misses: Int
        /// Windows currently kept.
        public let entries: Int
        /// Raw decoder outputs held, including shorter retries inside a repair window.
        public let retainedDecodes: Int
        /// Bytes of audio kept for exact matching.
        public let pcmBytes: Int
    }

    let cache: BatchWindowReuseCache

    public init(maximumEntries: Int = 16) {
        cache = BatchWindowReuseCache(maximumEntries: maximumEntries)
    }

    #if DEBUG
    /// Count any provisional final windows retained before Stop.
    public func finalWindowCountForTesting() async -> Int {
        await cache.finalWindowCountForTesting()
    }

    /// Replay the pre-cache merge and repair work for a controlled comparison.
    public init(maximumEntries: Int, rebuildSeamTablesForTesting: Bool) {
        cache = BatchWindowReuseCache(maximumEntries: maximumEntries, rebuildSeamTables: rebuildSeamTablesForTesting)
    }
    #endif

    public func statistics() async -> Statistics {
        await cache.statistics()
    }
}

/// Exact batch windows decoded for one recording. No feature tensors or decoder state cross requests.
internal actor BatchWindowReuseCache {
    /// Swift arrays share the input buffer until mutation. Float equality would
    /// conflate signed zeros and reject identical NaN payloads, so compare bytes.
    private struct PCM: Equatable, Sendable {
        let samples: [Float]

        static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.samples.withUnsafeBytes { a in
                rhs.samples.withUnsafeBytes { b in
                    guard a.count == b.count else { return false }
                    guard let left = a.baseAddress, let right = b.baseAddress else { return a.isEmpty }
                    return memcmp(left, right, a.count) == 0
                }
            }
        }
    }

    internal struct Key: Equatable, Sendable {
        /// The loaded encoder (`AsrManager.loadedEncoderIdentity`), so a context passed to another
        /// model set never matches.
        let model: ObjectIdentifier
        let contextSamples: Int
        let chunkStart: Int
        let isLastChunk: Bool
        let flushPendingTokens: Bool?
        let maxModelSamples: Int
        let language: String?
        let fillerScope: UltraFillerScope?
        let emitTokensAfterFrame: Int?
        let initialTimeIndex: Int?
        /// Relative slices in order. Even one changed boundary invalidates the entire window.
        let retries: [Range<Int>]
        // Compare cheap fields before the audio. The offset alone never authorizes reuse.
        private let pcm: PCM
        var pcmBytes: Int { pcm.samples.count * MemoryLayout<Float>.stride }

        init(
            model: ObjectIdentifier, samples: [Float], contextSamples: Int, chunkStart: Int, isLastChunk: Bool,
            flushPendingTokens: Bool?, maxModelSamples: Int, language: Language?,
            emitTokensAfterFrame: Int?, initialTimeIndex: Int?, retries: [Range<Int>] = []
        ) {
            self.retries = retries
            self.model = model
            self.pcm = PCM(samples: samples)
            self.contextSamples = contextSamples
            self.chunkStart = chunkStart
            self.isLastChunk = isLastChunk
            self.flushPendingTokens = flushPendingTokens
            self.maxModelSamples = maxModelSamples
            self.language = language?.rawValue
            self.fillerScope = UltraFillerRemoval.scope
            self.emitTokensAfterFrame = emitTokensAfterFrame
            self.initialTimeIndex = initialTimeIndex
        }
    }

    internal struct Value: Sendable {
        let tokens: [Int]
        let timestamps: [Int]
        let confidences: [Float]
        let durations: [Int]
        var fillerSignals: [UltraFillerSignal?]?

        var alignedDurations: [Int] {
            durations.count == tokens.count ? durations : Array(repeating: 0, count: tokens.count)
        }

        func hasCompleteEvidence(for scope: UltraFillerScope) -> Bool {
            guard tokens.count == timestamps.count, tokens.count == confidences.count,
                tokens.count == durations.count
            else { return false }
            guard !tokens.isEmpty else { return fillerSignals?.isEmpty != false }
            guard let fillerSignals, fillerSignals.count == tokens.count else { return false }
            return tokens.indices.allSatisfy { index in
                guard let signal = fillerSignals[index] else { return false }
                return signal.failure(in: scope, tokenID: tokens[index], confidence: confidences[index]) == nil
            }
        }

        func windows() throws -> [ChunkProcessor.TokenWindow] {
            guard tokens.count == timestamps.count, tokens.count == confidences.count else {
                throw ASRError.processingFailed("Token, timestamp, and confidence arrays are misaligned")
            }
            let durations = alignedDurations
            let signals = fillerSignals?.count == tokens.count ? fillerSignals : nil
            return tokens.indices.map { index in
                .init(
                    token: tokens[index], timestamp: timestamps[index], confidence: confidences[index],
                    duration: durations[index], fillerSignal: signals?[index])
            }
        }
    }

    let maximumEntries: Int
    // At most 32 entries. A single LRU keeps the original PCM on a hit instead of
    // retaining a second equal key in a separate recency list.
    private var entries: [(key: Key, outputs: [Value?])] = []
    private var hits = 0
    private var misses = 0

    let rebuildSeamTables: Bool

    init(maximumEntries: Int, rebuildSeamTables: Bool = false) {
        self.maximumEntries = max(1, min(32, maximumEntries))
        self.rebuildSeamTables = rebuildSeamTables
    }

    enum HitPolicy {
        case refresh
        // At Stop, primary outputs are already in the merge. Retire these before
        // untouched probes that a later repair pass may still need.
        case consume
    }

    // Only the next full pass after explicit repair preparation should retire
    // consumed primaries first. Ordinary growing transcriptions rely on LRU.
    private var nextPrimaryHitPolicy: HitPolicy = .refresh

    func prioritizePreparedRepairs() {
        nextPrimaryHitPolicy = .consume
    }

    func takePrimaryHitPolicy() -> HitPolicy {
        defer { nextPrimaryHitPolicy = .refresh }
        return nextPrimaryHitPolicy
    }

    func value(for key: Key, attempt: Int = 0, hitPolicy: HitPolicy = .refresh) -> Value? {
        guard let index = entries.firstIndex(where: { $0.key == key }),
            let output = entries[index].outputs[attempt]
        else {
            misses += 1
            return nil
        }
        hits += 1
        let hit = entries.remove(at: index)
        switch hitPolicy {
        case .refresh: entries.append(hit)
        case .consume: entries.insert(hit, at: 0)
        }
        return output
    }

    func store(_ value: Value, for key: Key, attempt: Int = 0) {
        // Never cache a failed readout. The decoder still returns its original raw tokens to the caller.
        if let scope = key.fillerScope, !value.hasCompleteEvidence(for: scope) { return }
        if let index = entries.firstIndex(where: { $0.key == key }) {
            var entry = entries.remove(at: index)
            entry.outputs[attempt] = value
            entries.append(entry)
        } else {
            if entries.count == maximumEntries { entries.removeFirst() }
            var outputs = [Value?](repeating: nil, count: 1 + key.retries.count)
            outputs[attempt] = value
            entries.append((key, outputs))
        }
    }

    #if DEBUG
    func finalWindowCountForTesting() -> Int {
        entries.filter(\.key.isLastChunk).count
    }
    #endif

    func statistics() -> BatchWindowReuseContext.Statistics {
        .init(
            hits: hits, misses: misses, entries: entries.count,
            retainedDecodes: entries.reduce(0) { $0 + $1.outputs.count(where: { $0 != nil }) },
            pcmBytes: entries.reduce(0) { $0 + $1.key.pcmBytes })
    }
}
