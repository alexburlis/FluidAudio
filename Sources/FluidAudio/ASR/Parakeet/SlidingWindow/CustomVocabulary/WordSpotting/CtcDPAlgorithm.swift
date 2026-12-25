/// Pure dynamic programming algorithms for CTC keyword spotting.
///
/// Extracted from `CtcKeywordSpotter` so that the DP logic can be tested
/// independently of CoreML model loading. All methods are static and
/// take only primitive inputs (`[[Float]]` log-prob matrices and `[Int]`
/// token ID arrays).
///
/// Implements the CTC-WS dynamic program from NeMo's `ctc_word_spotter.py`
/// (arXiv:2406.07096). Unlike a naive token-only DP, this version operates
/// on the **blank-expanded symbol sequence** `[B, t1, B, t2, ..., tN, B]`
/// and accumulates blank emission log-probs along stay/within-token paths.
/// This is what makes the score probabilistically meaningful and what
/// correctly enforces a blank between repeated tokens.
enum CtcDPAlgorithm {

    /// Wildcard token ID: represents "*" that matches anything at zero cost.
    static let wildcardTokenId = ContextBiasingConstants.wildcardTokenId

    // MARK: - Expanded symbol helpers

    /// Symbols on the blank-expanded CTC alignment graph.
    fileprivate enum ExpandedSymbol {
        case blank
        case token(Int)
        case wildcard
    }

    /// Build the blank-expanded symbol sequence `[B, t1, B, t2, ..., tN, B]`
    /// of length `2N + 1` from the keyword token sequence.
    private static func buildExpandedSequence(_ keywordTokens: [Int]) -> [ExpandedSymbol] {
        var s: [ExpandedSymbol] = []
        s.reserveCapacity(2 * keywordTokens.count + 1)
        for id in keywordTokens {
            s.append(.blank)
            s.append(id == wildcardTokenId ? .wildcard : .token(id))
        }
        s.append(.blank)
        return s
    }

    /// Emission log-probability for a symbol at a given frame.
    /// - Wildcard symbols emit zero (free match).
    /// - Out-of-range token / blank IDs emit zero (caller's vocab does not
    ///   include the symbol — same convention as the previous DP, which
    ///   simply skipped invalid tokens).
    @inline(__always)
    private static func emissionLogProb(
        symbol: ExpandedSymbol,
        frame: [Float],
        blankId: Int
    ) -> Float {
        switch symbol {
        case .blank:
            return blankId >= 0 && blankId < frame.count ? frame[blankId] : 0
        case .token(let id):
            return id >= 0 && id < frame.count ? frame[id] : -Float.greatestFiniteMagnitude
        case .wildcard:
            return 0
        }
    }

    /// True iff the DP may transition from position `s-2` directly to `s`
    /// (skipping the intermediate blank). This is allowed only when `s` is
    /// a non-blank symbol distinct from `s-2`. Repeated tokens MUST go
    /// through the intervening blank — this is the CTC rule that the old
    /// DP violated.
    @inline(__always)
    private static func canSkipBlank(_ s: [ExpandedSymbol], at idx: Int) -> Bool {
        guard idx >= 2 else { return false }
        switch s[idx] {
        case .blank:
            return false
        case .token(let cur):
            if case .token(let prev) = s[idx - 2], prev == cur { return false }
            return true
        case .wildcard:
            if case .wildcard = s[idx - 2] { return false }
            return true
        }
    }

    // MARK: - Core DP

    /// Terminal keyword states shared by all CTC word spotting variants.
    ///
    /// The internal table is built on the blank-expanded symbol sequence of
    /// length `2N + 1`. Three transitions are evaluated per state:
    ///   - **stay** at `s`: adds `log p_t[symbol_s]` (blank emission cost
    ///     for stays in blank states; token emission for stays in token
    ///     states).
    ///   - **advance** from `s-1`: standard CTC step.
    ///   - **skip blank** from `s-2`: only when `canSkipBlank` permits it.
    ///
    /// Each frame records the better of ending on the keyword's final token
    /// or on its following blank. Earlier token states are needed only by
    /// the next frame, so two working rows suffice. Retained storage is
    /// O(T + N); scores, free starts and predecessor tie-breaking are unchanged.
    ///
    /// - Parameters:
    ///   - logProbs: CTC log-probabilities `[T, vocab_size]`
    ///   - keywordTokens: Token IDs for the keyword (may include `wildcardTokenId`)
    ///   - blankId: Vocabulary index of the CTC blank token
    /// - Returns: Three arrays of length `T+1`:
    ///   - `scores[t]` = best raw log-prob score for consuming the keyword
    ///     by frame `t` (sum of emission log-probs along the path,
    ///     **including** blank emissions).
    ///   - `starts[t]` = inferred keyword start frame (0-indexed) for
    ///     the best path ending at `scores[t]`.
    ///   - `ends[t]` = frame at which the most recent non-blank
    ///     token was emitted along that path.
    ///
    /// > Note: Raw scores are **larger in magnitude** than the previous
    /// > token-only DP because blank emission costs are now included.
    /// > Callers using token-count normalization (`/ N`) will see
    /// > systematically more negative per-token averages; tune
    /// > `defaultMinSpotterScore` and `defaultMinVocabCtcScore`
    /// > accordingly. A per-frame normalization
    /// > (`raw / (endFrame - startFrame)`) is more stable.
    static func terminalStates(
        logProbs: [[Float]],
        keywordTokens: [Int],
        blankId: Int = ContextBiasingConstants.defaultBlankId
    ) -> (scores: [Float], starts: [Int], ends: [Int]) {
        let T = logProbs.count
        let N = keywordTokens.count
        let neg = -Float.greatestFiniteMagnitude

        var scores = Array(repeating: N == 0 ? 0 : neg, count: T + 1)
        var starts = Array(repeating: 0, count: T + 1)
        var ends = Array(repeating: 0, count: T + 1)

        if N == 0 { return (scores, starts, ends) }

        let s = buildExpandedSequence(keywordTokens)
        let sLen = s.count  // = 2N + 1

        // Expanded states depend only on the preceding frame. Keep two rows
        // and retain only the final token/blank pair at each frame.
        var previousScores = Array(repeating: neg, count: sLen)
        var currentScores = Array(repeating: neg, count: sLen)
        var previousStarts = Array(repeating: 0, count: sLen)
        var currentStarts = Array(repeating: 0, count: sLen)
        var previousLastTokens = Array(repeating: 0, count: sLen)
        var currentLastTokens = Array(repeating: 0, count: sLen)
        // s = 0 is the initial blank; free-start convention says any frame
        // can be the start of the keyword, so dp at the initial state is 0
        // and the candidate start frame is the current frame index.
        previousScores[0] = 0

        for t in 1...T {
            currentScores[0] = 0
            currentStarts[0] = t
            currentLastTokens[0] = 0
            let frame = logProbs[t - 1]
            for sIdx in 1..<sLen {
                let sym = s[sIdx]
                let emitLogProb = emissionLogProb(symbol: sym, frame: frame, blankId: blankId)
                let isWildcard: Bool = { if case .wildcard = sym { return true } else { return false } }()
                let isToken: Bool = { if case .token = sym { return true } else { return false } }()
                // Wildcards are zero-cost regardless of underlying frame log-probs.
                let added: Float = isWildcard ? 0 : emitLogProb

                let stay = previousScores[sIdx]
                let advance = previousScores[sIdx - 1]
                let skipBlank = canSkipBlank(s, at: sIdx) ? previousScores[sIdx - 2] : neg

                var bestPred = stay
                var predKind = 0  // 0 = stay, 1 = advance, 2 = skip-blank
                if advance > bestPred {
                    bestPred = advance
                    predKind = 1
                }
                if skipBlank > bestPred {
                    bestPred = skipBlank
                    predKind = 2
                }

                if bestPred <= neg / 2 {
                    currentScores[sIdx] = neg
                    currentStarts[sIdx] = 0
                    currentLastTokens[sIdx] = 0
                    continue
                }

                currentScores[sIdx] = bestPred + added
                let isMatchFrame = isToken || isWildcard

                switch predKind {
                case 0:
                    currentStarts[sIdx] = previousStarts[sIdx]
                    currentLastTokens[sIdx] = isMatchFrame ? t : previousLastTokens[sIdx]
                case 1:
                    if sIdx == 1 {
                        // First non-blank symbol: keyword starts at this frame.
                        currentStarts[sIdx] = t - 1
                    } else {
                        currentStarts[sIdx] = previousStarts[sIdx - 1]
                    }
                    currentLastTokens[sIdx] = isMatchFrame ? t : previousLastTokens[sIdx - 1]
                default:
                    // Skip-blank: predecessor is at sIdx - 2, which by
                    // canSkipBlank must be a token (or wildcard). For
                    // sIdx = 2 we still inherit start from sIdx - 2 = 0,
                    // which records the candidate keyword-start frame.
                    currentStarts[sIdx] = previousStarts[sIdx - 2]
                    currentLastTokens[sIdx] = isMatchFrame ? t : previousLastTokens[sIdx - 2]
                }
            }
            let sTok = 2 * N - 1
            let sBlank = 2 * N
            let scTok = currentScores[sTok]
            let scBlank = currentScores[sBlank]
            if scTok >= scBlank {
                scores[t] = scTok
                starts[t] = currentStarts[sTok]
                ends[t] = currentLastTokens[sTok]
            } else {
                scores[t] = scBlank
                starts[t] = currentStarts[sBlank]
                ends[t] = currentLastTokens[sBlank]
            }
            swap(&previousScores, &currentScores)
            swap(&previousStarts, &currentStarts)
            swap(&previousLastTokens, &currentLastTokens)
        }

        return (scores, starts, ends)
    }

    /// Count non-wildcard tokens for score normalization.
    static func nonWildcardCount(_ keywordTokens: [Int]) -> Int {
        keywordTokens.filter { $0 != wildcardTokenId }.count
    }

    /// Unreachable DP cells are not acoustic evidence. Check the raw score
    /// before dividing: normalizing the finite sentinel makes token count
    /// decide which impossible alignment appears better.
    static func normalizedAlignmentScore(_ rawScore: Float, tokenCount: Int) -> Float {
        guard rawScore.isFinite, rawScore > -Float.greatestFiniteMagnitude / 2 else {
            return -.infinity
        }
        return rawScore / Float(max(1, tokenCount))
    }

    /// Reusable scratch buffers for allocation-free constrained CTC DP across candidates.
    struct DPScratch {
        fileprivate var expandedSymbols: [ExpandedSymbol] = []
        var previousScores: [Float] = []
        var currentScores: [Float] = []
        var previousStarts: [Int] = []
        var currentStarts: [Int] = []
        var previousLastTokens: [Int] = []
        var currentLastTokens: [Int] = []

        init() {}

        mutating func prepare(keywordTokens: [Int]) {
            let neg = -Float.greatestFiniteMagnitude
            let sLen = 2 * keywordTokens.count + 1
            expandedSymbols.removeAll(keepingCapacity: true)
            if expandedSymbols.capacity < sLen { expandedSymbols.reserveCapacity(sLen) }
            for id in keywordTokens {
                expandedSymbols.append(.blank)
                expandedSymbols.append(id == wildcardTokenId ? .wildcard : .token(id))
            }
            expandedSymbols.append(.blank)

            if previousScores.count < sLen {
                previousScores = Array(repeating: neg, count: sLen)
                currentScores = Array(repeating: neg, count: sLen)
                previousStarts = Array(repeating: 0, count: sLen)
                currentStarts = Array(repeating: 0, count: sLen)
                previousLastTokens = Array(repeating: 0, count: sLen)
                currentLastTokens = Array(repeating: 0, count: sLen)
            } else {
                for idx in 0..<sLen {
                    previousScores[idx] = neg
                    currentScores[idx] = neg
                    previousStarts[idx] = 0
                    currentStarts[idx] = 0
                    previousLastTokens[idx] = 0
                    currentLastTokens[idx] = 0
                }
            }
        }
    }

    // MARK: - Word Spotting

    /// Constrained CTC word spotting within a temporal window.
    ///
    /// - Parameters:
    ///   - logProbs: CTC log-probabilities `[T, vocab_size]`
    ///   - keywordTokens: Token IDs for the keyword
    ///   - searchStartFrame: Start of search window (inclusive)
    ///   - searchEndFrame: End of search window (exclusive)
    ///   - blankId: Vocabulary index of the CTC blank token
    /// - Returns: `(score, startFrame, endFrame)` in global frame coordinates.
    ///   `score` is normalized by the number of non-wildcard tokens — i.e.
    ///   the *per-token* average log-probability of the best alignment,
    ///   which now includes blank-emission costs along stay paths.
    static func ctcWordSpotConstrained(
        logProbs: [[Float]],
        keywordTokens: [Int],
        searchStartFrame: Int,
        searchEndFrame: Int,
        blankId: Int = ContextBiasingConstants.defaultBlankId
    ) -> (score: Float, startFrame: Int, endFrame: Int) {
        var scratch = DPScratch()
        return ctcWordSpotConstrained(
            logProbs: logProbs,
            keywordTokens: keywordTokens,
            searchStartFrame: searchStartFrame,
            searchEndFrame: searchEndFrame,
            blankId: blankId,
            scratch: &scratch
        )
    }

    /// Allocation-free constrained CTC word spotting reading `logProbs` directly by frame index.
    static func ctcWordSpotConstrained(
        logProbs: [[Float]],
        keywordTokens: [Int],
        searchStartFrame: Int,
        searchEndFrame: Int,
        blankId: Int = ContextBiasingConstants.defaultBlankId,
        scratch: inout DPScratch
    ) -> (score: Float, startFrame: Int, endFrame: Int) {
        let T = logProbs.count
        let N = keywordTokens.count

        let clampedStart = max(0, searchStartFrame)
        let clampedEnd = min(T, searchEndFrame)

        if N == 0 || clampedEnd <= clampedStart {
            return (-Float.infinity, clampedStart, clampedStart)
        }

        let windowT = clampedEnd - clampedStart
        if windowT < N {
            return (-Float.infinity, clampedStart, clampedStart)
        }

        let neg = -Float.greatestFiniteMagnitude
        let halfNeg = neg / 2
        scratch.prepare(keywordTokens: keywordTokens)
        let sLen = scratch.expandedSymbols.count
        let sTok = 2 * N - 1
        let sBlank = 2 * N
        scratch.previousScores[0] = 0

        var bestScore = neg
        var bestStart = 0
        var bestEndFrame = 0

        for t in 1...windowT {
            scratch.currentScores[0] = 0
            scratch.currentStarts[0] = t
            scratch.currentLastTokens[0] = 0
            let frame = logProbs[clampedStart + t - 1]
            let frameCount = frame.count
            let blankProb: Float = (blankId >= 0 && blankId < frameCount) ? frame[blankId] : 0

            for sIdx in 1..<sLen {
                let sym = scratch.expandedSymbols[sIdx]
                let added: Float
                let isMatchFrame: Bool
                switch sym {
                case .blank:
                    added = blankProb
                    isMatchFrame = false
                case .token(let id):
                    added = (id >= 0 && id < frameCount) ? frame[id] : neg
                    isMatchFrame = true
                case .wildcard:
                    added = 0
                    isMatchFrame = true
                }

                let stay = scratch.previousScores[sIdx]
                let advance = scratch.previousScores[sIdx - 1]
                let skipBlank = canSkipBlank(scratch.expandedSymbols, at: sIdx) ? scratch.previousScores[sIdx - 2] : neg

                var bestPred = stay
                var predKind = 0
                if advance > bestPred {
                    bestPred = advance
                    predKind = 1
                }
                if skipBlank > bestPred {
                    bestPred = skipBlank
                    predKind = 2
                }

                if bestPred <= halfNeg {
                    scratch.currentScores[sIdx] = neg
                    scratch.currentStarts[sIdx] = 0
                    scratch.currentLastTokens[sIdx] = 0
                    continue
                }

                scratch.currentScores[sIdx] = bestPred + added
                switch predKind {
                case 0:
                    scratch.currentStarts[sIdx] = scratch.previousStarts[sIdx]
                    scratch.currentLastTokens[sIdx] = isMatchFrame ? t : scratch.previousLastTokens[sIdx]
                case 1:
                    scratch.currentStarts[sIdx] = sIdx == 1 ? (t - 1) : scratch.previousStarts[sIdx - 1]
                    scratch.currentLastTokens[sIdx] = isMatchFrame ? t : scratch.previousLastTokens[sIdx - 1]
                default:
                    scratch.currentStarts[sIdx] = scratch.previousStarts[sIdx - 2]
                    scratch.currentLastTokens[sIdx] = isMatchFrame ? t : scratch.previousLastTokens[sIdx - 2]
                }
            }

            if t >= N {
                let scTok = scratch.currentScores[sTok]
                let scBlank = scratch.currentScores[sBlank]
                let frameScore: Float
                let frameStart: Int
                let frameEnd: Int
                if scTok >= scBlank {
                    frameScore = scTok
                    frameStart = scratch.currentStarts[sTok]
                    frameEnd = scratch.currentLastTokens[sTok]
                } else {
                    frameScore = scBlank
                    frameStart = scratch.currentStarts[sBlank]
                    frameEnd = scratch.currentLastTokens[sBlank]
                }
                if frameScore > bestScore {
                    bestScore = frameScore
                    bestStart = frameStart
                    bestEndFrame = frameEnd
                }
            }

            swap(&scratch.previousScores, &scratch.currentScores)
            swap(&scratch.previousStarts, &scratch.currentStarts)
            swap(&scratch.previousLastTokens, &scratch.currentLastTokens)
        }

        let normFactor = nonWildcardCount(keywordTokens)
        let normalizedScore = normalizedAlignmentScore(bestScore, tokenCount: normFactor)
        guard normalizedScore.isFinite else {
            return (-.infinity, clampedStart, clampedStart)
        }

        return (normalizedScore, clampedStart + bestStart, clampedStart + bestEndFrame)
    }

    /// Find ALL occurrences of a keyword in the log-probabilities.
    static func ctcWordSpotMultiple(
        logProbs: [[Float]],
        keywordTokens: [Int],
        minScore: Float = ContextBiasingConstants.defaultMinSpotterScore,
        mergeOverlap: Bool = true,
        blankId: Int = ContextBiasingConstants.defaultBlankId
    ) -> [(score: Float, startFrame: Int, endFrame: Int)] {
        ctcWordSpotMultiple(
            logProbs: logProbs,
            frameRange: 0..<logProbs.count,
            keywordTokens: keywordTokens,
            minScore: minScore,
            mergeOverlap: mergeOverlap,
            blankId: blankId
        )
    }

    /// Zero-copy `ctcWordSpotMultiple` operating directly on `frameRange` inside `logProbs`.
    /// Returned frame indices are relative to `frameRange.lowerBound`.
    static func ctcWordSpotMultiple(
        logProbs: [[Float]],
        frameRange: Range<Int>,
        keywordTokens: [Int],
        minScore: Float = ContextBiasingConstants.defaultMinSpotterScore,
        mergeOverlap: Bool = true,
        blankId: Int = ContextBiasingConstants.defaultBlankId
    ) -> [(score: Float, startFrame: Int, endFrame: Int)] {
        let clampedStart = max(0, frameRange.lowerBound)
        let clampedEnd = min(logProbs.count, frameRange.upperBound)
        let T = clampedEnd - clampedStart
        let N = keywordTokens.count

        if N == 0 || T <= 0 || T < N {
            return []
        }

        let neg = -Float.greatestFiniteMagnitude
        let halfNeg = neg / 2
        let s = buildExpandedSequence(keywordTokens)
        let sLen = s.count
        var previousScores = Array(repeating: neg, count: sLen)
        var currentScores = Array(repeating: neg, count: sLen)
        var previousStarts = Array(repeating: 0, count: sLen)
        var currentStarts = Array(repeating: 0, count: sLen)
        var previousLastTokens = Array(repeating: 0, count: sLen)
        var currentLastTokens = Array(repeating: 0, count: sLen)
        var scores = Array(repeating: neg, count: T + 1)
        var starts = Array(repeating: 0, count: T + 1)
        var ends = Array(repeating: 0, count: T + 1)
        previousScores[0] = 0

        let sTok = 2 * N - 1
        let sBlank = 2 * N
        for t in 1...T {
            currentScores[0] = 0
            currentStarts[0] = t
            currentLastTokens[0] = 0
            let frame = logProbs[clampedStart + t - 1]
            let frameCount = frame.count
            let blankProb: Float = (blankId >= 0 && blankId < frameCount) ? frame[blankId] : 0
            for sIdx in 1..<sLen {
                let sym = s[sIdx]
                let added: Float
                let isMatchFrame: Bool
                switch sym {
                case .blank:
                    added = blankProb
                    isMatchFrame = false
                case .token(let id):
                    added = (id >= 0 && id < frameCount) ? frame[id] : neg
                    isMatchFrame = true
                case .wildcard:
                    added = 0
                    isMatchFrame = true
                }
                let stay = previousScores[sIdx]
                let advance = previousScores[sIdx - 1]
                let skipBlank = canSkipBlank(s, at: sIdx) ? previousScores[sIdx - 2] : neg
                var bestPred = stay
                var predKind = 0
                if advance > bestPred { bestPred = advance; predKind = 1 }
                if skipBlank > bestPred { bestPred = skipBlank; predKind = 2 }
                if bestPred <= halfNeg {
                    currentScores[sIdx] = neg
                    currentStarts[sIdx] = 0
                    currentLastTokens[sIdx] = 0
                    continue
                }
                currentScores[sIdx] = bestPred + added
                switch predKind {
                case 0:
                    currentStarts[sIdx] = previousStarts[sIdx]
                    currentLastTokens[sIdx] = isMatchFrame ? t : previousLastTokens[sIdx]
                case 1:
                    currentStarts[sIdx] = sIdx == 1 ? (t - 1) : previousStarts[sIdx - 1]
                    currentLastTokens[sIdx] = isMatchFrame ? t : previousLastTokens[sIdx - 1]
                default:
                    currentStarts[sIdx] = previousStarts[sIdx - 2]
                    currentLastTokens[sIdx] = isMatchFrame ? t : previousLastTokens[sIdx - 2]
                }
            }
            let scTok = currentScores[sTok]
            let scBlank = currentScores[sBlank]
            if scTok >= scBlank {
                scores[t] = scTok
                starts[t] = currentStarts[sTok]
                ends[t] = currentLastTokens[sTok]
            } else {
                scores[t] = scBlank
                starts[t] = currentStarts[sBlank]
                ends[t] = currentLastTokens[sBlank]
            }
            swap(&previousScores, &currentScores)
            swap(&previousStarts, &currentStarts)
            swap(&previousLastTokens, &currentLastTokens)
        }

        let wildcardFreeCount = nonWildcardCount(keywordTokens)
        let normFactor = max(1, wildcardFreeCount)
        var candidates: [(score: Float, startFrame: Int, endFrame: Int)] = []

        for t in N...T {
            let rawScore = scores[t]
            let normalizedScore = normalizedAlignmentScore(rawScore, tokenCount: normFactor)
            guard normalizedScore.isFinite else { continue }
            let prevScore = t > N ? normalizedAlignmentScore(scores[t - 1], tokenCount: normFactor) : -.infinity
            let nextScore = t < T ? normalizedAlignmentScore(scores[t + 1], tokenCount: normFactor) : -.infinity
            if normalizedScore >= prevScore && normalizedScore > nextScore && normalizedScore >= minScore {
                candidates.append((score: normalizedScore, startFrame: starts[t], endFrame: ends[t]))
            }
        }

        if candidates.isEmpty {
            var bestEnd = 0
            var bestScore = -Float.greatestFiniteMagnitude
            for t in N...T {
                let normalizedScore = normalizedAlignmentScore(scores[t], tokenCount: normFactor)
                guard normalizedScore.isFinite else { continue }
                if normalizedScore > bestScore {
                    bestScore = normalizedScore
                    bestEnd = t
                }
            }
            if bestEnd > 0 && bestScore.isFinite && bestScore >= minScore {
                candidates.append((score: bestScore, startFrame: starts[bestEnd], endFrame: ends[bestEnd]))
            }
        }

        guard mergeOverlap else { return candidates }

        let sorted = candidates.sorted { $0.startFrame < $1.startFrame }
        var merged: [(score: Float, startFrame: Int, endFrame: Int)] = []

        for candidate in sorted {
            if let last = merged.last {
                if candidate.startFrame <= last.endFrame {
                    var best = candidate.score > last.score ? candidate : last
                    best.endFrame = max(last.endFrame, candidate.endFrame)
                    merged[merged.count - 1] = best
                } else {
                    merged.append(candidate)
                }
            } else {
                merged.append(candidate)
            }
        }

        return merged
    }
}
