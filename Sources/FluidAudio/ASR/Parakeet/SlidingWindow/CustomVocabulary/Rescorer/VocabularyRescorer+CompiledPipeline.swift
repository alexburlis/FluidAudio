import Foundation

// MARK: - Compiled Vocabulary, Shared Transcript, Unified Scoring, and Incremental Checkpoints

extension VocabularyRescorer {

    // MARK: - Character Histogram & Bounded Edit Distance

    /// 37-bin bitmask histogram (`a-z`, `0-9`, `other`). Each occurrence count increments
    /// the bit level, so counting intersecting bits equals summing per-bin minimums.
    static func histogramMasks(asciiBytes: [UInt8]) -> [UInt64] {
        var counts = [Int](repeating: 0, count: 37)
        var levels: [UInt64] = [0]
        for b in asciiBytes {
            let bin: Int
            if b >= 97 && b <= 122 {
                bin = Int(b - 97)
            } else if b >= 48 && b <= 57 {
                bin = 26 + Int(b - 48)
            } else {
                bin = 36
            }
            let level = counts[bin]
            if level == levels.count { levels.append(0) }
            levels[level] |= UInt64(1) << bin
            counts[bin] += 1
        }
        return levels
    }

    static func histogramMasks(chars: [Character]) -> [UInt64] {
        var counts = [Int](repeating: 0, count: 37)
        var levels: [UInt64] = [0]
        for ch in chars {
            let bin: Int
            switch ch.asciiValue {
            case let ascii? where (97...122).contains(ascii): bin = Int(ascii - 97)
            case let ascii? where (48...57).contains(ascii): bin = 26 + Int(ascii - 48)
            default: bin = 36
            }
            let level = counts[bin]
            if level == levels.count { levels.append(0) }
            levels[level] |= UInt64(1) << bin
            counts[bin] += 1
        }
        return levels
    }

    static func fillHistogram(asciiBytes: [UInt8], counts: inout [Int], levels: inout [UInt64]) {
        for idx in 0..<37 { counts[idx] = 0 }
        levels.removeAll(keepingCapacity: true)
        levels.append(0)
        for b in asciiBytes {
            let bin: Int
            if b >= 97 && b <= 122 {
                bin = Int(b - 97)
            } else if b >= 48 && b <= 57 {
                bin = 26 + Int(b - 48)
            } else {
                bin = 36
            }
            let level = counts[bin]
            if level == levels.count { levels.append(0) }
            levels[level] |= UInt64(1) << bin
            counts[bin] += 1
        }
    }

    @inline(__always)
    static func histogramOverlapMeets(
        lhs: [UInt64],
        lhsLen: Int,
        rhs: [UInt64],
        rhsLen: Int,
        required: Int
    ) -> Bool {
        if required <= 0 { return true }
        guard !lhs.isEmpty, !rhs.isEmpty else { return false }
        if (lhs[0] & ~rhs[0]).nonzeroBitCount > lhsLen - required { return false }
        if (rhs[0] & ~lhs[0]).nonzeroBitCount > rhsLen - required { return false }
        var overlap = (lhs[0] & rhs[0]).nonzeroBitCount
        if overlap < required {
            let minLevels = min(lhs.count, rhs.count)
            if minLevels > 1 {
                for i in 1..<minLevels {
                    overlap += (lhs[i] & rhs[i]).nonzeroBitCount
                    if overlap >= required { return true }
                }
            }
        }
        return overlap >= required
    }

    struct EditDistanceScratch {
        var prev: [Int] = []
        var curr: [Int] = []
        var concatBytes: [UInt8] = []
        var concatChars: [Character] = []
        var concatHistogram: [UInt64] = []
        var counts = [Int](repeating: 0, count: 37)

        @inline(__always)
        mutating func boundedDistance(
            _ a: [UInt8],
            _ b: [UInt8],
            limit: Int
        ) -> Int? {
            let n = a.count
            let m = b.count
            if abs(n - m) > limit { return nil }
            if n == 0 || m == 0 {
                let d = max(n, m)
                return d <= limit ? d : nil
            }
            if prev.count < m + 1 { prev = [Int](repeating: 0, count: m + 1) }
            if curr.count < m + 1 { curr = [Int](repeating: 0, count: m + 1) }
            for j in 0...m { prev[j] = j }
            for i in 1...n {
                curr[0] = i
                var rowMin = i
                let ai = a[i - 1]
                for j in 1...m {
                    let cost = ai == b[j - 1] ? 0 : 1
                    let del = prev[j] + 1
                    let ins = curr[j - 1] + 1
                    let sub = prev[j - 1] + cost
                    let val = min(del, min(ins, sub))
                    curr[j] = val
                    if val < rowMin { rowMin = val }
                }
                if rowMin > limit { return nil }
                swap(&prev, &curr)
            }
            return prev[m] <= limit ? prev[m] : nil
        }

        @inline(__always)
        mutating func boundedDistance(
            _ a: [Character],
            _ b: [Character],
            limit: Int
        ) -> Int? {
            let n = a.count
            let m = b.count
            if abs(n - m) > limit { return nil }
            if n == 0 || m == 0 {
                let d = max(n, m)
                return d <= limit ? d : nil
            }
            if prev.count < m + 1 { prev = [Int](repeating: 0, count: m + 1) }
            if curr.count < m + 1 { curr = [Int](repeating: 0, count: m + 1) }
            for j in 0...m { prev[j] = j }
            for i in 1...n {
                curr[0] = i
                var rowMin = i
                let ai = a[i - 1]
                for j in 1...m {
                    let cost = ai == b[j - 1] ? 0 : 1
                    let del = prev[j] + 1
                    let ins = curr[j - 1] + 1
                    let sub = prev[j - 1] + cost
                    let val = min(del, min(ins, sub))
                    curr[j] = val
                    if val < rowMin { rowMin = val }
                }
                if rowMin > limit { return nil }
                swap(&prev, &curr)
            }
            return prev[m] <= limit ? prev[m] : nil
        }

        /// Returns exact `stringSimilarity(a, b)` when `>= minSimilarity`, otherwise `nil`.
        @inline(__always)
        mutating func boundedSimilarity(
            asciiA: [UInt8],
            histA: [UInt64],
            form: CompiledForm,
            minSimilarity: Float
        ) -> Float? {
            if form.isASCII {
                let lenA = asciiA.count
                let lenB = form.length
                let maxLen = max(lenA, lenB)
                guard maxLen > 0 else { return 1.0 }
                // Add small slack for Float rounding so borderline matches are never pruned.
                let maxEdits = max(0, Int(floor(Double(1.0 - Double(minSimilarity)) * Double(maxLen) + 1e-4)))
                if abs(lenA - lenB) > maxEdits { return nil }
                let required = maxLen - maxEdits
                if !histogramOverlapMeets(
                    lhs: histA, lhsLen: lenA, rhs: form.histogram, rhsLen: lenB, required: required
                ) {
                    return nil
                }
                guard let dist = boundedDistance(asciiA, form.asciiBytes, limit: maxEdits) else {
                    return nil
                }
                let sim = 1.0 - Float(dist) / Float(maxLen)
                return sim >= minSimilarity ? sim : nil
            }
            let charsA = asciiA.map { Character(UnicodeScalar($0)) }
            let lenA = charsA.count
            let lenB = form.length
            let maxLen = max(lenA, lenB)
            guard maxLen > 0 else { return 1.0 }
            let maxEdits = max(0, Int(floor(Double(1.0 - Double(minSimilarity)) * Double(maxLen) + 1e-4)))
            if abs(lenA - lenB) > maxEdits { return nil }
            guard let dist = boundedDistance(charsA, form.chars, limit: maxEdits) else { return nil }
            let sim = 1.0 - Float(dist) / Float(maxLen)
            return sim >= minSimilarity ? sim : nil
        }

        @inline(__always)
        mutating func boundedSimilarity(
            charsA: [Character],
            histA: [UInt64],
            form: CompiledForm,
            minSimilarity: Float
        ) -> Float? {
            let lenA = charsA.count
            let lenB = form.length
            let maxLen = max(lenA, lenB)
            guard maxLen > 0 else { return 1.0 }
            let maxEdits = max(0, Int(floor(Double(1.0 - Double(minSimilarity)) * Double(maxLen) + 1e-4)))
            if abs(lenA - lenB) > maxEdits { return nil }
            let required = maxLen - maxEdits
            if !histogramOverlapMeets(
                lhs: histA, lhsLen: lenA, rhs: form.histogram, rhsLen: lenB, required: required
            ) {
                return nil
            }
            let formChars: [Character] = form.isASCII ? form.asciiBytes.map { Character(UnicodeScalar($0)) } : form.chars
            guard let dist = boundedDistance(charsA, formChars, limit: maxEdits) else { return nil }
            let sim = 1.0 - Float(dist) / Float(maxLen)
            return sim >= minSimilarity ? sim : nil
        }
    }

    // MARK: - Compiled Vocabulary

    public struct CompiledForm: Sendable {
        public let normalized: String
        public let wordCount: Int
        public let matchedAlias: String?
        public let isASCII: Bool
        public let asciiBytes: [UInt8]
        public let chars: [Character]
        public let length: Int
        public let histogram: [UInt64]
        public let compact: String
    }

    public struct CompiledTerm: Sendable {
        public let termIndex: Int
        public let term: CustomVocabularyTerm
        public let vocabTerm: String
        public let vocabTermLength: Int
        public let canonicalKey: String
        public let vocabTokens: [Int]
        public let vocabNoBoundaryTokens: [Int]?
        public let minSimilarityOverride: Float?
        public let normalizedSet: Set<String>
        public let preflightForms: [String]
        public let singleWordForms: [CompiledForm]
        public let multiWordForms: [CompiledForm]
        public let minMultiWordCount: Int
        public let maxMultiWordCount: Int
        public let maxMultiSpan: Int
        public let multiFormComponentCounts: Set<Int>
        public let multiFormWords: Set<String>
        public let neverReplaceEntries: [String]
    }

    public struct CompiledPreflightForm: Sendable {
        public let canonicalNormalized: String
        public let isASCII: Bool
        public let asciiBytes: [UInt8]
        public let chars: [Character]
        public let histogram: [UInt64]
    }

    public struct CompiledPreflightBucket: Sendable {
        public let length: Int
        public let minSimilarityOverride: Float?
        public let forms: [CompiledPreflightForm]
    }

    public struct CompiledVocabulary: Sendable {
        public let terms: [CompiledTerm]
        public let canonicalByLength: [Int: Set<String>]
        public let preflightBuckets: [CompiledPreflightBucket]
        public let minTermLength: Int
    }

    static func compileForm(_ form: NormalizedForm) -> CompiledForm {
        let lower = form.normalized.lowercased()
        let isASCII = lower.utf8.allSatisfy { $0 < 128 }
        let asciiBytes: [UInt8] = isASCII ? Array(lower.utf8) : []
        let chars: [Character] = isASCII ? [] : Array(lower)
        let length = isASCII ? asciiBytes.count : chars.count
        let histogram = isASCII ? histogramMasks(asciiBytes: asciiBytes) : histogramMasks(chars: chars)
        let compact = lower.filter { $0 != " " && $0 != "-" && $0 != "'" }
        return CompiledForm(
            normalized: form.normalized,
            wordCount: form.wordCount,
            matchedAlias: form.matchedAlias,
            isASCII: isASCII,
            asciiBytes: asciiBytes,
            chars: chars,
            length: length,
            histogram: histogram,
            compact: compact
        )
    }

    static func compileVocabulary(
        vocabulary: CustomVocabularyContext,
        formsByKey: [TermFormKey: [NormalizedForm]],
        neverReplaceForms: [String: [String]],
        tokenizer: CtcTokenizer?
    ) -> CompiledVocabulary {
        var compiledTerms: [CompiledTerm] = []
        compiledTerms.reserveCapacity(vocabulary.terms.count)

        var canonicalByLength: [Int: Set<String>] = [:]
        struct PreflightKey: Hashable {
            let length: Int
            let minSimilarityOverride: Float?
        }
        var preflightMap: [PreflightKey: [CompiledPreflightForm]] = [:]

        for (index, term) in vocabulary.terms.enumerated() {
            let vocabTerm = term.text
            let canonicalKey = normalizedLexical(vocabTerm)
            let canonicalWordCount = canonicalKey.split(separator: " ").count
            if canonicalWordCount > 0 {
                canonicalByLength[canonicalWordCount, default: []].insert(canonicalKey)
            }

            let vocabTokens = term.ctcTokenIds ?? term.tokenIds ?? []
            let noBoundary: [Int]?
            if let tokenizer, !vocabTokens.isEmpty {
                let alt = tokenizer.encodeWithoutBoundary(vocabTerm)
                noBoundary = (!alt.isEmpty && alt != vocabTokens) ? alt : nil
            } else {
                noBoundary = nil
            }

            let forms = formsByKey[TermFormKey(term)] ?? []
            let normalizedSet = Set(forms.map(\.normalized))
            let compiledForms = forms.map(compileForm)
            let singleForms = compiledForms.filter { $0.wordCount == 1 }
            let multiForms = compiledForms.filter { $0.wordCount > 1 }
            let maxWC = multiForms.map(\.wordCount).max() ?? 0
            let minWC = multiForms.map(\.wordCount).min() ?? 0
            let maxSpan = min(4, maxWC + 1)
            let componentCounts = Set(
                multiForms.map { $0.normalized.split { $0 == " " || $0 == "-" }.count }
            )
            let multiWords = Set(
                multiForms.flatMap { $0.normalized.split(separator: " ").map(String.init) }
            )
            var rawForms = [term.text]
            rawForms.append(contentsOf: term.aliases ?? [])
            let preflightForms = Array(Set(rawForms.map(normalizeForSimilarity).filter { !$0.isEmpty }))

            compiledTerms.append(
                CompiledTerm(
                    termIndex: index,
                    term: term,
                    vocabTerm: vocabTerm,
                    vocabTermLength: vocabTerm.count,
                    canonicalKey: canonicalKey,
                    vocabTokens: vocabTokens,
                    vocabNoBoundaryTokens: noBoundary,
                    minSimilarityOverride: term.minSimilarity,
                    normalizedSet: normalizedSet,
                    preflightForms: preflightForms,
                    singleWordForms: singleForms,
                    multiWordForms: multiForms,
                    minMultiWordCount: minWC,
                    maxMultiWordCount: maxWC,
                    maxMultiSpan: maxSpan,
                    multiFormComponentCounts: componentCounts,
                    multiFormWords: multiWords,
                    neverReplaceEntries: neverReplaceForms[term.textLowercased] ?? []
                )
            )

            // Build preflight buckets identical to Paraspeech's buildPreflightEntries.
            if vocabTerm.count >= vocabulary.minTermLength && !vocabTokens.isEmpty {
                let canonical = normalizeForSimilarity(vocabTerm)
                var seen = Set<String>()
                func include(_ norm: String) {
                    guard !norm.isEmpty, seen.insert(norm).inserted else { return }
                    let lower = norm.lowercased()
                    let isASCII = lower.utf8.allSatisfy { $0 < 128 }
                    let asciiBytes = isASCII ? Array(lower.utf8) : []
                    let chars = isASCII ? [] : Array(lower)
                    let length = isASCII ? asciiBytes.count : chars.count
                    let hist = isASCII ? histogramMasks(asciiBytes: asciiBytes) : histogramMasks(chars: chars)
                    let key = PreflightKey(length: length, minSimilarityOverride: term.minSimilarity)
                    preflightMap[key, default: []].append(
                        CompiledPreflightForm(
                            canonicalNormalized: canonical,
                            isASCII: isASCII,
                            asciiBytes: asciiBytes,
                            chars: chars,
                            histogram: hist
                        )
                    )
                }
                for raw in [term.text] + (term.aliases ?? []) {
                    let norm = normalizeForSimilarity(raw)
                    include(norm)
                    if norm.contains(" ") { include(norm.replacingOccurrences(of: " ", with: "")) }
                }
            }
        }

        let buckets = preflightMap.map {
            CompiledPreflightBucket(length: $0.key.length, minSimilarityOverride: $0.key.minSimilarityOverride, forms: $0.value)
        }
        return CompiledVocabulary(
            terms: compiledTerms,
            canonicalByLength: canonicalByLength,
            preflightBuckets: buckets,
            minTermLength: vocabulary.minTermLength
        )
    }

    // MARK: - Shared Prepared Transcript

    public struct PreparedWord: Sendable {
        public let word: String
        public let startTime: Double
        public let endTime: Double
        public let tokenRange: Range<Int>?
        public let minConfidence: Float?
        public let normalized: String
        public let lexical: String
        public let isASCII: Bool
        public let asciiBytes: [UInt8]
        public let chars: [Character]
        public let normalizedLength: Int
        public let histogram: [UInt64]
        public let componentCount: Int
        public let isSentenceInitial: Bool
        public let utf8LexicalRange: Range<Int>?
        public let timing: WordTiming
    }

    public struct PreparedTranscript: Sendable {
        public let baseText: String
        public let tokenTimings: [TokenTiming]
        public let words: [PreparedWord]
        public let wordTimings: [WordTiming]
        public let baseWords: [String]
        public let hasJoinedWords: Bool
        public let alignedWordRanges: [Range<Int>?]
        public let wordEndUTF8Offsets: [Int]?
        public let alignmentHasNoBranchPoints: Bool

        public init(
            baseText: String,
            tokenTimings: [TokenTiming],
            words: [PreparedWord],
            wordTimings: [WordTiming],
            baseWords: [String],
            hasJoinedWords: Bool,
            alignedWordRanges: [Range<Int>?],
            wordEndUTF8Offsets: [Int]?,
            alignmentHasNoBranchPoints: Bool
        ) {
            self.baseText = baseText
            self.tokenTimings = tokenTimings
            self.words = words
            self.wordTimings = wordTimings
            self.baseWords = baseWords
            self.hasJoinedWords = hasJoinedWords
            self.alignedWordRanges = alignedWordRanges
            self.wordEndUTF8Offsets = wordEndUTF8Offsets
            self.alignmentHasNoBranchPoints = alignmentHasNoBranchPoints
        }
    }

    private static let workerOpeningPunctuation: Set<Character> = [
        "\"", "“", "«", "‹", "「", "『", "(", "[", "{",
    ]
    private static let workerClosingPunctuation: Set<Character> = [
        ".", "!", "?", ",", ";", ":", "…", "。", "、", "；",
        "\"", "”", "»", "›", "」", "』", ")", "]", "}",
    ]

    public static func strippingWorkerBoundaryPunctuation(_ phrase: String) -> String {
        phrase.split(separator: " ").compactMap { token -> Substring? in
            var slice = token[...]
            while let first = slice.first, workerOpeningPunctuation.contains(first) {
                slice = slice.dropFirst()
            }
            while let last = slice.last, workerClosingPunctuation.contains(last) {
                slice = slice.dropLast()
            }
            return slice.isEmpty ? nil : slice
        }.joined(separator: " ")
    }

    private static func workerLexicalUTF8Range(
        for exactRange: Range<String.Index>,
        in transcript: String
    ) -> Range<Int>? {
        var lower = exactRange.lowerBound
        var upper = exactRange.upperBound
        while lower < upper, workerOpeningPunctuation.contains(transcript[lower]) {
            lower = transcript.index(after: lower)
        }
        while lower < upper {
            let prev = transcript.index(before: upper)
            guard workerClosingPunctuation.contains(transcript[prev]) else { break }
            upper = prev
        }
        guard lower < upper,
            let lowerUTF8 = lower.samePosition(in: transcript.utf8),
            let upperUTF8 = upper.samePosition(in: transcript.utf8)
        else {
            return nil
        }
        let start = transcript.utf8.distance(from: transcript.utf8.startIndex, to: lowerUTF8)
        let end = transcript.utf8.distance(from: transcript.utf8.startIndex, to: upperUTF8)
        return start..<end
    }

    private static func findUTF8Substring(
        _ needle: String,
        in haystack: String,
        from cursor: String.UTF8View.Index
    ) -> Range<String.Index>? {
        let needleUTF8 = needle.utf8
        guard !needleUTF8.isEmpty else { return nil }
        let hayUTF8 = haystack.utf8
        let needleCount = needleUTF8.count
        let hayEnd = hayUTF8.endIndex
        var pos = cursor
        let firstByte = needleUTF8[needleUTF8.startIndex]

        while pos < hayEnd {
            if hayUTF8[pos] == firstByte {
                var i = pos
                var j = needleUTF8.startIndex
                var matched = true
                while j < needleUTF8.endIndex {
                    if i == hayEnd || hayUTF8[i] != needleUTF8[j] {
                        matched = false
                        break
                    }
                    hayUTF8.formIndex(after: &i)
                    needleUTF8.formIndex(after: &j)
                }
                if matched,
                    let lower = String.Index(pos, within: haystack),
                    let upper = String.Index(i, within: haystack)
                {
                    return lower..<upper
                }
            }
            if hayUTF8.distance(from: pos, to: hayEnd) < needleCount { break }
            hayUTF8.formIndex(after: &pos)
        }
        return nil
    }

    @inline(__always)
    static func countHyphenComponents(_ normalized: String) -> Int {
        var count = 0
        var inComponent = false
        for b in normalized.utf8 {
            if b == 45 {
                inComponent = false
            } else if !inComponent {
                count += 1
                inComponent = true
            }
        }
        return max(1, count)
    }

    @inline(__always)
    private static func tokensIdentical(_ a: TokenTiming, _ b: TokenTiming) -> Bool {
        a.tokenId == b.tokenId
            && a.startTime.bitPattern == b.startTime.bitPattern
            && a.endTime.bitPattern == b.endTime.bitPattern
            && a.confidence.bitPattern == b.confidence.bitPattern
            && a.token.utf8.elementsEqual(b.token.utf8)
    }

    @inline(__always)
    private static func isSentenceEndingWord(_ word: String) -> Bool {
        var prev = word[...]
        while let last = prev.last, "\"”'’)]}".contains(last) {
            prev = prev.dropLast()
        }
        return prev.last.map { ".!?".contains($0) } ?? false
    }

    /// Build the shared transcript word representation once, optionally reusing an identical prefix.
    public static func prepareTranscript(
        transcript: String,
        tokenTimings: [TokenTiming],
        includeUTF8Alignment: Bool = true,
        reusing previous: PreparedTranscript? = nil
    ) -> PreparedTranscript {
        var words: [PreparedWord] = []
        var wordTimings: [WordTiming] = []
        var baseWords: [String] = []
        var hasJoinedWords = false

        var reusedWordCount = 0
        var startTokenIndex = 0
        var workerCursor = transcript.utf8.startIndex
        var workerWordEnds: [Int] = []

        if let previous, !previous.tokenTimings.isEmpty, !tokenTimings.isEmpty {
            let maxCommon = min(previous.tokenTimings.count, tokenTimings.count)
            var commonTokens = 0
            while commonTokens < maxCommon && tokensIdentical(previous.tokenTimings[commonTokens], tokenTimings[commonTokens]) {
                commonTokens += 1
            }
            if commonTokens > 0 {
                let isExactTokenMatch = (commonTokens == previous.tokenTimings.count && commonTokens == tokenTimings.count)
                for w in previous.words {
                    guard let range = w.tokenRange else { break }
                    // Keep the final word only when the entire token array matched or
                    // the next token strictly starts a new word (so no continuation merges in).
                    if isExactTokenMatch && range.upperBound <= commonTokens {
                        reusedWordCount += 1
                    } else if range.upperBound < commonTokens {
                        reusedWordCount += 1
                    } else if range.upperBound == commonTokens,
                        commonTokens < tokenTimings.count,
                        isWordBoundary(tokenTimings[commonTokens].token)
                    {
                        reusedWordCount += 1
                    } else {
                        break
                    }
                }
                if reusedWordCount > 0, let lastRange = previous.words[reusedWordCount - 1].tokenRange {
                    // Verify the transcript prefix matches bytes up to the last reused word's end.
                    let canReuseWorkerRanges: Bool
                    if let prevEnds = previous.wordEndUTF8Offsets,
                        prevEnds.count >= reusedWordCount,
                        transcript.utf8.count >= prevEnds[reusedWordCount - 1]
                    {
                        let byteEnd = prevEnds[reusedWordCount - 1]
                        canReuseWorkerRanges = previous.baseText.utf8.prefix(byteEnd).elementsEqual(
                            transcript.utf8.prefix(byteEnd)
                        )
                    } else {
                        canReuseWorkerRanges = false
                    }
                    if canReuseWorkerRanges {
                        let byteEnd = previous.wordEndUTF8Offsets![reusedWordCount - 1]
                        startTokenIndex = lastRange.upperBound
                        workerCursor = transcript.utf8.index(transcript.utf8.startIndex, offsetBy: byteEnd)
                        words.reserveCapacity(reusedWordCount + (tokenTimings.count - startTokenIndex) / 2 + 1)
                        wordTimings.reserveCapacity(reusedWordCount + (tokenTimings.count - startTokenIndex) / 2 + 1)
                        baseWords.reserveCapacity(reusedWordCount + (tokenTimings.count - startTokenIndex) / 2 + 1)
                        workerWordEnds.reserveCapacity(reusedWordCount + (tokenTimings.count - startTokenIndex) / 2 + 1)
                        for idx in 0..<reusedWordCount {
                            let w = previous.words[idx]
                            words.append(w)
                            wordTimings.append(w.timing)
                            baseWords.append(w.word)
                            if w.componentCount > 1 { hasJoinedWords = true }
                            workerWordEnds.append(previous.wordEndUTF8Offsets![idx])
                        }
                    } else {
                        reusedWordCount = 0
                    }
                }
            }
        }

        if reusedWordCount == 0 {
            let est = tokenTimings.count / 2 + 1
            words.reserveCapacity(est)
            wordTimings.reserveCapacity(est)
            baseWords.reserveCapacity(est)
            workerWordEnds.reserveCapacity(est)
        }

        func appendWord(
            _ trimmed: String,
            startTime: Double,
            endTime: Double,
            tokenRange: Range<Int>?,
            minConfidence: Float?
        ) {
            let isSentenceInitial = words.isEmpty ? true : isSentenceEndingWord(words[words.count - 1].word)
            let normalized = normalizeForSimilarity(trimmed)
            let lexical = normalized.utf8.allSatisfy({ $0 < 128 }) && trimmed.utf8.allSatisfy({ $0 < 128 })
                ? normalized
                : normalizedLexical(trimmed)
            let isASCII = normalized.utf8.allSatisfy { $0 < 128 }
            let asciiBytes = isASCII ? Array(normalized.utf8) : []
            let chars = isASCII ? [] : Array(normalized)
            let normLen = isASCII ? asciiBytes.count : chars.count
            let histogram = isASCII ? histogramMasks(asciiBytes: asciiBytes) : histogramMasks(chars: chars)
            let componentCount = countHyphenComponents(normalized)
            if componentCount > 1 { hasJoinedWords = true }

            let utf8Range: Range<Int>?
            if !transcript.isEmpty {
                if let exactMatch = findUTF8Substring(trimmed, in: transcript, from: workerCursor) {
                    workerCursor = exactMatch.upperBound.samePosition(in: transcript.utf8) ?? transcript.utf8.endIndex
                    utf8Range = workerLexicalUTF8Range(for: exactMatch, in: transcript)
                } else {
                    let core = strippingWorkerBoundaryPunctuation(trimmed)
                    if !core.isEmpty,
                        let fallbackMatch = findUTF8Substring(core, in: transcript, from: workerCursor)
                    {
                        workerCursor =
                            fallbackMatch.upperBound.samePosition(in: transcript.utf8) ?? transcript.utf8.endIndex
                        utf8Range = workerLexicalUTF8Range(for: fallbackMatch, in: transcript)
                    } else {
                        utf8Range = nil
                    }
                }
            } else {
                utf8Range = nil
            }
            workerWordEnds.append(transcript.utf8.distance(from: transcript.utf8.startIndex, to: workerCursor))

            let wt = WordTiming(
                word: trimmed,
                startTime: startTime,
                endTime: endTime,
                tokenRange: tokenRange,
                minConfidence: minConfidence
            )
            words.append(
                PreparedWord(
                    word: trimmed,
                    startTime: startTime,
                    endTime: endTime,
                    tokenRange: tokenRange,
                    minConfidence: minConfidence,
                    normalized: normalized,
                    lexical: lexical,
                    isASCII: isASCII,
                    asciiBytes: asciiBytes,
                    chars: chars,
                    normalizedLength: normLen,
                    histogram: histogram,
                    componentCount: componentCount,
                    isSentenceInitial: isSentenceInitial,
                    utf8LexicalRange: utf8Range,
                    timing: wt
                )
            )
            wordTimings.append(wt)
            baseWords.append(trimmed)
        }

        // Group tokens starting at startTokenIndex into words.
        var currentWord = ""
        var wordStart: Double = 0
        var wordEnd: Double = 0
        var wordTokenStart = 0
        var wordTokenEnd = 0
        var wordTokensAreContiguous = true
        var wordMinConfidence = Float.infinity

        for tokenIndex in startTokenIndex..<tokenTimings.count {
            let timing = tokenTimings[tokenIndex]
            let token = timing.token
            if token.isEmpty || token == "<blank>" || token == "<pad>" {
                continue
            }

            let startsNewWord = isWordBoundary(token) || currentWord.isEmpty
            if startsNewWord && !currentWord.isEmpty {
                let trimmed = trimASCIIWhitespace(currentWord)
                if !trimmed.isEmpty {
                    appendWord(
                        trimmed,
                        startTime: wordStart,
                        endTime: wordEnd,
                        tokenRange: wordTokensAreContiguous ? wordTokenStart..<wordTokenEnd : nil,
                        minConfidence: wordMinConfidence.isFinite ? wordMinConfidence : nil
                    )
                }
                currentWord = ""
            }

            if startsNewWord {
                currentWord = stripWordBoundaryPrefix(token)
                wordStart = timing.startTime
                wordTokenStart = tokenIndex
                wordTokensAreContiguous = true
                wordMinConfidence = .infinity
            } else {
                if tokenIndex != wordTokenEnd {
                    wordTokensAreContiguous = false
                }
                currentWord += token
            }
            wordEnd = timing.endTime
            wordTokenEnd = tokenIndex + 1
            if containsAlphanumeric(token) {
                wordMinConfidence = min(wordMinConfidence, timing.confidence)
            }
        }

        let finalTrimmed = trimASCIIWhitespace(currentWord)
        if !finalTrimmed.isEmpty {
            appendWord(
                finalTrimmed,
                startTime: wordStart,
                endTime: wordEnd,
                tokenRange: wordTokensAreContiguous ? wordTokenStart..<wordTokenEnd : nil,
                minConfidence: wordMinConfidence.isFinite ? wordMinConfidence : nil
            )
        }

        let alignedRanges: [Range<Int>?]
        let alignEndOffsets: [Int]?
        let hasNoBranchPoints: Bool

        if !includeUTF8Alignment {
            alignedRanges = []
            alignEndOffsets = nil
            hasNoBranchPoints = false
        } else if let previous,
            previous.alignmentHasNoBranchPoints,
            reusedWordCount > 0,
            let prevEnds = previous.wordEndUTF8Offsets,
            prevEnds.count >= reusedWordCount,
            reusedWordCount <= words.count,
            previous.alignedWordRanges.count >= reusedWordCount,
            transcript.utf8.count >= prevEnds[reusedWordCount - 1],
            previous.baseText.utf8.prefix(prevEnds[reusedWordCount - 1]).elementsEqual(
                transcript.utf8.prefix(prevEnds[reusedWordCount - 1])
            )
        {
            if reusedWordCount == words.count && previous.baseText.utf8.elementsEqual(transcript.utf8) {
                alignedRanges = previous.alignedWordRanges
                alignEndOffsets = prevEnds
                hasNoBranchPoints = true
            } else {
                let prefixByteEnd = prevEnds[reusedWordCount - 1]
                let suffixStartUTF8 = transcript.utf8.index(transcript.utf8.startIndex, offsetBy: prefixByteEnd)
                if let suffixStart = String.Index(suffixStartUTF8, within: transcript) {
                    let suffixText = String(transcript[suffixStart...])
                    let suffixWords = Array(baseWords[reusedWordCount...])
                    if suffixWords.isEmpty {
                        if suffixText.allSatisfy(Self.isInterWordDelimiter) {
                            alignedRanges = Array(previous.alignedWordRanges[0..<reusedWordCount])
                            alignEndOffsets = Array(prevEnds[0..<reusedWordCount])
                            hasNoBranchPoints = true
                        } else {
                            let full = alignBaseWordsToUTF8RangesDetailed(baseText: transcript, baseWords: baseWords)
                            alignedRanges = full.ranges
                            alignEndOffsets = full.wordEndUTF8Offsets
                            hasNoBranchPoints = !full.hasBranchPoints
                        }
                    } else {
                        let suffixAlign = alignBaseWordsToUTF8RangesDetailed(baseText: suffixText, baseWords: suffixWords)
                        if !suffixAlign.hasBranchPoints, let suffixEnds = suffixAlign.wordEndUTF8Offsets {
                            var combinedRanges: [Range<Int>?] = []
                            var combinedEnds: [Int] = []
                            combinedRanges.reserveCapacity(baseWords.count)
                            combinedEnds.reserveCapacity(baseWords.count)
                            combinedRanges.append(contentsOf: previous.alignedWordRanges[0..<reusedWordCount])
                            combinedEnds.append(contentsOf: prevEnds[0..<reusedWordCount])
                            for r in suffixAlign.ranges {
                                combinedRanges.append(r.map { ($0.lowerBound + prefixByteEnd)..<($0.upperBound + prefixByteEnd) })
                            }
                            for e in suffixEnds {
                                combinedEnds.append(e + prefixByteEnd)
                            }
                            alignedRanges = combinedRanges
                            alignEndOffsets = combinedEnds
                            hasNoBranchPoints = true
                        } else {
                            let full = alignBaseWordsToUTF8RangesDetailed(baseText: transcript, baseWords: baseWords)
                            alignedRanges = full.ranges
                            alignEndOffsets = full.wordEndUTF8Offsets
                            hasNoBranchPoints = !full.hasBranchPoints
                        }
                    }
                } else {
                    let full = alignBaseWordsToUTF8RangesDetailed(baseText: transcript, baseWords: baseWords)
                    alignedRanges = full.ranges
                    alignEndOffsets = full.wordEndUTF8Offsets
                    hasNoBranchPoints = !full.hasBranchPoints
                }
            }
        } else {
            let full = alignBaseWordsToUTF8RangesDetailed(baseText: transcript, baseWords: baseWords)
            alignedRanges = full.ranges
            alignEndOffsets = full.wordEndUTF8Offsets
            hasNoBranchPoints = !full.hasBranchPoints
        }

        // Prefer alignment end offsets when available; otherwise leave nil to disable unsafe prefix reuse.
        let effectiveEndOffsets = hasNoBranchPoints ? alignEndOffsets : nil

        return PreparedTranscript(
            baseText: transcript,
            tokenTimings: tokenTimings,
            words: words,
            wordTimings: wordTimings,
            baseWords: baseWords,
            hasJoinedWords: hasJoinedWords,
            alignedWordRanges: alignedRanges,
            wordEndUTF8Offsets: effectiveEndOffsets,
            alignmentHasNoBranchPoints: hasNoBranchPoints
        )
    }

    // MARK: - Per-Call Token & Acoustic Evaluation Cache

    struct EvaluationCache {
        struct FrameKey: Hashable {
            let start: Int
            let end: Int
            let tokens: [Int]
        }

        private var boundaryTokens: [String: [Int]] = [:]
        private var noBoundaryTokens: [String: [Int]] = [:]
        private var dpResults: [FrameKey: (score: Float, startFrame: Int, endFrame: Int)] = [:]
        var dpScratch = CtcDPAlgorithm.DPScratch()

        mutating func encode(_ text: String, using tokenizer: CtcTokenizer) -> [Int] {
            if let cached = boundaryTokens[text] { return cached }
            let ids = tokenizer.encode(text)
            boundaryTokens[text] = ids
            return ids
        }

        mutating func encodeWithoutBoundary(_ text: String, using tokenizer: CtcTokenizer) -> [Int] {
            if let cached = noBoundaryTokens[text] { return cached }
            let ids = tokenizer.encodeWithoutBoundary(text)
            noBoundaryTokens[text] = ids
            return ids
        }

        mutating func scoreConstrained(
            logProbs: [[Float]],
            tokens: [Int],
            searchStart: Int,
            searchEnd: Int,
            blankId: Int
        ) -> (score: Float, startFrame: Int, endFrame: Int) {
            let clampedStart = max(0, searchStart)
            let clampedEnd = min(logProbs.count, searchEnd)
            guard !tokens.isEmpty, clampedEnd > clampedStart, clampedEnd - clampedStart >= tokens.count else {
                return (-Float.infinity, clampedStart, clampedStart)
            }
            let key = FrameKey(start: clampedStart, end: clampedEnd, tokens: tokens)
            if let cached = dpResults[key] {
                return cached
            }
            let result = CtcDPAlgorithm.ctcWordSpotConstrained(
                logProbs: logProbs,
                keywordTokens: tokens,
                searchStartFrame: clampedStart,
                searchEndFrame: clampedEnd,
                blankId: blankId,
                scratch: &dpScratch
            )
            dpResults[key] = result
            return result
        }
    }

    // MARK: - Unified Evaluation & Incremental Checkpointing

    public enum CandidatePassKind: Hashable, Sendable {
        case multiWord(Int)
        case singleWord
    }

    struct CachedCandidate: Sendable {
        let termIndex: Int
        let passKind: CandidatePassKind
        let startIdx: Int
        let wordRange: Range<Int>
        let spanEndTime: Double
        let maxRequiredFrame: Int
        let matchCandidate: CTCMatchCandidate
        let matchResult: CTCMatchResult
        let symmetricOriginalScore: Float?
    }

    public struct IncrementalCheckpoint: Sendable {
        let rescorerIdentity: UUID
        let cbw: Float
        let marginSeconds: Double
        let minSimilarity: Float
        let frameDuration: Double
        let includeSymmetricOriginalScore: Bool
        let stableLogProbFrameCount: Int
        public let preparedTranscript: PreparedTranscript
        let recognizedSpans: RecognizedVocabularySpans
        let cachedCandidates: [CachedCandidate]
    }

    public struct UnifiedEvaluationResult: Sendable {
        public let evidence: CandidateEvidenceOutput
        public let symmetricOriginalScores: [Float?]
        public let checkpoint: IncrementalCheckpoint?
        public let reusedCandidates: Int
        public let recomputedCandidates: Int
        public let skippedStarts: Int
    }

    private func computeSymmetricOriginalScore(
        originalPhrase: String,
        rawOriginalScore: Float?,
        startTime: Double,
        endTime: Double,
        logProbs: [[Float]],
        frameDuration: Double,
        marginSeconds: Double,
        blankId: Int,
        cache: inout EvaluationCache
    ) -> Float? {
        guard let rawOrig = rawOriginalScore, rawOrig.isFinite else { return nil }
        guard let tokenizer = ctcTokenizer, frameDuration > 0, !logProbs.isEmpty else { return rawOrig }
        let spokenOrig = Self.strippingWorkerBoundaryPunctuation(originalPhrase)
        guard !spokenOrig.isEmpty else { return rawOrig }

        let noBoundaryTokens = cache.encodeWithoutBoundary(spokenOrig, using: tokenizer)
        let boundaryTokens = cache.encode(spokenOrig, using: tokenizer)
        guard !noBoundaryTokens.isEmpty, noBoundaryTokens != boundaryTokens else { return rawOrig }

        let marginFrames = max(1, Int(marginSeconds / frameDuration))
        let sFrame = max(0, Int(startTime / frameDuration) - marginFrames)
        let eFrame = min(logProbs.count, Int(endTime / frameDuration) + marginFrames + 1)
        guard eFrame - sFrame >= noBoundaryTokens.count else { return rawOrig }

        let extraTokens = max(0, noBoundaryTokens.count - ContextBiasingConstants.baselineTokenCountForThreshold)
        let adjustedThreshold = -25.0 - Float(extraTokens) * ContextBiasingConstants.thresholdRelaxationPerToken
        let (score, _, _) = cache.scoreConstrained(
            logProbs: logProbs,
            tokens: noBoundaryTokens,
            searchStart: sFrame,
            searchEnd: eFrame,
            blankId: blankId
        )
        let noBoundaryScore = (score.isFinite && score >= adjustedThreshold) ? score : -.infinity
        return max(rawOrig, noBoundaryScore)
    }

    private static func maxFrameRequired(
        for candidate: CTCMatchCandidate,
        wordTimings: [WordTiming],
        recognizedSpans: RecognizedVocabularySpans,
        frameDuration: Double,
        frameCount: Int,
        marginSeconds: Double,
        includeSymmetricOriginalScore: Bool
    ) -> Int {
        guard frameDuration > 0 else { return Int.max }
        let window = protectedSearchWindow(
            for: candidate,
            wordTimings: wordTimings,
            recognizedSpans: recognizedSpans,
            frameDuration: frameDuration,
            frameCount: frameCount,
            marginSeconds: marginSeconds
        )
        let marginFrames = Int(marginSeconds / frameDuration)
        let symMarginFrames = max(1, marginFrames)
        let origEnd = Int(candidate.spanEndTime / frameDuration) + marginFrames
        let symEnd = includeSymmetricOriginalScore
            ? (Int(candidate.spanEndTime / frameDuration) + symMarginFrames + 1)
            : origEnd
        return max(window.frames.upperBound, max(origEnd, symEnd))
    }

    @inline(__always)
    private static func wordsMatchForIncremental(_ a: PreparedWord, _ b: PreparedWord) -> Bool {
        a.word.utf8.elementsEqual(b.word.utf8)
            && a.startTime.bitPattern == b.startTime.bitPattern
            && a.endTime.bitPattern == b.endTime.bitPattern
            && a.tokenRange == b.tokenRange
            && a.minConfidence?.bitPattern == b.minConfidence?.bitPattern
    }

    /// Evaluate vocabulary candidates and optionally Paraspeech's symmetric original scores
    /// in a single pass, reusing an incremental checkpoint for provably unchanged prefix regions.
    public func evaluateUnified(
        preparedTranscript: PreparedTranscript,
        logProbs: [[Float]],
        frameDuration: Double,
        cbw: Float = ContextBiasingConstants.defaultCbw,
        marginSeconds: Double = ContextBiasingConstants.defaultMarginSeconds,
        minSimilarity: Float = ContextBiasingConstants.minSimilarityFloor,
        includeSymmetricOriginalScore: Bool = true,
        checkpoint: IncrementalCheckpoint? = nil,
        verifiedStableLogProbFrames: Int = 0,
        producedCheckpointStableFrames: Int? = nil
    ) -> UnifiedEvaluationResult {
        let words = preparedTranscript.words
        let wordTimings = preparedTranscript.wordTimings
        guard !words.isEmpty, !logProbs.isEmpty else {
            return UnifiedEvaluationResult(
                evidence: CandidateEvidenceOutput(
                    baseText: preparedTranscript.baseText,
                    baseWords: preparedTranscript.baseWords,
                    candidates: []
                ),
                symmetricOriginalScores: [],
                checkpoint: nil,
                reusedCandidates: 0,
                recomputedCandidates: 0,
                skippedStarts: 0
            )
        }

        if useBKTree {
            let evidence = ctcTokenEvaluateCandidates(
                transcript: preparedTranscript.baseText,
                tokenTimings: preparedTranscript.tokenTimings,
                logProbs: logProbs,
                frameDuration: frameDuration,
                cbw: cbw,
                marginSeconds: marginSeconds,
                minSimilarity: minSimilarity
            )
            let blankId = acousticRescueBlankId ?? ContextBiasingConstants.defaultBlankId
            var evalCache = EvaluationCache()
            let symScores: [Float?] = includeSymmetricOriginalScore
                ? evidence.candidates.map { ev in
                    let startT = ev.startTime ?? 0
                    let endT = ev.endTime ?? startT
                    return computeSymmetricOriginalScore(
                        originalPhrase: ev.basePhrase,
                        rawOriginalScore: ev.rawOriginalCTCScore,
                        startTime: startT,
                        endTime: endT,
                        logProbs: logProbs,
                        frameDuration: frameDuration,
                        marginSeconds: marginSeconds,
                        blankId: blankId,
                        cache: &evalCache
                    )
                }
                : Array(repeating: nil, count: evidence.candidates.count)
            return UnifiedEvaluationResult(
                evidence: evidence,
                symmetricOriginalScores: symScores,
                checkpoint: nil,
                reusedCandidates: 0,
                recomputedCandidates: evidence.candidates.count,
                skippedStarts: 0
            )
        }

        let produceCheckpoint = (producedCheckpointStableFrames ?? 0) > 0

        // Compute recognized vocabulary spans once using precomputed lexical forms.
        let recognizedSpans = Self.recognizedVocabularySpans(
            in: words,
            canonicalByLength: compiledVocabulary.canonicalByLength
        )

        // Check incremental compatibility (strict identity + parameter match + no BK-tree + no rescue).
        let rescueActive = config.spotterRescueEnabled && vocabulary.terms.count <= ContextBiasingConstants.largeVocabThreshold
        let activeCheckpoint: IncrementalCheckpoint?
        let sameWordCount: Int
        let lexicalSafeLimit: Int
        let earliestChangedAnchorStartTime: Double
        let effectiveStableFrames: Int

        if let cp = checkpoint,
            !rescueActive,
            cp.rescorerIdentity == self.identity,
            cp.cbw.bitPattern == cbw.bitPattern,
            cp.marginSeconds.bitPattern == marginSeconds.bitPattern,
            cp.minSimilarity.bitPattern == minSimilarity.bitPattern,
            cp.frameDuration.bitPattern == frameDuration.bitPattern,
            cp.includeSymmetricOriginalScore == includeSymmetricOriginalScore,
            cp.preparedTranscript.hasJoinedWords == preparedTranscript.hasJoinedWords,
            verifiedStableLogProbFrames > 0
        {
            let oldWords = cp.preparedTranscript.words
            let maxCommon = min(oldWords.count, words.count)
            var common = 0
            while common < maxCommon && Self.wordsMatchForIncremental(oldWords[common], words[common]) {
                common += 1
            }

            // Diff (canonical, range) pairs so a span whose text changed to a different term is invalidated.
            struct CanonicalSpan: Hashable {
                let canonical: String
                let range: Range<Int>
            }
            var oldCanonicalSpans = Set<CanonicalSpan>()
            for (canonical, ranges) in cp.recognizedSpans.byCanonical {
                for range in ranges { oldCanonicalSpans.insert(CanonicalSpan(canonical: canonical, range: range)) }
            }
            var newCanonicalSpans = Set<CanonicalSpan>()
            for (canonical, ranges) in recognizedSpans.byCanonical {
                for range in ranges { newCanonicalSpans.insert(CanonicalSpan(canonical: canonical, range: range)) }
            }
            var earliestAnchorIdx = Int.max
            var earliestAnchorStart = Double.infinity
            for diff in oldCanonicalSpans.symmetricDifference(newCanonicalSpans) {
                let span = diff.range
                if span.lowerBound < earliestAnchorIdx {
                    earliestAnchorIdx = span.lowerBound
                }
                if span.lowerBound < oldWords.count {
                    earliestAnchorStart = min(earliestAnchorStart, oldWords[span.lowerBound].startTime)
                }
                if span.lowerBound < words.count {
                    earliestAnchorStart = min(earliestAnchorStart, words[span.lowerBound].startTime)
                }
            }

            let baseLimit = (common == oldWords.count && common == words.count) ? common : max(0, common - 3)
            let safeLimit = earliestAnchorIdx < Int.max ? min(baseLimit, max(0, earliestAnchorIdx - 3)) : baseLimit

            activeCheckpoint = cp
            sameWordCount = common
            lexicalSafeLimit = safeLimit
            earliestChangedAnchorStartTime = earliestAnchorStart
            effectiveStableFrames = min(cp.stableLogProbFrameCount, min(verifiedStableLogProbFrames, logProbs.count))
        } else {
            activeCheckpoint = nil
            sameWordCount = 0
            lexicalSafeLimit = 0
            earliestChangedAnchorStartTime = Double.infinity
            effectiveStableFrames = 0
        }

        // Index cached candidates by (termIndex, passKind) preserving original discovery order.
        struct PassKey: Hashable {
            let termIndex: Int
            let passKind: CandidatePassKind
        }
        var cachedByPass: [PassKey: [CachedCandidate]] = [:]
        if let cp = activeCheckpoint {
            for c in cp.cachedCandidates where c.startIdx < lexicalSafeLimit {
                cachedByPass[PassKey(termIndex: c.termIndex, passKind: c.passKind), default: []].append(c)
            }
        }

        let blankId = acousticRescueBlankId ?? ContextBiasingConstants.defaultBlankId
        var evalCache = EvaluationCache()
        var editScratch = EditDistanceScratch()
        var collector: CandidateEvidenceCollector? = CandidateEvidenceCollector(
            baseText: preparedTranscript.baseText,
            baseWords: preparedTranscript.baseWords,
            alignedWordRanges: preparedTranscript.alignedWordRanges,
            candidates: []
        )
        var pendingReplacements: [PendingReplacement] = []
        var symmetricScores: [Float?] = []
        var nextCachedCandidates: [CachedCandidate] = []
        if produceCheckpoint { nextCachedCandidates.reserveCapacity(64) }

        var reusedCount = 0
        var recomputedCount = 0
        var skippedStarts = 0

        func emitCandidate(
            termIndex: Int,
            passKind: CandidatePassKind,
            startIdx: Int,
            candidate: CTCMatchCandidate,
            compiledTerm: CompiledTerm,
            result: CTCMatchResult,
            symScore: Float?,
            cachedFrameEnd: Int?
        ) {
            let candidateID = Self.recordCandidateEvidence(
                candidate: candidate,
                result: result,
                candidateEvidence: &collector
            )
            symmetricScores.append(symScore)
            if result.shouldReplace {
                pendingReplacements.append(
                    PendingReplacement(
                        candidateID: candidateID,
                        candidate: candidate,
                        result: result,
                        similarity: candidate.similarity
                    )
                )
            }
            if produceCheckpoint {
                let reqFrame = cachedFrameEnd ?? Self.maxFrameRequired(
                    for: candidate,
                    wordTimings: wordTimings,
                    recognizedSpans: recognizedSpans,
                    frameDuration: frameDuration,
                    frameCount: logProbs.count,
                    marginSeconds: marginSeconds,
                    includeSymmetricOriginalScore: includeSymmetricOriginalScore
                )
                nextCachedCandidates.append(
                    CachedCandidate(
                        termIndex: termIndex,
                        passKind: passKind,
                        startIdx: startIdx,
                        wordRange: Self.wordRange(for: candidate.spanIndices) ?? 0..<0,
                        spanEndTime: candidate.spanEndTime,
                        maxRequiredFrame: reqFrame,
                        matchCandidate: candidate,
                        matchResult: result,
                        symmetricOriginalScore: symScore
                    )
                )
            }
        }

        func evaluateFresh(
            candidate: CTCMatchCandidate,
            compiledTerm: CompiledTerm
        ) -> (CTCMatchResult, Float?) {
            recomputedCount += 1
            let result = evaluateCTCMatchFast(
                candidate: candidate,
                compiledTerm: compiledTerm,
                wordTimings: wordTimings,
                recognizedSpans: recognizedSpans,
                logProbs: logProbs,
                frameDuration: frameDuration,
                cbw: cbw,
                marginSeconds: marginSeconds,
                cache: &evalCache
            )
            let symScore: Float?
            if includeSymmetricOriginalScore {
                symScore = computeSymmetricOriginalScore(
                    originalPhrase: candidate.originalPhrase,
                    rawOriginalScore: result.rawOriginalCTCScore,
                    startTime: candidate.spanStartTime,
                    endTime: candidate.spanEndTime,
                    logProbs: logProbs,
                    frameDuration: frameDuration,
                    marginSeconds: marginSeconds,
                    blankId: blankId,
                    cache: &evalCache
                )
            } else {
                symScore = nil
            }
            return (result, symScore)
        }

        func replayCachedPrefix(termIndex: Int, passKind: CandidatePassKind, compiledTerm: CompiledTerm) {
            guard activeCheckpoint != nil,
                let list = cachedByPass[PassKey(termIndex: termIndex, passKind: passKind)]
            else { return }
            for c in list {
                let canReuseAcoustics =
                    c.wordRange.upperBound <= sameWordCount
                    && c.maxRequiredFrame <= effectiveStableFrames
                    && (c.spanEndTime + marginSeconds + Self.timingTolerance) < earliestChangedAnchorStartTime
                if canReuseAcoustics {
                    reusedCount += 1
                    emitCandidate(
                        termIndex: termIndex,
                        passKind: passKind,
                        startIdx: c.startIdx,
                        candidate: c.matchCandidate,
                        compiledTerm: compiledTerm,
                        result: c.matchResult,
                        symScore: c.symmetricOriginalScore,
                        cachedFrameEnd: c.maxRequiredFrame
                    )
                } else {
                    let (result, symScore) = evaluateFresh(candidate: c.matchCandidate, compiledTerm: compiledTerm)
                    emitCandidate(
                        termIndex: termIndex,
                        passKind: passKind,
                        startIdx: c.startIdx,
                        candidate: c.matchCandidate,
                        compiledTerm: compiledTerm,
                        result: result,
                        symScore: symScore,
                        cachedFrameEnd: nil
                    )
                }
            }
        }

        // Reuse the compiled term-centric scanner for exact discovery & order parity.
        let hasJoinedWords = preparedTranscript.hasJoinedWords
        let wordCount = words.count

        for compiledTerm in compiledVocabulary.terms {
            guard compiledTerm.vocabTermLength >= vocabulary.minTermLength,
                !compiledTerm.vocabTokens.isEmpty,
                (!compiledTerm.singleWordForms.isEmpty || !compiledTerm.multiWordForms.isEmpty)
            else { continue }

            let termMinSimilarity = compiledTerm.minSimilarityOverride ?? minSimilarity

            // Multi-word forms
            if !compiledTerm.multiWordForms.isEmpty && compiledTerm.minMultiWordCount <= compiledTerm.maxMultiSpan {
                let minSpan = hasJoinedWords ? 1 : compiledTerm.minMultiWordCount
                let maxSpan = compiledTerm.maxMultiSpan
                let multiBaseThreshold = max(termMinSimilarity, 0.55)
                for spanLength in minSpan...maxSpan {
                    guard spanLength <= wordCount else { break }
                    let passKind = CandidatePassKind.multiWord(spanLength)
                    if activeCheckpoint != nil {
                        replayCachedPrefix(termIndex: compiledTerm.termIndex, passKind: passKind, compiledTerm: compiledTerm)
                    }
                    let maxStart = wordCount - spanLength
                    let loopStart: Int
                    if activeCheckpoint != nil && lexicalSafeLimit > 0 {
                        let skip = min(lexicalSafeLimit, maxStart + 1)
                        skippedStarts += skip
                        loopStart = skip
                    } else {
                        loopStart = 0
                    }
                    if loopStart > maxStart { continue }

                    for startIdx in loopStart...maxStart {
                        if spanLength < compiledTerm.minMultiWordCount {
                            var compCount = 0
                            for offset in 0..<spanLength { compCount += words[startIdx + offset].componentCount }
                            guard compiledTerm.multiFormComponentCounts.contains(compCount) else { continue }
                        }

                        // Fast lossless pre-check over normalized bytes before joining raw display phrase.
                        let allASCII = (0..<spanLength).allSatisfy { words[startIdx + $0].isASCII }
                        var potentialMatch = false
                        if allASCII {
                            editScratch.concatBytes.removeAll(keepingCapacity: true)
                            for offset in 0..<spanLength {
                                let part = words[startIdx + offset].asciiBytes
                                guard !part.isEmpty else { continue }
                                if !editScratch.concatBytes.isEmpty { editScratch.concatBytes.append(32) }
                                editScratch.concatBytes.append(contentsOf: part)
                            }
                            guard !editScratch.concatBytes.isEmpty else { continue }
                            let phraseLen = editScratch.concatBytes.count
                            var computedHist = false
                            for form in compiledTerm.multiWordForms {
                                if !form.isASCII {
                                    potentialMatch = true
                                    break
                                }
                                let maxLen = max(phraseLen, form.length)
                                let maxEdits = max(0, Int(floor(Double(1.0 - Double(multiBaseThreshold)) * Double(maxLen) + 1e-4)))
                                if abs(phraseLen - form.length) > maxEdits { continue }
                                if !computedHist {
                                    Self.fillHistogram(
                                        asciiBytes: editScratch.concatBytes,
                                        counts: &editScratch.counts,
                                        levels: &editScratch.concatHistogram
                                    )
                                    computedHist = true
                                }
                                if editScratch.boundedSimilarity(
                                    asciiA: editScratch.concatBytes,
                                    histA: editScratch.concatHistogram,
                                    form: form,
                                    minSimilarity: multiBaseThreshold
                                ) != nil {
                                    potentialMatch = true
                                    break
                                }
                            }
                            guard potentialMatch else { continue }
                        }

                        let spanIndices = Array(startIdx..<(startIdx + spanLength))
                        let spanWords = spanIndices.map { words[$0].word }
                        let tdtPhrase = spanWords.joined(separator: " ")
                        let normalizedPhrase = Self.normalizeForSimilarity(tdtPhrase)
                        guard !normalizedPhrase.isEmpty else { continue }

                        var bestSimilarity: Float = 0
                        var matchedAlias: String?
                        for form in compiledTerm.multiWordForms {
                            let sim = Self.stringSimilarity(normalizedPhrase, form.normalized)
                            if sim > bestSimilarity {
                                bestSimilarity = sim
                                matchedAlias = form.matchedAlias
                            }
                        }

                        if Self.isCanonicalMatch(
                            lexical: Self.lexicalPhrase(words, spanIndices),
                            canonicalKey: compiledTerm.canonicalKey
                        ) {
                            continue
                        }
                        if vocabularyNormalizedSet.contains(normalizedPhrase)
                            && !compiledTerm.normalizedSet.contains(normalizedPhrase)
                        {
                            continue
                        }

                        let minSimilarityForSpan = requiredSimilarity(
                            minSimilarity: termMinSimilarity,
                            spanLength: max(2, spanLength)
                        )
                        let (shouldSkipStopword, stopwordSimilarity) = checkStopwordRules(
                            normalizedWord: words[startIdx].normalized,
                            spanLength: spanLength,
                            spanWords: spanIndices.map { words[$0].normalized }.filter { !compiledTerm.multiFormWords.contains($0) },
                            vocabTerm: compiledTerm.vocabTerm,
                            termForms: compiledTerm.normalizedSet,
                            currentSimilarity: minSimilarityForSpan
                        )
                        if shouldSkipStopword || bestSimilarity < stopwordSimilarity { continue }

                        if Self.isLookalikeSpan(
                            spanWords: spanIndices.map { words[$0].normalized },
                            termForms: compiledTerm.preflightForms
                        ) {
                            continue
                        }

                        let matchCandidate = CTCMatchCandidate(
                            origin: .termCentricMultiWord,
                            originalPhrase: tdtPhrase,
                            vocabTerm: compiledTerm.vocabTerm,
                            matchedAlias: matchedAlias,
                            vocabTokens: compiledTerm.vocabTokens,
                            similarity: bestSimilarity,
                            spanLength: spanLength,
                            spanIndices: spanIndices,
                            tokenRange: Self.tokenRange(for: spanIndices, in: wordTimings),
                            spanStartTime: words[startIdx].startTime,
                            spanEndTime: words[startIdx + spanLength - 1].endTime
                        )
                        guard Self.preservesRecognizedSpans(
                            matchCandidate, recognizedSpans: recognizedSpans, wordTimings: wordTimings
                        ) else { continue }

                        let (result, symScore) = evaluateFresh(candidate: matchCandidate, compiledTerm: compiledTerm)
                        emitCandidate(
                            termIndex: compiledTerm.termIndex,
                            passKind: passKind,
                            startIdx: startIdx,
                            candidate: matchCandidate,
                            compiledTerm: compiledTerm,
                            result: result,
                            symScore: symScore,
                            cachedFrameEnd: nil
                        )
                    }
                }
            }

            // Single-word forms (including 2-word and 3-word compound detection).
            if !compiledTerm.singleWordForms.isEmpty {
                let passKind = CandidatePassKind.singleWord
                if activeCheckpoint != nil {
                    replayCachedPrefix(termIndex: compiledTerm.termIndex, passKind: passKind, compiledTerm: compiledTerm)
                }
                let loopStart: Int
                if activeCheckpoint != nil && lexicalSafeLimit > 0 {
                    let skip = min(lexicalSafeLimit, wordCount)
                    skippedStarts += skip
                    loopStart = skip
                } else {
                    loopStart = 0
                }
                if loopStart < wordCount {
                    for wordIdx in loopStart..<wordCount {
                        let w = words[wordIdx]
                        let normalizedWord = w.normalized
                        guard !normalizedWord.isEmpty else { continue }

                        if Self.isCanonicalMatch(lexical: w.lexical, canonicalKey: compiledTerm.canonicalKey) {
                            continue
                        }
                        if vocabularyNormalizedSet.contains(normalizedWord)
                            && !compiledTerm.normalizedSet.contains(normalizedWord)
                        {
                            continue
                        }

                        var bestSimilarity: Float = 0
                        var matchedSpanLength = 1
                        var matchedAlias: String?
                        var hasAboveFloor = false

                        // Span 1: lossless bounded similarity at termMinSimilarity.
                        for form in compiledTerm.singleWordForms {
                            let sim: Float?
                            if w.isASCII {
                                sim = editScratch.boundedSimilarity(
                                    asciiA: w.asciiBytes,
                                    histA: w.histogram,
                                    form: form,
                                    minSimilarity: termMinSimilarity
                                )
                            } else {
                                sim = editScratch.boundedSimilarity(
                                    charsA: w.chars,
                                    histA: w.histogram,
                                    form: form,
                                    minSimilarity: termMinSimilarity
                                )
                            }
                            if let sim {
                                hasAboveFloor = true
                                if sim > bestSimilarity {
                                    bestSimilarity = sim
                                    matchedAlias = form.matchedAlias
                                }
                            }
                        }

                        // Span 2 compound detection (when vocabTerm.count >= 4).
                        let w2: PreparedWord? = (wordIdx + 1 < wordCount) ? words[wordIdx + 1] : nil
                        let w3: PreparedWord? = (wordIdx + 2 < wordCount) ? words[wordIdx + 2] : nil
                        let minCompoundThreshold = max(termMinSimilarity, 0.55)

                        // When span 1 already cleared termMinSimilarity, a higher 2-word compound similarity
                        // below 0.55 still overrides matchedSpanLength to 2 (raising requiredSimilarity to 0.55).
                        if let w2, !w2.normalized.isEmpty, compiledTerm.vocabTermLength >= 4 {
                            let compoundFloor = hasAboveFloor ? bestSimilarity : minCompoundThreshold
                            let combinedLen = w.normalizedLength + w2.normalizedLength
                            let couldBeat: Bool
                            if w.isASCII && w2.isASCII {
                                couldBeat = compiledTerm.singleWordForms.contains { form in
                                    if !form.isASCII { return true }
                                    let maxLen = max(combinedLen, form.length)
                                    let maxEdits = max(0, Int(floor(Double(1.0 - Double(compoundFloor)) * Double(maxLen) + 1e-4)))
                                    return abs(combinedLen - form.length) <= maxEdits
                                }
                            } else {
                                couldBeat = true
                            }
                            if couldBeat {
                                let w2MatchesVocab = compiledTerm.singleWordForms.contains { form in
                                    let sim: Float?
                                    if w2.isASCII {
                                        sim = editScratch.boundedSimilarity(
                                            asciiA: w2.asciiBytes, histA: w2.histogram, form: form, minSimilarity: 0.9
                                        )
                                    } else {
                                        sim = editScratch.boundedSimilarity(
                                            charsA: w2.chars, histA: w2.histogram, form: form, minSimilarity: 0.9
                                        )
                                    }
                                    return sim != nil
                                }
                                if !w2MatchesVocab {
                                    if w.isASCII && w2.isASCII {
                                        editScratch.concatBytes.removeAll(keepingCapacity: true)
                                        editScratch.concatBytes.append(contentsOf: w.asciiBytes)
                                        editScratch.concatBytes.append(contentsOf: w2.asciiBytes)
                                        Self.fillHistogram(
                                            asciiBytes: editScratch.concatBytes,
                                            counts: &editScratch.counts,
                                            levels: &editScratch.concatHistogram
                                        )
                                        for form in compiledTerm.singleWordForms {
                                            if let sim = editScratch.boundedSimilarity(
                                                asciiA: editScratch.concatBytes,
                                                histA: editScratch.concatHistogram,
                                                form: form,
                                                minSimilarity: compoundFloor
                                            ) {
                                                hasAboveFloor = true
                                                if sim > bestSimilarity {
                                                    bestSimilarity = sim
                                                    matchedSpanLength = 2
                                                    matchedAlias = form.matchedAlias
                                                }
                                            }
                                        }
                                    } else {
                                        let concatenated = normalizedWord + w2.normalized
                                        for form in compiledTerm.singleWordForms {
                                            let concatSimilarity = Self.stringSimilarity(concatenated, form.normalized)
                                            if concatSimilarity >= compoundFloor {
                                                hasAboveFloor = true
                                                if concatSimilarity > bestSimilarity {
                                                    bestSimilarity = concatSimilarity
                                                    matchedSpanLength = 2
                                                    matchedAlias = form.matchedAlias
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Span 3 compound detection (when vocabTerm.count >= 8).
                        if let w2, let w3, !w2.normalized.isEmpty, !w3.normalized.isEmpty,
                            compiledTerm.vocabTermLength >= 8
                        {
                            let compoundFloor = hasAboveFloor ? bestSimilarity : minCompoundThreshold
                            let combinedLen = w.normalizedLength + w2.normalizedLength + w3.normalizedLength
                            let couldBeat: Bool
                            if w.isASCII && w2.isASCII && w3.isASCII {
                                couldBeat = compiledTerm.singleWordForms.contains { form in
                                    if !form.isASCII { return true }
                                    let maxLen = max(combinedLen, form.length)
                                    let maxEdits = max(0, Int(floor(Double(1.0 - Double(compoundFloor)) * Double(maxLen) + 1e-4)))
                                    return abs(combinedLen - form.length) <= maxEdits
                                }
                            } else {
                                couldBeat = true
                            }
                            if couldBeat {
                                let laterWordMatchesVocab = compiledTerm.singleWordForms.contains { form in
                                    let s2 = w2.isASCII
                                        ? editScratch.boundedSimilarity(
                                            asciiA: w2.asciiBytes, histA: w2.histogram, form: form, minSimilarity: 0.9)
                                        : editScratch.boundedSimilarity(
                                            charsA: w2.chars, histA: w2.histogram, form: form, minSimilarity: 0.9)
                                    if s2 != nil { return true }
                                    let s3 = w3.isASCII
                                        ? editScratch.boundedSimilarity(
                                            asciiA: w3.asciiBytes, histA: w3.histogram, form: form, minSimilarity: 0.9)
                                        : editScratch.boundedSimilarity(
                                            charsA: w3.chars, histA: w3.histogram, form: form, minSimilarity: 0.9)
                                    return s3 != nil
                                }
                                if !laterWordMatchesVocab {
                                    if w.isASCII && w2.isASCII && w3.isASCII {
                                        editScratch.concatBytes.removeAll(keepingCapacity: true)
                                        editScratch.concatBytes.append(contentsOf: w.asciiBytes)
                                        editScratch.concatBytes.append(contentsOf: w2.asciiBytes)
                                        editScratch.concatBytes.append(contentsOf: w3.asciiBytes)
                                        Self.fillHistogram(
                                            asciiBytes: editScratch.concatBytes,
                                            counts: &editScratch.counts,
                                            levels: &editScratch.concatHistogram
                                        )
                                        for form in compiledTerm.singleWordForms {
                                            if let sim = editScratch.boundedSimilarity(
                                                asciiA: editScratch.concatBytes,
                                                histA: editScratch.concatHistogram,
                                                form: form,
                                                minSimilarity: compoundFloor
                                            ) {
                                                hasAboveFloor = true
                                                if sim > bestSimilarity {
                                                    bestSimilarity = sim
                                                    matchedSpanLength = 3
                                                    matchedAlias = form.matchedAlias
                                                }
                                            }
                                        }
                                    } else {
                                        let concatenated = normalizedWord + w2.normalized + w3.normalized
                                        for form in compiledTerm.singleWordForms {
                                            let concatSimilarity = Self.stringSimilarity(concatenated, form.normalized)
                                            if concatSimilarity >= compoundFloor {
                                                hasAboveFloor = true
                                                if concatSimilarity > bestSimilarity {
                                                    bestSimilarity = concatSimilarity
                                                    matchedSpanLength = 3
                                                    matchedAlias = form.matchedAlias
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        guard hasAboveFloor else { continue }

                        var minSimilarityForSpan = requiredSimilarity(
                            minSimilarity: termMinSimilarity,
                            spanLength: matchedSpanLength
                        )
                        if matchedSpanLength == 1 {
                            minSimilarityForSpan = checkLengthRatioRules(
                                normalizedWord: normalizedWord,
                                vocabTerm: compiledTerm.vocabTerm,
                                currentSimilarity: bestSimilarity,
                                minSimilarity: minSimilarityForSpan
                            )
                        }
                        let spanWords = matchedSpanLength >= 2
                            ? (0..<matchedSpanLength).map { words[wordIdx + $0].normalized }
                            : []
                        let (shouldSkipStopword, adjustedSimilarity) = checkStopwordRules(
                            normalizedWord: normalizedWord,
                            spanLength: matchedSpanLength,
                            spanWords: spanWords,
                            vocabTerm: compiledTerm.vocabTerm,
                            termForms: compiledTerm.normalizedSet,
                            currentSimilarity: minSimilarityForSpan
                        )
                        if shouldSkipStopword || bestSimilarity < adjustedSimilarity { continue }

                        let spanIndices = Array(wordIdx..<(wordIdx + matchedSpanLength))
                        let originalPhrase = matchedSpanLength == 1
                            ? w.word
                            : spanIndices.map { words[$0].word }.joined(separator: " ")

                        if Self.isLookalikeSpan(
                            spanWords: matchedSpanLength >= 2 ? spanWords : [normalizedWord],
                            termForms: compiledTerm.preflightForms
                        ) {
                            continue
                        }

                        let matchCandidate = CTCMatchCandidate(
                            origin: .termCentricSingleWord,
                            originalPhrase: originalPhrase,
                            vocabTerm: compiledTerm.vocabTerm,
                            matchedAlias: matchedAlias,
                            vocabTokens: compiledTerm.vocabTokens,
                            similarity: bestSimilarity,
                            spanLength: matchedSpanLength,
                            spanIndices: spanIndices,
                            tokenRange: Self.tokenRange(for: spanIndices, in: wordTimings),
                            spanStartTime: w.startTime,
                            spanEndTime: words[wordIdx + matchedSpanLength - 1].endTime
                        )
                        guard Self.preservesRecognizedSpans(
                            matchCandidate, recognizedSpans: recognizedSpans, wordTimings: wordTimings
                        ) else { continue }

                        let (result, symScore) = evaluateFresh(candidate: matchCandidate, compiledTerm: compiledTerm)
                        emitCandidate(
                            termIndex: compiledTerm.termIndex,
                            passKind: passKind,
                            startIdx: wordIdx,
                            candidate: matchCandidate,
                            compiledTerm: compiledTerm,
                            result: result,
                            symScore: symScore,
                            cachedFrameEnd: nil
                        )
                    }
                }
            }
        }

        // Spotter-anchored rescue runs only when active (no incremental checkpoint path).
        if rescueActive {
            var rescueCandidates: CandidateEvidenceCollector? = collector
            var rescuePending = pendingReplacements
            let rescueBeforeCount = rescueCandidates?.candidates.count ?? 0
            collectSpotterAnchoredCandidates(
                wordTimings: wordTimings,
                logProbs: logProbs,
                frameDuration: frameDuration,
                cbw: cbw,
                marginSeconds: marginSeconds,
                vocabularyNormalizedSet: vocabularyNormalizedSet,
                recognizedSpans: recognizedSpans,
                pendingReplacements: &rescuePending,
                candidateEvidence: &rescueCandidates
            )
            collector = rescueCandidates
            pendingReplacements = rescuePending
            let rescueAfterCount = collector?.candidates.count ?? 0
            if includeSymmetricOriginalScore && rescueAfterCount > rescueBeforeCount {
                for idx in rescueBeforeCount..<rescueAfterCount {
                    guard let ev = collector?.candidates[idx] else {
                        symmetricScores.append(nil)
                        continue
                    }
                    let startT = ev.startTime ?? 0
                    let endT = ev.endTime ?? startT
                    let sym = computeSymmetricOriginalScore(
                        originalPhrase: ev.basePhrase,
                        rawOriginalScore: ev.rawOriginalCTCScore,
                        startTime: startT,
                        endTime: endT,
                        logProbs: logProbs,
                        frameDuration: frameDuration,
                        marginSeconds: marginSeconds,
                        blankId: blankId,
                        cache: &evalCache
                    )
                    symmetricScores.append(sym)
                }
            } else if rescueAfterCount > rescueBeforeCount {
                symmetricScores.append(contentsOf: repeatElement(nil, count: rescueAfterCount - rescueBeforeCount))
            }
        }

        // Run global overlap arbitration so legacyOutcome matches a full run identically.
        let arbitration = Self.arbitratePendingReplacements(pendingReplacements, occupiedIndices: [])
        let appliedCandidateIDs = Set(arbitration.applied.compactMap(\.candidateID))
        if var c = collector {
            Self.reconcileLegacyOutcomes(candidates: &c.candidates, appliedCandidateIDs: appliedCandidateIDs)
            collector = c
        }

        let outputCheckpoint: IncrementalCheckpoint?
        if let producedFrames = producedCheckpointStableFrames, producedFrames > 0, !rescueActive {
            outputCheckpoint = IncrementalCheckpoint(
                rescorerIdentity: self.identity,
                cbw: cbw,
                marginSeconds: marginSeconds,
                minSimilarity: minSimilarity,
                frameDuration: frameDuration,
                includeSymmetricOriginalScore: includeSymmetricOriginalScore,
                stableLogProbFrameCount: min(producedFrames, logProbs.count),
                preparedTranscript: preparedTranscript,
                recognizedSpans: recognizedSpans,
                cachedCandidates: nextCachedCandidates
            )
        } else {
            outputCheckpoint = nil
        }

        return UnifiedEvaluationResult(
            evidence: CandidateEvidenceOutput(
                baseText: preparedTranscript.baseText,
                baseWords: collector?.baseWords ?? [],
                candidates: collector?.candidates ?? []
            ),
            symmetricOriginalScores: symmetricScores,
            checkpoint: outputCheckpoint,
            reusedCandidates: reusedCount,
            recomputedCandidates: recomputedCount,
            skippedStarts: skippedStarts
        )
    }

    /// Fast `evaluateCTCMatch` reusing compiled alternate token IDs, per-call token cache,
    /// and allocation-free constrained DP scratch buffers.
    func evaluateCTCMatchFast(
        candidate: CTCMatchCandidate,
        compiledTerm: CompiledTerm,
        wordTimings: [WordTiming],
        recognizedSpans: RecognizedVocabularySpans,
        logProbs: [[Float]],
        frameDuration: Double,
        cbw: Float,
        marginSeconds: Double,
        cache: inout EvaluationCache
    ) -> CTCMatchResult {
        if !compiledTerm.neverReplaceEntries.isEmpty,
            let entry = Self.neverReplaceEntry(in: candidate.originalPhrase, entries: compiledTerm.neverReplaceEntries)
        {
            return CTCMatchResult(
                shouldReplace: false,
                comparisonWasPerformed: false,
                originalScore: -Float.infinity,
                boostedVocabScore: -Float.infinity,
                rawVocabularyCTCScore: nil,
                rawOriginalCTCScore: nil,
                effectiveBoost: nil,
                replacement: candidate.vocabTerm,
                reason: "'\(entry)' is in the neverReplace list of '\(candidate.vocabTerm)'"
            )
        }

        let searchWindow = Self.protectedSearchWindow(
            for: candidate,
            wordTimings: wordTimings,
            recognizedSpans: recognizedSpans,
            frameDuration: frameDuration,
            frameCount: logProbs.count,
            marginSeconds: marginSeconds
        )
        let searchStart = searchWindow.frames.lowerBound
        let searchEnd = searchWindow.frames.upperBound
        let inflectedTerm = Self.preservingPossessive(candidate.vocabTerm, from: candidate.originalPhrase)
        let isUninflected = (inflectedTerm == candidate.vocabTerm)
        let boundaryTokens: [Int]
        if isUninflected {
            boundaryTokens = candidate.vocabTokens
        } else if let tokenizer = ctcTokenizer {
            boundaryTokens = cache.encode(inflectedTerm, using: tokenizer)
        } else {
            boundaryTokens = candidate.vocabTokens
        }

        let blankId = acousticRescueBlankId ?? ContextBiasingConstants.defaultBlankId
        var vocabTokensUsed = boundaryTokens
        var vocabCtcScore: Float = -.infinity
        var acousticFrameRange: Range<Int>?
        do {
            let (score, start, end) = cache.scoreConstrained(
                logProbs: logProbs,
                tokens: boundaryTokens,
                searchStart: searchStart,
                searchEnd: searchEnd,
                blankId: blankId
            )
            vocabCtcScore = score
            if start < end { acousticFrameRange = start..<end }
        }
        if let tokenizer = ctcTokenizer {
            let altTokens: [Int]?
            if isUninflected {
                altTokens = compiledTerm.vocabNoBoundaryTokens
            } else {
                let alt = cache.encodeWithoutBoundary(inflectedTerm, using: tokenizer)
                altTokens = (!alt.isEmpty && alt != boundaryTokens) ? alt : nil
            }
            if let altTokens {
                let (altScore, start, end) = cache.scoreConstrained(
                    logProbs: logProbs,
                    tokens: altTokens,
                    searchStart: searchStart,
                    searchEnd: searchEnd,
                    blankId: blankId
                )
                if altScore > vocabCtcScore {
                    vocabCtcScore = altScore
                    vocabTokensUsed = altTokens
                    acousticFrameRange = start < end ? start..<end : nil
                }
            }
        }

        guard let tokenizer = ctcTokenizer else {
            return CTCMatchResult(
                shouldReplace: false,
                comparisonWasPerformed: false,
                originalScore: -Float.infinity,
                boostedVocabScore: vocabCtcScore,
                rawVocabularyCTCScore: vocabCtcScore.isFinite ? vocabCtcScore : nil,
                rawOriginalCTCScore: nil,
                effectiveBoost: nil,
                replacement: candidate.vocabTerm,
                reason: "No tokenizer available"
            )
        }

        let originalTokens = cache.encode(candidate.originalPhrase, using: tokenizer)
        guard !originalTokens.isEmpty else {
            return CTCMatchResult(
                shouldReplace: false,
                comparisonWasPerformed: false,
                originalScore: -Float.infinity,
                boostedVocabScore: vocabCtcScore,
                rawVocabularyCTCScore: vocabCtcScore.isFinite ? vocabCtcScore : nil,
                rawOriginalCTCScore: nil,
                effectiveBoost: nil,
                replacement: candidate.vocabTerm,
                reason: "Empty tokens for original phrase"
            )
        }

        if candidate.similarity < 1, Self.isMostlyUnknown(originalTokens, unknownTokenId: tokenizer.unknownTokenId) {
            return CTCMatchResult(
                shouldReplace: false,
                comparisonWasPerformed: false,
                originalScore: -Float.infinity,
                boostedVocabScore: vocabCtcScore,
                rawVocabularyCTCScore: vocabCtcScore.isFinite ? vocabCtcScore : nil,
                rawOriginalCTCScore: nil,
                effectiveBoost: nil,
                replacement: candidate.vocabTerm,
                reason: "Original phrase is outside the CTC vocabulary"
            )
        }

        let marginFrames = Int(marginSeconds / frameDuration)
        let originalSearchStart = max(0, Int(candidate.spanStartTime / frameDuration) - marginFrames)
        let originalSearchEnd = min(logProbs.count, Int(candidate.spanEndTime / frameDuration) + marginFrames)
        var (originalCtcScore, _, _) = cache.scoreConstrained(
            logProbs: logProbs,
            tokens: originalTokens,
            searchStart: originalSearchStart,
            searchEnd: originalSearchEnd,
            blankId: blankId
        )
        let spokenPhrase = Self.strippingBoundaryPunctuation(candidate.originalPhrase)
        if spokenPhrase != candidate.originalPhrase {
            let spokenTokens = cache.encode(spokenPhrase, using: tokenizer)
            if !spokenTokens.isEmpty && spokenTokens != originalTokens {
                let (spokenScore, _, _) = cache.scoreConstrained(
                    logProbs: logProbs,
                    tokens: spokenTokens,
                    searchStart: originalSearchStart,
                    searchEnd: originalSearchEnd,
                    blankId: blankId
                )
                originalCtcScore = max(originalCtcScore, spokenScore)
            }
        }

        let configuredBoost = config.adaptiveCbw(baseCbw: cbw, tokenCount: vocabTokensUsed.count)
        let confidentlyHeardOtherWord =
            config.confidentWordBiasGate && !Self.isCloseSpelling(candidate)
            && Self.isConfidentlyHeard(candidate, wordTimings: wordTimings)
        let adaptiveCbwValue =
            (searchWindow.createsAdjacentDuplicate && !Self.isTextSupportedRepetition(candidate))
            || confidentlyHeardOtherWord
            ? min(0, configuredBoost) : configuredBoost
        let boostedVocabScore = vocabCtcScore + adaptiveCbwValue

        guard
            let shouldReplace = CtcScoreComparison.shouldReplace(
                original: originalCtcScore,
                vocabulary: vocabCtcScore,
                boost: adaptiveCbwValue,
                exactAlias: candidate.similarity == 1
            )
        else {
            return CTCMatchResult(
                shouldReplace: false,
                comparisonWasPerformed: false,
                originalScore: originalCtcScore,
                boostedVocabScore: boostedVocabScore,
                rawVocabularyCTCScore: vocabCtcScore.isFinite ? vocabCtcScore : nil,
                rawOriginalCTCScore: originalCtcScore.isFinite ? originalCtcScore : nil,
                effectiveBoost: adaptiveCbwValue.isFinite ? adaptiveCbwValue : nil,
                replacement: candidate.vocabTerm,
                reason: "CTC comparison unavailable: missing alignment or non-finite score"
            )
        }

        let sourceFrameRange =
            Self.frameFloor(candidate.spanStartTime, frameDuration: frameDuration)..<max(
                Self.frameFloor(candidate.spanStartTime, frameDuration: frameDuration),
                Self.frameCeil(candidate.spanEndTime, frameDuration: frameDuration)
            )
        let firstOriginalWord =
            candidate.originalPhrase.split(separator: " ").first.map(String.init)
            ?? candidate.originalPhrase
        let replacement = preserveCapitalization(original: firstOriginalWord, replacement: inflectedTerm)
        let reasonPrefix = candidate.spanLength > 1 ? "CTC-vs-CTC (multi-word)" : "CTC-vs-CTC"
        let reason = Self.ctcComparisonReason(
            prefix: reasonPrefix,
            vocabularyTerm: inflectedTerm,
            boostedVocabularyScore: boostedVocabScore,
            originalPhrase: candidate.originalPhrase,
            originalScore: originalCtcScore,
            comparisonPassed: shouldReplace
        )

        return CTCMatchResult(
            shouldReplace: shouldReplace,
            comparisonWasPerformed: true,
            originalScore: originalCtcScore,
            boostedVocabScore: boostedVocabScore,
            rawVocabularyCTCScore: vocabCtcScore.isFinite ? vocabCtcScore : nil,
            rawOriginalCTCScore: originalCtcScore.isFinite ? originalCtcScore : nil,
            effectiveBoost: adaptiveCbwValue.isFinite ? adaptiveCbwValue : nil,
            replacement: replacement,
            reason: reason,
            acousticFrameRange: acousticFrameRange,
            sourceFrameRange: sourceFrameRange
        )
    }

    static func lexicalPhrase(_ words: [PreparedWord], _ indices: [Int]) -> String {
        var result = ""
        for idx in indices {
            let lex = words[idx].lexical
            guard !lex.isEmpty else { continue }
            if !result.isEmpty { result.append(" ") }
            result.append(lex)
        }
        return result
    }

    // MARK: - Zero-Copy Slice Scoring for Windowed Rescue

    /// Score vocabulary keywords directly over `frameRange` inside `logProbs` without copying frames.
    public static func scoreKeywordsInFrameRange(
        logProbs: [[Float]],
        frameRange: Range<Int>,
        frameDuration: Double,
        customVocabulary: CustomVocabularyContext,
        minScore: Float?,
        blankId: Int
    ) -> [CtcKeywordSpotter.KeywordDetection] {
        let clampedStart = max(0, frameRange.lowerBound)
        let clampedEnd = min(logProbs.count, frameRange.upperBound)
        let sliceLen = clampedEnd - clampedStart
        guard sliceLen > 0 else { return [] }

        var results: [CtcKeywordSpotter.KeywordDetection] = []
        for term in customVocabulary.terms {
            guard term.text.count >= customVocabulary.minTermLength else { continue }
            let ids = term.ctcTokenIds ?? term.tokenIds
            guard let ids, !ids.isEmpty, sliceLen >= ids.count else { continue }

            let extraTokens = max(0, ids.count - ContextBiasingConstants.baselineTokenCountForThreshold)
            let adjustedThreshold: Float = minScore.map {
                $0 - Float(extraTokens) * ContextBiasingConstants.thresholdRelaxationPerToken
            } ?? ContextBiasingConstants.defaultMinSpotterScore

            let multipleDetections = CtcDPAlgorithm.ctcWordSpotMultiple(
                logProbs: logProbs,
                frameRange: clampedStart..<clampedEnd,
                keywordTokens: ids,
                minScore: adjustedThreshold,
                mergeOverlap: true,
                blankId: blankId
            )
            for (score, start, end) in multipleDetections {
                results.append(
                    CtcKeywordSpotter.KeywordDetection(
                        term: term,
                        score: score,
                        totalFrames: sliceLen,
                        startFrame: start,
                        endFrame: end,
                        startTime: TimeInterval(start) * frameDuration,
                        endTime: TimeInterval(end) * frameDuration
                    )
                )
            }
        }
        return results
    }

    /// Score a single phrase's boundary/no-boundary variants directly over `frameRange` without copying `logProbs`.
    public func scorePhraseVariantsInFrameRange(
        _ phrase: String,
        logProbs: [[Float]],
        frameRange: Range<Int>,
        minScore: Float = -25.0
    ) -> Float {
        guard let tokenizer = ctcTokenizer, !phrase.isEmpty else { return -.infinity }
        let clampedStart = max(0, frameRange.lowerBound)
        let clampedEnd = min(logProbs.count, frameRange.upperBound)
        let sliceLen = clampedEnd - clampedStart
        guard sliceLen > 0 else { return -.infinity }

        let blankId = acousticRescueBlankId ?? ContextBiasingConstants.defaultBlankId
        var scratch = CtcDPAlgorithm.DPScratch()
        var best: Float = -.infinity
        for tokens in tokenizer.encodeVariants(phrase) where !tokens.isEmpty && tokens.count <= sliceLen {
            let extraTokens = max(0, tokens.count - ContextBiasingConstants.baselineTokenCountForThreshold)
            let adjustedThreshold = minScore - Float(extraTokens) * ContextBiasingConstants.thresholdRelaxationPerToken
            let (score, _, _) = CtcDPAlgorithm.ctcWordSpotConstrained(
                logProbs: logProbs,
                keywordTokens: tokens,
                searchStartFrame: clampedStart,
                searchEndFrame: clampedEnd,
                blankId: blankId,
                scratch: &scratch
            )
            if score.isFinite && score >= adjustedThreshold && score > best {
                best = score
            }
        }
        return best
    }
}
