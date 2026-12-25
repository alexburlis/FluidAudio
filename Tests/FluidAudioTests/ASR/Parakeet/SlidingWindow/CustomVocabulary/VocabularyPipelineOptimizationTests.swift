import Foundation
import XCTest

@testable import FluidAudio

final class VocabularyPipelineOptimizationTests: XCTestCase {

    private func makeTokens(_ words: [(String, Double, Double, Float)]) -> [TokenTiming] {
        words.enumerated().map { idx, item in
            TokenTiming(token: item.0, tokenId: idx + 1, startTime: item.1, endTime: item.2, confidence: item.3)
        }
    }

    private func makeLogProbs(frames: Int, vocabSize: Int = 64, seed: UInt64 = 42) -> [[Float]] {
        var state = seed
        func nextFloat() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Float(state >> 40) / Float(1 << 24)
            return -6.0 + u * 5.8
        }
        return (0..<frames).map { _ in (0..<vocabSize).map { _ in nextFloat() } }
    }

    private func writeSyntheticTokenizer(dir: URL) throws -> URL {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var vocab: [String: Int] = ["<unk>": 0, "▁": 1]
        var nextId = 2
        for scalar in "abcdefghijklmnopqrstuvwxyz0123456789'-.,!?()\"" {
            vocab[String(scalar)] = nextId
            nextId += 1
        }
        let merges = ["▁ v", "v a", "a l", "r e", "l e", "i n", "t i", "o n", "s s", "▁ r"]
        for m in merges {
            let parts = m.split(separator: " ", maxSplits: 1)
            let merged = String(parts[0]) + String(parts[1])
            if vocab[merged] == nil {
                vocab[merged] = nextId
                nextId += 1
            }
        }
        let payload: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocab, "merges": merges],
            "added_tokens": [["content": "<unk>", "id": 0]],
        ]
        let data = try JSONSerialization.data(withJSONObject: payload)
        try data.write(to: dir.appendingPathComponent("tokenizer.json"))
        return dir
    }

    func testNormalizationAndStringUtilsParity() {
        let samples = [
            "", "   ", "Hello, World!", "Release-Readiness's", "ready’s", "café", "naïve",
            "multi   space\t\nline", "A\r\nB", "123-456", "😀test", "(Speak Mac),",
        ]
        for s in samples {
            // Check pure-ASCII and Unicode paths match reference behavior.
            let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "'-"))
            var ref = ""
            var lastSpace = true
            for scalar in s.lowercased().unicodeScalars {
                if allowed.contains(scalar) {
                    ref.append(Character(scalar))
                    lastSpace = false
                } else if scalar == " " || scalar == "\t" || scalar == "\n" {
                    if !lastSpace && !ref.isEmpty {
                        ref.append(" ")
                        lastSpace = true
                    }
                }
            }
            ref = ref.trimmingCharacters(in: .whitespacesAndNewlines)
            XCTAssertEqual(VocabularyRescorer.normalizeForSimilarity(s), ref, "normalize mismatch for \(s)")
        }

        let pairs = [("", ""), ("abc", ""), ("", "xyz"), ("kitten", "sitting"), ("validation", "validashun"), ("a", "a")]
        for (a, b) in pairs {
            let d = StringUtils.levenshteinDistance(a, b)
            XCTAssertEqual(d, StringUtils.levenshteinDistance(b, a))
            XCTAssertGreaterThanOrEqual(d, abs(a.count - b.count))
        }
        XCTAssertEqual(StringUtils.levenshteinDistance("kitten", "sitting"), 3)
        XCTAssertEqual(StringUtils.levenshteinDistance("validation", "validashun"), 3)
    }

    func testAlignmentDetailedMatchesSimpleAndHandlesAmbiguity() {
        let cases: [(String, [String])] = [
            ("Hello, world!", ["Hello,", "world!"]),
            ("a a", ["a", "a"]),
            ("foo... bar", ["foo", "bar"]),
            ("  \"Release\"  readiness. ", ["\"Release\"", "readiness."]),
            ("unmatched text", ["other"]),
            ("re\u{0301}lease ready", ["re\u{0301}lease", "ready"]),
            ("a", ["a", ""]),
            ("foo-bar baz", ["foo-bar", "baz"]),
        ]
        for (text, words) in cases {
            let detailed = VocabularyRescorer.alignBaseWordsToUTF8RangesDetailed(baseText: text, baseWords: words)
            XCTAssertEqual(detailed.ranges, VocabularyRescorer.alignBaseWordsToUTF8Ranges(baseText: text, baseWords: words))
        }
    }

    func testConstrainedDPScratchMatchesReferenceTerminalStates() {
        let logProbs = makeLogProbs(frames: 40, vocabSize: 32, seed: 99)
        var scratch = CtcDPAlgorithm.DPScratch()
        let tokenSets = [[2, 5, 7], [3, 3, 4], [1, -1, 6], [2], [9, 10, 11, 12, 13]]
        for tokens in tokenSets {
            for (s, e) in [(0, 40), (5, 25), (10, 12), (0, 3), (38, 40), (20, 20)] {
                let fast = CtcDPAlgorithm.ctcWordSpotConstrained(
                    logProbs: logProbs,
                    keywordTokens: tokens,
                    searchStartFrame: s,
                    searchEndFrame: e,
                    blankId: 31,
                    scratch: &scratch
                )
                let clampedStart = max(0, s)
                let clampedEnd = min(logProbs.count, e)
                if clampedEnd - clampedStart >= tokens.count {
                    let window = Array(logProbs[clampedStart..<clampedEnd])
                    let (scores, starts, ends) = CtcDPAlgorithm.terminalStates(
                        logProbs: window, keywordTokens: tokens, blankId: 31
                    )
                    var bestEnd = 0
                    var bestScore = -Float.greatestFiniteMagnitude
                    for t in tokens.count...window.count where scores[t] > bestScore {
                        bestScore = scores[t]
                        bestEnd = t
                    }
                    let expectedScore = CtcDPAlgorithm.normalizedAlignmentScore(
                        bestScore, tokenCount: CtcDPAlgorithm.nonWildcardCount(tokens)
                    )
                    if expectedScore.isFinite {
                        XCTAssertEqual(fast.score.bitPattern, expectedScore.bitPattern)
                        XCTAssertEqual(fast.startFrame, clampedStart + starts[bestEnd])
                        XCTAssertEqual(fast.endFrame, clampedStart + ends[bestEnd])
                    } else {
                        XCTAssertFalse(fast.score.isFinite)
                    }
                } else {
                    XCTAssertFalse(fast.score.isFinite)
                }
            }
        }
    }

    func testUnifiedAndIncrementalMatchLegacyEvidenceBitForBit() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("vocab-opt-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try writeSyntheticTokenizer(dir: dir)
        let tokenizer = try await CtcTokenizer.load(from: dir)

        let termTexts = ["Validation", "Release", "Readiness", "Release readiness"]
        let terms = termTexts.map {
            CustomVocabularyTerm(text: $0, aliases: $0 == "Validation" ? ["Validations"] : nil, ctcTokenIds: tokenizer.encode($0))
        }
        let context = CustomVocabularyContext(terms: terms)
        let config = VocabularyRescorer.Config(
            shortTermCbwTaperPivot: 5,
            shortTermCbwTaperExponent: 2.0,
            spotterRescueEnabled: false
        )
        let rescorer = try await VocabularyRescorer.create(
            vocabulary: context, config: config, ctcModelDirectory: dir
        )

        let baseSpecs: [(String, Double, Double, Float)] = [
            (" We", 0.0, 0.2, 0.9),
            (" ran", 0.2, 0.4, 0.8),
            (" valid", 0.4, 0.6, 0.6),
            ("ation", 0.6, 0.8, 0.6),
            (" and", 0.8, 1.0, 0.9),
            (" rele", 1.0, 1.2, 0.5),
            ("ase", 1.2, 1.4, 0.5),
            (" ready", 1.4, 1.6, 0.4),
            ("ness,", 1.6, 1.8, 0.4),
            (" then", 1.8, 2.0, 0.95),
            (" release", 2.0, 2.3, 0.99),
            (" read", 2.3, 2.5, 0.5),
            ("iness", 2.5, 2.7, 0.5),
            (" validashun", 2.7, 3.0, 0.3),
            (" for", 3.0, 3.2, 0.95),
            (" releese", 3.2, 3.5, 0.3),
            (" ready-ness.", 3.5, 3.8, 0.4),
            (" Validation", 3.8, 4.1, 0.99),
            (" passed.", 4.1, 4.4, 0.95),
        ]
        let logProbs = makeLogProbs(frames: 80, vocabSize: 64, seed: 2026)
        let frameDuration = 0.08
        let cbw: Float = 4.5
        let minSim: Float = 0.50

        func assertEvidenceBitIdentical(
            _ actual: VocabularyRescorer.CandidateEvidenceOutput,
            _ expected: VocabularyRescorer.CandidateEvidenceOutput,
            label: String
        ) {
            XCTAssertEqual(actual.baseText, expected.baseText, label)
            XCTAssertEqual(actual.baseWords, expected.baseWords, label)
            XCTAssertEqual(actual.candidates.count, expected.candidates.count, label)
            for (a, b) in zip(actual.candidates, expected.candidates) {
                XCTAssertEqual(a, b, label)
                XCTAssertEqual(a.similarity.bitPattern, b.similarity.bitPattern, label)
                XCTAssertEqual(a.rawVocabularyCTCScore?.bitPattern, b.rawVocabularyCTCScore?.bitPattern, label)
                XCTAssertEqual(a.rawOriginalCTCScore?.bitPattern, b.rawOriginalCTCScore?.bitPattern, label)
                XCTAssertEqual(a.effectiveBoost?.bitPattern, b.effectiveBoost?.bitPattern, label)
            }
        }

        let baseTokens = makeTokens(baseSpecs)
        let baseText = baseTokens.map(\.token).joined().trimmingCharacters(in: .whitespaces)
        let legacy = rescorer.ctcTokenEvaluateCandidates(
            transcript: baseText,
            tokenTimings: baseTokens,
            logProbs: logProbs,
            frameDuration: frameDuration,
            cbw: cbw,
            marginSeconds: ContextBiasingConstants.defaultMarginSeconds,
            minSimilarity: minSim
        )
        let preparedBase = VocabularyRescorer.prepareTranscript(transcript: baseText, tokenTimings: baseTokens)
        let unified = rescorer.evaluateUnified(
            preparedTranscript: preparedBase,
            logProbs: logProbs,
            frameDuration: frameDuration,
            cbw: cbw,
            marginSeconds: ContextBiasingConstants.defaultMarginSeconds,
            minSimilarity: minSim,
            includeSymmetricOriginalScore: true,
            producedCheckpointStableFrames: nil
        )
        assertEvidenceBitIdentical(unified.evidence, legacy, label: "base full unified vs legacy")

        // Stress incremental checkpoint equivalence across 10,000 perturbations? Run 1,000 thorough
        // deterministic edits over real prefix cuts and varying stableFrameCounts for fast unit test runtime.
        var rng: UInt64 = 1234567
        func next(_ bound: Int) -> Int {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return Int(rng >> 32) % bound
        }
        let edits = [" validashun", " release", " readiness", " ready-ness", " releese", " hello", " Validation", " rediness", " rélease", " re\u{0301}lease", " 😀"]
        var reusedTotal = 0
        for i in 0..<1000 {
            let cut = 1 + next(baseTokens.count - 1)
            let prefixTokens = Array(baseTokens.prefix(cut))
            let prefixText = prefixTokens.map(\.token).joined().trimmingCharacters(in: .whitespaces)
            let stableFrames = 5 + next(logProbs.count - 5)
            let prefixPrepared = VocabularyRescorer.prepareTranscript(transcript: prefixText, tokenTimings: prefixTokens)
            let cpEval = rescorer.evaluateUnified(
                preparedTranscript: prefixPrepared,
                logProbs: logProbs,
                frameDuration: frameDuration,
                cbw: cbw,
                marginSeconds: ContextBiasingConstants.defaultMarginSeconds,
                minSimilarity: minSim,
                includeSymmetricOriginalScore: true,
                verifiedStableLogProbFrames: 0,
                producedCheckpointStableFrames: stableFrames
            )
            let cp = try XCTUnwrap(cpEval.checkpoint)

            var finalTokens = baseTokens
            let pos = next(finalTokens.count)
            switch i % 6 {
            case 0:
                let old = finalTokens[pos]
                finalTokens[pos] = TokenTiming(
                    token: edits[next(edits.count)], tokenId: old.tokenId,
                    startTime: old.startTime, endTime: old.endTime, confidence: Float(next(101)) / 100
                )
            case 1:
                if finalTokens.count > 2 { finalTokens.remove(at: pos) }
            case 2:
                let old = finalTokens[pos]
                finalTokens.insert(
                    TokenTiming(
                        token: edits[next(edits.count)], tokenId: 99,
                        startTime: old.startTime, endTime: old.endTime, confidence: 0.4
                    ),
                    at: pos
                )
            case 3:
                let old = finalTokens[pos]
                finalTokens[pos] = TokenTiming(
                    token: old.token, tokenId: old.tokenId,
                    startTime: old.startTime + 0.08, endTime: old.endTime + 0.08, confidence: old.confidence
                )
            case 4:
                finalTokens = prefixTokens
            default:
                break
            }
            let finalText = finalTokens.map(\.token).joined().trimmingCharacters(in: .whitespaces)
            let expected = rescorer.ctcTokenEvaluateCandidates(
                transcript: finalText,
                tokenTimings: finalTokens,
                logProbs: logProbs,
                frameDuration: frameDuration,
                cbw: cbw,
                marginSeconds: ContextBiasingConstants.defaultMarginSeconds,
                minSimilarity: minSim
            )
            let fullPrep = VocabularyRescorer.prepareTranscript(transcript: finalText, tokenTimings: finalTokens)
            let fullUnified = rescorer.evaluateUnified(
                preparedTranscript: fullPrep,
                logProbs: logProbs,
                frameDuration: frameDuration,
                cbw: cbw,
                marginSeconds: ContextBiasingConstants.defaultMarginSeconds,
                minSimilarity: minSim,
                includeSymmetricOriginalScore: true
            )
            let incPrep = VocabularyRescorer.prepareTranscript(
                transcript: finalText, tokenTimings: finalTokens, reusing: cp.preparedTranscript
            )
            let incUnified = rescorer.evaluateUnified(
                preparedTranscript: incPrep,
                logProbs: logProbs,
                frameDuration: frameDuration,
                cbw: cbw,
                marginSeconds: ContextBiasingConstants.defaultMarginSeconds,
                minSimilarity: minSim,
                includeSymmetricOriginalScore: true,
                checkpoint: cp,
                verifiedStableLogProbFrames: stableFrames
            )
            reusedTotal += incUnified.reusedCandidates
            assertEvidenceBitIdentical(fullUnified.evidence, expected, label: "full unified case \(i)")
            assertEvidenceBitIdentical(incUnified.evidence, expected, label: "incremental unified case \(i)")
            XCTAssertEqual(
                incUnified.symmetricOriginalScores.map { $0?.bitPattern },
                fullUnified.symmetricOriginalScores.map { $0?.bitPattern },
                "symmetric score mismatch at case \(i)"
            )
        }
        XCTAssertGreaterThan(reusedTotal, 0)
    }

    func testCompoundSub55OverridesSpan1ToMatchLegacy() async throws {
        // Exact non-lookalike sub-0.55 pair:
        // term = "a0b1c2d3e4f5g6h7i8j9kqlwme" (26 chars), minSimilarity = 0.50
        // w1   = "axbxcxdxexfxgxhxixjxkxlxm"  (25 chars, 13 edits -> 13/26 = 0.5000 >= 0.50)
        // w2   = "e" -> concat 26 chars, 12 edits -> 14/26 = 0.5385 (< 0.55, > 0.5000)
        // Legacy picks span2 (sim 0.5385, required 0.55) and rejects; using compoundFloor = max(0.55, sim1)
        // would skip span2 and falsely emit span1 (sim 0.5000 >= 0.50).
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("vocab-compound-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try writeSyntheticTokenizer(dir: dir)
        let tokenizer = try await CtcTokenizer.load(from: dir)
        let termText = "a0b1c2d3e4f5g6h7i8j9kqlwme"
        let term = CustomVocabularyTerm(text: termText, ctcTokenIds: tokenizer.encode(termText))
        let rescorer = try await VocabularyRescorer.create(
            vocabulary: CustomVocabularyContext(terms: [term], minSimilarity: 0.50),
            config: VocabularyRescorer.Config(spotterRescueEnabled: false),
            ctcModelDirectory: dir
        )
        let tokens = makeTokens([
            (" axbxcxdxexfxgxhxixjxkxlxm", 0.0, 0.5, 0.4),
            (" e", 0.5, 0.8, 0.4),
        ])
        let text = tokens.map(\.token).joined().trimmingCharacters(in: .whitespaces)
        let logProbs = makeLogProbs(frames: 40, vocabSize: 64, seed: 314)
        let legacy = rescorer.ctcTokenEvaluateCandidates(
            transcript: text, tokenTimings: tokens, logProbs: logProbs,
            frameDuration: 0.08, cbw: 4.5, marginSeconds: 0.10, minSimilarity: 0.50
        )
        let prepared = VocabularyRescorer.prepareTranscript(transcript: text, tokenTimings: tokens)
        let unified = rescorer.evaluateUnified(
            preparedTranscript: prepared, logProbs: logProbs, frameDuration: 0.08,
            cbw: 4.5, marginSeconds: 0.10, minSimilarity: 0.50, includeSymmetricOriginalScore: true
        )
        XCTAssertTrue(legacy.candidates.isEmpty, "Legacy must reject span1 after span2 (0.5385 < 0.55) overrides it")
        XCTAssertEqual(unified.evidence.candidates, legacy.candidates)
    }

    func testZeroCopySliceRescueMatchesSpotter() {
        let logProbs = makeLogProbs(frames: 50, vocabSize: 40, seed: 777)
        let vocab = CustomVocabularyContext(
            terms: [
                CustomVocabularyTerm(text: "Validation", ctcTokenIds: [2, 3, 4]),
                CustomVocabularyTerm(text: "Release", ctcTokenIds: [5, 6]),
            ],
            minTermLength: 4
        )
        let range = 10..<35
        let slice = Array(logProbs[range])
        let ref = CtcKeywordSpotter.scoreKeywordsFromLogProbs(
            logProbs: slice,
            frameDuration: 0.08,
            customVocabulary: vocab,
            minScore: -6.0,
            blankId: 39
        ).detections
        let fast = VocabularyRescorer.scoreKeywordsInFrameRange(
            logProbs: logProbs,
            frameRange: range,
            frameDuration: 0.08,
            customVocabulary: vocab,
            minScore: -6.0,
            blankId: 39
        )
        XCTAssertEqual(fast.count, ref.count)
        for (a, b) in zip(fast, ref) {
            XCTAssertEqual(a.term.text, b.term.text)
            XCTAssertEqual(a.score.bitPattern, b.score.bitPattern)
            XCTAssertEqual(a.startFrame, b.startFrame)
            XCTAssertEqual(a.endFrame, b.endFrame)
            XCTAssertEqual(a.totalFrames, b.totalFrames)
        }
    }
}
