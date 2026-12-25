import Foundation
import XCTest

@testable import FluidAudio

final class UltraFillerDecisionTests: XCTestCase {
    private let request = UltraFillerRequest(id: UUID(), language: .english, mode: .clean)
    private let modelID = UUID()

    private func sample(
        _ pieces: [String] = ["We", " um", " agree."], for other: UltraFillerRequest? = nil,
        model: UUID? = nil, detector: String = UltraFillerRequest.detectorID,
        vocabulary: [CustomVocabularyTerm] = [],
        modify: (inout [TokenTiming]) -> Void = { _ in }
    ) -> ASRResult {
        let scope = UltraFillerScope(
            request: other ?? request, modelID: model ?? modelID, detectorID: detector, vocabulary: vocabulary)
        var tokens = pieces.enumerated().map { index, piece in
            let time = Double(index) / 10
            var token = TokenTiming(
                token: piece, tokenId: index, startTime: time, endTime: time + 0.1, confidence: 0.97)
            token.ultraFillerSignal = UltraFillerSignal(language: .english, score: 8)
                .bound(to: scope, tokenID: index, confidence: token.confidence)
            return token
        }
        modify(&tokens)
        UltraFillerSegment.bind(&tokens, expectedCount: pieces.count, scope: scope)
        return wrap(pieces.joined().trimmingCharacters(in: .whitespaces), tokens)
    }

    private func wrap(_ text: String, _ tokens: [TokenTiming]?) -> ASRResult {
        ASRResult(text: text, confidence: 0.97, duration: 4, processingTime: 0.3, tokenTimings: tokens)
    }

    private func assertDegraded(
        _ result: ASRResult, _ reason: UltraFillerDecision.Reason,
        for other: UltraFillerRequest? = nil, file: StaticString = #filePath, line: UInt = #line
    ) {
        let decision = result.ultraFillerDecision(for: other ?? request)
        XCTAssertEqual(decision.outcome, .degraded(reason), file: file, line: line)
        XCTAssertTrue(decision.isDegraded, file: file, line: line)
        XCTAssertEqual(decision.text, result.text, file: file, line: line)
        XCTAssertNil(decision.executedDetectorID, file: file, line: line)
        XCTAssertEqual(decision.requestID, (other ?? request).id, file: file, line: line)
        XCTAssertEqual(decision.requestedDetectorID, UltraFillerRequest.detectorID, file: file, line: line)
    }

    func testOneDecisionPreservesRawAndReturnsOriginalUTF8WordRanges() {
        let result = sample(["Café,", " um", ",", " please", " uh", " wait."])
        let decision = result.ultraFillerDecision(for: request)
        XCTAssertEqual(decision.outcome, .edited([7..<9, 18..<20]))
        XCTAssertEqual(decision.text, "Café please wait.")
        XCTAssertEqual(decision.requestID, request.id)
        XCTAssertEqual(decision.mode, .clean)
        XCTAssertEqual(decision.executedDetectorID, UltraFillerRequest.detectorID)
        XCTAssertFalse(decision.isDegraded)
        XCTAssertEqual(result.text, "Café, um, please uh wait.")
        let keep = sample(["We", " agree."]).ultraFillerDecision(for: request)
        XCTAssertEqual(keep.outcome, .kept)
        XCTAssertEqual(keep.executedDetectorID, UltraFillerRequest.detectorID)
    }

    func testOnlyEnglishUltraWithAnExplicitMatchingLanguageIsEligible() {
        for language in Language.allCases where language != .english {
            let other = UltraFillerRequest(id: UUID(), language: language, mode: .clean)
            XCTAssertEqual(sample().ultraFillerDecision(for: other).outcome, .ineligible(.unsupportedLanguage))
        }
        XCTAssertEqual(request.ineligibility(language: nil, model: .ultra), .unsupportedLanguage)
        XCTAssertEqual(request.ineligibility(language: .german, model: .ultra), .unsupportedLanguage)
        XCTAssertEqual(request.ineligibility(language: .english, model: .v3), .unsupportedModel)
        XCTAssertEqual(request.ineligibility(language: .english, model: nil), .unsupportedModel)
        XCTAssertNil(request.ineligibility(language: .english, model: .ultra))
        let observe = UltraFillerRequest(id: request.id, language: .english, mode: .observe)
        let result = sample(for: observe)
        let decision = result.ultraFillerDecision(for: observe)
        XCTAssertEqual(decision.outcome, .observed)
        XCTAssertEqual(decision.text, result.text)
        XCTAssertEqual(decision.executedDetectorID, UltraFillerRequest.detectorID)
        assertDegraded(result, .stale)
        assertDegraded(sample(), .stale, for: .init(id: UUID(), language: .english, mode: .clean))
    }

    func testFaultOnLastUnrelatedEmissionVetoesEveryEdit() throws {
        assertDegraded(wrap("We um agree.", nil), .missing)
        assertDegraded(sample { $0[2].ultraFillerSignal = nil }, .partial)
        assertDegraded(sample(detector: "other"), .incompatible)
        let scope = UltraFillerScope(request: request, modelID: modelID)
        for value in [Float.nan, .infinity, -.infinity] {
            assertDegraded(
                sample {
                    $0[2].ultraFillerSignal = UltraFillerSignal(language: .english, score: value)
                        .bound(to: scope, tokenID: 2, confidence: 0.97)
                }, .nonfinite)
        }
        assertDegraded(
            sample {
                $0[2].ultraFillerSignal = UltraFillerSignal(language: .german, score: 8)
                    .bound(to: scope, tokenID: 2, confidence: 0.97)
            }, .incompatible)
        assertDegraded(sample { $0[2] = $0[2].shifted(by: .infinity) }, .nonfinite)
        assertDegraded(sample { $0[2].ultraFillerSignal = $0[1].ultraFillerSignal }, .stale)
        let intact = sample()
        let tokens = try XCTUnwrap(intact.tokenTimings)
        assertDegraded(wrap(intact.text, Array(tokens.dropLast())), .partial)
        assertDegraded(wrap(intact.text, [tokens[0], tokens[1], tokens[1]]), .stale)
        assertDegraded(wrap("We um left.", tokens), .stale)
        assertDegraded(intact.withRescoring(text: "We um left.", detected: nil, applied: nil), .stale)
        assertDegraded(wrap(intact.text, [tokens[0], tokens[1], tokens[2].shifted(by: 1)]), .stale)
    }

    func testJoiningOnlyAcceptsCompleteSegmentsFromTheSameRequestAndModel() throws {
        let left = try XCTUnwrap(sample().tokenTimings)
        func joined(_ right: ASRResult) throws -> ASRResult {
            let tokens = try XCTUnwrap(right.tokenTimings).map { $0.shifted(by: 2) }
            return wrap("We um agree. Thanks.", left + tokens)
        }
        let good = try joined(sample([" Thanks."]))
        XCTAssertEqual(good.ultraFillerDecision(for: request).text, "We agree. Thanks.")
        assertDegraded(try joined(sample([" Thanks."], model: UUID())), .stale)
        let other = UltraFillerRequest(id: UUID(), language: .english, mode: .clean)
        assertDegraded(try joined(sample([" Thanks."], for: other)), .stale)
        assertDegraded(try joined(sample([" Thanks."]) { $0[0].ultraFillerSignal = nil }), .partial)
    }

    func testRescoringAndBiasAbstentionsKeepOnlyProtectedWords() {
        let scope = UltraFillerScope(request: request, modelID: modelID)
        let result = sample(["We", " um", " agree", " uh", " today."]) {
            $0[1].ultraFillerSignal = UltraFillerSignal(language: .english, reading: .vocabularyBias)
                .bound(to: scope, tokenID: 1, confidence: 0.97)
        }
        XCTAssertEqual(result.ultraFillerDecision(for: request).text, "We um agree today.")
        let raw = sample()
        for protected in [
            raw.withRescoring(text: raw.text, detected: ["UM"], applied: nil),
            raw.withRescoring(text: raw.text, detected: nil, applied: ["Um Labs"]),
            sample(vocabulary: [CustomVocabularyTerm(text: "Acme", aliases: ["um"])]),
        ] {
            XCTAssertEqual(protected.ultraFillerDecision(for: request).outcome, .kept)
        }
        XCTAssertEqual(raw.ultraFillerDecision(for: request, protecting: ["(UM)"]).outcome, .kept)
        let ctc = sample(["We", " um", " tried", " pair", " speech."])
            .withRescoring(
                text: "We um tried Paraspeech.", detected: nil, applied: ["Paraspeech"],
                substitutions: [(12..<23, "Paraspeech", "Paraspeech")])
        XCTAssertEqual(ctc.ultraFillerDecision(for: request).text, "We tried Paraspeech.")
    }

    func testOnlyVerifiedVocabularyChangesCanCarryEvidenceToNewText() {
        let raw = sample()
        let newText = "We um disagree."
        assertDegraded(raw.withRescoring(text: newText, detected: nil, applied: ["unrelated"]), .stale)
        assertDegraded(raw.withRescoring(text: "We um um agree.", detected: nil, applied: ["um"]), .stale)
        let valid = (range: 6..<11, term: "disagree", replacement: "disagree")
        let exact = raw.withRescoring(
            text: newText, detected: nil, applied: ["disagree"], substitutions: [valid])
        XCTAssertEqual(exact.ultraFillerDecision(for: request).text, "We disagree.")
        for invalid in [
            [valid, valid], [(6..<12, "disagree", "disagree")], [(6..<11, "other", "disagree")],
            [(-1..<99, "disagree", "disagree")], [(6..<11, "disagree", "agree")],
        ] {
            assertDegraded(
                raw.withRescoring(text: newText, detected: nil, applied: ["disagree"], substitutions: invalid),
                .stale)
        }
        let shifted = sample(["Café", " um", " agree."])
        assertDegraded(
            shifted.withRescoring(
                text: "Café um disagree.", detected: nil, applied: ["disagree"],
                substitutions: [(3..<4, "disagree", "disagree")]), .stale)
    }

    func testUnmappedRangesAndSplitWordGapsAbstain() {
        let raw = sample()
        for span: Range<Int>? in [nil, 1..<1, 1..<12, -1..<1] {
            let replacement = VocabularyRescorer.RescoringResult(
                originalWord: "agree", originalScore: 0.1, replacementWord: "agree", replacementScore: 0.9,
                shouldReplace: true, reason: "matched", wordRange: nil, tokenRange: span)
            let rescored = raw.withRescoring(
                text: raw.text, detected: nil, applied: ["agree"], replacements: [replacement])
            assertDegraded(rescored, .partial)
        }
        let split = sample(["We", " u", "m", " agree."]) {
            $0[2] = $0[2].shifted(by: 0.6)
            $0[3] = $0[3].shifted(by: 0.6)
        }
        XCTAssertEqual(split.ultraFillerDecision(for: request).outcome, .kept)
    }

    func testOnlyLiveEvidenceWorksAcrossCodableRoundTrip() throws {
        let result = sample()
        let bytes = try JSONEncoder().encode(result)
        let json = String(decoding: bytes, as: UTF8.self)
        for value in ["ultraFiller", "detectorID", request.id.uuidString, modelID.uuidString] {
            XCTAssertFalse(json.contains(value))
        }
        let restored = try JSONDecoder().decode(ASRResult.self, from: bytes)
        assertDegraded(restored, .deserialized)
        assertDegraded(restored.withRescoring(text: restored.text, detected: nil, applied: nil), .deserialized)
        XCTAssertEqual(restored.text, result.text)
    }

    @MainActor
    func testCacheRejectsIncompleteEvidenceAndSeparatesModesModelsAndRequests() async {
        let encoder = ObjectIdentifier(self)
        let cache = BatchWindowReuseCache(maximumEntries: 4)
        func key(_ scope: UltraFillerScope, retries: [Range<Int>] = []) -> BatchWindowReuseCache.Key {
            UltraFillerRemoval.$scope.withValue(scope) {
                .init(
                    model: encoder, samples: [0, 1, 2, 3], contextSamples: 0, chunkStart: 0, isLastChunk: false,
                    flushPendingTokens: nil, maxModelSamples: ASRConstants.maxModelSamples, language: .english,
                    emitTokensAfterFrame: nil, initialTimeIndex: nil, retries: retries)
            }
        }
        let scope = UltraFillerScope(request: request, modelID: modelID)
        let observe = UltraFillerRequest(id: request.id, language: .english, mode: .observe)
        let other = UltraFillerRequest(id: UUID(), language: .english, mode: .clean)
        let original = key(scope)
        XCTAssertNotEqual(original, key(.init(request: observe, modelID: modelID)))
        XCTAssertNotEqual(original, key(.init(request: other, modelID: modelID)))
        XCTAssertNotEqual(original, key(.init(request: request, modelID: UUID())))
        XCTAssertNotEqual(original, key(.init(request: request, modelID: modelID, detectorID: "different")))
        var value = BatchWindowReuseCache.Value(
            tokens: [1], timestamps: [2], confidences: [0.98], durations: [1], fillerSignals: [])
        await cache.store(value, for: original)
        let partial = await cache.value(for: original)
        XCTAssertNil(partial)
        value.fillerSignals = [
            UltraFillerSignal(language: .english, score: 2).bound(to: scope, tokenID: 1, confidence: 0.98)
        ]
        await cache.store(value, for: key(.init(request: other, modelID: modelID)))
        let stale = await cache.value(for: key(.init(request: other, modelID: modelID)))
        XCTAssertNil(stale)
        await cache.store(value, for: original)
        let hit = await cache.value(for: original)
        XCTAssertEqual(hit?.tokens, [1])

        // Each shorter repair has separate evidence, even when it shares the primary audio.
        let repair = key(scope, retries: [1..<3, 2..<4])
        await cache.store(value, for: repair, attempt: 1)
        let retry = await cache.value(for: repair, attempt: 1)
        XCTAssertEqual(retry?.fillerSignals, value.fillerSignals)
        value.fillerSignals = nil
        await cache.store(value, for: repair, attempt: 2)
        let missing = await cache.value(for: repair, attempt: 2)
        let primary = await cache.value(for: repair)
        XCTAssertNil(missing)
        XCTAssertNil(primary)
    }
}
