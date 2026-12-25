import Foundation
import XCTest

@testable import FluidAudio

/// Exercise evidence handling directly. End-to-end tests use the installed, unmodified Ultra weights.
final class UltraFillerRemovalTests: XCTestCase {
    private let request = UltraFillerRequest(id: UUID(), language: .english, mode: .clean)
    private let modelID = UUID()

    private func emission(_ piece: String, _ language: Language = .english, score: Float? = 80) -> TokenTiming {
        var timing = TokenTiming(token: piece, tokenId: 1, startTime: 1, endTime: 1.1, confidence: 0.9)
        timing.ultraFillerSignal = score.map { UltraFillerSignal(language: language, score: $0) }
        return timing
    }

    private func result(_ original: [TokenTiming]) -> ASRResult {
        let scope = UltraFillerScope(request: request, modelID: modelID)
        var tokens = original.map { token in
            var bound = token
            bound.ultraFillerSignal = token.ultraFillerSignal?.bound(
                to: scope, tokenID: token.tokenId, confidence: token.confidence)
            return bound
        }
        UltraFillerSegment.bind(&tokens, expectedCount: original.count, scope: scope)
        return ASRResult(
            text: tokens.map(\.token).joined(), confidence: 0.93, duration: 2, processingTime: 0.12,
            tokenTimings: tokens)
    }

    private func clean(_ sentence: String, _ language: Language = .english, terms: [String] = []) -> String {
        let tokens = sentence.split(separator: " ").enumerated().map { index, word in
            emission((index > 0 ? " " : "") + word, language)
        }
        let selected = UltraFillerRequest(id: request.id, language: language, mode: .clean)
        return result(tokens).ultraFillerDecision(for: selected, protecting: terms).text
    }

    func testNonEnglishRequestsNeverEditEvenWithStrongScores() {
        for language in Language.allCases where language != .english {
            XCTAssertEqual(clean("We um agree.", language), "We um agree.")
        }
        for sentence in [
            "Ähm, wir kommen um acht.", "Wir eh fahren.", "Wir brauchen ähm noch eine Kopie.",
            "Ich möchte eh meine Antwort ändern.", "Wir em fahren heute zum Markt.",
        ] {
            XCTAssertEqual(clean(sentence, .german), sentence)
        }
        for sentence in ["On peut euh partir.", "Euh, on a son manteau."] {
            XCTAssertEqual(clean(sentence, .french), sentence)
        }
    }

    func testFrozenEnglishThresholdIsInclusive() {
        let threshold: Float = -0.5
        func decision(_ margin: Float) -> UltraFillerDecision {
            result([emission("We"), emission(" um", score: margin), emission(" agree.")])
                .ultraFillerDecision(for: request)
        }
        XCTAssertEqual(decision(threshold.nextDown).outcome, .kept)
        XCTAssertEqual(decision(threshold).outcome, .edited([3..<5]))
        XCTAssertEqual(decision(threshold.nextUp).text, "We agree.")
    }

    func testPreservesContentAndRepairsOnlyTheJoin() {
        XCTAssertEqual(clean("Um, send it to them."), "Send it to them.")
        XCTAssertEqual(clean("We, um, might uh take it."), "We might take it.")
        XCTAssertEqual(clean("Try again, um."), "Try again.")
        XCTAssertEqual(clean("Um, uh, please try again."), "Please try again.")
        XCTAssertEqual(clean("We, um, uh, leave now."), "We leave now.")
        XCTAssertEqual(clean("Uh uh, I disagree."), "Uh uh, I disagree.")
        XCTAssertEqual(clean("She replied, uh, and fell silent."), "She replied, uh, and fell silent.")
        XCTAssertEqual(clean("Should we? Uh, probably."), "Should we? Probably.")
        XCTAssertEqual(clean("Uh, iPhone is ready."), "iPhone is ready.")
        XCTAssertEqual(clean("I really really like it."), "I really really like it.")
        XCTAssertEqual(clean("I mean you know him."), "I mean you know him.")
        XCTAssertEqual(clean("I meant ten, no, twelve."), "I meant ten, no, twelve.")
    }

    func testProtectsMeaningfulUsesEvenWithStrongEvidence() {
        for text in [
            "The word um is short.", "Type uh twice.", "I heard “um” yesterday.", "I think 'um' fits.",
            "Uh huh, do it.", "Uh-oh, wait.", "My initials are UM.", "Open um.txt now.",
            "That is um-shaped.", "UM is nearby.", "We can hum it.", "Choose uh or um.", "Um.", "Um, uh.",
        ] {
            XCTAssertEqual(clean(text), text, text)
        }
        for text in ["Um acht Uhr.", "Das ist eh gut.", "Schreib ähm bitte.", "Das Wort äh ist kurz."] {
            XCTAssertEqual(clean(text, .german), text)
        }
        for text in ["Chez eux demain.", "Le mot euh est court.", "Écris euh ici."] {
            XCTAssertEqual(clean(text, .french), text)
        }
    }

    func testWholeWordEvidenceRequiredAndLocalToSelectedLanguage() {
        let raw = result([emission("We"), emission(" u"), emission("m"), emission(" agree.")])
        XCTAssertEqual(raw.ultraFillerDecision(for: request).text, "We agree.")
        let german = UltraFillerRequest(id: request.id, language: .german, mode: .clean)
        XCTAssertEqual(raw.ultraFillerDecision(for: german).outcome, .ineligible(.unsupportedLanguage))
        for weak in [emission("m", score: nil), emission("m", .german), emission("m", score: .nan)] {
            let split = result([emission("We"), emission(" u"), weak, emission(" agree.")])
            XCTAssertEqual(split.ultraFillerDecision(for: request).text, split.text)
        }
        for weak in [emission(" um", score: -80), emission(" um", score: .infinity), emission(" um", score: nil)] {
            let unscored = result([emission("We"), weak, emission(" agree.")])
            XCTAssertEqual(unscored.ultraFillerDecision(for: request).text, unscored.text)
        }
    }

    func testNeverDropsANameOrAFragmentOfAnAllSoundUtterance() {
        for sentence in [
            "We met Dr. um last night.", "Did um win the game?", "I studied at um last year.",
            "Um, uh, um.", "Please underline um today.", "He whispered uh to himself.",
            "He goes by, um, at work.", "Her response was uh.", "They are known as uh.",
            "The client is, um, from London.", "The colors of um matter.",
        ] {
            XCTAssertEqual(clean(sentence), sentence)
        }
        let split = result([emission("We"), emission(" u"), emission("m").shifted(by: 0.6), emission(" work.")])
        XCTAssertEqual(split.ultraFillerDecision(for: request).text, split.text)
        let broken = result([emission("We"), emission(" um").shifted(by: .infinity), emission(" work.")])
        XCTAssertEqual(broken.ultraFillerDecision(for: request).text, broken.text)
        XCTAssertEqual(clean("Le son euh est bref.", .french), "Le son euh est bref.")
        XCTAssertEqual(clean("Euh est un bruit.", .french), "Euh est un bruit.")
        XCTAssertEqual(clean("Sie sprach, äh, ins Telefon.", .german), "Sie sprach, äh, ins Telefon.")
    }

    func testKeepsAmbiguousSubjectNameBeforeAnAuxiliary() {
        for sentence in [
            "His colleague, um, has joined the team.", "Our neighbor, um, will speak.",
            "Their friend um is here.", "The author um was invited.",
        ] {
            XCTAssertEqual(clean(sentence), sentence)
        }
        XCTAssertEqual(clean("We, um, might uh take it."), "We might take it.")
    }

    func testAmbiguousNounPositionRequiresStrongerEvidence() {
        let clause = ["A", " glass", " of", " um", " cold", " water."]
        let weak = result(clause.map { emission($0, score: 2.5) })
        let strong = result(clause.map { emission($0, score: 5) })
        XCTAssertEqual(weak.ultraFillerDecision(for: request).text, weak.text)
        XCTAssertEqual(strong.ultraFillerDecision(for: request).text, "A glass of cold water.")
        XCTAssertEqual(strong.ultraFillerDecision(for: request, protecting: ["UM"]).text, strong.text)
    }

    func testAmbiguityAndLowConfidenceKeepLiteralSpeech() {
        for sentence in [
            "They spoke to um about our trip.", "I work at um every week.", "I have a meeting at, um, near the park.",
            "I was right, um, right here.", "We need um um one more.", "I studied at um last year.",
            "I sent the form to UM today.", "The letter um was printed.", "The answer was um this time.",
        ] {
            XCTAssertEqual(clean(sentence), sentence)
        }
        for sentence in ["Streich äh nicht aus der Überschrift.", "Lass äh da.", "Füge ähm ein."] {
            XCTAssertEqual(clean(sentence, .german), sentence)
        }
        for sentence in ["Euh figure dans la liste.", "Euh fait partie du groupe."] {
            XCTAssertEqual(clean(sentence, .french), sentence)
        }
        XCTAssertEqual(clean("I need to um open the window."), "I need to open the window.")
        XCTAssertEqual(clean("I will send it to um the team."), "I will send it to the team.")
        let uncertain = TokenTiming(token: " open", tokenId: 2, startTime: 1.1, endTime: 1.2, confidence: 0.01)
        let v = result([emission("We"), emission(" um"), uncertain, emission(" today.")])
        XCTAssertEqual(v.ultraFillerDecision(for: request).text, v.text)
    }

    func testProtectsAcronymsSubjectsAndDictationCues() {
        for text in [
            "She studied at, um, for years.", "Students at um are here.",
            "The faculty of UM wants a new lab.", "The research team at um has a proposal.",
            "He spoke with Professor um today.", "We met at um before the concert.",
            "Right, uh, in the margin.", "Please put um inside the box.", "The word um goes here.",
            "Do not change, uh, the answer.", "Please type uh on the keyboard.",
        ] {
            XCTAssertEqual(clean(text), text, text)
        }
        XCTAssertEqual(clean("Where did you put, uh, the glass?"), "Where did you put the glass?")
        XCTAssertEqual(clean("We need, um, a new battery."), "We need a new battery.")
        XCTAssertEqual(clean("I heard from her, um, last night."), "I heard from her last night.")
    }

    func testKeepsDestinationsAndSubjectsWhileRecognizingInfinitives() {
        for sentence in [
            "The road to um runs through the forest.", "A letter to, um, got lost.",
            "The train to um leaves at noon.", "I lost the tickets to um Thursday.", "I know who um hired.",
            "They donated to um last month.",
            "The entry should be uh in this form.", "We need to talk to UM tomorrow.",
            "She introduced herself as um at the party.", "The letter to um went missing.",
            "This parcel goes to um September first.",
        ] {
            XCTAssertEqual(clean(sentence), sentence, sentence)
        }
        XCTAssertEqual(clean("I need to um pick up my coat."), "I need to pick up my coat.")
        XCTAssertEqual(clean("I would like to, um, ask a question."), "I would like to ask a question.")
        XCTAssertEqual(clean("Can we, uh, get the bill?"), "Can we get the bill?")
        XCTAssertEqual(clean("Um can you see me?"), "Can you see me?")
    }

    func testDictionaryAndRescoredSpansWin() {
        let raw = result([emission("We"), emission(" um"), emission(" tried"), emission(" pair"), emission(" speech.")])
        let updated = raw.withRescoring(
            text: "We um tried Paraspeech.", detected: nil, applied: ["Paraspeech"],
            substitutions: [(12..<23, "Paraspeech", "Paraspeech")])
        XCTAssertEqual(updated.ultraFillerDecision(for: request).text, "We tried Paraspeech.")
        XCTAssertEqual(updated.ultraFillerDecision(for: request, protecting: ["UM Labs"]).text, updated.text)
        XCTAssertEqual(updated.ultraFillerDecision(for: request, protecting: ["(Um)"]).text, updated.text)
        let literal = raw.withRescoring(text: raw.text, detected: nil, applied: ["um"])
        XCTAssertEqual(literal.ultraFillerDecision(for: request).text, raw.text)
        let replaced = VocabularyRescorer.RescoringResult(
            originalWord: "um", originalScore: 0.1, replacementWord: "Um", replacementScore: 0.9,
            shouldReplace: true, reason: "matched", wordRange: 1..<2, tokenRange: 1..<2)
        let reserved = raw.withRescoring(text: raw.text, detected: nil, applied: nil, replacements: [replaced])
        XCTAssertEqual(reserved.ultraFillerDecision(for: request).text, raw.text)
        let ambiguous = raw.withRescoring(text: "We um um tried pair speech.", detected: nil, applied: ["other"])
        XCTAssertEqual(ambiguous.ultraFillerDecision(for: request).text, ambiguous.text)
        XCTAssertEqual(raw.text, "We um tried pair speech.")
    }

    func testTimingShiftPreservesEvidenceButArchivingCannotRestoreIt() throws {
        let tokens = [emission("We"), emission(" um"), emission(" agree.")]
        let fresh = result(tokens.map { $0.shifted(by: 8) })
        XCTAssertEqual(fresh.tokenTimings?.first?.startTime, 9)
        XCTAssertEqual(fresh.ultraFillerDecision(for: request).text, "We agree.")
        let json = try JSONEncoder().encode(fresh)
        XCTAssertFalse(String(decoding: json, as: UTF8.self).contains("ultraFiller"))
        let old = try JSONDecoder().decode(ASRResult.self, from: json)
        XCTAssertEqual(old.ultraFillerDecision(for: request).text, fresh.text)
    }

    func testReusedWindowAndClampedTimestampsRetainOnlyAlignedEvidence() throws {
        let signal = UltraFillerSignal(language: .english, score: 9)
        var value = BatchWindowReuseCache.Value(
            tokens: [10, 11], timestamps: [50, 49], confidences: [0.8, 0.7], durations: [1, 2],
            fillerSignals: [nil, signal])
        let merged = ChunkProcessor.enforceMonotonicTimestamps(try value.windows())
        XCTAssertEqual(merged.map(\.timestamp), [50, 50])
        XCTAssertEqual(merged.map { $0.fillerSignal?.score }, [nil, 9])
        value.fillerSignals = [signal]
        XCTAssertTrue(try value.windows().allSatisfy { $0.fillerSignal == nil })
        let model = ObjectIdentifier(self)
        func key() -> BatchWindowReuseCache.Key {
            .init(
                model: model, samples: [], contextSamples: 0, chunkStart: 0, isLastChunk: false,
                flushPendingTokens: nil, maxModelSamples: ASRConstants.maxModelSamples, language: .english,
                emitTokensAfterFrame: nil, initialTimeIndex: nil)
        }
        let plain = key()
        let scope = UltraFillerScope(request: request, modelID: modelID)
        let scoring = UltraFillerRemoval.$scope.withValue(scope) { key() }
        XCTAssertNotEqual(plain, scoring)
        XCTAssertEqual(plain, key())
    }

    @MainActor
    func testStableTimeOrderCarriesScores() async {
        let manager = AsrManager()
        #if DEBUG
        await manager.setVocabularyForTesting([
            7: "We", 9: " um", 3: " agree", 0: ASRConstants.sentencePieceUnknownToken,
        ])
        let evidence = UltraFillerSignal(language: .english, score: 80)
        let filtered = await manager.processTranscriptionResult(
            tokenIds: [7, 0, 9, 3], timestamps: [0, 1, 2, 3], confidences: [1, 1, 1, 1],
            fillerSignals: [nil, nil, evidence, nil], encoderSequenceLength: 4, audioSampleCount: 16000,
            processingTime: 0)
        XCTAssertEqual(filtered.text, "We um agree")
        XCTAssertEqual(filtered.tokenTimings?.map { $0.ultraFillerSignal?.score }, [nil, 80, nil])
        XCTAssertEqual(filtered.ultraFillerDecision(for: request).outcome, .degraded(.missing))
        #endif
        let signals = [7, 9, 3].map { UltraFillerSignal(language: .english, score: Float($0)) }
        let timings = await manager.createTokenTimings(
            from: [7, 9, 3], timestamps: [5, 2, 2], confidences: [0.6, 0.7, 0.8],
            tokenDurations: [1, 3, 5], fillerSignals: signals)
        XCTAssertEqual(timings.map(\.tokenId), [9, 3, 7])
        XCTAssertEqual(timings.map { $0.ultraFillerSignal?.score }, [9, 3, 7])
        let invalid = await manager.createTokenTimings(
            from: [7, 9], timestamps: [2, 3], confidences: [0.6, 0.8], fillerSignals: signals)
        XCTAssertTrue(invalid.allSatisfy { $0.ultraFillerSignal == nil })
    }
}
