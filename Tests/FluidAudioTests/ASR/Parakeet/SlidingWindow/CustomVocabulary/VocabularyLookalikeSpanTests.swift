import XCTest

@testable import FluidAudio

/// A recognized word that rhymes with a one-word term but starts with another sound
/// ("million" for "Dillion") is a different word and must not be replaced by the term.
final class VocabularyLookalikeSpanTests: XCTestCase {
    private func words(_ span: String) -> [String] {
        span.split(separator: " ").map(String.init)
    }

    private func isRhyming(_ span: String, _ forms: [String]) -> Bool {
        VocabularyRescorer.isRhymingWordSpan(spanWords: words(span), termForms: forms)
    }

    private func isLookalike(_ span: String, _ forms: [String]) -> Bool {
        VocabularyRescorer.isLookalikeSpan(spanWords: words(span), termForms: forms)
    }

    func testRhymeWithAnotherFirstSoundIsAnotherWord() {
        // Recorded calls turned "two million" and "around 3 million" into "Dillion".
        XCTAssertTrue(isRhyming("million", ["dillion"]))
        XCTAssertTrue(isRhyming("billion", ["dillion"]))
        XCTAssertTrue(isRhyming("trillion", ["dillion"]))
        XCTAssertTrue(isRhyming("ran", ["cran"]))
    }

    func testSpanHoldingARhymeWithAnotherFirstSoundIsAnotherPhrase() {
        // With "million" rejected, the next candidates were "two million" and "3 million".
        XCTAssertTrue(isRhyming("two million", ["dillion"]))
        XCTAssertTrue(isRhyming("3 million", ["dillion"]))
        XCTAssertTrue(isRhyming("million views", ["dillion"]))
    }

    func testSpellingOfTheSameFirstSoundStaysACandidate() {
        XCTAssertFalse(isRhyming("cubernetes", ["kubernetes"]))
        XCTAssertFalse(isRhyming("phone", ["fone"]))
    }

    func testMisrecognitionsThatDoNotRhymeStayCandidates() {
        XCTAssertFalse(isRhyming("dillon", ["dillion"]))
        XCTAssertFalse(isRhyming("superbass", ["supabase"]))
        XCTAssertFalse(isRhyming("dillions", ["dillion"]))
        XCTAssertFalse(isRhyming("dill ion", ["dillion"]))
        XCTAssertFalse(isRhyming("super base", ["supabase"]))
    }

    func testExactFormsAndMultiWordFormsAreLeftToOtherRules() {
        XCTAssertFalse(isRhyming("dillion", ["dillion"]))
        XCTAssertFalse(isRhyming("million", ["dillion", "million"]))
        XCTAssertFalse(isRhyming("bote", ["note buddy"]))
    }

    func testLookalikeCoversPartialAndRhymingSpans() {
        XCTAssertTrue(isLookalike("speech", ["paraspeech"]))
        XCTAssertTrue(isLookalike("million", ["dillion"]))
        XCTAssertTrue(isLookalike("market", ["mark"]))
        XCTAssertFalse(isLookalike("fair speech", ["paraspeech"]))
        XCTAssertFalse(isLookalike("superbass", ["supabase"]))
    }

    func testExtendedOrdinaryWordContainingShortTermIsLookalike() {
        // Real AMI meeting roster regression: "Mark" overwrote "market" and "marking".
        XCTAssertTrue(isLookalike("market", ["mark"]))
        XCTAssertTrue(isLookalike("marking", ["mark"]))
        XCTAssertTrue(isLookalike("marked", ["mark"]))
        XCTAssertTrue(isLookalike("marker", ["mark"]))
        XCTAssertTrue(isLookalike("benchmark", ["mark"]))
        XCTAssertTrue(isLookalike("the market", ["mark"]))
        XCTAssertTrue(isLookalike("maybe", ["may"]))
        XCTAssertTrue(isLookalike("willing", ["will"]))
        XCTAssertTrue(isLookalike("billing", ["bill"]))
        XCTAssertTrue(isLookalike("maximum", ["max"]))
        XCTAssertTrue(isLookalike("artist", ["art"]))
        XCTAssertTrue(isLookalike("machine", ["mac"]))
    }

    func testInflectionsAliasesAndMultiWordResemblanceStayCandidates() {
        XCTAssertFalse(isLookalike("marks", ["mark"]))
        XCTAssertFalse(isLookalike("mark's", ["mark"]))
        XCTAssertFalse(isLookalike("dillions", ["dillion"]))
        XCTAssertFalse(isLookalike("joneses", ["jones"]))
        XCTAssertFalse(isLookalike("market", ["mark", "market"]))
        XCTAssertFalse(isLookalike("market smith", ["mark smith", "mark"]))
        XCTAssertFalse(isLookalike("annal star", ["alastair"]))
        XCTAssertFalse(isLookalike("dirk mengfeld", ["dirk meinfeld"]))
    }

    func testEnglishContractionIsLookalikeForNonContractionTerm() {
        XCTAssertTrue(isLookalike("we'll", ["will"]))
        XCTAssertTrue(isLookalike("he'll", ["hill"]))
        XCTAssertTrue(isLookalike("don't", ["dante"]))
        XCTAssertTrue(isLookalike("they're", ["there"]))
        // Possessives and terms carrying an apostrophe stay candidates.
        XCTAssertFalse(isLookalike("will's", ["will"]))
        XCTAssertFalse(isLookalike("o'brien", ["o'brien"]))
        XCTAssertFalse(isLookalike("we'll", ["we'll"]))
    }
}
