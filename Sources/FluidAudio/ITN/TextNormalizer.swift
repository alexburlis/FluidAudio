#if canImport(CNemoTextProcessing)
import CNemoTextProcessing
#endif
import Foundation
import NaturalLanguage

/// Inverse Text Normalization (ITN) for post-processing ASR output.
///
/// Converts spoken-form text to written form:
/// - "two hundred thirty two" → "232"
/// - "five dollars and fifty cents" → "$5.50"
/// - "january fifth twenty twenty five" → "January 5, 2025"
/// - "period" → "."
///
/// Supports three modes:
/// - `normalize(_:)` — single expression normalization
/// - `normalizeSentence(_:)` — sentence-mode with sliding window span matching
/// - `normalizeSentence(_:maxSpanTokens:)` — sentence-mode with custom span size
/// - `normalizeSentence(_:maxSpanTokens:smallNumbersAsWords:)` — sentence-mode
///   that keeps everyday small numbers as words, as NeMo does
///
/// Uses Apple NaturalLanguage framework to avoid false positives on ambiguous words
/// (e.g., "period" as a noun vs. punctuation).
///
/// The native engine (`text-processing-rs`) ships with the package as a binary
/// target and is linked directly — no runtime discovery. Consumers on Swift 6.2+
/// may opt out with the `NemoTextProcessing` trait, in which case this class
/// stays present and passes text through (`isNativeAvailable == false`).
public final class TextNormalizer: Sendable {

    /// Whether the native NeMo library is available.
    ///
    /// A compile-time constant: `true` whenever the bundled `NemoTextProcessing`
    /// binary target is linked (the default), `false` only when the consumer
    /// resolved the package with that trait disabled (#880, #888) — every
    /// call then returns its input unchanged. Releases ≤ 0.15.6 resolved the
    /// library at runtime instead.
    #if canImport(CNemoTextProcessing)
    public let isNativeAvailable = true
    #else
    public let isNativeAvailable = false
    #endif

    /// Whether the linked library exposes the TN (written→spoken) surface used
    /// by the TTS frontends.
    ///
    /// Tracks `isNativeAvailable`: the bundled library carries both surfaces.
    public var isTnAvailable: Bool { isNativeAvailable }

    /// Shared instance for convenience.
    public static let shared = TextNormalizer()

    private static let logger = AppLogger(category: "ITN")

    /// Words that are ambiguous — they could be punctuation spoken forms OR normal English words.
    /// When these appear in sentence context, NLTagger is used to check if they're nouns/verbs/adjectives
    /// (natural language) vs. standalone punctuation commands.
    private static let ambiguousWords: Set<String> = [
        "period", "dash", "colon", "pipe", "slash", "dot", "plus", "hash", "percent",
    ]

    /// Ambiguous numeric operators must remain available to ITN.
    private static let numericInfixWords: Set<String> = ["dot", "plus"]

    #if canImport(CNemoTextProcessing)
    // Since 0.3.5 the binary defaults to compiled grammars. Preserve the existing
    // sentence options, punctuation commands and numeric spans. The switch is
    // process-wide, so set it once. NemoTextNormalizer uses nemo_tn_fst directly.
    private static let configureNormalization: Void = nemo_set_rule_based_engine(1)
    #endif

    public init() {
        #if canImport(CNemoTextProcessing)
        _ = Self.configureNormalization
        #endif
    }

    // MARK: - Normalization

    /// Normalize spoken-form text to written form (single expression).
    ///
    /// - Parameter input: Spoken-form text from ASR (e.g., "two hundred")
    /// - Returns: Written-form text (e.g., "200"), or original if no normalization applies
    public func normalize(_ input: String) -> String {
        #if canImport(CNemoTextProcessing)
        guard let resultPtr = nemo_normalize(input) else {
            return input
        }
        defer { nemo_free_string(resultPtr) }
        return String(cString: resultPtr)
        #else
        return input
        #endif
    }

    // MARK: - Text Normalization (written → spoken)

    /// Normalize written-form text to spoken form (single expression), e.g.
    /// `"$5.50"` → `"five dollars fifty cents"`.
    public func tnNormalize(_ input: String) -> String {
        #if canImport(CNemoTextProcessing)
        guard let resultPtr = nemo_tn_normalize(input) else {
            return input
        }
        defer { nemo_free_string(resultPtr) }
        return String(cString: resultPtr)
        #else
        return input
        #endif
    }

    /// Normalize a full sentence to spoken form, rewriting written-form spans
    /// in place (`"I paid $5"` → `"I paid five dollars"`).
    public func tnNormalizeSentence(_ input: String) -> String {
        #if canImport(CNemoTextProcessing)
        guard let resultPtr = nemo_tn_normalize_sentence(input) else {
            return input
        }
        defer { nemo_free_string(resultPtr) }
        return String(cString: resultPtr)
        #else
        return input
        #endif
    }

    /// Normalize a full sentence, replacing spoken-form spans with written form.
    ///
    /// Uses a sliding window to find normalizable spans within the sentence.
    /// Applies NLTagger-based context spotting to avoid false positives on
    /// ambiguous words (e.g., "period" as a noun stays unchanged).
    ///
    /// - Parameter input: Full sentence from ASR
    /// - Returns: Sentence with spoken-form spans replaced
    public func normalizeSentence(_ input: String) -> String {
        #if canImport(CNemoTextProcessing)
        let (masked, restore) = maskAmbiguousWords(in: input)
        guard let resultPtr = nemo_normalize_sentence(masked) else {
            return input
        }
        defer { nemo_free_string(resultPtr) }
        return restoreMaskedWords(String(cString: resultPtr), restore)
        #else
        return input
        #endif
    }

    /// Normalize a full sentence with a configurable max span size.
    ///
    /// - Parameters:
    ///   - input: Full sentence from ASR
    ///   - maxSpanTokens: Maximum consecutive tokens per normalizable span
    /// - Returns: Sentence with spoken-form spans replaced
    public func normalizeSentence(_ input: String, maxSpanTokens: UInt32) -> String {
        #if canImport(CNemoTextProcessing)
        let (masked, restore) = maskAmbiguousWords(in: input)
        guard let resultPtr = nemo_normalize_sentence_with_options(masked, 0, maxSpanTokens, 0) else {
            return input
        }
        defer { nemo_free_string(resultPtr) }
        return restoreMaskedWords(String(cString: resultPtr), restore)
        #else
        return input
        #endif
    }

    /// Normalize a full sentence, optionally keeping everyday small numbers as words.
    ///
    /// With `smallNumbersAsWords`, a lone "zero" to "twelve" stays a word
    /// ("no one knows" rather than "no 1 knows"), and "three to five" is read as
    /// a time only when a.m. or p.m. follows ("quarter to five" still is), as
    /// NeMo does. Numbers with a unit or currency or more number words
    /// ("five dollars", "one two three") still convert (text-processing-rs #109).
    ///
    /// - Parameters:
    ///   - input: Full sentence from ASR
    ///   - maxSpanTokens: Maximum consecutive tokens per normalizable span;
    ///     `0` uses the library default (16)
    ///   - smallNumbersAsWords: Keep lone small numbers and "M to H" ranges as words
    /// - Returns: Sentence with spoken-form spans replaced
    public func normalizeSentence(
        _ input: String, maxSpanTokens: UInt32 = 0, smallNumbersAsWords: Bool
    ) -> String {
        #if canImport(CNemoTextProcessing)
        let (masked, restore) = maskAmbiguousWords(in: input)
        guard
            let resultPtr = nemo_normalize_sentence_lang_with_options(
                masked, "en", 0, maxSpanTokens, 0, smallNumbersAsWords ? 1 : 0)
        else {
            return input
        }
        defer { nemo_free_string(resultPtr) }
        return restoreMaskedWords(String(cString: resultPtr), restore)
        #else
        return input
        #endif
    }

    /// Normalize an ASR result, returning a new result with normalized text.
    ///
    /// - Parameter result: The original ASR result
    /// - Returns: A new ASR result with normalized text
    public func normalize(result: ASRResult) -> ASRResult {
        let normalizedText = normalizeSentence(result.text)

        guard normalizedText != result.text else {
            return result
        }

        return ASRResult(
            text: normalizedText,
            confidence: result.confidence,
            duration: result.duration,
            processingTime: result.processingTime,
            tokenTimings: result.tokenTimings,
            ctcDetectedTerms: result.ctcDetectedTerms,
            ctcAppliedTerms: result.ctcAppliedTerms,
            ctcReplacements: result.ctcReplacements
        )
    }

    // MARK: - Custom Rules

    /// Add a custom spoken→written normalization rule.
    ///
    /// Custom rules have the highest priority, checked before all built-in taggers.
    /// Matching is case-insensitive on the spoken form.
    ///
    /// - Parameters:
    ///   - spoken: The spoken form to match (e.g., "gee pee tee")
    ///   - written: The written replacement (e.g., "GPT")
    public func addRule(spoken: String, written: String) {
        #if canImport(CNemoTextProcessing)
        nemo_add_rule(spoken, written)
        #else
        Self.logger.warning("addRule ignored: NemoTextProcessing engine not linked")
        #endif
    }

    /// Remove a custom normalization rule.
    ///
    /// - Parameter spoken: The spoken form to remove
    /// - Returns: True if the rule was found and removed
    @discardableResult
    public func removeRule(spoken: String) -> Bool {
        #if canImport(CNemoTextProcessing)
        nemo_remove_rule(spoken) != 0
        #else
        return false
        #endif
    }

    /// Clear all custom normalization rules.
    public func clearRules() {
        #if canImport(CNemoTextProcessing)
        nemo_clear_rules()
        #else
        return
        #endif
    }

    /// The number of custom rules currently registered.
    public var ruleCount: Int {
        #if canImport(CNemoTextProcessing)
        Int(nemo_rule_count())
        #else
        return 0
        #endif
    }

    // MARK: - Info

    /// The native library version.
    public var version: String? {
        #if canImport(CNemoTextProcessing)
        guard let versionPtr = nemo_version() else {
            return nil
        }
        return String(cString: versionPtr)
        #else
        return nil
        #endif
    }

    // MARK: - NLTagger Context Spotting

    /// Mask ambiguous words that NLTagger identifies as natural language, so the
    /// native normalizer can't rewrite them (e.g. the noun "period" → ".").
    ///
    /// Each protected word is replaced with a unique Private-Use-Area sentinel
    /// character; the native normalizer passes those through unchanged, and the
    /// caller restores them via the returned map. Returns the (possibly)
    /// rewritten string and a sentinel→original map (empty when nothing was
    /// masked).
    func maskAmbiguousWords(in input: String) -> (masked: String, restore: [Character: String]) {
        // Scan whitespace-delimited words directly from `input` with their exact ranges
        // so original whitespace (double spaces, tabs, newlines) is preserved byte-for-byte.
        var wordRanges: [Range<String.Index>] = []
        var cursor = input.startIndex
        while cursor < input.endIndex {
            while cursor < input.endIndex && input[cursor].isWhitespace {
                cursor = input.index(after: cursor)
            }
            guard cursor < input.endIndex else { break }
            let wordStart = cursor
            while cursor < input.endIndex && !input[cursor].isWhitespace {
                cursor = input.index(after: cursor)
            }
            wordRanges.append(wordStart..<cursor)
        }

        // Quick check: are there any ambiguous words at all?
        let hasAmbiguous = wordRanges.contains { range in
            Self.ambiguousWords.contains(input[range].lowercased())
        }
        guard hasAmbiguous else {
            return (input, [:])
        }

        let tagger = NLTagger(tagSchemes: [.lexicalClass])
        tagger.string = input

        // Collect existing Private Use Area scalars in `input` so generated sentinels
        // never collide with user text containing PUA characters.
        var usedScalars = Set<UInt32>()
        for scalar in input.unicodeScalars where scalar.value >= 0xE000 && scalar.value <= 0xF8FF {
            usedScalars.insert(scalar.value)
        }

        var nextSentinel: UInt32 = 0xE000
        func allocateSentinel() -> Character? {
            while nextSentinel <= 0xF8FF {
                let candidate = nextSentinel
                nextSentinel += 1
                if !usedScalars.contains(candidate), let scalar = UnicodeScalar(candidate) {
                    usedScalars.insert(candidate)
                    return Character(scalar)
                }
            }
            return nil
        }

        var restore: [Character: String] = [:]
        var masked = ""
        masked.reserveCapacity(input.count)
        var lastCopied = input.startIndex

        for (index, wordRange) in wordRanges.enumerated() {
            let word = input[wordRange]
            let wordLower = word.lowercased()

            guard Self.ambiguousWords.contains(wordLower) else {
                continue
            }

            let tag = tagger.tag(at: wordRange.lowerBound, unit: .word, scheme: .lexicalClass).0

            // A noun/verb/adjective/adverb in a multi-word sentence is being used
            // as natural language — mask it so the normalizer leaves it alone.
            // Standalone or "other" usage is a potential punctuation command;
            // leave it for the normalizer to process.
            let isNaturalLanguage = tag == .noun || tag == .verb || tag == .adjective || tag == .adverb

            let hasNumericOperands: Bool
            if Self.numericInfixWords.contains(wordLower), index > 0, index + 1 < wordRanges.count {
                let previousTag = tagger.tag(
                    at: wordRanges[index - 1].lowerBound,
                    unit: .word,
                    scheme: .lexicalClass
                ).0
                let nextTag = tagger.tag(
                    at: wordRanges[index + 1].lowerBound,
                    unit: .word,
                    scheme: .lexicalClass
                ).0
                hasNumericOperands = previousTag == .number && nextTag == .number
            } else {
                hasNumericOperands = false
            }

            if isNaturalLanguage && !hasNumericOperands && wordRanges.count > 1,
                let sentinel = allocateSentinel()
            {
                masked.append(contentsOf: input[lastCopied..<wordRange.lowerBound])
                masked.append(sentinel)
                restore[sentinel] = String(word)
                lastCopied = wordRange.upperBound
            }
        }

        guard !restore.isEmpty else {
            return (input, [:])
        }
        masked.append(contentsOf: input[lastCopied..<input.endIndex])
        return (masked, restore)
    }

    /// Restore sentinel characters produced by ``maskAmbiguousWords(in:)``.
    private func restoreMaskedWords(_ text: String, _ restore: [Character: String]) -> String {
        guard !restore.isEmpty else { return text }
        var out = text
        for (sentinel, original) in restore {
            out = out.replacingOccurrences(of: String(sentinel), with: original)
        }
        return out
    }
}
