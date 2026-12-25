import Foundation

extension VocabularyRescorer {

    // MARK: - String Similarity

    /// Compute string similarity using Levenshtein distance
    static func stringSimilarity(_ a: String, _ b: String) -> Float {
        let aLower = a.lowercased()
        let bLower = b.lowercased()

        let distance = StringUtils.levenshteinDistance(aLower, bLower)
        let maxLen = max(aLower.count, bLower.count)

        guard maxLen > 0 else { return 1.0 }
        return 1.0 - Float(distance) / Float(maxLen)
    }

    /// True when a recognized span only looks like the term in spelling and is another word:
    /// it covers part of the term (``isPartialTermSpan(spanWords:termForms:)``), extends a
    /// one-word term into a longer word (``isExtendedTermWordSpan(spanWords:termForms:)``),
    /// is an English contraction matched against a non-contraction term
    /// (``isContractionWordSpan(spanWords:termForms:)``),
    /// or rhymes with it but starts with another sound (``isRhymingWordSpan(spanWords:termForms:)``).
    /// Replacing such a span changes what was said.
    static func isLookalikeSpan(spanWords: [String], termForms: [String]) -> Bool {
        isPartialTermSpan(spanWords: spanWords, termForms: termForms)
            || isExtendedTermWordSpan(spanWords: spanWords, termForms: termForms)
            || isContractionWordSpan(spanWords: spanWords, termForms: termForms)
            || isRhymingWordSpan(spanWords: spanWords, termForms: termForms)
    }

    /// True when a single-word recognized span is a standard non-possessive English contraction
    /// ("we'll", "he'll", "they're", "you've", "i'm", "don't") matched against a term whose
    /// canonical and alias forms carry no apostrophe ("Will", "Hill", "Dante").
    ///
    /// Possessives ("Mark's") and terms that legitimately contain apostrophes ("O'Brien")
    /// remain candidates.
    static func isContractionWordSpan(spanWords: [String], termForms: [String]) -> Bool {
        guard spanWords.count == 1, let rawWord = spanWords.first else { return false }
        let word = rawWord.lowercased()
        guard word.contains("'"), !termForms.contains(where: { $0.contains("'") }) else { return false }
        let contractionSuffixes = ["'ll", "'re", "'ve", "'m", "n't", "'d"]
        return contractionSuffixes.contains { suffix in
            word.count > suffix.count && word.hasSuffix(suffix)
        }
    }

    /// True when a recognized span contains an ordinary word that strictly extends a one-word
    /// term form at its start or end ("market", "marking", "benchmark" for "Mark"; "maybe" for
    /// "May"; "willing" for "Will"), so replacing it would discard spoken syllables.
    ///
    /// Single-character suffixes (`"s"` in `"dillions"` or `"Mark's"`) and sibilant `"-es"`
    /// plurals stay candidates. A span that matches any form/alias verbatim, or closely
    /// resembles a multi-word form of the same term ("market smith" for "Mark Smith"), is kept.
    static func isExtendedTermWordSpan(spanWords: [String], termForms: [String]) -> Bool {
        let words = spanWords.map(compactForm).filter { !$0.isEmpty }
        let compactForms = termForms.map(compactForm).filter { !$0.isEmpty }
        guard !words.isEmpty, !compactForms.isEmpty else { return false }
        let joined = words.joined()
        guard !compactForms.contains(joined) else { return false }

        let relations = termForms.map { extendedWordRelation(of: words, joined: joined, toNormalizedForm: $0) }
        return relations.contains(.partial) && !relations.contains(.resembles)
    }

    private static func extendedWordRelation(
        of words: [String], joined: String, toNormalizedForm normalizedForm: String
    ) -> EdgeRelation {
        let compact = compactForm(normalizedForm)
        guard !compact.isEmpty else { return .unrelated }

        if normalizedForm.contains(" ") {
            return stringSimilarity(joined, compact) >= 0.75 ? .resembles : .unrelated
        }

        let minimumForm = ContextBiasingConstants.extendedTermMinFormLength
        let minimumExtra = ContextBiasingConstants.extendedTermMinExtraLength
        guard compact.count >= minimumForm else { return .unrelated }

        let extends = words.contains { word in
            guard word.count - compact.count >= minimumExtra else { return false }
            if word.hasPrefix(compact) {
                let suffix = String(word.dropFirst(compact.count))
                return !isSibilantPluralSuffix(suffix, for: compact)
            }
            return word.hasSuffix(compact)
        }
        return extends ? .partial : .unrelated
    }

    private static func isSibilantPluralSuffix(_ suffix: String, for form: String) -> Bool {
        guard suffix == "es" else { return false }
        return form.hasSuffix("s") || form.hasSuffix("x") || form.hasSuffix("z")
            || form.hasSuffix("ch") || form.hasSuffix("sh")
    }

    /// True when a recognized span is an ordinary word that only covers the start or end of a
    /// term's form, so replacing it would invent the rest of the term.
    ///
    /// Plain character similarity makes "speech" 60% similar to "paraspeech", and the
    /// context-biasing boost then outweighs a lower acoustic score. A complete recognized
    /// word of `partialTermMinWordLength` or more characters that is a proper prefix or
    /// suffix of a form makes the span partial for that form unless the span's other words
    /// resemble the rest of it in spelling or in sound: "para speech", "fair speech" and
    /// "super base" stay candidates, "speech", "use speech" and "for speech" do not. The span is
    /// rejected when it is partial for some form and resembles none; an alias it does not
    /// touch at all ("paraspeak") cannot rescue it, and a span equal to any form (canonical or
    /// alias) is never partial.
    ///
    /// - Parameters:
    ///   - spanWords: The span's words, normalized with `normalizeForSimilarity`.
    ///   - termForms: The term's normalized canonical and alias forms.
    static func isPartialTermSpan(spanWords: [String], termForms: [String]) -> Bool {
        let words = spanWords.map(compactForm).filter { !$0.isEmpty }
        let forms = termForms.map(compactForm).filter { !$0.isEmpty }
        guard !words.isEmpty, !forms.isEmpty else { return false }
        guard !forms.contains(words.joined()) else { return false }
        let relations = forms.map { edgeRelation(of: words, to: $0) }
        return relations.contains(.partial) && !relations.contains(.resembles)
    }

    private enum EdgeRelation {
        /// The span shares no complete edge word with the form.
        case unrelated
        /// A complete span word is the form's start or end, and the rest does not match.
        case partial
        /// A complete span word is the form's start or end, and the rest resembles the form's rest.
        case resembles
    }

    private static func edgeRelation(of words: [String], to form: String) -> EdgeRelation {
        let minimum = ContextBiasingConstants.partialTermMinWordLength
        let missing = ContextBiasingConstants.partialTermMinMissingLength
        var rests: [(span: String, form: String)] = []
        if let last = words.last, last.count >= minimum, form.count - last.count >= missing, form.hasSuffix(last) {
            rests.append((words.dropLast().joined(), String(form.dropLast(last.count))))
        }
        if let first = words.first, first.count >= minimum, form.count - first.count >= missing,
            form.hasPrefix(first)
        {
            rests.append((words.dropFirst().joined(), String(form.dropFirst(first.count))))
        }
        guard !rests.isEmpty else { return .unrelated }
        let resembles = rests.contains { rest in
            guard !rest.span.isEmpty else { return false }
            if stringSimilarity(rest.span, rest.form) >= ContextBiasingConstants.partialTermRestSimilarity {
                return true
            }
            return soundsAlike(rest.span, rest.form)
        }
        return resembles ? .resembles : .partial
    }

    /// True when `span` can be a mishearing of `form`: the same consonant classes, at least as
    /// long, and a vowel in common, like "fair" for "para" in a misheard "fair speech". "for"
    /// (shorter), "free" (no shared vowel) and "her" (other consonants) are not.
    private static func soundsAlike(_ span: String, _ form: String) -> Bool {
        let spanKey = consonantKey(span)
        guard !spanKey.isEmpty, spanKey == consonantKey(form), span.count >= form.count else { return false }
        return span.contains { "aeiou".contains($0) && form.contains($0) }
    }

    /// True when a word of the span rhymes exactly with a one-word form but begins with another
    /// consonant sound, so the span holds a different word: "million", "billion" and "two
    /// million" are not "Dillion", "ran" is not "CRAN". Edit distance rates such minimal pairs as
    /// near matches, and the context-biasing boost then outweighs the acoustic evidence of the
    /// first sound. Spellings of the same sound ("cubernetes" for "kubernetes") and split terms
    /// ("dill ion") stay candidates.
    static func isRhymingWordSpan(spanWords: [String], termForms: [String]) -> Bool {
        let words = spanWords.map(compactForm).filter { !$0.isEmpty }
        let forms = termForms.filter { !$0.contains(" ") }.map(compactForm).filter { !$0.isEmpty }
        guard !words.isEmpty, !forms.contains(words.joined()) else { return false }
        return words.contains { word in
            let (wordOnset, wordRhyme) = onsetAndRhyme(word)
            return forms.contains { form in
                let (formOnset, formRhyme) = onsetAndRhyme(form)
                return !wordRhyme.isEmpty && wordRhyme == formRhyme
                    && consonantKey(wordOnset) != consonantKey(formOnset)
            }
        }
    }

    /// Splits a word into its leading consonants and the rest from the first vowel.
    private static func onsetAndRhyme(_ word: String) -> (onset: String, rhyme: String) {
        guard let firstVowel = word.firstIndex(where: { "aeiouy".contains($0) }) else { return (word, "") }
        return (String(word[..<firstVowel]), String(word[firstVowel...]))
    }

    /// Soundex consonant classes of a word, without vowels, "h", "w" and "y" and with repeated
    /// classes collapsed: "fair" and "para" are both "16", "use" is "2".
    private static func consonantKey(_ word: String) -> String {
        var key = ""
        for character in word {
            let digit: Character
            switch character {
            case "b", "f", "p", "v": digit = "1"
            case "c", "g", "j", "k", "q", "s", "x", "z": digit = "2"
            case "d", "t": digit = "3"
            case "l": digit = "4"
            case "m", "n": digit = "5"
            case "r": digit = "6"
            default: continue
            }
            if key.last != digit { key.append(digit) }
        }
        return key
    }

    /// A normalized form without the separators `normalizeForSimilarity` keeps.
    private static func compactForm(_ normalized: String) -> String {
        normalized.filter { $0 != " " && $0 != "-" && $0 != "'" }
    }

    /// Compute string similarity with length penalty for compound matches.
    /// Penalizes when compound length differs significantly from vocab term length.
    static func lengthPenalizedSimilarity(_ compound: String, _ vocabTerm: String) -> Float {
        let baseSimilarity = stringSimilarity(compound, vocabTerm)

        // Length ratio: how well do the lengths match?
        let compoundLen = Float(compound.count)
        let vocabLen = Float(vocabTerm.count)
        let lengthRatio = min(compoundLen, vocabLen) / max(compoundLen, vocabLen)

        // Apply square root to soften the penalty
        return baseSimilarity * sqrt(lengthRatio)
    }

    // MARK: - Normalized Forms

    /// Represents a normalized form of a vocabulary term (canonical or alias)
    struct NormalizedForm: Hashable, Sendable {
        let normalized: String
        let wordCount: Int
        let matchedAlias: String?
    }

    /// Build normalized canonical and alias forms while retaining the exact alias source.
    static func normalizedForms(canonicalTerm: String, aliases: [String]) -> [NormalizedForm] {
        let rawForms: [(text: String, matchedAlias: String?)] =
            [(canonicalTerm, nil)] + aliases.map { ($0, $0) }
        var seen = Set<String>()
        var forms: [NormalizedForm] = []

        for rawForm in rawForms {
            let normalized = normalizeForSimilarity(rawForm.text)
            guard !normalized.isEmpty, seen.insert(normalized).inserted else { continue }

            forms.append(
                NormalizedForm(
                    normalized: normalized,
                    wordCount: normalized.split(separator: " ").count,
                    matchedAlias: rawForm.matchedAlias
                ))
        }

        return forms
    }

    /// Prepare immutable term forms once, retaining the default matcher ordering.
    static func prepareNormalizedForms(for vocabulary: CustomVocabularyContext) -> [TermFormKey: [NormalizedForm]] {
        var aliasesByCanonical: [String: [String]] = [:]
        for term in vocabulary.terms {
            aliasesByCanonical[term.textLowercased, default: []].append(contentsOf: term.aliases ?? [])
        }
        var formsByText: [TermFormKey: [NormalizedForm]] = [:]
        for term in vocabulary.terms {
            formsByText[TermFormKey(term)] = Self.normalizedForms(
                canonicalTerm: term.text,
                aliases: (aliasesByCanonical[term.textLowercased] ?? []) + (term.aliases ?? []))
        }
        return formsByText
    }

    /// Each term's `neverReplace` entries in `normalizedLexical` form, empty ones dropped, keyed by lowercased
    /// term text. Terms that share a text share their lists, as they share aliases (#1193).
    static func prepareNeverReplaceForms(for vocabulary: CustomVocabularyContext) -> [String: [String]] {
        var forms: [String: [String]] = [:]
        for term in vocabulary.terms {
            for entry in term.neverReplace ?? [] {
                let normalized = normalizedLexical(entry)
                guard !normalized.isEmpty, forms[term.textLowercased]?.contains(normalized) != true else { continue }
                forms[term.textLowercased, default: []].append(normalized)
            }
        }
        return forms
    }

    /// The first of `entries` (in `normalizedLexical` form) that `phrase` holds as whole words, ignoring case
    /// and punctuation, or `nil`. `мы` matches `Мы могли,` but not `мыло` (#1193).
    static func neverReplaceEntry(in phrase: String, entries: [String]) -> String? {
        guard !entries.isEmpty else { return nil }
        let words = " \(normalizedLexical(phrase)) "
        return entries.first { words.contains(" \($0) ") }
    }

    /// Build all normalized forms (canonical + aliases) for a vocabulary term
    func buildNormalizedForms(for term: CustomVocabularyTerm) -> [NormalizedForm] {
        if let prepared = normalizedTermForms[TermFormKey(term)] { return prepared }
        var aliases: [String] = []
        let termLower = term.textLowercased

        // Look up canonical term in vocabulary to get ALL aliases
        for vocabTerm in vocabulary.terms where vocabTerm.textLowercased == termLower {
            if let vocabularyAliases = vocabTerm.aliases {
                aliases.append(contentsOf: vocabularyAliases)
            }
        }
        // Also add aliases from the term itself
        if let termAliases = term.aliases {
            aliases.append(contentsOf: termAliases)
        }

        return Self.normalizedForms(canonicalTerm: term.text, aliases: aliases)
    }

    // MARK: - Similarity Thresholds

    /// Determine required similarity threshold based on span length and word length
    /// Note: Using permissive thresholds to avoid rejecting valid matches
    func requiredSimilarity(minSimilarity: Float, spanLength: Int) -> Float {
        // Multi-word spans: slightly higher threshold to avoid false positives
        if spanLength >= 2 {
            return max(minSimilarity, 0.55)
        }

        // Single words: use the configured minimum similarity
        // Note: The 0.85 threshold for short words was too aggressive (caused regression)
        return minSimilarity
    }

    // MARK: - Text Utilities

    /// Preserve capitalization from original word in replacement
    func preserveCapitalization(original: String, replacement: String) -> String {
        guard let firstChar = original.first else { return replacement }

        if firstChar.isUppercase && replacement.first?.isLowercase == true {
            return replacement.prefix(1).uppercased() + replacement.dropFirst()
        }
        return replacement
    }

    private static let similarityAllowedScalars = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "'-"))

    /// Normalize text for similarity checks: lowercase, collapse whitespace,
    /// and strip punctuation while preserving letters, numbers, apostrophes, and hyphens.
    static func normalizeForSimilarity(_ text: String) -> String {
        if text.utf8.allSatisfy({ $0 < 128 }) {
            var bytes: [UInt8] = []
            bytes.reserveCapacity(text.utf8.count)
            var lastWasSpace = true
            for raw in text.utf8 {
                let b = (raw >= 65 && raw <= 90) ? raw &+ 32 : raw
                if (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 39 || b == 45 {
                    bytes.append(b)
                    lastWasSpace = false
                } else if b == 32 || b == 9 || b == 10 {
                    if !lastWasSpace && !bytes.isEmpty {
                        bytes.append(32)
                        lastWasSpace = true
                    }
                }
            }
            if bytes.last == 32 {
                bytes.removeLast()
            }
            return String(decoding: bytes, as: UTF8.self)
        }

        var result = ""
        var lastWasSpace = true

        for scalar in text.lowercased().unicodeScalars {
            if similarityAllowedScalars.contains(scalar) {
                result.append(Character(scalar))
                lastWasSpace = false
            } else if scalar == " " || scalar == "\t" || scalar == "\n" {
                if !lastWasSpace && !result.isEmpty {
                    result.append(" ")
                    lastWasSpace = true
                }
            }
            // Skip other characters (punctuation)
        }

        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    @inline(__always)
    private static func utf8StartsWith(
        _ textUTF8: String.UTF8View,
        at start: String.UTF8View.Index,
        prefix: String.UTF8View
    ) -> Bool {
        var i = start
        var j = prefix.startIndex
        let textEnd = textUTF8.endIndex
        let prefixEnd = prefix.endIndex
        while j < prefixEnd {
            if i == textEnd || textUTF8[i] != prefix[j] { return false }
            textUTF8.formIndex(after: &i)
            prefix.formIndex(after: &j)
        }
        return true
    }

    /// Detailed alignment result exposing whether the match required backtracking.
    static func alignBaseWordsToUTF8RangesDetailed(
        baseText: String,
        baseWords: [String]
    ) -> (ranges: [Range<Int>?], wordEndUTF8Offsets: [Int]?, hasBranchPoints: Bool) {
        guard !baseWords.isEmpty else { return ([], [], false) }
        guard baseWords.allSatisfy({ !$0.isEmpty }) else {
            return (Array(repeating: nil, count: baseWords.count), nil, true)
        }

        let textUTF8 = baseText.utf8
        // Fast linear pass: if every word has exactly one match inside its delimiter run
        // and the text ends with delimiters only, the alignment is provably unique.
        var fastCursor = baseText.startIndex
        var fastMatches: [Range<String.Index>] = []
        fastMatches.reserveCapacity(baseWords.count)
        var fastLinearOK = true

        for word in baseWords {
            let limit = baseText[fastCursor...].firstIndex(where: { !isInterWordDelimiter($0) }) ?? baseText.endIndex
            let wordUTF8 = word.utf8
            var matchCount = 0
            var matchedStart: String.Index?
            var pos = fastCursor
            while true {
                if pos < baseText.endIndex,
                    let posUTF8 = pos.samePosition(in: textUTF8),
                    utf8StartsWith(textUTF8, at: posUTF8, prefix: wordUTF8)
                {
                    matchCount += 1
                    if matchCount == 1 {
                        matchedStart = pos
                    } else {
                        break
                    }
                }
                if pos >= limit { break }
                pos = baseText.index(after: pos)
            }
            guard matchCount == 1, let start = matchedStart,
                let startUTF8 = start.samePosition(in: textUTF8),
                let endUTF8 = textUTF8.index(startUTF8, offsetBy: wordUTF8.count, limitedBy: textUTF8.endIndex),
                let end = String.Index(endUTF8, within: baseText)
            else {
                fastLinearOK = false
                break
            }
            fastMatches.append(start..<end)
            fastCursor = end
        }

        if fastLinearOK {
            let trailingLimit =
                baseText[fastCursor...].firstIndex(where: { !isInterWordDelimiter($0) }) ?? baseText.endIndex
            if trailingLimit == baseText.endIndex {
                var ranges: [Range<Int>?] = []
                var endOffsets: [Int] = []
                ranges.reserveCapacity(fastMatches.count)
                endOffsets.reserveCapacity(fastMatches.count)
                for match in fastMatches {
                    ranges.append(lexicalUTF8Range(for: match, in: baseText))
                    let upperUTF8 = match.upperBound.samePosition(in: textUTF8) ?? textUTF8.endIndex
                    endOffsets.append(textUTF8.distance(from: textUTF8.startIndex, to: upperUTF8))
                }
                return (ranges, endOffsets, false)
            }
        }

        // Exact iterative backtracking fallback for ambiguous or multi-alignment inputs.
        struct State: Hashable {
            let wordIndex: Int
            let cursor: String.Index
        }
        struct Frame {
            let state: State
            let limit: String.Index
            var next: String.Index?
            let alignmentsAtEntry: Int
        }

        var alignmentCount = 0
        var alignment: [Range<String.Index>] = []
        var path: [Range<String.Index>] = []
        var deadStates = Set<State>()

        func frame(wordIndex: Int, cursor: String.Index) -> Frame {
            let limit = baseText[cursor...].firstIndex(where: { !isInterWordDelimiter($0) }) ?? baseText.endIndex
            return Frame(
                state: State(wordIndex: wordIndex, cursor: cursor),
                limit: limit,
                next: cursor,
                alignmentsAtEntry: alignmentCount
            )
        }

        var stack = [frame(wordIndex: 0, cursor: baseText.startIndex)]
        path.reserveCapacity(baseWords.count)

        while alignmentCount < 2, let top = stack.last {
            let wordIndex = top.state.wordIndex
            if wordIndex == baseWords.count {
                if top.limit == baseText.endIndex {
                    alignmentCount += 1
                    if alignmentCount == 1 { alignment = path }
                }
                stack.removeLast()
                if !path.isEmpty { path.removeLast() }
                continue
            }

            guard let start = top.next, start < baseText.endIndex else {
                if alignmentCount == top.alignmentsAtEntry { deadStates.insert(top.state) }
                stack.removeLast()
                if !path.isEmpty { path.removeLast() }
                continue
            }
            stack[stack.count - 1].next = start < top.limit ? baseText.index(after: start) : nil

            let wordUTF8 = baseWords[wordIndex].utf8
            guard
                let startUTF8 = start.samePosition(in: textUTF8),
                utf8StartsWith(textUTF8, at: startUTF8, prefix: wordUTF8),
                let endUTF8 = textUTF8.index(startUTF8, offsetBy: wordUTF8.count, limitedBy: textUTF8.endIndex),
                let matchEnd = String.Index(endUTF8, within: baseText),
                !deadStates.contains(State(wordIndex: wordIndex + 1, cursor: matchEnd))
            else { continue }

            path.append(start..<matchEnd)
            stack.append(frame(wordIndex: wordIndex + 1, cursor: matchEnd))
        }

        guard alignmentCount == 1 else {
            return (Array(repeating: nil, count: baseWords.count), nil, true)
        }

        return (alignment.map { lexicalUTF8Range(for: $0, in: baseText) }, nil, true)
    }

    /// Align the complete internal word sequence to one byte-exact occurrence in the untouched transcript.
    ///
    /// Each returned range is half-open in UTF-8 bytes. It excludes recognized quotation wrappers
    /// and terminal punctuation while retaining technical boundary symbols such as `+`, `#`, `@`,
    /// `$`, and a leading `.`. When a lexical boundary is ambiguous, the complete sequence is
    /// absent, or more than one valid alignment exists, the affected range is `nil` rather than a
    /// guess.
    static func alignBaseWordsToUTF8Ranges(baseText: String, baseWords: [String]) -> [Range<Int>?] {
        alignBaseWordsToUTF8RangesDetailed(baseText: baseText, baseWords: baseWords).ranges
    }

    /// Build one candidate span from aligned source words and validate it against the evaluated phrase.
    static func candidateBaseTextUTF8Range(
        wordRange: Range<Int>,
        alignedWordRanges: [Range<Int>?],
        baseText: String,
        basePhrase: String
    ) -> Range<Int>? {
        guard !wordRange.isEmpty,
            wordRange.lowerBound >= 0,
            wordRange.upperBound <= alignedWordRanges.count,
            let first = alignedWordRanges[wordRange.lowerBound],
            let last = alignedWordRanges[wordRange.upperBound - 1]
        else {
            return nil
        }

        for index in wordRange where alignedWordRanges[index] == nil {
            return nil
        }

        let candidateRange = first.lowerBound..<last.upperBound
        guard let candidateText = substring(in: baseText, utf8Range: candidateRange),
            normalizeForSimilarity(String(candidateText)) == normalizeForSimilarity(basePhrase)
        else {
            return nil
        }
        return candidateRange
    }

    /// Return a substring only when both UTF-8 offsets are valid `String` boundaries.
    static func substring(in text: String, utf8Range: Range<Int>) -> Substring? {
        guard utf8Range.lowerBound >= 0,
            utf8Range.upperBound >= utf8Range.lowerBound,
            utf8Range.upperBound <= text.utf8.count,
            let lowerUTF8 = text.utf8.index(
                text.utf8.startIndex,
                offsetBy: utf8Range.lowerBound,
                limitedBy: text.utf8.endIndex
            ),
            let upperUTF8 = text.utf8.index(
                text.utf8.startIndex,
                offsetBy: utf8Range.upperBound,
                limitedBy: text.utf8.endIndex
            ),
            let lower = String.Index(lowerUTF8, within: text),
            let upper = String.Index(upperUTF8, within: text)
        else {
            return nil
        }
        return text[lower..<upper]
    }

    private static func lexicalUTF8Range(
        for exactRange: Range<String.Index>,
        in text: String
    ) -> Range<Int>? {
        var lower = exactRange.lowerBound
        var upper = exactRange.upperBound

        while lower < upper, leadingQuotationWrappers.contains(text[lower]) {
            lower = text.index(after: lower)
        }
        while lower < upper {
            let previous = text.index(before: upper)
            let character = text[previous]
            guard
                trailingQuotationWrappers.contains(character)
                    || trailingSentencePunctuation.contains(character)
            else { break }
            upper = previous
        }
        guard lower < upper,
            isSafeLexicalBoundary(text[lower]),
            isSafeLexicalBoundary(text[text.index(before: upper)]),
            let lowerUTF8 = lower.samePosition(in: text.utf8),
            let upperUTF8 = upper.samePosition(in: text.utf8)
        else {
            return nil
        }

        let lowerOffset = text.utf8.distance(from: text.utf8.startIndex, to: lowerUTF8)
        let upperOffset = text.utf8.distance(from: text.utf8.startIndex, to: upperUTF8)
        return lowerOffset..<upperOffset
    }

    private static func isDelimiterOnly(_ text: Substring) -> Bool {
        text.allSatisfy(isInterWordDelimiter)
    }

    static func isInterWordDelimiter(_ character: Character) -> Bool {
        !character.isLetter && !character.isNumber
    }

    private static func isSafeLexicalBoundary(_ character: Character) -> Bool {
        if character.isLetter || character.isNumber || technicalPunctuation.contains(character) {
            return true
        }

        var containsTechnicalSymbol = false
        for scalar in character.unicodeScalars {
            switch scalar.properties.generalCategory {
            case .mathSymbol, .currencySymbol:
                containsTechnicalSymbol = true
            case .nonspacingMark, .spacingMark, .enclosingMark:
                continue
            default:
                return false
            }
        }
        return containsTechnicalSymbol
    }

    private static let leadingQuotationWrappers: Set<Character> = [
        "\"", "“", "«", "‹", "「", "『",
    ]

    private static let trailingQuotationWrappers: Set<Character> = [
        "\"", "”", "»", "›", "」", "』",
    ]

    private static let trailingSentencePunctuation: Set<Character> = [
        ".", ",", ";", "…", "。", "、", "；",
    ]

    /// Punctuation that Unicode does not classify as a symbol but that commonly belongs to a
    /// technical token. Unicode math and currency categories cover operators and currency signs
    /// such as `+`, `=`, and `$` without admitting unrelated symbols such as emoji or trademarks.
    private static let technicalPunctuation: Set<Character> = [
        "#", ".", "@", "%", "&", "*", "/", "\\", "_", "-", "`", "'", "’", "^",
    ]

}

// MARK: - Token Word Boundary Utilities

/// Check if a token string indicates a word boundary.
///
/// SentencePiece and TDT tokenizers use prefixes to indicate word starts:
/// - `▁` (U+2581 LOWER ONE EIGHTH BLOCK) - SentencePiece convention
/// - ` ` (space) - TDT/some tokenizer formats
///
/// - Parameter token: The token string to check
/// - Returns: True if the token starts a new word
public func isWordBoundary(_ token: String) -> Bool {
    token.hasPrefix(ASRConstants.sentencePieceWordBoundary) || token.hasPrefix(" ")
}

/// Strip word boundary prefix from a token.
///
/// Removes the leading `▁` or space character if present.
///
/// - Parameter token: The token string to process
/// - Returns: Token with word boundary prefix removed
public func stripWordBoundaryPrefix(_ token: String) -> String {
    if token.hasPrefix(ASRConstants.sentencePieceWordBoundary) || token.hasPrefix(" ") {
        return String(token.dropFirst())
    }
    return token
}
