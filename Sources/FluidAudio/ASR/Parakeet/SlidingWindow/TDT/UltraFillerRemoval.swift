import Foundation

/// Optional cleanup of short filled pauses for final Ultra dictation. The raw ASR result is unchanged.
enum UltraFillerRemoval {
    // One transcription can use multiple workers, or share its manager with other recordings.
    // Never store opt-in or evidence on the manager, a model, or a global mutable singleton.
    @TaskLocal static var scope: UltraFillerScope?

    fileprivate struct Profile {
        let forms: Set<String>
        let mentions: Set<String>
        let minimumScore: Float
    }

    // Only isolated sounds. Quoting, spelling or dictating a name can make any sound literal.
    fileprivate static let english = Profile(
        forms: ["um", "uh", "uhm", "umm", "uhh", "erm", "ummm", "uhhh", "ehm"],
        mentions: [
            "word", "words", "term", "letters", "initials", "initial", "phrase", "sound", "sounds",
            "say", "says", "said", "saying", "pronounce", "spell", "spelling", "spelled", "type", "typed",
            "write", "written", "wrote", "dictate", "read", "reads", "keep", "remove", "delete", "replace",
            "repeat", "insert", "means", "meaning", "name", "named", "called", "code", "password",
            "abbreviation", "acronym", "quote", "quotes", "quotation", "appears", "occurs", "count", "twice",
            "example", "literal", "filler", "hesitation", "transcript", "subtitle", "label", "text", "correct",
            "dictionary", "glossary", "bracket", "brackets", "parenthesis", "parentheses", "italic", "underline",
            "underlined", "quoted", "caption", "subtitles", "verbatim", "vowel", "slogan", "brand", "logo",
            "nickname", "handle", "paragraph", "mutter", "muttered", "whisper", "whispers", "whispered",
            "pronounced", "hears", "hearing", "printed", "dialogue", "sentence", "title", "novel",
            "script", "abbreviated", "response", "reply", "replying", "replied", "answers", "answered",
            "responded", "respond", "yelled", "yells", "shouted", "exclaimed", "utterance", "placeholder",
            "erase", "initialism", "syllable", "vowels", "circle", "italicize",
            "keyboard", "notebook", "margin", "page", "line", "textbox", "checkbox",
            "capitalize", "capitalized", "capitalization", "lowercase", "uppercase", "pronunciation",
            "pronounces", "examples", "editing", "hyphen", "entry", "entered", "symbol", "characters",
        ], minimumScore: -0.5)
}

extension ASRResult {
    /// Project once after final dictionary rescoring. Include every configured term and alias in `terms`.
    public func ultraFillerDecision(
        for request: UltraFillerRequest, protecting terms: [String] = []
    ) -> UltraFillerDecision {
        func keep(_ outcome: UltraFillerDecision.Outcome) -> UltraFillerDecision {
            UltraFillerDecision(request: request, outcome: outcome, text: text)
        }
        guard request.language == .english else { return keep(.ineligible(.unsupportedLanguage)) }
        guard confidence.isFinite, duration.isFinite, processingTime.isFinite else {
            return keep(.degraded(.nonfinite))
        }
        let scope: UltraFillerScope
        switch ultraFillerState {
        case .deserialized:
            return keep(.degraded(.deserialized))
        case .refused(let original, let outcome):
            return keep(original == request ? outcome : .degraded(.stale))
        case .empty(let original):
            guard original.request == request else { return keep(.degraded(.stale)) }
            guard original.detectorID == UltraFillerRequest.detectorID else { return keep(.degraded(.incompatible)) }
            guard text.isEmpty, tokenTimings?.isEmpty == true else { return keep(.degraded(.partial)) }
            return keep(request.mode == .observe ? .observed : .kept)
        case .live(let rawText):
            guard let timings = tokenTimings, !timings.isEmpty else { return keep(.degraded(.missing)) }
            guard let first = timings.first?.ultraFillerPosition else {
                return keep(.degraded(timings.contains { $0.ultraFillerPosition != nil } ? .partial : .missing))
            }
            scope = first.segment.scope
            guard scope.request == request else { return keep(.degraded(.stale)) }
            if let reason = UltraFillerSegment.failure(in: timings, scope: scope, rawText: rawText) {
                return keep(.degraded(reason))
            }
            guard
                (ctcReplacements ?? []).allSatisfy({ entry in
                    guard entry.shouldReplace else { return true }
                    guard let range = entry.tokenRange else { return false }
                    return !range.isEmpty && range.lowerBound >= 0 && range.upperBound <= timings.count
                })
            else { return keep(.degraded(.partial)) }
            guard verifiesSubstitutions(in: rawText) else { return keep(.degraded(.stale)) }
        }
        let replacements = ctcReplacements ?? []
        let protected = terms + scope.terms + replacements.flatMap { [$0.originalWord, $0.replacementWord ?? ""] }
        let projection = ultraFillerProjection(protecting: protected + ultraSubstitutions.map(\.replacement))
        guard request.mode == .clean else { return keep(.observed) }
        guard !projection.ranges.isEmpty else { return keep(.kept) }
        return UltraFillerDecision(request: request, outcome: .edited(projection.ranges), text: projection.text)
    }

    /// A reported term alone cannot tie a changed transcript to the decoder.
    /// Check every byte outside the accepted substitutions, including separators.
    private func verifiesSubstitutions(in raw: String) -> Bool {
        guard !ultraSubstitutions.isEmpty else { return text.utf8.elementsEqual(raw.utf8) }
        let original = Array(raw.utf8)
        let applied = Set(ctcAppliedTerms ?? [])
        guard !applied.isEmpty, applied == Set(ultraSubstitutions.map(\.term)) else { return false }
        var expected = [UInt8]()
        var cursor = 0
        for edit in ultraSubstitutions.sorted(by: { $0.range.lowerBound < $1.range.lowerBound }) {
            guard !edit.range.isEmpty, edit.range.lowerBound >= cursor, edit.range.upperBound <= original.count,
                !edit.term.isEmpty, !edit.replacement.isEmpty,
                String(bytes: original[edit.range], encoding: .utf8) != nil
            else { return false }
            expected.append(contentsOf: original[cursor..<edit.range.lowerBound])
            expected.append(contentsOf: edit.replacement.utf8)
            cursor = edit.range.upperBound
        }
        expected.append(contentsOf: original[cursor...])
        return expected.elementsEqual(text.utf8)
    }

    private func ultraFillerProjection(protecting terms: [String]) -> (text: String, ranges: [Range<Int>]) {
        let profile = UltraFillerRemoval.english
        guard let timings = tokenTimings else { return (text, []) }
        let words = text.split(whereSeparator: \.isWhitespace)
        guard words.count > 1 else { return (text, []) }
        let evidence = FillerEvidence.align(timings, with: words, replacements: ctcReplacements ?? [])
        let protected = Set(
            (terms + (ctcAppliedTerms ?? []) + (ctcDetectedTerms ?? []))
                .flatMap { $0.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init) })
        let context = words.map { word in
            word.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init)
        }
        let veto = context.indices.map { index in
            context[index].contains { part in
                let before = index > 0 ? context[index - 1].last : nil
                let after = index + 1 < context.count ? context[index + 1].first : nil
                if part == "hear" || part == "heard" { return after != "from" }
                if part == "name", ["of", "was", "is"].contains(after ?? "") { return false }
                if part == "written",
                    ["answer", "request", "statement", "report", "agreement"].contains(after ?? "")
                {
                    return false
                }
                if part == "say",
                    after == "hello" || ["instructions", "directions", "reports"].contains(before ?? "")
                {
                    return false
                }
                if part == "called", before == "um" || before == "uh" { return false }
                return profile.mentions.contains(part)
            }
        }
        var remove = Set<Int>()
        for index in words.indices {
            guard let signal = evidence[index], signal.language == .english, signal.score.isFinite,
                let form = context[index].first, context[index].count == 1, profile.forms.contains(form),
                signal.score >= profile.minimumScore,
                !protected.contains(form), Self.isStandalone(words[index], form: form),
                !Self.isLiteral(words, context: context, veto: veto, at: index),
                Self.hasPauseContext(signal, form: form, words: words, context: context, at: index)
            else { continue }
            remove.insert(index)
        }
        // Do not truncate an utterance made entirely of sounds, even with mixed or incomplete evidence.
        guard !remove.isEmpty, context.contains(where: { $0.contains { !profile.forms.contains($0) } })
        else { return (text, []) }
        let ranges = remove.sorted().map { index in
            let word = words[index]
            let start = text.utf8.distance(from: text.startIndex, to: word.startIndex)
            return start..<(start + word.prefix(while: \.isLetter).utf8.count)
        }
        return (Self.removingPauses(remove, from: words, in: text), ranges)
    }

    private static func isStandalone(_ word: Substring, form: String) -> Bool {
        let letters = word.prefix(while: \.isLetter)
        let tail = word.dropFirst(letters.count)
        return letters.lowercased() == form && letters.contains(where: \.isLowercase)
            && (tail.isEmpty || [",", ".", ";", ":", "…", "..."].contains(tail))
    }

    private static let englishArticles: Set<String> = ["a", "an", "the", "my", "our", "their", "your"]

    private static func hasPauseContext(
        _ signal: UltraFillerSignal, form: String, words: [Substring], context: [[String]], at index: Int
    ) -> Bool {
        let previous = index > 0 ? context[index - 1].last : nil
        let next = index + 1 < words.count ? context[index + 1].first : nil
        // A short unpunctuated fragment can be a name or the subject of the sentence.
        if index == 0, words.count <= 3, words[index].last?.isLetter == true { return false }
        return allowsEnglishPause(signal, form, words, context, at: index, previous: previous, next: next)
    }

    private static func allowsEnglishPause(
        _ signal: UltraFillerSignal, _ form: String, _ words: [Substring], _ context: [[String]],
        at index: Int, previous: String?, next: String?
    ) -> Bool {
        // An imperative can be recognized as a homophone of "write".
        if previous == "right", index <= 2 { return false }
        if form == "um", ["too", "two"].contains(previous ?? "") { return false }
        if ["hear", "heard", "yesterday", "today", "tomorrow"].contains(previous ?? "") { return false }
        if ["add", "use", "mark", "copy", "change", "enter", "select", "paste", "put"].contains(previous ?? ""),
            !englishArticles.contains(next ?? "")
        {
            return false
        }
        if index > 0,
            (max(0, index - 2)..<index).contains(where: { pos in
                ["never", "not", "no"].contains(context[pos].first ?? "")
            })
        {
            return false
        }
        let following = index + 2 < words.count ? context[index + 2].first : nil
        let question = ["i", "you", "we", "they", "it", "there", "he", "she", "anyone", "someone"].contains(
            following ?? "")
        if index == 0, words[index].last?.isLetter == true, !question,
            ["has", "had", "is", "was", "did", "does", "can", "means"].contains(next ?? "")
        {
            return false
        }
        // Check the object locally so a reference to a letter later in the sentence is harmless.
        let objectMarkers = ["letter", "answer", "name"]
        let qualifier = index > 1 ? context[index - 2].last : nil
        let nonliteral =
            previous == "answer" && ["wrong", "right", "correct", "only", "final"].contains(qualifier ?? "")
        if (objectMarkers.contains(previous ?? "") && !nonliteral) || objectMarkers.contains(next ?? "")
            || (objectMarkers.contains(qualifier ?? "")
                && ["is", "was", "of", "as", "with"].contains(previous ?? "") && !englishArticles.contains(next ?? "")
                && !["difficult", "hard", "easy", "about"].contains(next ?? ""))
        {
            return false
        }
        if let previous {
            if ["dr", "ms", "mrs", "mr", "miss", "mister", "doctor", "professor", "sir", "prof"].contains(previous) {
                return false
            }
            if let verb = qualifier,
                (previous == "as" && ["known", "listed", "identified", "refer", "referred"].contains(verb))
                    || (previous == "by" && ["goes", "go", "went", "known"].contains(verb))
            {
                return false
            }
            let boundary = words[index - 1].last.map { ".!?".contains($0) } == true
            let isolated = words[index - 1].last == "," && words[index].last == ","
            // A capital letter without a sentence boundary is normally a name.
            let introduced =
                previous == "as"
                && ["himself", "herself", "itself", "myself", "themselves", "it"].contains(qualifier ?? "")
            if introduced { return false }
            if !boundary, words[index].first?.isUppercase == true,
                !(words[index].last == "," && englishArticles.contains(next ?? "")
                    && !["met", "hired", "invited", "found"].contains(previous))
            {
                return false
            }
            let auxiliary = [
                "it", "do", "can", "could", "did", "does", "should", "would", "will", "has", "have", "had", "is", "was",
            ]
            if index == 1, form == "um" || (!isolated && !boundary), auxiliary.contains(previous) { return false }
            if form == "um" {
                // A lowercased name can sit between a noun phrase and its verb,
                // even when the recognizer puts commas around it.
                if !boundary, let qualifier,
                    englishArticles.contains(qualifier) || ["his", "her", "its"].contains(qualifier),
                    let next, next != "it", auxiliary.contains(next)
                {
                    return false
                }
                // In a relative clause or indirect question this can be the subject, as in "who UM hired".
                if ["who", "whom", "whose"].contains(previous) { return false }
                if auxiliary.contains(previous),
                    ["what", "why", "where", "how", "when", "much"].contains(qualifier ?? "")
                {
                    return false
                }
                let academic = [
                    "campus", "university", "studied", "student", "students", "faculty", "graduate", "degree",
                    "college", "tuition", "dean", "professor", "scholarship",
                ]
                let local = max(0, index - 5)..<min(words.count, index + 6)
                if local.contains(where: { pos in context[pos].contains(where: academic.contains) }) { return false }
                if !allowsEnglishUm(
                    after: previous, before: next, margin: signal.score, in: words, context: context,
                    at: index, isolated: isolated || boundary)
                {
                    return false
                }
            }
        }
        for i in max(0, index - 6)..<index {
            if let verb = context[i].last, ["call", "calls"].contains(verb),
                let object = context[i + 1].first,
                ["my", "your", "our", "their", "his", "her", "that", "this", "me", "him", "it", "them"].contains(
                    object)
            {
                return false
            }
        }
        return true
    }

    /// "UM" can name a person or institution even when the recognizer lowercases it.
    /// A time or place following a possible name is a reason to keep it. A determiner or
    /// a confident infinitive after a preposition is a reason to accept the hesitation.
    private static func allowsEnglishUm(
        after previous: String, before next: String?, margin: Float, in words: [Substring],
        context: [[String]], at index: Int, isolated: Bool
    ) -> Bool {
        let preposition = [
            "it", "to", "at", "from", "for", "by", "with", "against", "into", "via", "through", "after", "about",
            "between",
            "over", "under", "before", "behind", "around", "near", "past",
        ].contains(previous)
        let object = [
            "met", "meet", "meeting", "contacted", "contact", "visited", "invited",
            "joined", "helped", "asked", "ask", "visit", "watched", "friend", "classmate", "called", "saw", "told",
            "left", "hired", "emailed",
        ].contains(previous)
        let noun = ["of", "is", "was"].contains(previous)
        if !preposition && !object && !noun { return true }
        guard let next, index + 1 < words.count else { return false }
        let count = words.count
        let nextIsName = words[index + 1].first?.isUppercase == true && words[index].last != "."
        if next == "about", previous == "is" || previous == "was", index > 1, isolated || margin >= 2 { return true }
        // A prepositional phrase or date can qualify a name ("went to UM in May").
        if [
            "at", "from", "to", "on", "in", "with", "by", "near", "for", "during", "as", "of", "about", "after",
            "before", "since", "until", "when", "where", "while", "because", "and", "or", "next", "last", "every",
            "today", "tomorrow", "yesterday", "this", "was", "is", "has", "had", "are", "came", "will",
        ].contains(next) {
            return false
        }
        let article = englishArticles.contains(next) || ["another", "some", "that", "her", "his"].contains(next)
        if noun { return index > 1 && index + 2 < count && (article || margin >= 3.5) }
        if object { return article || (previous == "ask" && nextIsName && margin >= 1) }
        // A capitalized destination or person's name supplies its own object. Do not treat
        // a second capital letter as evidence when the recognizer started a new sentence.
        if nextIsName && !["it", "at", "by"].contains(previous) && margin >= 1
            && ![
                "i", "we", "he", "she", "they", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
                "sunday",
                "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
                "november", "december",
            ].contains(next)
        {
            return true
        }
        guard index + 2 < count else { return false }
        if previous == "from" { return ["my", "our", "your", "their", "that", "another", "some"].contains(next) }
        if article { return true }
        if previous == "to" {
            // An infinitive needs evidence of a governing verb or an object.
            let infinitive = [
                "need", "needed", "needs", "want", "wants", "wanted", "hoping", "have", "has",
                "had", "going", "able", "agreed", "agree", "try", "tried", "trying", "about", "like", "love", "prefer",
                "plan",
                "plans", "hope", "used", "decided", "remember", "time", "ready", "supposed", "asked", "us", "me", "you",
            ]
            let preceding = index > 1 ? context[index - 2].last : nil
            let following = context[index + 2].first
            let verbObject = englishArticles.contains(following ?? "") && !next.hasSuffix("s") && !next.hasSuffix("ed")
            return infinitive.contains(preceding ?? "") || verbObject
        }
        return ["with", "for", "about"].contains(previous)
            && ["someone", "anyone", "another", "something", "anything", "everyone", "somebody", "people", "one"]
                .contains(next)
    }

    private static func isLiteral(
        _ words: [Substring], context: [[String]], veto: [Bool], at index: Int
    ) -> Bool {
        let nearby = max(0, index - 6)..<min(words.count, index + 7)
        if veto[nearby].contains(true) { return true }
        for word in words[nearby] {
            if word.contains(where: { "«»„“”‟\"‘‹›".contains($0) }) || word == "'" { return true }
        }
        // Keep acknowledgements and contrasts ("uh huh", "uh oh", "X or Y").
        if index > 0, index + 1 < words.count, let before = context[index - 1].last,
            before == context[index + 1].first
        {
            return true
        }
        let neighbors = ["huh", "oh", "hmm", "hm", "or", "oder", "ou"]
        for i in [index - 1, index + 1] where words.indices.contains(i) {
            guard let word = context[i].first else { continue }
            if neighbors.contains(word) || word == context[index].first { return true }
        }
        return false
    }

    private static func removingPauses(_ remove: Set<Int>, from words: [Substring], in text: String) -> String {
        var result = String(text[..<words[0].startIndex])
        var previous = words[0].startIndex
        var capitalize = false
        var atStart = true
        for (index, word) in words.enumerated() {
            if remove.contains(index) {
                if result.last == "," { result.removeLast() }
                if !atStart, word.last == ".", let last = result.last, last.isLetter || last.isNumber {
                    result.append(".")
                }
                capitalize = atStart || result.last.map { ".!?".contains($0) } == true
            } else {
                if !atStart { result += text[previous..<word.startIndex] }
                if capitalize, let first = word.first, first.isLowercase, !word.contains(where: \.isUppercase) {
                    result += first.uppercased() + word.dropFirst()
                } else {
                    result += word
                }
                capitalize = false
                atStart = false
            }
            previous = word.endIndex
        }
        return result + text[previous...]
    }
}

/// A word uses the first lexical token's score. Require evidence on every lexical piece so a
/// dictionary-biased continuation can never complete a removable word.
private struct FillerEvidence {
    var word = ""
    var signal: UltraFillerSignal?
    var onset: Int?
    var blocked = false
    var lexicalEnd: TimeInterval?

    static func align(
        _ tokens: [TokenTiming], with words: [Substring], replacements: [VocabularyRescorer.RescoringResult]
    ) -> [UltraFillerSignal?] {
        let applied = replacements.filter(\.shouldReplace)
        let replaced = applied.compactMap(\.tokenRange)
        var source = [FillerEvidence]()
        var current = FillerEvidence()
        func finish() {
            if !current.word.isEmpty { source.append(current) }
            current = FillerEvidence()
        }
        for (index, token) in tokens.enumerated() {
            let piece = token.token
            for character in piece {
                if character.isWhitespace {
                    finish()
                    continue
                }
                current.word.append(character)
                if token.ultraFillerSignal?.reading == .vocabularyBias { current.blocked = true }
                if character.isLetter || character.isNumber {
                    // A pause inside a putative single word can join pieces of different spoken words.
                    // Keep the text when pieces are separated by more than three encoder frames.
                    if let end = current.lexicalEnd,
                        token.startTime - end > ASRConstants.secondsPerEncoderFrame * 3 + 0.001
                    {
                        current.blocked = true
                    }
                    current.lexicalEnd = token.endTime
                    if let signal = token.ultraFillerSignal, signal.score.isFinite,
                        token.startTime.isFinite, token.endTime.isFinite, token.endTime >= token.startTime,
                        !replaced.contains(where: { $0.contains(index) }),
                        current.signal == nil || current.signal?.language == signal.language
                    {
                        if current.signal == nil {
                            current.signal = signal
                            current.onset = index
                        }
                    } else {
                        current.blocked = true
                    }
                }
            }
        }
        finish()
        // Rescoring can change word counts. Trust only unchanged outer spans. Keep a repeated
        // word when both ends could match it to different emissions.
        var left = 0
        let limit = min(words.count, source.count)
        while left < limit && words[left] == source[left].word { left += 1 }
        var right = 0
        if left != limit || words.count != source.count {
            while right < limit && words[words.count - 1 - right] == source[source.count - 1 - right].word {
                right += 1
            }
        }
        let safeLeft = min(left, limit - right)
        let safeRight = min(right, limit - left)
        return words.indices.map { index in
            let i: Int
            if index < safeLeft {
                i = index
            } else if index >= words.count - safeRight {
                i = source.count - (words.count - index)
            } else {
                return nil
            }
            let item = source[i]
            guard !item.blocked, let signal = item.signal, let onset = item.onset else { return nil }
            // If surrounding words were poorly recognized, a literal-use cue may be missing.
            // Use a bounded neighborhood so an unrelated part of a long recording cannot veto an edit.
            let around = tokens[max(0, onset - 5)..<min(tokens.count, onset + 6)]
            let total = around.reduce(Float.zero) { $0 + $1.confidence }
            guard total.isFinite, total >= Float(around.count) * 0.78 else { return nil }
            return signal
        }
    }
}
