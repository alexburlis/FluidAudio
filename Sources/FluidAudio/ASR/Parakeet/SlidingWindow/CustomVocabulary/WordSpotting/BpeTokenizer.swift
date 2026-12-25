import Foundation

/// BPE tokenizer for CTC vocabulary boosting.
/// Only implements encoding - no decoding, chat templates, or other features.
/// Supports the specific tokenizer.json format used by Parakeet models.
///
/// Text normalization: Applies lowercasing + NFKC normalization before BPE encoding,
/// matching the standard NeMo CTC tokenization pipeline.
public final class BpeTokenizer: Sendable {
    private struct MergeRule: Sendable {
        let rank: Int32
        let merged: Int32
    }

    private let symbolToOutputId: [Int]
    private let stringToSymbol: [String: Int32]
    private let asciiToSymbol: [Int32]
    private let wordBoundarySymbolId: Int32
    private let mergeRules: [UInt64: MergeRule]
    private let cachedUnknownTokenId: Int

    public enum Error: Swift.Error, LocalizedError {
        case fileNotFound(URL)
        case invalidJSON(String)
        case missingField(String)
        case unsupportedTokenizerType(String)

        public var errorDescription: String? {
            switch self {
            case .fileNotFound(let url):
                return "tokenizer.json not found at \(url.path)"
            case .invalidJSON(let message):
                return "Invalid JSON: \(message)"
            case .missingField(let field):
                return "Missing required field: \(field)"
            case .unsupportedTokenizerType(let type):
                return "Unsupported tokenizer type: \(type). Only 'BPE' is supported."
            }
        }
    }

    /// Load tokenizer from a folder containing tokenizer.json
    public static func load(from modelFolder: URL) throws -> BpeTokenizer {
        let tokenizerPath = modelFolder.appendingPathComponent("tokenizer.json")

        guard FileManager.default.fileExists(atPath: tokenizerPath.path) else {
            throw Error.fileNotFound(tokenizerPath)
        }

        let data = try Data(contentsOf: tokenizerPath)

        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Error.invalidJSON("Root is not a dictionary")
        }

        // Parse model section
        guard let model = json["model"] as? [String: Any] else {
            throw Error.missingField("model")
        }

        guard let modelType = model["type"] as? String else {
            throw Error.missingField("model.type")
        }

        guard modelType == "BPE" else {
            throw Error.unsupportedTokenizerType(modelType)
        }

        // Parse vocabulary: {"token": id, ...}
        guard let vocabDict = model["vocab"] as? [String: Int] else {
            throw Error.missingField("model.vocab")
        }

        // Parse merges: ["a b", "c d", ...]
        guard let mergesArray = model["merges"] as? [String] else {
            throw Error.missingField("model.merges")
        }

        let merges = mergesArray.compactMap { mergeStr -> (String, String)? in
            let parts = mergeStr.split(separator: " ", maxSplits: 1)
            guard parts.count == 2 else { return nil }
            return (String(parts[0]), String(parts[1]))
        }

        // Parse added_tokens (special tokens like <unk>, <pad>)
        var addedTokensDict: [String: Int] = [:]
        let addedTokensList = (json["added_tokens"] as? [[String: Any]]) ?? []
        for token in addedTokensList {
            guard let content = token["content"] as? String,
                let id = token["id"] as? Int
            else { continue }
            addedTokensDict[content] = id
        }

        return BpeTokenizer(
            vocab: vocabDict,
            merges: merges,
            addedTokens: addedTokensDict
        )
    }

    private init(vocab: [String: Int], merges: [(String, String)], addedTokens: [String: Int]) {
        let unkId = addedTokens["<unk>"] ?? vocab["<unk>"] ?? 0
        self.cachedUnknownTokenId = unkId

        var symbolByString: [String: Int32] = [:]
        var outputIds: [Int] = []
        symbolByString.reserveCapacity(vocab.count + addedTokens.count + merges.count)
        outputIds.reserveCapacity(vocab.count + addedTokens.count + merges.count)

        @inline(__always)
        func intern(_ token: String) -> Int32 {
            if let existing = symbolByString[token] {
                return existing
            }
            let id = Int32(outputIds.count)
            symbolByString[token] = id
            outputIds.append(addedTokens[token] ?? vocab[token] ?? unkId)
            return id
        }

        for token in addedTokens.keys {
            _ = intern(token)
        }
        for token in vocab.keys {
            _ = intern(token)
        }

        var rules: [UInt64: MergeRule] = [:]
        rules.reserveCapacity(merges.count)
        for (rank, pair) in merges.enumerated() {
            let leftId = intern(pair.0)
            let rightId = intern(pair.1)
            let mergedId = intern(pair.0 + pair.1)
            let key = Self.pairKey(leftId, rightId)
            // Preserve firstIndex(where:) priority when a pair appears more than once.
            if rules[key] == nil {
                rules[key] = MergeRule(rank: Int32(rank), merged: mergedId)
            }
        }

        let boundaryId = symbolByString[ASRConstants.sentencePieceWordBoundary] ?? -1
        var asciiTable = [Int32](repeating: -1, count: 128)
        for byte in 0..<128 {
            if byte == 32 {
                asciiTable[byte] = boundaryId
            } else if byte >= 65 && byte <= 90 {
                let lower = String(UnicodeScalar(byte + 32)!)
                asciiTable[byte] = symbolByString[lower] ?? -1
            } else {
                let str = String(UnicodeScalar(byte)!)
                asciiTable[byte] = symbolByString[str] ?? -1
            }
        }

        self.symbolToOutputId = outputIds
        self.stringToSymbol = symbolByString
        self.asciiToSymbol = asciiTable
        self.wordBoundarySymbolId = boundaryId
        self.mergeRules = rules
    }

    @inline(__always)
    private static func pairKey(_ left: Int32, _ right: Int32) -> UInt64 {
        (UInt64(UInt32(bitPattern: left)) << 32) | UInt64(UInt32(bitPattern: right))
    }

    /// Encode text to token IDs using BPE.
    ///
    /// - Parameters:
    ///   - text: Input text.
    ///   - addSpecialTokens: Currently unused; kept for API compatibility.
    ///   - prependWordBoundary: If `true` (default), prepend a SentencePiece
    ///     `▁` word-boundary marker before encoding, matching standard NeMo
    ///     CTC tokenization. Set to `false` to produce a "mid-utterance"
    ///     tokenization that omits the leading boundary, which is useful
    ///     for keyword-spotting against audio where the keyword does not
    ///     start at a word boundary (e.g. compound matches like
    ///     `Liv` + `marli` → `Livmarli`).
    public func encode(
        _ text: String,
        addSpecialTokens: Bool = false,
        prependWordBoundary: Bool = true
    ) -> [Int] {
        var ids: [Int32] = []

        // All 128 ASCII chars are NFKC-fixed; exclude CR (13) so CRLF grapheme
        // clustering matches String Character iteration on the slow path.
        let isFastASCII = text.utf8.allSatisfy { $0 < 128 && $0 != 13 }
        if isFastASCII {
            ids.reserveCapacity(text.utf8.count + (prependWordBoundary ? 1 : 0))
            if prependWordBoundary {
                ids.append(wordBoundarySymbolId)
            }
            for byte in text.utf8 {
                ids.append(asciiToSymbol[Int(byte)])
            }
        } else {
            // Normalize: lowercase + NFKC normalization (matches NeMo CTC models)
            let normalized = text.lowercased().precomposedStringWithCompatibilityMapping

            // Pre-tokenize: replace spaces with ▁ (sentencepiece style)
            let leading = prependWordBoundary ? ASRConstants.sentencePieceWordBoundary : ""
            let preprocessed =
                leading + normalized.replacingOccurrences(of: " ", with: ASRConstants.sentencePieceWordBoundary)

            ids.reserveCapacity(preprocessed.count)
            for ch in preprocessed {
                ids.append(stringToSymbol[String(ch)] ?? -1)
            }
        }

        // Apply BPE merges iteratively in-place using precompiled rank lookup.
        var count = ids.count
        while count >= 2 {
            var bestRank = Int32.max
            var bestFirst: Int32 = -1
            var bestSecond: Int32 = -1
            var bestMerged: Int32 = -1

            for i in 0..<(count - 1) {
                let first = ids[i]
                let second = ids[i + 1]
                if first < 0 || second < 0 { continue }
                guard let rule = mergeRules[Self.pairKey(first, second)] else { continue }
                if rule.rank < bestRank {
                    bestRank = rule.rank
                    bestFirst = first
                    bestSecond = second
                    bestMerged = rule.merged
                }
            }

            guard bestRank != Int32.max else { break }

            var write = 0
            var read = 0
            while read < count {
                if read + 1 < count && ids[read] == bestFirst && ids[read + 1] == bestSecond {
                    ids[write] = bestMerged
                    write += 1
                    read += 2
                } else {
                    ids[write] = ids[read]
                    write += 1
                    read += 1
                }
            }
            count = write
        }

        var result: [Int] = []
        result.reserveCapacity(count)
        for i in 0..<count {
            let sym = ids[i]
            result.append(sym >= 0 ? symbolToOutputId[Int(sym)] : cachedUnknownTokenId)
        }
        return result
    }

    /// The ID `encode` emits for a piece outside the vocabulary: `<unk>`, or 0 when the vocabulary lacks one.
    var unknownTokenId: Int {
        cachedUnknownTokenId
    }
}
