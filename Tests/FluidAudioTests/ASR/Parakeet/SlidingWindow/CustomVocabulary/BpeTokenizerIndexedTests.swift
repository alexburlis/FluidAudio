import Foundation
import XCTest

@testable import FluidAudio

final class BpeTokenizerIndexedTests: XCTestCase {

    /// Exact copy of the pre-optimization linear-search BPE encoder for equivalence checks.
    private struct ReferenceBpeTokenizer {
        let vocab: [String: Int]
        let merges: [(String, String)]
        let addedTokens: [String: Int]

        static func load(from modelFolder: URL) throws -> ReferenceBpeTokenizer {
            let url = modelFolder.appendingPathComponent("tokenizer.json")
            let data = try Data(contentsOf: url)
            let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            let model = try XCTUnwrap(json["model"] as? [String: Any])
            let vocab = try XCTUnwrap(model["vocab"] as? [String: Int])
            let mergesRaw = try XCTUnwrap(model["merges"] as? [String])
            let merges = mergesRaw.compactMap { str -> (String, String)? in
                let parts = str.split(separator: " ", maxSplits: 1)
                guard parts.count == 2 else { return nil }
                return (String(parts[0]), String(parts[1]))
            }
            var added: [String: Int] = [:]
            for item in (json["added_tokens"] as? [[String: Any]]) ?? [] {
                if let content = item["content"] as? String, let id = item["id"] as? Int {
                    added[content] = id
                }
            }
            return ReferenceBpeTokenizer(vocab: vocab, merges: merges, addedTokens: added)
        }

        var unknownTokenId: Int {
            addedTokens["<unk>"] ?? vocab["<unk>"] ?? 0
        }

        func encode(_ text: String, prependWordBoundary: Bool = true) -> [Int] {
            let normalized = text.lowercased().precomposedStringWithCompatibilityMapping
            let leading = prependWordBoundary ? ASRConstants.sentencePieceWordBoundary : ""
            let preprocessed =
                leading + normalized.replacingOccurrences(of: " ", with: ASRConstants.sentencePieceWordBoundary)
            var word = preprocessed.map { String($0) }

            while word.count >= 2 {
                var bestMergeIndex: Int?
                var bestMergePair: (String, String)?
                for i in 0..<(word.count - 1) {
                    let pair = (word[i], word[i + 1])
                    guard let mergeIndex = merges.firstIndex(where: { $0.0 == pair.0 && $0.1 == pair.1 }) else {
                        continue
                    }
                    if bestMergeIndex.map({ mergeIndex < $0 }) ?? true {
                        bestMergeIndex = mergeIndex
                        bestMergePair = pair
                    }
                }
                guard let (first, second) = bestMergePair else { break }
                var newWord: [String] = []
                var i = 0
                while i < word.count {
                    if i < word.count - 1 && word[i] == first && word[i + 1] == second {
                        newWord.append(first + second)
                        i += 2
                    } else {
                        newWord.append(word[i])
                        i += 1
                    }
                }
                word = newWord
            }

            return word.compactMap { token -> Int? in
                if let id = addedTokens[token] { return id }
                if let id = vocab[token] { return id }
                return unknownTokenId
            }
        }
    }

    private func writeSyntheticTokenizer(
        vocab: [String: Int],
        merges: [String],
        addedTokens: [[String: Any]]
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("bpe-indexed-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let payload: [String: Any] = [
            "model": [
                "type": "BPE",
                "vocab": vocab,
                "merges": merges,
            ],
            "added_tokens": addedTokens,
        ]
        let data = try JSONSerialization.data(withJSONObject: payload)
        try data.write(to: dir.appendingPathComponent("tokenizer.json"))
        return dir
    }

    private func installedTokenizerDirectory() -> URL? {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let candidates = [
            home.appendingPathComponent(
                "Library/Containers/me.offlocalhost.Paraspeech/Data/Library/Application Support/FluidAudio/Models/parakeet-ctc-110m-coreml",
                isDirectory: true
            ),
            FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?
                .appendingPathComponent("FluidAudio/Models/parakeet-ctc-110m-coreml", isDirectory: true),
        ].compactMap { $0 }
        return candidates.first {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("tokenizer.json").path)
        }
    }

    func testSyntheticEdgeCasesMatchReference() throws {
        // Covers duplicate merge rules, added token overrides, missing/present <unk>,
        // NFKC ligatures, combining diacritics, CRLF, emoji, Cyrillic, and empty/whitespace input.
        let dir = try writeSyntheticTokenizer(
            vocab: [
                "<unk>": 1,
                "▁": 2,
                "a": 3,
                "b": 4,
                "c": 5,
                "f": 6,
                "i": 7,
                "r": 8,
                "e": 9,
                "é": 10,
                "2": 11,
                "ab": 12,
                "fi": 13,
                "▁f": 14,
                "▁fi": 15,
                "re": 16,
                "bc": 17,
                "abc": 18,
                "r\u{0301}e": 19,
            ],
            merges: [
                "a b",
                "f i",
                "▁ f",
                "ab c",
                "a b",  // Duplicate with lower priority: must keep rank 0.
                "b c",
                "▁ fi",
                "r e",
                "x y",  // Symbols absent from vocab (should intern to unkId).
            ],
            addedTokens: [
                ["content": "<unk>", "id": 99],
                ["content": "ab", "id": 77],  // Overrides vocab["ab"] = 12.
            ]
        )
        defer { try? FileManager.default.removeItem(at: dir) }

        let indexed = try BpeTokenizer.load(from: dir)
        let reference = try ReferenceBpeTokenizer.load(from: dir)
        XCTAssertEqual(indexed.unknownTokenId, 99)
        XCTAssertEqual(indexed.unknownTokenId, reference.unknownTokenId)

        let cases = [
            "",
            " ",
            "   ",
            "abc",
            "ABC",
            "ab ab c",
            "ﬁ",
            "ﬀ",
            "ＡＢＣ",
            "²",
            "fi",
            "rélease",
            "re\u{0301}lease",
            "a\r\nb",
            "a\nb",
            "😀",
            "привет",
            "a😀b",
            "f i",
            "z",
            "x y",
            "aaabbbccc",
        ]
        for text in cases {
            for boundary in [true, false] {
                XCTAssertEqual(
                    indexed.encode(text, prependWordBoundary: boundary),
                    reference.encode(text, prependWordBoundary: boundary),
                    "Mismatch for \(String(reflecting: text)) boundary=\(boundary)"
                )
            }
        }
    }

    func testSyntheticMissingUnkDefaultsToZero() throws {
        let dir = try writeSyntheticTokenizer(
            vocab: ["a": 5, "b": 6, "ab": 7],
            merges: ["a b", "u v"],
            addedTokens: []
        )
        defer { try? FileManager.default.removeItem(at: dir) }

        let indexed = try BpeTokenizer.load(from: dir)
        let reference = try ReferenceBpeTokenizer.load(from: dir)
        XCTAssertEqual(indexed.unknownTokenId, 0)
        for text in ["", "a", "ab", "uv", "a z b", "xyz"] {
            for boundary in [true, false] {
                XCTAssertEqual(
                    indexed.encode(text, prependWordBoundary: boundary),
                    reference.encode(text, prependWordBoundary: boundary),
                    "Mismatch for \(String(reflecting: text)) boundary=\(boundary)"
                )
            }
        }
    }

    func testInstalledTokenizerMatchesReferenceAcrossOverTwoThousandCases() throws {
        guard let dir = installedTokenizerDirectory() else {
            throw XCTSkip("parakeet-ctc-110m-coreml tokenizer.json not installed")
        }
        let indexed = try BpeTokenizer.load(from: dir)
        let reference = try ReferenceBpeTokenizer.load(from: dir)
        XCTAssertEqual(indexed.unknownTokenId, reference.unknownTokenId)

        let baseWords = [
            "", " ", "   ", "a", "I", "the", "validation", "Validation", "VALIDATION",
            "release", "Release", "readiness", "Readiness", "ready-ness", "ready's", "ready’s",
            "validation.", "validation,", "validation!", "validation?", "(validation)", "\"release\"",
            "hello world", "release readiness", "validate request", "superbass", "supabase",
            "livmarli", "nvidia", "kubernetes", "postgresql", "typescript", "javascript",
            "rélease", "re\u{0301}lease", "ﬁnal", "ﬀ", "ＡＢＣ", "²", "a\r\nb", "foo\nbar",
            "😀", "привет", "café", "naïve", "coöperate", "12345", "v2.0.1", "user@example.com",
            "O'Brien", "don't", "we'll", "it's", "can't", "hyphen-ated-word", "multiple   spaces",
            "Zorblax999", "Parakeet", "Paraspeech", "FluidAudio", "CoreML", "NeuralEngine",
        ]

        // Derive > 1,100 unique inputs (> 2,200 checks across both boundary modes) from
        // the installed vocabulary pieces plus combinations with punctuation and casing.
        let data = try Data(contentsOf: dir.appendingPathComponent("tokenizer.json"))
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let model = try XCTUnwrap(json["model"] as? [String: Any])
        let vocab = try XCTUnwrap(model["vocab"] as? [String: Int])
        let sortedTokens = vocab.keys.sorted()

        var inputs = baseWords
        inputs.append(contentsOf: sortedTokens)
        for i in stride(from: 0, to: min(sortedTokens.count - 1, 240), by: 2) {
            inputs.append(sortedTokens[i] + sortedTokens[i + 1])
            inputs.append(sortedTokens[i].uppercased() + " " + sortedTokens[i + 1])
            inputs.append(sortedTokens[i] + "'s,")
        }

        var checked = 0
        for text in inputs {
            for boundary in [true, false] {
                let actual = indexed.encode(text, prependWordBoundary: boundary)
                let expected = reference.encode(text, prependWordBoundary: boundary)
                XCTAssertEqual(
                    actual, expected,
                    "Mismatch at case \(checked) for \(String(reflecting: text)) boundary=\(boundary)"
                )
                checked += 1
            }
        }
        XCTAssertGreaterThan(checked, 2000)
    }
}
