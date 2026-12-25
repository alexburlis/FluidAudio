import Foundation

/// Shared by decoder workers and cache keys for the same immutable model load and recording.
final class UltraFillerScope: Equatable, Sendable {
    let request: UltraFillerRequest
    let modelID: UUID
    let detectorID: String
    let terms: [String]

    init(
        request: UltraFillerRequest, modelID: UUID, detectorID: String = UltraFillerRequest.detectorID,
        vocabulary: [CustomVocabularyTerm] = []
    ) {
        self.request = request
        self.modelID = modelID
        self.detectorID = detectorID
        self.terms = vocabulary.flatMap { [$0.text] + ($0.aliases ?? []) }
    }

    static func == (lhs: UltraFillerScope, rhs: UltraFillerScope) -> Bool {
        lhs === rhs
            || (lhs.request == rhs.request && lhs.modelID == rhs.modelID
                && lhs.detectorID == rhs.detectorID && lhs.terms == rhs.terms)
    }
}

/// Bind the accepted decoder label before sorting, seam repair or caching.
struct UltraFillerEmission: Equatable, Sendable {
    let scope: UltraFillerScope
    let tokenID: Int
    let confidence: Float
}

extension UltraFillerSignal {
    func bound(to scope: UltraFillerScope, tokenID: Int, confidence: Float) -> Self {
        var result = self
        result.emission = UltraFillerEmission(scope: scope, tokenID: tokenID, confidence: confidence)
        return result
    }

    func failure(
        in scope: UltraFillerScope, tokenID: Int, confidence: Float
    ) -> UltraFillerDecision.Reason? {
        guard confidence.isFinite else { return .nonfinite }
        guard language == .english, scope.request.language == language,
            scope.detectorID == UltraFillerRequest.detectorID,
            (0..<AsrModelVersion.ultra.blankId).contains(tokenID), (0...1).contains(confidence)
        else { return .incompatible }
        guard let emission else { return .partial }
        guard emission.scope == scope, emission.tokenID == tokenID, emission.confidence == confidence else {
            return .stale
        }
        switch reading {
        case .score(let value): return value.isFinite ? nil : .nonfinite
        case .vocabularyBias: return nil
        case .incompatible: return .incompatible
        }
    }
}

/// Each winning region owns an immutable snapshot taken after filtering and time adjustment.
/// The snapshot predates the position references, so there is no reference cycle.
final class UltraFillerSegment: Sendable {
    struct Position: Sendable {
        let segment: UltraFillerSegment
        let index: Int
        var offset: TimeInterval = 0
    }

    let scope: UltraFillerScope
    private let expected: [TokenTiming]
    private let expectedCount: Int

    private init(scope: UltraFillerScope, expected: [TokenTiming], expectedCount: Int) {
        self.scope = scope
        self.expected = expected
        self.expectedCount = expectedCount
    }

    static func bind(_ tokens: inout [TokenTiming], expectedCount: Int, scope: UltraFillerScope) {
        let segment = UltraFillerSegment(scope: scope, expected: tokens, expectedCount: expectedCount)
        for index in tokens.indices {
            tokens[index].ultraFillerPosition = Position(segment: segment, index: index)
        }
    }

    /// Accept complete contiguous regions only. A silent-gap join can shift a whole region uniformly.
    static func failure(
        in tokens: [TokenTiming], scope: UltraFillerScope, rawText: String
    ) -> UltraFillerDecision.Reason? {
        var start = 0
        var seen = Set<ObjectIdentifier>()
        var regions: [String] = []
        while start < tokens.count {
            guard let position = tokens[start].ultraFillerPosition else { return .partial }
            let segment = position.segment
            let count = segment.expectedCount
            guard count > 0, count == segment.expected.count, count <= tokens.count - start else { return .partial }
            guard scope == segment.scope, seen.insert(ObjectIdentifier(segment)).inserted else { return .stale }
            guard position.offset.isFinite else { return .nonfinite }
            if start > 0 {
                guard position.offset > 0, tokens[start].startTime > tokens[start - 1].endTime,
                    tokens[start].token.first?.isWhitespace == true
                else { return .stale }
            }
            regions.append(segment.expected.map(\.token).joined().trimmingCharacters(in: .whitespaces))
            for index in segment.expected.indices {
                let actual = tokens[start + index]
                let original = segment.expected[index]
                guard let signal = actual.ultraFillerSignal, let stamp = actual.ultraFillerPosition else {
                    return .partial
                }
                guard actual.startTime.isFinite, actual.endTime.isFinite, stamp.offset.isFinite else {
                    return .nonfinite
                }
                if let failure = signal.failure(in: scope, tokenID: actual.tokenId, confidence: actual.confidence) {
                    return failure
                }
                guard stamp.segment === segment, stamp.index == index, stamp.offset == position.offset,
                    index == 0 || tokens[start + index - 1].startTime <= actual.startTime,
                    actual.startTime >= 0, actual.endTime >= actual.startTime,
                    actual.startTime == original.startTime + position.offset,
                    actual.endTime == original.endTime + position.offset,
                    actual.tokenId == original.tokenId, actual.token.utf8.elementsEqual(original.token.utf8),
                    actual.confidence == original.confidence, signal == original.ultraFillerSignal
                else { return .stale }
            }
            start += count
        }
        guard regions.joined(separator: " ").utf8.elementsEqual(rawText.utf8) else { return .stale }
        return nil
    }
}
