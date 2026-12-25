import Foundation

/// Immutable opt-in for one final English Ultra transcription. Omit the request to disable it.
public struct UltraFillerRequest: Equatable, Sendable {
    /// Observation runs the detector but always returns the unedited transcript.
    public enum Mode: Equatable, Sendable {
        case observe
        case clean
    }

    /// The guard revision and the SHA-256 of the frozen dev8 source manifest.
    public static let detectorID =
        "ultra-en-dev8-guard2-863e1f1d8ddc4c08829092af58dba244cbac439e376b62ff484ce3359fe650e0"
    public let id: UUID
    public let language: Language
    public let mode: Mode

    /// Use a fresh ID at recording start. Keep the same request for its windows and final result.
    public init(id: UUID, language: Language, mode: Mode) {
        self.id = id
        self.language = language
        self.mode = mode
    }

    func ineligibility(language: Language?, model: AsrModelVersion?) -> UltraFillerDecision.Reason? {
        guard self.language == .english, language == self.language else { return .unsupportedLanguage }
        guard model == .ultra else { return .unsupportedModel }
        return nil
    }

    /// Keep pre-cleanup text when the caller can no longer prove the recording or model binding.
    public func degraded(_ reason: UltraFillerDecision.Reason, text: String) -> UltraFillerDecision {
        UltraFillerDecision(request: self, outcome: .degraded(reason), text: text)
    }

    #if DEBUG
    /// Construct a presentation fixture without loading a model or manufacturing decoder evidence.
    public func decisionForTesting(_ outcome: UltraFillerDecision.Outcome, text: String) -> UltraFillerDecision {
        UltraFillerDecision(request: self, outcome: outcome, text: text)
    }
    #endif
}

/// An ephemeral projection of the final result. Store the original result for raw history.
public struct UltraFillerDecision: Equatable, Sendable {
    /// Why the selected detector could not be used.
    public enum Reason: Equatable, Sendable {
        case missing
        case partial
        case nonfinite
        case stale
        case incompatible
        case deserialized
        case unsupportedLanguage
        case unsupportedModel
    }

    /// Edits are ordered UTF-8 byte ranges of the removed words in the pre-cleanup text.
    /// Adjacent spacing, punctuation and capitalization repairs are excluded from those ranges.
    public enum Outcome: Equatable, Sendable {
        case kept
        case edited([Range<Int>])
        case observed
        case degraded(Reason)
        case ineligible(Reason)
    }

    public let requestID: UUID
    public let requestedDetectorID: String
    public let mode: UltraFillerRequest.Mode
    public let text: String
    public let outcome: Outcome

    /// Only complete, validated projections count as executions.
    public var executedDetectorID: String? {
        switch outcome {
        case .kept, .edited, .observed: requestedDetectorID
        case .degraded, .ineligible: nil
        }
    }

    /// A degraded request must keep pre-cleanup text and bypass any legacy filler filter.
    public var isDegraded: Bool {
        if case .degraded = outcome { return true }
        return false
    }

    init(request: UltraFillerRequest, outcome: Outcome, text: String) {
        self.requestID = request.id
        self.requestedDetectorID = UltraFillerRequest.detectorID
        self.mode = request.mode
        self.outcome = outcome
        self.text = text
    }
}

/// No Codable conformance. The default on decoding legacy and current results is always .deserialized.
enum UltraFillerState: Sendable {
    case deserialized
    case live(rawText: String)
    case empty(UltraFillerScope)
    case refused(UltraFillerRequest, UltraFillerDecision.Outcome)
}
