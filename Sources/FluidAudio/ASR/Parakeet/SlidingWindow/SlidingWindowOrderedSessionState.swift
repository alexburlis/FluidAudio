import Foundation

/// Explicit dual-mode and ordered-streaming lifecycle state machine for
/// `SlidingWindowAsrManager`. Isolating this state in its own Paraspeech-owned
/// file keeps ordered-session transitions compiler-checked and testable without
/// CoreML models.
enum SlidingWindowStreamMode: Sendable {
    case idle
    case legacyPCM(recognizerTask: Task<Void, Never>)
    case ordered(OrderedSessionState)

    var isOrdered: Bool {
        if case .ordered = self { return true }
        return false
    }

    var isOrderedCancelled: Bool {
        if case .ordered(let session) = self, case .cancelled = session.phase {
            return true
        }
        return false
    }

    var canStartLegacyOrLoadModels: Bool {
        switch self {
        case .idle, .legacyPCM:
            return true
        case .ordered:
            return false
        }
    }

    var canReset: Bool {
        switch self {
        case .idle, .legacyPCM:
            return true
        case .ordered(let session):
            if case .starting = session.phase { return true }
            return false
        }
    }

    var orderedProgress: SlidingWindowAudioProgress {
        if case .ordered(let session) = self {
            return session.accounting.progress
        }
        return SlidingWindowAudioProgress(
            acceptedSamples: 0, processedSamples: 0, inFlightSamples: 0, highWaterSamples: 0)
    }

    mutating func beginOrderedStart() throws {
        guard case .idle = self else {
            throw SlidingWindowAsrError.invalidStreamState
        }
        self = .ordered(OrderedSessionState())
    }

    mutating func completeOrderedStart() throws {
        guard case .ordered(var session) = self, case .starting = session.phase else {
            throw CancellationError()
        }
        session.phase = .running(inFlight: nil)
        self = .ordered(session)
    }

    func validateCanAppend() throws {
        guard case .ordered(let session) = self else {
            throw SlidingWindowAsrError.invalidStreamState
        }
        switch session.phase {
        case .cancelled:
            throw CancellationError()
        case .running(let inFlight):
            guard inFlight == nil else {
                throw SlidingWindowAsrError.bufferOverflow
            }
        case .starting, .finishing, .finished, .failed:
            throw SlidingWindowAsrError.invalidStreamState
        }
    }

    mutating func recordAppendAccepted(sampleCount: Int) {
        guard case .ordered(var session) = self else { return }
        session.accounting.recordAccepted(sampleCount)
        self = .ordered(session)
    }

    mutating func attachAppendTask(_ task: Task<Void, Never>) {
        guard case .ordered(var session) = self else { return }
        switch session.phase {
        case .running(nil):
            session.phase = .running(inFlight: task)
            self = .ordered(session)
        case .finishing(let finishTask, nil):
            session.phase = .finishing(task: finishTask, inFlightInput: task)
            self = .ordered(session)
        default:
            return
        }
    }

    /// Complete an in-flight append task. Returns `true` when the session newly
    /// transitioned from `.running` to `.failed` so callers close updates once.
    mutating func completeAppend(sampleCount: Int, cancelled: Bool, windowFailed: Bool) -> Bool {
        guard case .ordered(var session) = self else { return false }
        session.accounting.inFlightSamples = 0
        if cancelled {
            if case .running = session.phase {
                session.phase = .running(inFlight: nil)
            } else if case .finishing(let finishTask, _) = session.phase {
                session.phase = .finishing(task: finishTask, inFlightInput: nil)
            }
            self = .ordered(session)
            return false
        }
        switch session.phase {
        case .running:
            if windowFailed {
                session.phase = .failed(finishTask: nil)
                self = .ordered(session)
                return true
            }
            session.phase = .running(inFlight: nil)
            session.accounting.processedSamples += sampleCount
            self = .ordered(session)
            return false
        case .finishing(let finishTask, _):
            // Preserve terminal/finishing phase across actor reentrancy instead of
            // clobbering `.finishing` back to `.failed`.
            if !windowFailed {
                session.accounting.processedSamples += sampleCount
            }
            session.phase = .finishing(task: finishTask, inFlightInput: nil)
            self = .ordered(session)
            return false
        case .finished, .failed, .cancelled, .starting:
            self = .ordered(session)
            return false
        }
    }

    enum FinishPlan: Sendable {
        case awaitExisting(Task<String, Error>)
        case startNew(inFlightInput: Task<Void, Never>?)
    }

    mutating func prepareFinishOrdered() throws -> FinishPlan {
        guard case .ordered(var session) = self else {
            throw SlidingWindowAsrError.invalidStreamState
        }
        switch session.phase {
        case .cancelled:
            throw CancellationError()
        case .finishing(let task?, _):
            return .awaitExisting(task)
        case .finished(let task):
            return .awaitExisting(task)
        case .failed(let finishTask?):
            return .awaitExisting(finishTask)
        case .running(let inFlight):
            session.phase = .finishing(task: nil, inFlightInput: inFlight)
            self = .ordered(session)
            return .startNew(inFlightInput: inFlight)
        case .failed(finishTask: nil):
            session.phase = .finishing(task: nil, inFlightInput: nil)
            self = .ordered(session)
            return .startNew(inFlightInput: nil)
        case .starting, .finishing(task: nil, _):
            throw SlidingWindowAsrError.invalidStreamState
        }
    }

    mutating func attachFinishTask(_ task: Task<String, Error>) {
        guard case .ordered(var session) = self,
            case .finishing(task: nil, let inFlightInput) = session.phase
        else {
            return
        }
        session.phase = .finishing(task: task, inFlightInput: inFlightInput)
        self = .ordered(session)
    }

    /// Mark ordered finish completed. Returns `true` if transitioned from `.finishing`.
    mutating func completeFinishOrdered() -> Bool {
        guard case .ordered(var session) = self,
            case .finishing(let task?, _) = session.phase
        else {
            return false
        }
        session.phase = .finished(task: task)
        self = .ordered(session)
        return true
    }

    /// Mark ordered finish failed (non-cancellation). Returns `true` if transitioned from `.finishing`.
    mutating func failFinishOrdered(with task: Task<String, Error>) -> Bool {
        guard case .ordered(var session) = self, case .finishing = session.phase else {
            return false
        }
        session.phase = .failed(finishTask: task)
        self = .ordered(session)
        return true
    }

    mutating func failRunningOnLegacyStreamAudio() {
        guard case .ordered(var session) = self, case .running = session.phase else {
            return
        }
        session.phase = .failed(finishTask: nil)
        self = .ordered(session)
    }

    struct CancellationHandles: Sendable {
        let legacyTask: Task<Void, Never>?
        let orderedInputTask: Task<Void, Never>?
        let orderedFinishTask: Task<String, Error>?
    }

    mutating func cancelAndDetach() -> CancellationHandles {
        switch self {
        case .idle:
            return CancellationHandles(legacyTask: nil, orderedInputTask: nil, orderedFinishTask: nil)
        case .legacyPCM(let recognizerTask):
            self = .idle
            return CancellationHandles(
                legacyTask: recognizerTask, orderedInputTask: nil, orderedFinishTask: nil)
        case .ordered(var session):
            let inputTask: Task<Void, Never>?
            let finishTask: Task<String, Error>?
            switch session.phase {
            case .running(let inFlight):
                inputTask = inFlight
                finishTask = nil
            case .finishing(let task, let inFlightInput):
                inputTask = inFlightInput
                finishTask = task
            case .finished(let task):
                inputTask = nil
                finishTask = task
            case .failed(let task):
                inputTask = nil
                finishTask = task
            case .starting, .cancelled:
                inputTask = nil
                finishTask = nil
            }
            session.phase = .cancelled
            session.accounting.inFlightSamples = 0
            self = .ordered(session)
            return CancellationHandles(
                legacyTask: nil, orderedInputTask: inputTask, orderedFinishTask: finishTask)
        }
    }

    mutating func finishLegacyAndResetToIdle() -> Task<Void, Never>? {
        guard case .legacyPCM(let task) = self else { return nil }
        self = .idle
        return task
    }
}

struct OrderedSessionState: Sendable {
    enum Phase: Sendable {
        case starting
        case running(inFlight: Task<Void, Never>?)
        case finishing(task: Task<String, Error>?, inFlightInput: Task<Void, Never>?)
        case finished(task: Task<String, Error>)
        case failed(finishTask: Task<String, Error>?)
        case cancelled
    }

    struct Accounting: Sendable {
        var acceptedSamples = 0
        var processedSamples = 0
        var inFlightSamples = 0
        var highWaterSamples = 0

        var progress: SlidingWindowAudioProgress {
            SlidingWindowAudioProgress(
                acceptedSamples: acceptedSamples,
                processedSamples: processedSamples,
                inFlightSamples: inFlightSamples,
                highWaterSamples: highWaterSamples
            )
        }

        mutating func recordAccepted(_ sampleCount: Int) {
            acceptedSamples += sampleCount
            inFlightSamples = sampleCount
            highWaterSamples = max(highWaterSamples, sampleCount)
        }
    }

    var phase: Phase = .starting
    var accounting = Accounting()
}
