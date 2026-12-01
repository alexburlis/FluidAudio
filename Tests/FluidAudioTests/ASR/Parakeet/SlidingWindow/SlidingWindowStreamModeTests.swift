import XCTest

@testable import FluidAudio

final class SlidingWindowStreamModeTests: XCTestCase {

    func testOrderedLifecycleHappyPathAndAccounting() throws {
        var mode = SlidingWindowStreamMode.idle
        XCTAssertTrue(mode.canReset)
        XCTAssertTrue(mode.canStartLegacyOrLoadModels)

        try mode.beginOrderedStart()
        XCTAssertTrue(mode.isOrdered)
        XCTAssertTrue(mode.canReset)
        XCTAssertFalse(mode.canStartLegacyOrLoadModels)

        try mode.completeOrderedStart()
        XCTAssertFalse(mode.canReset)

        try mode.validateCanAppend()
        mode.recordAppendAccepted(sampleCount: 3_200)
        XCTAssertEqual(mode.orderedProgress.acceptedSamples, 3_200)
        XCTAssertEqual(mode.orderedProgress.inFlightSamples, 3_200)
        XCTAssertEqual(mode.orderedProgress.highWaterSamples, 3_200)

        let appendTask = Task<Void, Never> {}
        mode.attachAppendTask(appendTask)

        // Concurrent append must throw bufferOverflow while task is attached.
        XCTAssertThrowsError(try mode.validateCanAppend()) { error in
            guard case SlidingWindowAsrError.bufferOverflow = error else {
                return XCTFail("Expected bufferOverflow, got \(error)")
            }
        }

        XCTAssertFalse(mode.completeAppend(sampleCount: 3_200, cancelled: false, windowFailed: false))
        XCTAssertEqual(mode.orderedProgress.processedSamples, 3_200)
        XCTAssertEqual(mode.orderedProgress.inFlightSamples, 0)

        let finishPlan = try mode.prepareFinishOrdered()
        guard case .startNew(let inFlight) = finishPlan else {
            return XCTFail("Expected startNew plan")
        }
        XCTAssertNil(inFlight)

        let finishTask = Task<String, Error> { "hello" }
        mode.attachFinishTask(finishTask)
        XCTAssertTrue(mode.completeFinishOrdered())

        // Repeated finish returns the same task without restarting.
        let secondPlan = try mode.prepareFinishOrdered()
        guard case .awaitExisting = secondPlan else {
            return XCTFail("Expected awaitExisting on repeated finish")
        }

        // Appending after finished is rejected.
        XCTAssertThrowsError(try mode.validateCanAppend()) { error in
            guard case SlidingWindowAsrError.invalidStreamState = error else {
                return XCTFail("Expected invalidStreamState, got \(error)")
            }
        }
    }

    func testCancelledAppendDoesNotIncrementProcessedSamples() throws {
        var mode = SlidingWindowStreamMode.idle
        try mode.beginOrderedStart()
        try mode.completeOrderedStart()
        try mode.validateCanAppend()
        mode.recordAppendAccepted(sampleCount: 2_400)
        mode.attachAppendTask(Task<Void, Never> {})

        let newlyFailed = mode.completeAppend(sampleCount: 2_400, cancelled: true, windowFailed: true)
        XCTAssertFalse(newlyFailed)
        XCTAssertEqual(mode.orderedProgress.acceptedSamples, 2_400)
        XCTAssertEqual(mode.orderedProgress.processedSamples, 0)
        XCTAssertEqual(mode.orderedProgress.inFlightSamples, 0)
    }

    func testCompleteAppendDoesNotClobberFinishingStateOnWindowFailure() throws {
        var mode = SlidingWindowStreamMode.idle
        try mode.beginOrderedStart()
        try mode.completeOrderedStart()
        try mode.validateCanAppend()
        mode.recordAppendAccepted(sampleCount: 4_000)

        let appendTask = Task<Void, Never> {}
        mode.attachAppendTask(appendTask)

        // Re-entrant finishOrderedStreaming arrives while append is suspended.
        let plan = try mode.prepareFinishOrdered()
        guard case .startNew(let inFlight) = plan else {
            return XCTFail("Expected startNew")
        }
        XCTAssertNotNil(inFlight)

        let finishTask = Task<String, Error> { "" }
        mode.attachFinishTask(finishTask)

        // Now append resumes and observes a failed window: must NOT overwrite .finishing -> .failed.
        let newlyFailed = mode.completeAppend(sampleCount: 4_000, cancelled: false, windowFailed: true)
        XCTAssertFalse(newlyFailed)
        if case .ordered(let session) = mode, case .finishing = session.phase {
            // Expected: remains .finishing
        } else {
            XCTFail("Expected phase to remain .finishing, got \(mode)")
        }
    }

    func testCancelLegacyModeResetsToIdleSoOrderedStartCanFollow() throws {
        let task = Task<Void, Never> {}
        var mode = SlidingWindowStreamMode.legacyPCM(recognizerTask: task)
        let handles = mode.cancelAndDetach()
        XCTAssertNotNil(handles.legacyTask)
        XCTAssertNil(handles.orderedInputTask)
        XCTAssertNil(handles.orderedFinishTask)

        // Must be idle now so beginOrderedStart succeeds.
        try mode.beginOrderedStart()
        XCTAssertTrue(mode.isOrdered)
    }

    func testCancelDuringFinishingDetachesBothInputAndFinishTasks() throws {
        var mode = SlidingWindowStreamMode.idle
        try mode.beginOrderedStart()
        try mode.completeOrderedStart()
        try mode.validateCanAppend()
        mode.recordAppendAccepted(sampleCount: 1_600)
        mode.attachAppendTask(Task<Void, Never> {})
        _ = try mode.prepareFinishOrdered()
        mode.attachFinishTask(Task<String, Error> { "" })

        let handles = mode.cancelAndDetach()
        XCTAssertNotNil(handles.orderedInputTask)
        XCTAssertNotNil(handles.orderedFinishTask)
        XCTAssertTrue(mode.isOrderedCancelled)
        XCTAssertEqual(mode.orderedProgress.inFlightSamples, 0)

        XCTAssertThrowsError(try mode.validateCanAppend()) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertThrowsError(try mode.prepareFinishOrdered()) { error in
            XCTAssertTrue(error is CancellationError)
        }
    }
}
