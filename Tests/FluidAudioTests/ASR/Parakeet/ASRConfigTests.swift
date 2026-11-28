import XCTest

@testable import FluidAudio

final class ASRConfigTests: XCTestCase {

    func testDefaultParallelChunkConcurrency() {
        XCTAssertEqual(ASRConfig.default.parallelChunkConcurrency, 4)
    }

    func testParallelChunkConcurrencyClampsToAtLeastOne() {
        XCTAssertEqual(ASRConfig(parallelChunkConcurrency: 0).parallelChunkConcurrency, 1)
        XCTAssertEqual(ASRConfig(parallelChunkConcurrency: -3).parallelChunkConcurrency, 1)
    }

    func testParallelChunkConcurrencyPreservesExplicitValue() {
        XCTAssertEqual(ASRConfig(parallelChunkConcurrency: 6).parallelChunkConcurrency, 6)
    }

    func testModelAdaptationPreservesDisabledSeamRepairsAndDualDecodeArbitration() async {
        let config = ASRConfig(
            melChunkContext: false,
            dualDecodeArbitration: true,
            seamGapRepair: false,
            seamGapRepairMinGapSeconds: 1.5,
            seamTimingRealignment: false
        )
        let adapted = config.replacing(encoderHiddenSize: 1024)
        XCTAssertEqual(adapted.encoderHiddenSize, 1024)
        XCTAssertEqual(adapted.melChunkContextOverride, false)
        XCTAssertTrue(adapted.dualDecodeArbitration)
        XCTAssertFalse(adapted.seamGapRepair)
        XCTAssertEqual(adapted.seamGapRepairMinGapSeconds, 1.5)
        XCTAssertFalse(adapted.seamTimingRealignment)

        let manager = AsrManager(config: adapted)
        let dualDecode = await manager.dualDecodeArbitration
        let gapRepair = await manager.seamGapRepair
        let minimumGap = await manager.seamGapRepairMinGapSeconds
        let realignment = await manager.seamTimingRealignment
        XCTAssertTrue(dualDecode)
        XCTAssertFalse(gapRepair)
        XCTAssertEqual(minimumGap, 1.5)
        XCTAssertFalse(realignment)
    }

    func testModelAdaptationPreservesHalfSecondGapTrialAndSeamRealignment() async {
        let config = ASRConfig(
            melChunkContext: false,
            dualDecodeArbitration: true,
            seamGapRepair: true,
            seamGapRepairMinGapSeconds: 0.5,
            seamTimingRealignment: true
        )
        let adapted = config.replacing(encoderHiddenSize: 1024)
        let manager = AsrManager(config: adapted)
        let dualDecode = await manager.dualDecodeArbitration
        let gapRepair = await manager.seamGapRepair
        let minimumGap = await manager.seamGapRepairMinGapSeconds
        let realignment = await manager.seamTimingRealignment
        XCTAssertTrue(dualDecode)
        XCTAssertTrue(gapRepair)
        XCTAssertEqual(minimumGap, 0.5)
        XCTAssertTrue(realignment)
    }
}
