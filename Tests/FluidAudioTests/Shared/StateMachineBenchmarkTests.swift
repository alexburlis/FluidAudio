import Foundation
import XCTest
import os

@testable import FluidAudio

/// Baseline and before/after benchmarks for FluidAudio implicit -> explicit
/// state machine conversions (`SM-FA-01`, `SM-FA-02`, `SM-FA-03`).
/// Heavy workloads run when `PARASPEECH_BENCHMARKS=1`; fast deterministic
/// invariant checks always run inside normal `swift test`.
final class StateMachineBenchmarkTests: XCTestCase {

    private struct BenchmarkMetric: Encodable {
        let name: String
        let smId: String
        let wallMs: Double
        let counts: [String: Int]
    }

    private var workDir: URL!

    override func setUpWithError() throws {
        workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("StateMachineBenchmarkTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
        ResumeStubURLProtocol.reset()
    }

    override func tearDownWithError() throws {
        ResumeStubURLProtocol.reset()
        try? FileManager.default.removeItem(at: workDir)
    }

    private static var benchmarksEnabled: Bool {
        ProcessInfo.processInfo.environment["PARASPEECH_BENCHMARKS"] == "1"
    }

    private func emitMetric(name: String, smId: String, wallMs: Double, counts: [String: Int]) throws {
        let rounded = (wallMs * 1_000).rounded() / 1_000
        let metric = BenchmarkMetric(name: name, smId: smId, wallMs: rounded, counts: counts)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let json = String(decoding: try encoder.encode(metric), as: UTF8.self)
        print("STATE_MACHINE_BENCHMARK \(json)")
    }

    // MARK: - FA-BM-01 (SM-FA-03): ConcurrentProgress Uncontended & Contended Throughput

    func testBM01_ConcurrentProgressThroughputAndMonotonicity() async throws {
        let perFileUpdates = Self.benchmarksEnabled ? 50_000 : 200
        let fileCount = Self.benchmarksEnabled ? 4 : 2
        let bytesPerFile = Int64(perFileUpdates)
        let totalBytes = Int64(fileCount) * bytesPerFile

        let warmupReporter = ProgressReporter(handler: { _ in }, downloadPhaseWeight: 1.0)
        let warmupProgress = ConcurrentProgress(reporter: warmupReporter, totalBytes: 1_000, totalFiles: 1)
        if let cb = warmupProgress.liveBytesCallback(fileIndex: 0) {
            for i in 1...100 { cb(Int64(i * 10), 1_000) }
        }
        _ = warmupProgress.fileCompleted(fileIndex: 0, size: 1_000)

        // 1. Uncontended single-stream progress updates (measures 3->2 lock reduction)
        let uncontendedStats = OSAllocatedUnfairLock(initialState: (emissions: 0, lastBytes: Int64(0), violations: 0))
        let uncontendedReporter = ProgressReporter(
            handler: { progress in
                uncontendedStats.withLock { st in
                    st.emissions += 1
                    let b = progress.downloadedBytes ?? -1
                    if b < st.lastBytes { st.violations += 1 }
                    st.lastBytes = b
                }
            },
            downloadPhaseWeight: 1.0
        )

        let uncontendedClock = ContinuousClock()
        let uncontendedStart = uncontendedClock.now
        let single = ConcurrentProgress(reporter: uncontendedReporter, totalBytes: bytesPerFile, totalFiles: 1)
        if let cb = single.liveBytesCallback(fileIndex: 0) {
            for i in 1...perFileUpdates {
                cb(Int64(i), bytesPerFile)
            }
        }
        let completedSingle = single.fileCompleted(fileIndex: 0, size: Int(bytesPerFile))
        let uncontendedElapsed = uncontendedClock.now - uncontendedStart

        XCTAssertEqual(completedSingle, 1)
        let uSnapshot = uncontendedStats.withLock { $0 }
        XCTAssertEqual(uSnapshot.violations, 0)
        XCTAssertEqual(uSnapshot.lastBytes, bytesPerFile)
        XCTAssertEqual(uSnapshot.emissions, perFileUpdates + 1)

        // 2. Contended multi-task progress updates
        let contendedStats = OSAllocatedUnfairLock(initialState: (emissions: 0, lastBytes: Int64(0), violations: 0))
        let contendedReporter = ProgressReporter(
            handler: { progress in
                contendedStats.withLock { st in
                    st.emissions += 1
                    let b = progress.downloadedBytes ?? -1
                    if b < st.lastBytes { st.violations += 1 }
                    st.lastBytes = b
                }
            },
            downloadPhaseWeight: 1.0
        )

        let contendedClock = ContinuousClock()
        let contendedStart = contendedClock.now
        let multi = ConcurrentProgress(reporter: contendedReporter, totalBytes: totalBytes, totalFiles: fileCount)
        await withTaskGroup(of: Int.self) { group in
            for idx in 0..<fileCount {
                group.addTask {
                    if let cb = multi.liveBytesCallback(fileIndex: idx) {
                        for step in 1...perFileUpdates {
                            cb(Int64(step), bytesPerFile)
                        }
                    }
                    return multi.fileCompleted(fileIndex: idx, size: Int(bytesPerFile))
                }
            }
            var sum = 0
            for await c in group { sum += c }
            XCTAssertGreaterThan(sum, 0)
        }
        let contendedElapsed = contendedClock.now - contendedStart

        let cSnapshot = contendedStats.withLock { $0 }
        XCTAssertEqual(cSnapshot.violations, 0)
        XCTAssertEqual(cSnapshot.lastBytes, totalBytes)

        let uMs = Double(uncontendedElapsed.components.seconds) * 1_000
            + Double(uncontendedElapsed.components.attoseconds) / 1e15
        let cMs = Double(contendedElapsed.components.seconds) * 1_000
            + Double(contendedElapsed.components.attoseconds) / 1e15

        try emitMetric(
            name: "FA-BM-01_ConcurrentProgress_Uncontended",
            smId: "SM-FA-03",
            wallMs: uMs,
            counts: [
                "emissions": uSnapshot.emissions,
                "updates": perFileUpdates,
                "violations": uSnapshot.violations,
            ]
        )
        try emitMetric(
            name: "FA-BM-01_ConcurrentProgress_Contended",
            smId: "SM-FA-03",
            wallMs: cMs,
            counts: [
                "emissions": cSnapshot.emissions,
                "updates": perFileUpdates * fileCount,
                "violations": cSnapshot.violations,
            ]
        )
    }

    // MARK: - FA-BM-02 (SM-FA-01): FileDownloader Streaming & Transaction Gate

    func testBM02_FileDownloaderStreamAndTransactionGate() async throws {
        let rounds = Self.benchmarksEnabled ? 8 : 1
        let chunkCount = Self.benchmarksEnabled ? 64 : 4
        let chunkData = Data(repeating: 0x41, count: 64 * 1024)
        let totalSize = chunkCount * chunkData.count
        let chunks = Array(repeating: chunkData, count: chunkCount)

        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [ResumeStubURLProtocol.self]

        let originalBaseURL = ModelRegistry.baseURL
        ModelRegistry.baseURL = "https://stub.test"
        defer { ModelRegistry.baseURL = originalBaseURL }

        let clock = ContinuousClock()
        let start = clock.now
        var totalBytesDownloaded = 0
        var totalProgressCallbacks = 0

        for round in 0..<rounds {
            ResumeStubURLProtocol.reset()
            let dest = workDir.appendingPathComponent("bench-\(round).bin")
            ResumeStubURLProtocol.enqueue(
                .init(status: 200, headers: ["ETag": "\"v1\""], chunks: chunks))

            let progressCalls = OSAllocatedUnfairLock(initialState: 0)
            let remote = RemoteFile(path: "bench-\(round).bin", size: totalSize)

            let outcomes = try await withThrowingTaskGroup(of: FileDownloader.Outcome.self) { group in
                for _ in 0..<4 {
                    group.addTask {
                        try await FileDownloader.ensure(
                            file: remote,
                            from: "repo",
                            at: dest,
                            recoveringBlockedPaths: false,
                            configuration: config,
                            onBytes: { _, _ in progressCalls.withLock { $0 += 1 } }
                        )
                    }
                }
                var list: [FileDownloader.Outcome] = []
                for try await outcome in group { list.append(outcome) }
                return list
            }

            XCTAssertEqual(outcomes.count, 4)
            XCTAssertEqual(ResumeStubURLProtocol.recordedRequests().count, 1)
            let data = try Data(contentsOf: dest)
            XCTAssertEqual(data.count, totalSize)
            totalBytesDownloaded += data.count
            totalProgressCallbacks += progressCalls.withLock { $0 }
        }

        let elapsed = clock.now - start
        let wallMs = Double(elapsed.components.seconds) * 1_000
            + Double(elapsed.components.attoseconds) / 1e15

        try emitMetric(
            name: "FA-BM-02_FileDownloader_StreamAndGate",
            smId: "SM-FA-01",
            wallMs: wallMs,
            counts: [
                "bytesDownloaded": totalBytesDownloaded,
                "progressCallbacks": totalProgressCallbacks,
                "rounds": rounds,
            ]
        )
    }

    // MARK: - FA-BM-03 (SM-FA-02): SlidingWindowAsrManager Lifecycle Guards & Cancel

    func testBM03_SlidingWindowAsrManagerLifecycleGuards() async throws {
        let iterations = Self.benchmarksEnabled ? 500 : 10
        let clock = ContinuousClock()
        let start = clock.now
        var rejectedInvalidStates = 0
        var cancelCycles = 0

        for _ in 0..<iterations {
            let manager = SlidingWindowAsrManager()
            do {
                try await manager.appendAudioSamples([0.1, 0.2, 0.3])
                XCTFail("Idle manager must reject appendAudioSamples")
            } catch let error as SlidingWindowAsrError {
                if case .invalidStreamState = error {
                    rejectedInvalidStates += 1
                }
            }
            do {
                _ = try await manager.finishOrderedStreaming()
                XCTFail("Idle manager must reject finishOrderedStreaming")
            } catch let error as SlidingWindowAsrError {
                if case .invalidStreamState = error {
                    rejectedInvalidStates += 1
                }
            }
            try await manager.reset()
            await manager.cancel()
            let progress = await manager.orderedAudioProgress
            XCTAssertEqual(progress.acceptedSamples, 0)
            XCTAssertEqual(progress.inFlightSamples, 0)
            cancelCycles += 1
        }

        let elapsed = clock.now - start
        let wallMs = Double(elapsed.components.seconds) * 1_000
            + Double(elapsed.components.attoseconds) / 1e15

        try emitMetric(
            name: "FA-BM-03_SlidingWindow_LifecycleGuards",
            smId: "SM-FA-02",
            wallMs: wallMs,
            counts: [
                "cancelCycles": cancelCycles,
                "rejectedInvalidStates": rejectedInvalidStates,
            ]
        )
    }
}
