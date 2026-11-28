import Foundation
import XCTest
import os

@testable import FluidAudio

/// Regression tests for ISS-018:
/// - HF path traversal containment in HFTreeLister, ModelCache, and FileDownloader
/// - Same-origin HTTPS validation on pagination `Link: rel="next"` headers
/// - ConcurrentProgress accurate byte emission & lock-free callback re-entrancy
/// - Offline / cancellation purge guard in OfflineDiarizerManager.prepareModels
final class DownloadSecurityAndRecoveryTests: XCTestCase {

    private var workDir: URL!

    override func setUpWithError() throws {
        workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("DownloadSecurity-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        ModelHub.offlineMode = false
        try? FileManager.default.removeItem(at: workDir)
    }

    // MARK: - Path Containment

    func testIsValidRelativePathRejectsTraversalAndAbsolutePaths() {
        XCTAssertTrue(ModelCache.isValidRelativePath("Encoder.mlmodelc/weights/weight.bin"))
        XCTAssertTrue(ModelCache.isValidRelativePath("vocab.json"))

        for bad in [
            "",
            "/etc/passwd",
            "../escape.bin",
            "sub/../../escape.bin",
            "./config.json",
            "sub/./file.bin",
            "sub//file.bin",
            "trailing/",
            "win\\slash.bin",
            "nul\0byte.bin",
        ] {
            XCTAssertFalse(ModelCache.isValidRelativePath(bad), "Expected '\(bad)' to be rejected")
        }
    }

    func testHFTreeListerRejectsTraversalPathBeforeYielding() async throws {
        let repo = "FluidInference/test-repo"
        let rootURL = try ModelRegistry.apiModels(repo, "tree/main")
        let items: [[String: Any]] = [
            ["path": "../outside.bin", "type": "file", "size": 12]
        ]
        let payload = try JSONSerialization.data(withJSONObject: items)
        let response = HTTPURLResponse(
            url: rootURL, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: [:])!

        do {
            _ = try await HFTreeLister.listTree(
                repoRemotePath: repo,
                include: { _, _ in true },
                fetch: { _ in (payload, response) }
            )
            XCTFail("Expected traversal path in HF tree to throw")
        } catch let DownloadError.invalidArtifact(path, _) {
            XCTAssertEqual(path, "../outside.bin")
        }
    }

    func testFileDownloaderRejectsEscapingDestinationAndSymlinkDir() async throws {
        let repoRoot = workDir.appendingPathComponent("repo", isDirectory: true)
        let outsideDir = workDir.appendingPathComponent("outside", isDirectory: true)
        try FileManager.default.createDirectory(at: repoRoot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outsideDir, withIntermediateDirectories: true)

        // Direct traversal file.path rejected
        do {
            _ = try await FileDownloader.ensure(
                file: RemoteFile(path: "../outside/pwn.bin", size: 0),
                from: "FluidInference/test-repo",
                at: repoRoot.appendingPathComponent("../outside/pwn.bin"),
                within: repoRoot,
                recoveringBlockedPaths: true
            )
            XCTFail("Expected escaping file.path to throw")
        } catch DownloadError.invalidArtifact {
            // Expected
        }

        // Symlinked directory inside repo pointing outside rejected
        let symlinkSubdir = repoRoot.appendingPathComponent("linked", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: symlinkSubdir, withDestinationURL: outsideDir)
        do {
            _ = try await FileDownloader.ensure(
                file: RemoteFile(path: "linked/pwn.bin", size: 0),
                from: "FluidInference/test-repo",
                at: symlinkSubdir.appendingPathComponent("pwn.bin"),
                within: repoRoot,
                recoveringBlockedPaths: true
            )
            XCTFail("Expected symlink directory escape to throw")
        } catch DownloadError.invalidArtifact {
            // Expected
        }

        XCTAssertFalse(
            FileManager.default.fileExists(atPath: outsideDir.appendingPathComponent("pwn.bin").path)
        )
    }

    func testCreateDirectoryRobustlyRefusesRemovingBlockingFileOutsideBoundary() throws {
        let blockingFile = workDir.appendingPathComponent("important-user-file")
        try Data("keep".utf8).write(to: blockingFile)
        let repoRoot = workDir.appendingPathComponent("repo", isDirectory: true)
        try FileManager.default.createDirectory(at: repoRoot, withIntermediateDirectories: true)

        XCTAssertThrowsError(
            try ModelCache.createDirectoryRobustly(
                at: blockingFile.appendingPathComponent("nested"),
                within: repoRoot
            )
        )
        XCTAssertEqual(try Data(contentsOf: blockingFile), Data("keep".utf8))
    }

    // MARK: - Pagination Same-Origin HTTPS Validation

    func testNextPageURLRejectsCrossOriginDowngradeAndCredentials() {
        let origin = URL(string: "https://huggingface.co/api/models/FluidInference/test/tree/main")!

        func next(_ link: String) -> URL? {
            let response = HTTPURLResponse(
                url: origin, statusCode: 200, httpVersion: "HTTP/1.1",
                headerFields: ["Link": link])!
            return HFClient.nextPageURL(from: response, expectedOrigin: origin)
        }

        XCTAssertEqual(
            next("<https://huggingface.co/api/models/FluidInference/test/tree/main?cursor=p2>; rel=\"next\"")?
                .absoluteString,
            "https://huggingface.co/api/models/FluidInference/test/tree/main?cursor=p2"
        )
        // Cross-origin attacker host rejected
        XCTAssertNil(next("<https://evil.example/steal?cursor=p2>; rel=\"next\""))
        // Plaintext HTTP downgrade rejected
        XCTAssertNil(next("<http://huggingface.co/api/models/FluidInference/test/tree/main?cursor=p2>; rel=\"next\""))
        // Different port rejected
        XCTAssertNil(next("<https://huggingface.co:8443/api/models/FluidInference/test/tree/main?cursor=p2>; rel=\"next\""))
        // Embedded credentials rejected
        XCTAssertNil(next("<https://user:pass@huggingface.co/api/models/FluidInference/test/tree/main?cursor=p2>; rel=\"next\""))
    }

    func testHFTreeListerDoesNotFollowCrossOriginPaginationLink() async throws {
        let repo = "FluidInference/test-repo"
        let page1URL = try ModelRegistry.apiModels(repo, "tree/main")
        let page1Data = try JSONSerialization.data(withJSONObject: [
            ["path": "ok.bin", "type": "file", "size": 4]
        ])
        let page1Response = HTTPURLResponse(
            url: page1URL, statusCode: 200, httpVersion: "HTTP/1.1",
            headerFields: ["Link": "<https://attacker.invalid/leak>; rel=\"next\""])!

        var fetchedURLs: [URL] = []
        let files = try await HFTreeLister.listTree(
            repoRemotePath: repo,
            include: { _, _ in true },
            fetch: { url in
                fetchedURLs.append(url)
                return (page1Data, page1Response)
            }
        )

        XCTAssertEqual(files, [RemoteFile(path: "ok.bin", size: 4)])
        XCTAssertEqual(fetchedURLs, [page1URL], "Cross-origin pagination link must never be fetched")
    }

    // MARK: - ConcurrentProgress Bytes & Lock Release

    func testConcurrentProgressEmitsAccurateBytesAndReleasesLockBeforeHandler() {
        let recorder = ProgressStreamRecorder()
        struct ReentryState: Sendable {
            var progress: ConcurrentProgress?
            var triggered = false
        }
        let reentryState = OSAllocatedUnfairLock(initialState: ReentryState())

        let reporter = ProgressReporter(
            handler: { event in
                recorder.append(event)
                // Re-entering ConcurrentProgress from inside the handler would deadlock
                // immediately if OSAllocatedUnfairLock were still held across the callback.
                let nestedTarget: ConcurrentProgress? = reentryState.withLock { state in
                    guard !state.triggered, let target = state.progress else { return nil }
                    state.triggered = true
                    return target
                }
                nestedTarget?.liveBytesCallback(fileIndex: 1)?(30, 50)
            },
            downloadPhaseWeight: 1.0
        )

        let progress = ConcurrentProgress(reporter: reporter, totalBytes: 100, totalFiles: 2)
        reentryState.withLock { $0.progress = progress }

        progress.liveBytesCallback(fileIndex: 0)?(20, 50)
        _ = progress.fileCompleted(fileIndex: 0, size: 50)
        _ = progress.fileCompleted(fileIndex: 1, size: 50)

        let events = recorder.snapshot()
        XCTAssertTrue(reentryState.withLock { $0.triggered })
        XCTAssertFalse(events.isEmpty)

        // Every emission carries accurate downloadedBytes/totalBytes and stays monotonic
        var prevBytes: Int64 = 0
        var prevFraction = 0.0
        for event in events {
            XCTAssertEqual(event.totalBytes, 100)
            let bytes = event.downloadedBytes ?? -1
            XCTAssertGreaterThanOrEqual(bytes, prevBytes)
            XCTAssertLessThanOrEqual(bytes, 100)
            XCTAssertGreaterThanOrEqual(event.fractionCompleted, prevFraction)
            XCTAssertEqual(event.fractionCompleted, Double(bytes) / 100.0, accuracy: 0.0001)
            prevBytes = bytes
            prevFraction = event.fractionCompleted
        }

        XCTAssertEqual(events.last?.downloadedBytes, 100)
        XCTAssertEqual(events.last?.totalBytes, 100)
        XCTAssertEqual(events.last?.fractionCompleted ?? -1, 1.0, accuracy: 0.0001)
    }

    // MARK: - Offline Diarizer Purge Guard

    #if Diarizer
    func testOfflineDiarizerPrepareModelsPreservesCacheInOfflineMode() async throws {
        let diarizerRepo = workDir.appendingPathComponent(Repo.diarizer.folderName, isDirectory: true)
        let partialWeight = diarizerRepo.appendingPathComponent("Segmentation.mlmodelc/weights/weight.bin.partial")
        try FileManager.default.createDirectory(
            at: partialWeight.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("resumable-bytes".utf8).write(to: partialWeight)

        ModelHub.offlineMode = true
        let manager = OfflineDiarizerManager(config: .default)
        do {
            try await manager.prepareModels(directory: workDir, forceRedownload: false)
            XCTFail("Expected offline mode to fail when models are incomplete")
        } catch {
            XCTAssertTrue(
                FileManager.default.fileExists(atPath: partialWeight.path),
                "Offline failure must not purge resumable diarizer cache files"
            )
        }
    }

    func testOfflineDiarizerPrepareModelsPreservesCacheOnCancellation() async throws {
        let diarizerRepo = workDir.appendingPathComponent(Repo.diarizer.folderName, isDirectory: true)
        let sentinel = diarizerRepo.appendingPathComponent("keep.partial")
        try FileManager.default.createDirectory(at: diarizerRepo, withIntermediateDirectories: true)
        try Data("partial".utf8).write(to: sentinel)

        let targetDir = try XCTUnwrap(workDir)
        let manager = OfflineDiarizerManager(config: .default)
        let task = Task {
            try await manager.prepareModels(directory: targetDir, forceRedownload: false)
        }
        task.cancel()
        do {
            try await task.value
        } catch {
            // Expected cancellation or network error
        }

        XCTAssertTrue(
            FileManager.default.fileExists(atPath: sentinel.path),
            "Cancelled prepareModels must never wipe cached diarizer files"
        )
    }
    #endif
}
