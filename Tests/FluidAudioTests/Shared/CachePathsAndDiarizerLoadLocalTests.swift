@preconcurrency import CoreML
import Foundation
import XCTest

@testable import FluidAudio

final class CachePathsAndDiarizerLoadLocalTests: XCTestCase {

    // MARK: - Canonical Cache Paths

    func testDefaultModelsDirectoryParity() {
        let base = MLModelConfigurationUtils.defaultBaseDirectory()
        let modelsRoot = MLModelConfigurationUtils.defaultModelsDirectory()

        XCTAssertEqual(base.lastPathComponent, "FluidAudio")
        XCTAssertEqual(modelsRoot.deletingLastPathComponent().standardizedFileURL, base.standardizedFileURL)
        XCTAssertEqual(modelsRoot.lastPathComponent, "Models")

        let expectedAsrV3 = modelsRoot.appendingPathComponent(Repo.parakeetV3.folderName, isDirectory: true)
        XCTAssertEqual(
            AsrModels.defaultCacheDirectory(for: .v3).standardizedFileURL,
            expectedAsrV3.standardizedFileURL
        )
        XCTAssertEqual(
            MLModelConfigurationUtils.defaultModelsDirectory(for: .parakeetV3).standardizedFileURL,
            expectedAsrV3.standardizedFileURL
        )

        let expectedCtc110m = modelsRoot.appendingPathComponent(Repo.parakeetCtc110m.folderName, isDirectory: true)
        XCTAssertEqual(
            CtcModels.defaultCacheDirectory(for: .ctc110m).standardizedFileURL,
            expectedCtc110m.standardizedFileURL
        )

        #if Diarizer
        if #available(macOS 14.0, iOS 17.0, *) {
            XCTAssertEqual(
                OfflineDiarizerModels.defaultModelsDirectory().standardizedFileURL,
                modelsRoot.standardizedFileURL
            )
        }
        #endif
    }

    // MARK: - OfflineDiarizerModels.loadPLDAPsi & loadLocal

    #if Diarizer
    @available(macOS 14.0, iOS 17.0, *)
    func testLoadPLDAPsiDecodesRootAndSubdirectoryFixtures() throws {
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("PLDAPsiTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: workDir) }
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)

        let floats: [Float] = [0.25, -1.5, 3.75, 0.0]
        let rawBytes = floats.withUnsafeBytes { Data($0) }
        let payload: [String: Any] = [
            "tensors": [
                "psi": [
                    "data_base64": rawBytes.base64EncodedString()
                ]
            ]
        ]
        let jsonData = try JSONSerialization.data(withJSONObject: payload)

        // Subdirectory resolution when root file is absent
        let subDir = workDir.appendingPathComponent("speaker-diarization-coreml", isDirectory: true)
        try FileManager.default.createDirectory(at: subDir, withIntermediateDirectories: true)
        try jsonData.write(to: subDir.appendingPathComponent("plda-parameters.json"))

        let subDecoded = try OfflineDiarizerModels.loadPLDAPsi(from: workDir)
        XCTAssertEqual(subDecoded, floats.map(Double.init))

        // Direct root file takes precedence
        let rootFloats: [Float] = [42.0, -7.25]
        let rootPayload: [String: Any] = [
            "tensors": [
                "psi": [
                    "data_base64": rootFloats.withUnsafeBytes { Data($0) }.base64EncodedString()
                ]
            ]
        ]
        try JSONSerialization.data(withJSONObject: rootPayload)
            .write(to: workDir.appendingPathComponent("plda-parameters.json"))

        let rootDecoded = try OfflineDiarizerModels.loadPLDAPsi(from: workDir)
        XCTAssertEqual(rootDecoded, rootFloats.map(Double.init))
    }

    @available(macOS 14.0, iOS 17.0, *)
    func testLoadPLDAPsiRejectsMissingEmptyAndMisalignedBytes() throws {
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("PLDAPsiInvalid-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: workDir) }
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)

        // Missing file
        XCTAssertThrowsError(try OfflineDiarizerModels.loadPLDAPsi(from: workDir))

        // Empty base64 payload
        let emptyPayload: [String: Any] = ["tensors": ["psi": ["data_base64": ""]]]
        try JSONSerialization.data(withJSONObject: emptyPayload)
            .write(to: workDir.appendingPathComponent("plda-parameters.json"))
        XCTAssertThrowsError(try OfflineDiarizerModels.loadPLDAPsi(from: workDir))

        // 5 bytes (not divisible by MemoryLayout<Float>.size == 4) must throw instead of crashing copyBytes
        let misaligned = Data([0x01, 0x02, 0x03, 0x04, 0x05]).base64EncodedString()
        let misalignedPayload: [String: Any] = ["tensors": ["psi": ["data_base64": misaligned]]]
        try JSONSerialization.data(withJSONObject: misalignedPayload)
            .write(to: workDir.appendingPathComponent("plda-parameters.json"))
        XCTAssertThrowsError(try OfflineDiarizerModels.loadPLDAPsi(from: workDir))
    }

    @available(macOS 14.0, iOS 17.0, *)
    func testLoadLocalThrowsMissingModelAndPassesExpectedDefaultConfigToLoaderHook() throws {
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("DiarizerLoadLocal-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: workDir) }
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)

        // Missing Segmentation.mlmodelc throws OfflineDiarizationError.modelNotLoaded before hook runs
        var hookCalled = false
        XCTAssertThrowsError(
            try OfflineDiarizerModels.loadLocal(
                from: workDir,
                loadModel: { _, _, _ in
                    hookCalled = true
                    throw CancellationError()
                }
            )
        ) { error in
            guard case OfflineDiarizationError.modelNotLoaded(let name) = error else {
                return XCTFail("Expected modelNotLoaded, got \(error)")
            }
            XCTAssertEqual(name, ModelNames.OfflineDiarizer.segmentationPath)
        }
        XCTAssertFalse(hookCalled)

        // Create directory placeholder so loadLocal invokes the custom loader hook on Segmentation
        let segURL = workDir.appendingPathComponent(ModelNames.OfflineDiarizer.segmentationPath, isDirectory: true)
        try FileManager.default.createDirectory(at: segURL, withIntermediateDirectories: true)

        struct SentinelError: Error {}
        var observedComponent: OfflineDiarizerModels.Component?
        var observedURL: URL?
        var observedConfig: MLModelConfiguration?

        XCTAssertThrowsError(
            try OfflineDiarizerModels.loadLocal(
                from: workDir,
                loadModel: { component, url, config in
                    observedComponent = component
                    observedURL = url
                    observedConfig = config
                    throw SentinelError()
                }
            )
        ) { error in
            XCTAssertTrue(error is SentinelError, "Expected SentinelError, got \(error)")
        }

        XCTAssertEqual(observedComponent, .segmentation)
        XCTAssertEqual(observedURL?.standardizedFileURL, segURL.standardizedFileURL)
        XCTAssertEqual(observedConfig?.computeUnits, .cpuAndNeuralEngine)
        XCTAssertEqual(observedConfig?.allowLowPrecisionAccumulationOnGPU, true)
    }
    #endif
}
