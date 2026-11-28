@preconcurrency import CoreML
import Foundation
import XCTest

#if Diarizer
import FastClusterWrapper
#endif
@testable import FluidAudio

final class SafetyMemoryAndEdgeCaseTests: XCTestCase {

    // MARK: - ISS-036: FastClusterWrapper Overflow & Bounds Safety

    #if Diarizer
    func testFastClusterRejectsIndexAndMultiplicationOverflows() {
        var sample: Double = 1.0
        var output = [Double](repeating: 0, count: 4)

        // pointCount > (INT32_MAX + 1) / 2 would overflow 2*N - 1 in t_index
        let overHalfMax = Int(Int32.max) / 2 + 2
        let statusHalfMax = fastcluster_compute_centroid_linkage(
            &sample, overHalfMax, 1, &output, output.count
        )
        XCTAssertEqual(statusHalfMax, FASTCLUSTER_WRAPPER_INDEX_OVERFLOW)

        // Huge dimension > MAX_INDEX
        let statusDim = fastcluster_compute_centroid_linkage(
            &sample, 2, Int(Int32.max) + 1, &output, output.count
        )
        XCTAssertEqual(statusDim, FASTCLUSTER_WRAPPER_INDEX_OVERFLOW)

        // Valid tiny input still computes exact Euclidean centroid linkage
        let points: [Double] = [
            0.0, 0.0,
            1.0, 0.0,
            10.0, 0.0,
        ]
        var dendrogram = [Double](repeating: 0, count: (3 - 1) * 4)
        let statusOk = points.withUnsafeBufferPointer { pts in
            dendrogram.withUnsafeMutableBufferPointer { out in
                fastcluster_compute_centroid_linkage(pts.baseAddress, 3, 2, out.baseAddress, out.count)
            }
        }
        XCTAssertEqual(statusOk, FASTCLUSTER_WRAPPER_SUCCESS)
        // First merge pairs points 0 and 1 at distance 1.0
        XCTAssertEqual(dendrogram[0], 0.0)
        XCTAssertEqual(dendrogram[1], 1.0)
        XCTAssertEqual(dendrogram[2], 1.0, accuracy: 1e-9)
        XCTAssertEqual(dendrogram[3], 2.0)
        // Second merge pairs centroid (0.5, 0.0) with point 2 (10.0, 0.0) at distance 9.5
        XCTAssertEqual(dendrogram[6], 9.5, accuracy: 1e-9)
        XCTAssertEqual(dendrogram[7], 3.0)
    }
    #endif

    // MARK: - ISS-036: TdtDecoderState Throwing Instead of fatalError

    func testTdtDecoderStateMakeThrowsOnInvalidLayerCount() throws {
        let valid = try TdtDecoderState.make(decoderLayers: 2)
        XCTAssertEqual(valid.hiddenState.shape.map(\.intValue), [2, 1, ASRConstants.decoderHiddenSize])

        XCTAssertThrowsError(try TdtDecoderState.make(decoderLayers: 0))
        XCTAssertThrowsError(try TdtDecoderState.make(decoderLayers: -1))
    }

    // MARK: - ISS-037: MLArrayCache Empty-Key Eviction & Byte Budget

    func testMLArrayCacheEvictsEmptyKeysAndRemainsActivePast100DistinctShapes() async throws {
        let cache = MLArrayCache(maxCacheSize: 100, maxCacheBytes: 16 * 1024 * 1024)

        // Cycle 150 distinct shapes: allocate -> return -> checkout.
        // Previously, empty keys lingered forever and disabled caching after 101 shapes.
        for length in 1...150 {
            let shape: [NSNumber] = [1, NSNumber(value: length)]
            let arr = try await cache.getArray(shape: shape, dataType: .float32)
            await cache.returnArray(arr)
            _ = try await cache.getArray(shape: shape, dataType: .float32)
        }

        let keysAfterDrain = await cache.keyCount
        let countAfterDrain = await cache.totalCachedCount
        let bytesAfterDrain = await cache.totalCachedByteCount
        XCTAssertEqual(keysAfterDrain, 0, "Empty keys must be evicted when their pool drains")
        XCTAssertEqual(countAfterDrain, 0)
        XCTAssertEqual(bytesAfterDrain, 0)

        // Cache must still accept and reuse arrays after seeing 150 shapes
        let shape: [NSNumber] = [1, 64]
        let array = try await cache.getArray(shape: shape, dataType: .float32)
        let originalPtr = array.dataPointer
        await cache.returnArray(array)
        let cachedCount = await cache.totalCachedCount
        XCTAssertEqual(cachedCount, 1)

        let reused = try await cache.getArray(shape: shape, dataType: .float32)
        XCTAssertEqual(reused.dataPointer, originalPtr, "Returned array should be reused after 150 distinct shapes")
    }

    func testMLArrayCacheEnforcesByteBudgetWithLRUEviction() async throws {
        // Each [1, 1024] float32 array is 4096 bytes. Cap at 8192 bytes -> at most 2 arrays.
        let cache = MLArrayCache(maxCacheSize: 100, maxCacheBytes: 8192)

        for index in 0..<5 {
            let arr = try await cache.getArray(shape: [1, NSNumber(value: 1024 - index)], dataType: .float32)
            await cache.returnArray(arr)
        }

        let totalBytes = await cache.totalCachedByteCount
        let totalCount = await cache.totalCachedCount
        XCTAssertLessThanOrEqual(totalBytes, 8192)
        XCTAssertLessThanOrEqual(totalCount, 2)

        // Individually oversized array is rejected cleanly rather than evicting everything into over-budget state
        let huge = try ANEMemoryUtils.createAlignedArray(shape: [1, 4096], dataType: .float32)
        await cache.returnArray(huge)
        let totalBytesAfterHuge = await cache.totalCachedByteCount
        XCTAssertLessThanOrEqual(totalBytesAfterHuge, 8192)
    }

    // MARK: - ISS-037: ANEMemoryUtils Stride-Aware Float16 & Zero-Copy Lifetime

    func testConvertToFloat16RespectsANEPaddedStrides() throws {
        // Tightly packed [3, 5] float32 array (innermost dim 5 % 16 != 0 -> output stride [16, 1])
        let input = try MLMultiArray(shape: [3, 5], dataType: .float32)
        for r in 0..<3 {
            for c in 0..<5 {
                let value = Float(r * 10 + c) + 0.5
                input[[NSNumber(value: r), NSNumber(value: c)]] = NSNumber(value: value)
            }
        }

        let converted = try ANEMemoryUtils.convertToFloat16(input)
        XCTAssertEqual(converted.dataType, .float16)
        XCTAssertEqual(converted.strides.map(\.intValue), [16, 1])

        for r in 0..<3 {
            for c in 0..<5 {
                let expected = Float(Float16(Float(r * 10 + c) + 0.5))
                let actual = converted[[NSNumber(value: r), NSNumber(value: c)]].floatValue
                XCTAssertEqual(actual, expected, accuracy: 1e-3, "Mismatch at (\(r), \(c))")
            }
        }

        // Verify ANE padding slots beyond column 4 are cleanly zeroed
        let halfPtr = converted.dataPointer.assumingMemoryBound(to: UInt16.self)
        for r in 0..<3 {
            for pad in 5..<16 {
                XCTAssertEqual(halfPtr[r * 16 + pad], 0, "Padding at row \(r), col \(pad) should be zero")
            }
        }
    }

    func testCreateZeroCopyViewRetainsBackingArrayLifetime() throws {
        func makeDetachedView() throws -> MLMultiArray {
            let source = try ANEMemoryUtils.createAlignedArray(shape: [1, 32], dataType: .float32)
            let ptr = source.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<32 {
                ptr[i] = Float(i) * 2.0
            }
            return try ANEMemoryUtils.createZeroCopyView(from: source, offset: 16, shape: [1, 16])
        }

        let view = try makeDetachedView()
        let viewPtr = view.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<16 {
            XCTAssertEqual(viewPtr[i], Float(16 + i) * 2.0, accuracy: 1e-6)
        }
        view.prefetchToNeuralEngine()
    }

    // MARK: - ISS-037: DiskBackedAudioSampleSource Deinit & Unaligned Slice

    func testDiskBackedAudioSampleSourceAutoCleansTempFileOnDeinitAndReadsUnalignedData() throws {
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("DiskBackedDeinitTest-\(UUID().uuidString).raw")
        let expected: [Float] = [0.25, -0.5, 1.0, 2.75]
        let payload = expected.withUnsafeBytes { Data($0) }
        try payload.write(to: tempURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tempURL.path))

        do {
            // Prefix with 1 byte and slice from index 1 so the underlying Data baseAddress is 1-byte misaligned
            var unalignedContainer = Data([0xAA])
            unalignedContainer.append(payload)
            let misalignedSlice = unalignedContainer.dropFirst(1)

            let source = DiskBackedAudioSampleSource(mappedData: misalignedSlice, fileURL: tempURL)
            XCTAssertEqual(source.sampleCount, expected.count)

            var out = [Float](repeating: 0, count: expected.count)
            try out.withUnsafeMutableBufferPointer { buf in
                try source.copySamples(into: buf.baseAddress!, offset: 0, count: expected.count)
            }
            XCTAssertEqual(out, expected)
            // Intentionally do NOT call source.cleanup(); deinit must delete tempURL
        }

        XCTAssertFalse(
            FileManager.default.fileExists(atPath: tempURL.path),
            "Temporary raw audio file must be removed automatically when DiskBackedAudioSampleSource deallocates"
        )
    }

    // MARK: - ISS-037: AppLogger Defaults & @autoclosure Laziness

    func testAppLoggerSkipsAutoclosureEvaluationBelowMinimumLevel() {
        let savedMin = AppLogger.minimumLevel
        let savedMirror = AppLogger.mirrorsToConsole
        defer {
            AppLogger.minimumLevel = savedMin
            AppLogger.mirrorsToConsole = savedMirror
        }

        AppLogger.minimumLevel = .error
        AppLogger.mirrorsToConsole = false
        let logger = AppLogger(category: "AutoclosureTest")

        var evaluated = false
        logger.debug({ evaluated = true; return "expensive debug payload" }())
        logger.info({ evaluated = true; return "expensive info payload" }())
        logger.warning({ evaluated = true; return "expensive warn payload" }())
        XCTAssertFalse(evaluated, "Message autoclosure must not be evaluated below minimumLevel")
    }

    // MARK: - ISS-037: ctcHeadLogProbs Direct dataPointer Parity (Rank 3 & 4, Float32 & Float16)

    func testCtcHeadLogProbsMatchesReferenceForRank3AndRank4Float32AndFloat16() throws {
        let rawValues: [[Float]] = [
            [1.0, 2.0, -0.5, 0.25],
            [-1.5, 0.0, 3.0, 1.25],
        ]
        let blankId = 3
        let temp = ContextBiasingConstants.ctcTemperature
        let blankBias = ContextBiasingConstants.blankBias

        func expectedRow(_ row: [Float]) -> [Float] {
            let scaled = row.map { $0 / temp }
            let m = scaled.max() ?? 0
            let lse = logf(scaled.reduce(0) { $0 + expf($1 - m) })
            var out = scaled.map { ($0 - m) - lse }
            out[blankId] -= blankBias
            return out
        }
        let expected = rawValues.map(expectedRow)

        // Rank-3 [1, T=2, V=4] with ANE padding (innermost 4 % 16 != 0 -> strides [32, 16, 1])
        let r3f32 = try ANEMemoryUtils.createAlignedArray(shape: [1, 2, 4], dataType: .float32)
        for t in 0..<2 {
            for v in 0..<4 {
                r3f32[[0, NSNumber(value: t), NSNumber(value: v)]] = NSNumber(value: rawValues[t][v])
            }
        }
        let gotR3F32 = try AsrManager.ctcHeadLogProbs(from: r3f32, blankId: blankId)
        XCTAssertEqual(gotR3F32.count, 2)
        for t in 0..<2 {
            for v in 0..<4 {
                XCTAssertEqual(gotR3F32[t][v], expected[t][v], accuracy: 1e-5)
            }
        }

        // Rank-3 Float16
        let r3f16 = try ANEMemoryUtils.convertToFloat16(r3f32)
        let gotR3F16 = try AsrManager.ctcHeadLogProbs(from: r3f16, blankId: blankId)
        for t in 0..<2 {
            for v in 0..<4 {
                XCTAssertEqual(gotR3F16[t][v], expected[t][v], accuracy: 1e-2)
            }
        }

        // Rank-4 [1, V=4, 1, T=2]
        let r4f32 = try ANEMemoryUtils.createAlignedArray(shape: [1, 4, 1, 2], dataType: .float32)
        for t in 0..<2 {
            for v in 0..<4 {
                r4f32[[0, NSNumber(value: v), 0, NSNumber(value: t)]] = NSNumber(value: rawValues[t][v])
            }
        }
        let gotR4F32 = try AsrManager.ctcHeadLogProbs(from: r4f32, blankId: blankId)
        for t in 0..<2 {
            for v in 0..<4 {
                XCTAssertEqual(gotR4F32[t][v], expected[t][v], accuracy: 1e-5)
            }
        }
    }

    // MARK: - ISS-054: CtcModels.loadVocabulary Rejects Invalid / Empty JSON

    func testCtcLoadVocabularyRejectsMalformedOrEmptyJSON() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("CtcVocabTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let vocabURL = dir.appendingPathComponent("vocab.json")

        // Non-object/non-array JSON
        try Data("12345".utf8).write(to: vocabURL)
        XCTAssertThrowsError(try CtcModels.loadVocabulary(from: dir))

        // Object with no integer keys -> empty vocabulary must throw
        try Data(#"{"not_an_int": "hello"}"#.utf8).write(to: vocabURL)
        XCTAssertThrowsError(try CtcModels.loadVocabulary(from: dir))

        // Empty array -> must throw
        try Data("[]".utf8).write(to: vocabURL)
        XCTAssertThrowsError(try CtcModels.loadVocabulary(from: dir))

        // Valid dictionary
        try Data(#"{"0": "<unk>", "1": "a"}"#.utf8).write(to: vocabURL)
        let dictVocab = try CtcModels.loadVocabulary(from: dir)
        XCTAssertEqual(dictVocab, [0: "<unk>", 1: "a"])

        // Valid array
        try Data(#"["<unk>", "b"]"#.utf8).write(to: vocabURL)
        let arrayVocab = try CtcModels.loadVocabulary(from: dir)
        XCTAssertEqual(arrayVocab, [0: "<unk>", 1: "b"])
    }

    // MARK: - ISS-054: TextNormalizer PUA Collision & Whitespace Preservation

    func testTextNormalizerAvoidsPUACollisionAndPreservesWhitespace() {
        let normalizer = TextNormalizer.shared
        // Input already contains U+E000 alongside the natural-language noun "period"
        // plus double spaces and a tab.
        let input = "the \u{E000} period   was\tlong"

        // 1. Swift-side masking must preserve exact original whitespace and pick a non-colliding sentinel
        let (masked, restore) = normalizer.maskAmbiguousWords(in: input)
        XCTAssertTrue(masked.contains("   "), "maskAmbiguousWords must preserve multi-space whitespace: \(masked)")
        XCTAssertTrue(masked.contains("\t"), "maskAmbiguousWords must preserve tab whitespace: \(masked)")
        XCTAssertTrue(masked.contains("\u{E000}"), "maskAmbiguousWords must leave existing U+E000 untouched")
        XCTAssertNil(restore["\u{E000}"], "maskAmbiguousWords must never allocate a PUA sentinel already in input")

        // 2. End-to-end sentence normalization preserves both U+E000 and the noun "period" without collision
        let output = normalizer.normalizeSentence(input)
        XCTAssertTrue(
            output.contains("\u{E000}"),
            "Existing U+E000 PUA character must not be overwritten by sentinel restoration: \(output)"
        )
        XCTAssertTrue(
            output.contains("period"),
            "Natural-language noun 'period' must stay masked: \(output)"
        )
        XCTAssertFalse(
            output.contains("period period"),
            "Existing U+E000 must never collide with 'period' sentinel: \(output)"
        )
    }
}
