#if Diarizer
import CoreML
import Foundation
import XCTest

@testable import FluidAudio

@available(macOS 14.0, iOS 17.0, *)
final class AccelerateKaldiFbankTests: XCTestCase {

    func testComputeFeaturesMatchesScalarKaldiReference() {
        // Multi-tone + noise signal spanning ~0.6 s (9_600 samples -> 58 frames)
        let sampleCount = 9_600
        var audio = [Float](repeating: 0, count: sampleCount)
        for i in 0..<sampleCount {
            let t = Double(i) / 16_000.0
            let v =
                0.25 * sin(2.0 * Double.pi * 220.0 * t)
                + 0.18 * sin(2.0 * Double.pi * 1_150.0 * t)
                + 0.10 * sin(2.0 * Double.pi * 3_700.0 * t)
                + 0.03 * cos(2.0 * Double.pi * 6_400.0 * t)
            audio[i] = Float(v)
        }

        let frames = 1 + (sampleCount - AccelerateKaldiFbank.frameLength) / AccelerateKaldiFbank.frameShift
        var actual = [Float](repeating: 0, count: frames * AccelerateKaldiFbank.numMelBins)
        audio.withUnsafeBufferPointer { src in
            actual.withUnsafeMutableBufferPointer { dst in
                AccelerateKaldiFbank.computeFeatures(samples: src, into: dst.baseAddress!)
            }
        }

        let reference = scalarReferenceKaldiFbank(audio: audio)
        XCTAssertEqual(actual.count, reference.count)

        var maxAbsDiff: Double = 0
        for idx in 0..<actual.count {
            XCTAssertTrue(actual[idx].isFinite)
            maxAbsDiff = max(maxAbsDiff, abs(Double(actual[idx]) - reference[idx]))
        }
        XCTAssertLessThan(maxAbsDiff, 1e-4, "vDSP Kaldi FBank drifted from scalar reference (maxDiff=\(maxAbsDiff))")

        // Verify per-band zero-mean normalization across frames.
        for band in 0..<AccelerateKaldiFbank.numMelBins {
            var sum = 0.0
            for frame in 0..<frames {
                sum += Double(actual[frame * AccelerateKaldiFbank.numMelBins + band])
            }
            XCTAssertEqual(sum / Double(frames), 0.0, accuracy: 1e-5)
        }
    }

    func testMakeFeatureMultiArrayMatchesComputeFeaturesExactly() throws {
        // 70 frames = 400 + 69 * 160 = 11_440 samples
        let sampleCount = 11_440
        let audio = (0..<sampleCount).map { i in
            Float(0.2 * sin(2.0 * Double.pi * 440.0 * Double(i) / 16_000.0))
        }
        let source = ArrayAudioSampleSource(samples: audio)

        let built = try AccelerateKaldiFbank.makeFeatureMultiArray(
            audioSource: source, sampleRange: 0..<sampleCount)

        XCTAssertEqual(built.frames, 70)
        XCTAssertEqual(built.features.shape.map(\.intValue), [1, 70, 80])

        var expected = [Float](repeating: 0, count: 70 * AccelerateKaldiFbank.numMelBins)
        audio.withUnsafeBufferPointer { src in
            expected.withUnsafeMutableBufferPointer { dst in
                AccelerateKaldiFbank.computeFeatures(samples: src, into: dst.baseAddress!)
            }
        }
        let actualPtr = built.features.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<expected.count {
            XCTAssertEqual(actualPtr[i], expected[i])
        }
    }

    func testSpeechComponentReconstructionNormalizesQualityScoreByWindowSupport() {
        var config = OfflineDiarizerConfig.default
        config.useSpeechComponentEmbeddings = true
        config.segmentationMinDurationOn = 0

        // Three overlapping chunks covering the same global frames:
        // Chunks 0 and 1 vote cluster 0; Chunk 2 is silent.
        // Rounded speaker count is round(2/3) = 1, and expected vote share is 2/3 (not degenerate 1.0).
        let frameDuration = 270.0 / 16_000.0
        let active: [[Float]] = [[1, 0], [1, 0], [1, 0], [1, 0]]
        let silent: [[Float]] = [[0, 0], [0, 0], [0, 0], [0, 0]]
        let seg = SegmentationOutput(
            logProbs: [],
            speakerWeights: [active, active, silent],
            numChunks: 3,
            numFrames: 4,
            numSpeakers: 2,
            chunkOffsets: [0.0, 0.0, 0.0],
            frameDuration: frameDuration
        )
        let outputs = OfflineReconstruction(config: config).buildSegmentOutputs(
            segmentation: seg,
            hardClusters: [[0, -2], [0, -2], [-2, -2]],
            centroids: [[1, 0, 0]]
        )
        XCTAssertEqual(outputs.speakerActivitySegments.count, 1)
        guard let first = outputs.speakerActivitySegments.first else { return }
        XCTAssertEqual(first.qualityScore, Float(2.0 / 3.0), accuracy: 1e-5)
    }

    // MARK: - Double-precision scalar reference matching FBank.mlmodelc

    private func scalarReferenceKaldiFbank(audio: [Float]) -> [Double] {
        let frameLength = 400
        let frameShift = 160
        let fftLength = 512
        let numBins = 257
        let numMelBins = 80
        let frames = 1 + (audio.count - frameLength) / frameShift

        var hamming = [Double](repeating: 0, count: frameLength)
        for n in 0..<frameLength {
            hamming[n] = 0.54 - 0.46 * cos(2.0 * Double.pi * Double(n) / Double(frameLength - 1))
        }

        func hzToMel(_ f: Double) -> Double { 1127.0 * log(1.0 + f / 700.0) }
        let melLow = hzToMel(20.0)
        let melHigh = hzToMel(8000.0)
        let melStep = (melHigh - melLow) / Double(numMelBins + 1)
        let binHz = 16_000.0 / Double(fftLength)

        var melFilters = Array(repeating: [Double](repeating: 0, count: numBins), count: numMelBins)
        for band in 0..<numMelBins {
            let left = melLow + Double(band) * melStep
            let center = melLow + Double(band + 1) * melStep
            let right = melLow + Double(band + 2) * melStep
            for bin in 0..<numBins {
                let mf = hzToMel(Double(bin) * binHz)
                melFilters[band][bin] = max(0.0, min((mf - left) / (center - left), (right - mf) / (right - center)))
            }
        }

        var logMel = [Double](repeating: 0, count: frames * numMelBins)
        for f in 0..<frames {
            let offset = f * frameShift
            var x = (0..<frameLength).map { Double(audio[offset + $0]) * 32_768.0 }
            let mean = x.reduce(0, +) / Double(frameLength)
            for i in 0..<frameLength { x[i] -= mean }
            var y = [Double](repeating: 0, count: frameLength)
            y[0] = x[0] * (1.0 - 0.97)
            for i in 1..<frameLength { y[i] = x[i] - 0.97 * x[i - 1] }
            for i in 0..<frameLength { y[i] *= hamming[i] }

            var power = [Double](repeating: 0, count: numBins)
            for k in 0..<numBins {
                var re = 0.0
                var im = 0.0
                let angleStep = -2.0 * Double.pi * Double(k) / Double(fftLength)
                for n in 0..<frameLength {
                    let a = angleStep * Double(n)
                    re += y[n] * cos(a)
                    im += y[n] * sin(a)
                }
                power[k] = re * re + im * im
            }

            for band in 0..<numMelBins {
                var energy = 0.0
                for k in 0..<numBins { energy += power[k] * melFilters[band][k] }
                logMel[f * numMelBins + band] = log(max(energy, Double(Float.ulpOfOne)))
            }
        }

        for band in 0..<numMelBins {
            var sum = 0.0
            for f in 0..<frames { sum += logMel[f * numMelBins + band] }
            let mean = sum / Double(frames)
            for f in 0..<frames { logMel[f * numMelBins + band] -= mean }
        }
        return logMel
    }
}
#endif
