#if Diarizer
import Accelerate
@preconcurrency import CoreML
import Foundation

/// Exact Kaldi 80-band log-mel filterbank matching `FBank.mlmodelc` (pyannote community-1):
/// - 16 kHz mono scaled by 32768
/// - 400-sample (25 ms) frames, 160-sample (10 ms) hop, valid framing (`1 + (count - 400) / 160`)
/// - Per-frame mean removal, pre-emphasis 0.97 (replicate left edge), 400-point Hamming window
/// - Zero-padded 512-point real FFT power spectrum (257 bins)
/// - 80-bin Kaldi triangular mel filterbank (20 Hz .. 8000 Hz, `1127 * ln(1 + f / 700)`)
/// - `log(max(mel, Float.ulpOfOne))` followed by per-band mean subtraction over the component's frames
///
/// Computed directly via `Accelerate` (`vDSP_fft_zrip` + `vDSP_mmul` + `vvlogf`) instead of running
/// the fixed 10-second `FBank.mlmodelc` dense-conv CoreML model on CPU for every component.
@available(macOS 14.0, iOS 17.0, *)
enum AccelerateKaldiFbank {
    static let sampleRate: Float = 16_000
    static let frameLength: Int = 400
    static let frameShift: Int = 160
    static let fftLength: Int = 512
    static let fftHalf: Int = 256
    static let numBins: Int = 257
    static let numMelBins: Int = 80
    static let preEmphasis: Float = 0.97
    static let pcmScale: Float = 32_768.0

    private final class Tables: @unchecked Sendable {
        let fftSetup: FFTSetup
        let hammingWindow: [Float]
        /// Transposed mel filterbank `[numBins, numMelBins]` = `[257, 80]` row-major for `vDSP_mmul`.
        let melWeightsTransposed: [Float]

        init() {
            guard let setup = vDSP_create_fftsetup(vDSP_Length(9), FFTRadix(kFFTRadix2)) else {
                fatalError("Failed to create 512-point vDSP FFT setup")
            }
            self.fftSetup = setup

            // Exact symmetric Hamming window: 0.54 - 0.46 * cos(2*pi*n/(N-1))
            var win = [Float](repeating: 0, count: frameLength)
            let denom = Double(frameLength - 1)
            for n in 0..<frameLength {
                win[n] = Float(0.54 - 0.46 * cos(2.0 * Double.pi * Double(n) / denom))
            }
            self.hammingWindow = win

            // Kaldi triangular mel filterbank: low=20 Hz, high=8000 Hz, 80 bins
            func hzToMel(_ f: Double) -> Double {
                1127.0 * log(1.0 + f / 700.0)
            }
            let melLow = hzToMel(20.0)
            let melHigh = hzToMel(8000.0)
            let melStep = (melHigh - melLow) / Double(numMelBins + 1)
            let binHz = Double(sampleRate) / Double(fftLength)

            var melT = [Float](repeating: 0, count: numBins * numMelBins)
            for bin in 0..<numBins {
                let melFreq = hzToMel(Double(bin) * binHz)
                let rowOffset = bin * numMelBins
                for band in 0..<numMelBins {
                    let left = melLow + Double(band) * melStep
                    let center = melLow + Double(band + 1) * melStep
                    let right = melLow + Double(band + 2) * melStep
                    let up = (melFreq - left) / (center - left)
                    let down = (right - melFreq) / (right - center)
                    let weight = max(0.0, min(up, down))
                    melT[rowOffset + band] = Float(weight)
                }
            }
            self.melWeightsTransposed = melT
        }

        deinit {
            vDSP_destroy_fftsetup(fftSetup)
        }
    }

    private static let shared = Tables()

    /// Compute mean-normalized `[1, frames, 80]` log-mel features directly from raw Float32 samples.
    static func computeFeatures(
        samples: UnsafeBufferPointer<Float>,
        into destination: UnsafeMutablePointer<Float>
    ) {
        let count = samples.count
        guard count >= frameLength, let base = samples.baseAddress else { return }
        let frames = 1 + (count - frameLength) / frameShift
        let tables = Self.shared

        var power = [Float](repeating: 0, count: frames * numBins)
        var frameBuf = [Float](repeating: 0, count: frameLength)
        var preEmphBuf = [Float](repeating: 0, count: frameLength)
        var realPart = [Float](repeating: 0, count: fftHalf)
        var imagPart = [Float](repeating: 0, count: fftHalf)

        var scale = pcmScale
        let frameLen = vDSP_Length(frameLength)
        let halfLen = vDSP_Length(fftHalf)

        power.withUnsafeMutableBufferPointer { powerBuf in
            let powerBase = powerBuf.baseAddress!
            tables.hammingWindow.withUnsafeBufferPointer { winBuf in
                let winBase = winBuf.baseAddress!
                realPart.withUnsafeMutableBufferPointer { realBuf in
                    imagPart.withUnsafeMutableBufferPointer { imagBuf in
                        var split = DSPSplitComplex(
                            realp: realBuf.baseAddress!,
                            imagp: imagBuf.baseAddress!
                        )
                        for frame in 0..<frames {
                            let src = base.advanced(by: frame * frameShift)
                            // 1. Scale by 32768
                            vDSP_vsmul(src, 1, &scale, &frameBuf, 1, frameLen)
                            // 2. Subtract per-frame mean
                            var mean: Float = 0
                            vDSP_meanv(frameBuf, 1, &mean, frameLen)
                            var negMean = -mean
                            vDSP_vsadd(frameBuf, 1, &negMean, &frameBuf, 1, frameLen)
                            // 3. Pre-emphasis 0.97 with left-edge replication:
                            //    y[0] = x[0] * (1 - 0.97), y[i] = x[i] - 0.97 * x[i - 1]
                            frameBuf.withUnsafeBufferPointer { xBuf in
                                let x = xBuf.baseAddress!
                                preEmphBuf.withUnsafeMutableBufferPointer { yBuf in
                                    let y = yBuf.baseAddress!
                                    y[0] = x[0] * (1.0 - preEmphasis)
                                    var negPre = -preEmphasis
                                    vDSP_vsma(
                                        x, 1, &negPre, x.advanced(by: 1), 1, y.advanced(by: 1), 1,
                                        vDSP_Length(frameLength - 1))
                                }
                            }
                            // 4. Hamming window
                            vDSP_vmul(preEmphBuf, 1, winBase, 1, &frameBuf, 1, frameLen)
                            // 5. Pack 400 real samples + 112 trailing zeros into even/odd split complex
                            //    (even indices 0..199 -> realp, odd indices 0..199 -> imagp, 200..255 -> 0)
                            let rPtr = realBuf.baseAddress!
                            let iPtr = imagBuf.baseAddress!
                            frameBuf.withUnsafeBufferPointer { fBuf in
                                fBuf.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: frameLength / 2) {
                                    cPtr in
                                    vDSP_ctoz(cPtr, 2, &split, 1, vDSP_Length(frameLength / 2))
                                }
                            }
                            vDSP_vclr(rPtr.advanced(by: frameLength / 2), 1, vDSP_Length(fftHalf - frameLength / 2))
                            vDSP_vclr(iPtr.advanced(by: frameLength / 2), 1, vDSP_Length(fftHalf - frameLength / 2))

                            // 6. 512-point forward real FFT (vDSP scales output by 2.0)
                            vDSP_fft_zrip(
                                tables.fftSetup, &split, 1, vDSP_Length(9), FFTDirection(kFFTDirection_Forward))

                            // 7. Unscaled DFT power spectrum = 0.25 * (re^2 + im^2)
                            let pOut = powerBase.advanced(by: frame * numBins)
                            let dc = rPtr[0]
                            let nyq = iPtr[0]
                            pOut[0] = 0.25 * dc * dc
                            pOut[fftHalf] = 0.25 * nyq * nyq
                            // Bins 1..255
                            vDSP_zvmags(&split, 1, pOut, 1, halfLen)
                            // Restore bin 0 (overwritten by zvmags with dc^2 + nyq^2) and scale bins 1..255 by 0.25
                            var quarter: Float = 0.25
                            vDSP_vsmul(
                                pOut.advanced(by: 1), 1, &quarter, pOut.advanced(by: 1), 1, vDSP_Length(fftHalf - 1))
                            pOut[0] = 0.25 * dc * dc
                        }
                    }
                }
            }
        }

        // 8. Matrix multiply: power [frames, 257] * melWeightsTransposed [257, 80] -> destination [frames, 80]
        power.withUnsafeBufferPointer { powerBuf in
            tables.melWeightsTransposed.withUnsafeBufferPointer { melBuf in
                vDSP_mmul(
                    powerBuf.baseAddress!, 1,
                    melBuf.baseAddress!, 1,
                    destination, 1,
                    vDSP_Length(frames),
                    vDSP_Length(numMelBins),
                    vDSP_Length(numBins)
                )
            }
        }

        // 9. Clamp to Float.ulpOfOne and apply natural log across all frames * 80 elements
        let totalElements = frames * numMelBins
        var floorVal = Float.ulpOfOne
        vDSP_vthr(destination, 1, &floorVal, destination, 1, vDSP_Length(totalElements))
        var count32 = Int32(totalElements)
        vvlogf(destination, destination, &count32)

        // 10. Subtract per-band mean across frames (each band has stride numMelBins = 80)
        let frameCountLen = vDSP_Length(frames)
        let stride = vDSP_Stride(numMelBins)
        for band in 0..<numMelBins {
            let col = destination.advanced(by: band)
            var bandMean: Float = 0
            vDSP_meanv(col, stride, &bandMean, frameCountLen)
            var negBandMean = -bandMean
            vDSP_vsadd(col, stride, &negBandMean, col, stride, frameCountLen)
        }
    }

    /// Convenience helper producing an exact `[1, frames, 80]` Float32 `MLMultiArray`
    /// for `EmbeddingUnpadded`.
    static func makeFeatureMultiArray(
        audioSource: AudioSampleSource,
        sampleRange: Range<Int>
    ) throws -> (features: MLMultiArray, frames: Int) {
        let count = sampleRange.count
        let frames = 1 + (count - frameLength) / frameShift
        var samples = [Float](repeating: 0, count: count)
        try samples.withUnsafeMutableBufferPointer { buf in
            try audioSource.copySamples(into: buf.baseAddress!, offset: sampleRange.lowerBound, count: count)
        }
        let features = try MLMultiArray(
            shape: [1, NSNumber(value: frames), NSNumber(value: numMelBins)], dataType: .float32)
        let dst = features.dataPointer.assumingMemoryBound(to: Float.self)
        samples.withUnsafeBufferPointer { buf in
            computeFeatures(samples: buf, into: dst)
        }
        return (features, frames)
    }
}
#endif
