@preconcurrency import CoreML
import Foundation

extension AsrManager {

    /// How the model is told where the audio ends inside the padded input.
    ///
    /// The empty set is the normal path. The flags are recovery perturbations
    /// for a window the model decodes to nothing although it carries speech
    /// (#909): Parakeet TDT v3 has input cuts on which the joint never beats
    /// blank — the fp16 MLX port blanks on the same cuts, so this is the model,
    /// not quantization — and the output is on a knife edge with respect to the
    /// length inputs. Declaring the zero padding valid to the encoder
    /// (`encoderFull`), or to the preprocessor (`preprocessorFull`), or
    /// declaring the audio 0.2 s shorter with that tail silenced (`trimmedTail`),
    /// each flip cuts the others do not, while a good cut is never touched (the
    /// ladder runs only after an empty decode, and the decoder still stops at
    /// the real frames). Every suspicious window gets the whole ladder: a
    /// reduced ladder would lose for good a one-off cut that only a later
    /// policy flips, and nothing cheaper than the model itself tells speech
    /// from music or noise here, so non-speech audio pays up to five extra
    /// passes per window (measured on MUSAN music: see LongTranscription.md).
    struct InferenceLengthPolicy: OptionSet, CustomStringConvertible {
        let rawValue: Int
        static let encoderFull = InferenceLengthPolicy(rawValue: 1)
        static let preprocessorFull = InferenceLengthPolicy(rawValue: 2)
        static let trimmedTail = InferenceLengthPolicy(rawValue: 4)
        var description: String {
            var parts: [String] = []
            if contains(.encoderFull) { parts.append("encoderFull") }
            if contains(.preprocessorFull) { parts.append("preprocessorFull") }
            if contains(.trimmedTail) { parts.append("trimmedTail") }
            return parts.isEmpty ? "actual" : parts.joined(separator: "+")
        }
    }

    /// Audio declared absent by `.trimmedTail` (0.2 s).
    static let trimmedTailSamples = ASRConstants.sampleRate / 5
    /// The recovery ladder, in the order it is tried. Trimming costs the final
    /// 0.2 s (covered by the next window's overlap everywhere but at the very
    /// end of a stream), so it comes last, alone and combined.
    static let emptyDecodeRecoveryPolicies: [InferenceLengthPolicy] = [
        .encoderFull, .preprocessorFull, .trimmedTail, [.trimmedTail, .encoderFull], [.trimmedTail, .preprocessorFull],
    ]

    /// Minimum audio behind an empty decode before recovery is attempted (2 s),
    /// and the RMS below which a window counts as silence (about −50 dBFS).
    static let emptyDecodeRecoveryMinimumSamples = 2 * ASRConstants.sampleRate
    static let emptyDecodeRecoveryMinimumRMS: Float = 0.003

    /// Mean token confidence a recovered hypothesis must reach to replace the
    /// empty decode, and the minimum token count. Genuine recoveries of the
    /// reproduced cuts score 0.89–0.93 over 33–62 tokens; the energy gate is a
    /// non-silence test, so a window of music or noise can reach the ladder,
    /// and what the perturbations coax out of it must not be accepted blindly.
    static let emptyDecodeRecoveryMinimumConfidence: Float = 0.7
    static let emptyDecodeRecoveryMinimumTokens = 2
    /// A decode that produced nothing at all — not even tokens suppressed
    /// before a streaming re-decode cutoff. A window whose only tokens were
    /// suppressed decoded fine; its new audio simply had no speech, and the
    /// suppressed tokens are seam evidence that must not be discarded. Pure.
    static func isWholeWindowBlank(_ hypothesis: TdtHypothesis) -> Bool {
        hypothesis.ySequence.isEmpty && hypothesis.suppressedTokens.isEmpty
    }

    /// Whether a recovered hypothesis is credible enough to replace an empty
    /// decode: enough tokens, and a mean confidence a hallucination on noise
    /// does not reach. Pure.
    static func recoveryIsCredible(_ hypothesis: TdtHypothesis) -> Bool {
        let confidences = hypothesis.tokenConfidences
        guard hypothesis.ySequence.count >= emptyDecodeRecoveryMinimumTokens, !confidences.isEmpty else {
            return false
        }
        return confidences.reduce(0, +) / Float(confidences.count) >= emptyDecodeRecoveryMinimumConfidence
    }

    /// Whether an empty decode of `samples[0..<actualLength]` deserves a retry:
    /// enough audio, and not silence. Pure.
    static func shouldRecoverEmptyDecode(samples: [Float], actualLength: Int) -> Bool {
        let length = min(actualLength, samples.count)
        guard length >= emptyDecodeRecoveryMinimumSamples else { return false }
        var energy: Double = 0
        samples.withUnsafeBufferPointer { buffer in
            for index in 0..<length { energy += Double(buffer[index] * buffer[index]) }
        }
        return (energy / Double(length)).squareRoot() >= Double(emptyDecodeRecoveryMinimumRMS)
    }

    internal func executeMLInferenceWithTimings(
        _ paddedAudio: [Float],
        originalLength: Int? = nil,
        actualAudioFrames: Int? = nil,
        decoderState: inout TdtDecoderState,
        contextFrameAdjustment: Int = 0,
        isLastChunk: Bool = false,
        flushPendingTokens: Bool? = nil,
        globalFrameOffset: Int = 0,
        language: Language? = nil,
        emitTokensAfterGlobalFrame: Int? = nil,
        initialTimeIndexOverride: Int? = nil
    ) async throws -> (hypothesis: TdtHypothesis, encoderSequenceLength: Int) {
        let result = try await executeMLInference(
            paddedAudio,
            originalLength: originalLength,
            actualAudioFrames: actualAudioFrames,
            decoderState: &decoderState,
            contextFrameAdjustment: contextFrameAdjustment,
            isLastChunk: isLastChunk,
            flushPendingTokens: flushPendingTokens,
            globalFrameOffset: globalFrameOffset,
            language: language,
            emitTokensAfterGlobalFrame: emitTokensAfterGlobalFrame,
            initialTimeIndexOverride: initialTimeIndexOverride,
            includeEncoderOutput: false
        )
        return (result.hypothesis, result.encoderSequenceLength)
    }

    internal func executeMLInferenceWithLocalEncoderOutput(
        _ paddedAudio: [Float],
        originalLength: Int? = nil,
        actualAudioFrames: Int? = nil,
        decoderState: inout TdtDecoderState,
        contextFrameAdjustment: Int = 0,
        isLastChunk: Bool = false,
        flushPendingTokens: Bool? = nil,
        globalFrameOffset: Int = 0,
        language: Language? = nil,
        emitTokensAfterGlobalFrame: Int? = nil,
        initialTimeIndexOverride: Int? = nil
    ) async throws -> (
        hypothesis: TdtHypothesis,
        encoderSequenceLength: Int,
        encoderOutput: MLMultiArray?
    ) {
        try await executeMLInference(
            paddedAudio,
            originalLength: originalLength,
            actualAudioFrames: actualAudioFrames,
            decoderState: &decoderState,
            contextFrameAdjustment: contextFrameAdjustment,
            isLastChunk: isLastChunk,
            flushPendingTokens: flushPendingTokens,
            globalFrameOffset: globalFrameOffset,
            language: language,
            emitTokensAfterGlobalFrame: emitTokensAfterGlobalFrame,
            initialTimeIndexOverride: initialTimeIndexOverride,
            includeEncoderOutput: true
        )
    }

    /// Runs the decode once and, when a window that carries speech decodes to
    /// nothing, retries it through the length-perturbation ladder (#909).
    private func executeMLInference(
        _ paddedAudio: [Float],
        originalLength: Int?,
        actualAudioFrames: Int?,
        decoderState: inout TdtDecoderState,
        contextFrameAdjustment: Int,
        isLastChunk: Bool,
        flushPendingTokens: Bool?,
        globalFrameOffset: Int,
        language: Language?,
        emitTokensAfterGlobalFrame: Int?,
        initialTimeIndexOverride: Int?,
        includeEncoderOutput: Bool
    ) async throws -> (
        hypothesis: TdtHypothesis,
        encoderSequenceLength: Int,
        encoderOutput: MLMultiArray?
    ) {
        let audioLength = originalLength ?? paddedAudio.count
        // Demonstrated on parakeet-tdt-0.6b-v3 only; the other models keep the
        // plain path until a blank of theirs is reproduced.
        let recoverable =
            asrModels?.version.isV3Family == true
            && Self.shouldRecoverEmptyDecode(samples: paddedAudio, actualLength: audioLength)
        // The decode mutates the state; keep a copy so a retry starts where the
        // first attempt did.
        let entryState = recoverable ? try TdtDecoderState(from: decoderState) : nil

        let result = try await runInference(
            paddedAudio, originalLength: originalLength, actualAudioFrames: actualAudioFrames,
            lengthPolicy: [], decoderState: &decoderState,
            contextFrameAdjustment: contextFrameAdjustment, isLastChunk: isLastChunk,
            flushPendingTokens: flushPendingTokens,
            globalFrameOffset: globalFrameOffset, language: language,
            emitTokensAfterGlobalFrame: emitTokensAfterGlobalFrame,
            initialTimeIndexOverride: initialTimeIndexOverride,
            includeEncoderOutput: includeEncoderOutput)
        guard Self.isWholeWindowBlank(result.hypothesis), let entryState else { return result }

        for policy in Self.emptyDecodeRecoveryPolicies {
            var retryState = try TdtDecoderState(from: entryState)
            let retry = try await runInference(
                paddedAudio, originalLength: originalLength, actualAudioFrames: actualAudioFrames,
                lengthPolicy: policy, decoderState: &retryState,
                contextFrameAdjustment: contextFrameAdjustment, isLastChunk: isLastChunk,
                flushPendingTokens: flushPendingTokens,
                globalFrameOffset: globalFrameOffset, language: language,
                emitTokensAfterGlobalFrame: emitTokensAfterGlobalFrame,
                initialTimeIndexOverride: initialTimeIndexOverride,
                includeEncoderOutput: includeEncoderOutput)
            guard Self.recoveryIsCredible(retry.hypothesis) else { continue }
            logger.info(
                "Empty decode of \(String(format: "%.1f", Double(audioLength) / Double(ASRConstants.sampleRate))) s of speech recovered with the \(String(describing: policy)) length policy (#909): \(retry.hypothesis.ySequence.count) tokens"
            )
            decoderState = retryState
            return retry
        }
        return result
    }

    private func runInference(
        _ paddedAudio: [Float],
        originalLength: Int?,
        actualAudioFrames: Int?,
        lengthPolicy: InferenceLengthPolicy,
        decoderState: inout TdtDecoderState,
        contextFrameAdjustment: Int,
        isLastChunk: Bool,
        flushPendingTokens: Bool?,
        globalFrameOffset: Int,
        language: Language?,
        emitTokensAfterGlobalFrame: Int?,
        initialTimeIndexOverride: Int?,
        includeEncoderOutput: Bool
    ) async throws -> (
        hypothesis: TdtHypothesis,
        encoderSequenceLength: Int,
        encoderOutput: MLMultiArray?
    ) {
        let fullLength = originalLength ?? paddedAudio.count
        // `.trimmedTail`: declare the audio 0.2 s shorter on a frame boundary and
        // silence the trimmed samples too — the declared length alone leaves
        // their mel frames in the input, and the cut does not flip.
        let trimmedLength =
            max(Self.emptyDecodeRecoveryMinimumSamples, fullLength - Self.trimmedTailSamples)
            / ASRConstants.samplesPerEncoderFrame * ASRConstants.samplesPerEncoderFrame
        let effectiveLength = lengthPolicy.contains(.trimmedTail) ? trimmedLength : fullLength
        var inputAudio = paddedAudio
        if lengthPolicy.contains(.trimmedTail), effectiveLength < inputAudio.count {
            for index in effectiveLength..<min(inputAudio.count, fullLength) {
                inputAudio[index] = 0
            }
        }
        let declaredLength: Int? = lengthPolicy.contains(.preprocessorFull) ? nil : effectiveLength
        let preprocessorInput = try await preparePreprocessorInput(inputAudio, actualLength: declaredLength)
        let preprocessorAudioArray = preprocessorInput.featureValue(for: "audio_signal")?.multiArrayValue
        do {
            guard let preprocessorModel = preprocessorModel else {
                throw ASRError.notInitialized
            }
            try Task.checkCancellation()
            let preprocessorOutput = try await preprocessorModel.compatPrediction(
                from: preprocessorInput,
                options: predictionOptions
            )
            let encoderOutputProvider: MLFeatureProvider
            if let defaultEncoder = encoderModel {
                // Split frontend: run separate encoder — the smallest ladder
                // function that holds the window's mel frames, else the
                // full-shape model.
                let melFrames =
                    preprocessorOutput.featureValue(for: "mel_length")?.multiArrayValue?[0].intValue ?? Int.max
                let function = encoderLadder.first { $0.melFrames >= melFrames }
                let encoderModel = function?.model ?? defaultEncoder
                var encoderInput = try prepareEncoderInput(
                    encoder: encoderModel,
                    preprocessorOutput: preprocessorOutput,
                    originalInput: preprocessorInput
                )
                if let function {
                    encoderInput = try Self.slicingMel(encoderInput, toFrames: function.melFrames)
                }
                if lengthPolicy.contains(.encoderFull) {
                    encoderInput = try Self.declaringFullMelLength(encoderInput)
                }
                try Task.checkCancellation()
                encoderOutputProvider = try await encoderModel.compatPrediction(
                    from: encoderInput,
                    options: predictionOptions
                )
            } else {
                // Fused frontend: preprocessor output already contains encoder features
                encoderOutputProvider = preprocessorOutput
            }
            let rawEncoderOutput = try extractFeatureValue(
                from: encoderOutputProvider, key: "encoder", errorMessage: "Invalid encoder output")
            let encoderLength = try extractFeatureValue(
                from: encoderOutputProvider, key: "encoder_length",
                errorMessage: "Invalid encoder output length")
            let encoderSequenceLength = encoderLength[0].intValue
            // Calculate actual audio frames if not provided using shared constants
            let actualFrames =
                lengthPolicy.contains(.trimmedTail)
                ? ASRConstants.calculateEncoderFrames(from: effectiveLength)
                : actualAudioFrames ?? ASRConstants.calculateEncoderFrames(from: fullLength)
            let hypothesis = try await tdtDecodeWithTimings(
                encoderOutput: rawEncoderOutput,
                encoderSequenceLength: encoderSequenceLength,
                actualAudioFrames: actualFrames,
                originalAudioSamples: inputAudio,
                decoderState: &decoderState,
                contextFrameAdjustment: contextFrameAdjustment,
                isLastChunk: isLastChunk,
                flushPendingTokens: flushPendingTokens,
                globalFrameOffset: globalFrameOffset,
                language: language,
                emitTokensAfterGlobalFrame: emitTokensAfterGlobalFrame,
                initialTimeIndexOverride: initialTimeIndexOverride
            )
            if let preprocessorAudioArray {
                await sharedMLArrayCache.returnArray(preprocessorAudioArray)
            }

            return (
                hypothesis,
                encoderSequenceLength,
                includeEncoderOutput ? rawEncoderOutput : nil
            )
        } catch {
            if let preprocessorAudioArray {
                await sharedMLArrayCache.returnArray(preprocessorAudioArray)
            }
            throw error
        }
    }

    internal func computeCtcHeadLogProbs(
        encoderOutput: MLMultiArray,
        audioSampleCount: Int
    ) async throws -> (logProbs: [[Float]], frameDuration: Double) {
        guard let models = asrModels else {
            throw ASRError.notInitialized
        }
        guard models.version == .tdtCtc110m else {
            throw ASRError.processingFailed("CTC-head rescoring requires TDT-CTC-110M")
        }
        guard let ctcHead = models.ctcHead else {
            throw ASRError.processingFailed("CTC-head model unavailable for TDT-CTC-110M")
        }

        let input = try MLDictionaryFeatureProvider(dictionary: [
            "encoder_output": MLFeatureValue(multiArray: encoderOutput)
        ])
        let output = try await ctcHead.compatPrediction(
            from: input,
            options: predictionOptions
        )
        guard let logits = output.featureValue(for: "ctc_logits")?.multiArrayValue else {
            let available = output.featureNames.sorted().joined(separator: ", ")
            throw ASRError.processingFailed(
                "Missing ctc_logits from CTC head output. Available outputs: \(available)"
            )
        }

        let allLogProbs = try Self.ctcHeadLogProbs(from: logits, blankId: models.version.blankId)
        guard !allLogProbs.isEmpty else { return ([], 0) }

        let sampleCount = min(max(audioSampleCount, 0), ASRConstants.maxModelSamples)
        let samplesPerFrame = Double(ASRConstants.maxModelSamples) / Double(allLogProbs.count)
        let validFrames = Int(ceil(Double(sampleCount) / samplesPerFrame))
        let frameCount = max(1, min(validFrames, allLogProbs.count))
        let trimmed = Array(allLogProbs.prefix(frameCount))
        let frameDuration =
            Double(sampleCount) / Double(frameCount) / Double(ASRConstants.sampleRate)
        return (trimmed, frameDuration)
    }

    static func ctcHeadLogProbs(
        from output: MLMultiArray,
        blankId: Int
    ) throws -> [[Float]] {
        let rank = output.shape.count
        guard rank == 3 || rank == 4 else {
            throw ASRError.processingFailed("Unexpected CTC output rank: \(output.shape)")
        }

        let timeSteps: Int
        let vocabularySize: Int
        let timeStride: Int
        let tokenStride: Int
        if rank == 3 {
            timeSteps = output.shape[1].intValue
            vocabularySize = output.shape[2].intValue
            timeStride = output.strides[1].intValue
            tokenStride = output.strides[2].intValue
        } else {
            vocabularySize = output.shape[1].intValue
            timeSteps = output.shape[3].intValue
            tokenStride = output.strides[1].intValue
            timeStride = output.strides[3].intValue
        }
        guard timeSteps > 0, vocabularySize > 0 else { return [] }

        let invTemperature = 1.0 / ContextBiasingConstants.ctcTemperature
        let blankBias = ContextBiasingConstants.blankBias
        var result = [[Float]]()
        result.reserveCapacity(timeSteps)

        let rawPtr = output.dataPointer
        let dataType = output.dataType
        var logits = [Float](repeating: 0, count: vocabularySize)

        for time in 0..<timeSteps {
            let timeBase = time * timeStride
            var maximum = -Float.infinity

            switch dataType {
            case .float32:
                let ptr = rawPtr.assumingMemoryBound(to: Float.self)
                for token in 0..<vocabularySize {
                    let value = ptr[timeBase + token * tokenStride] * invTemperature
                    logits[token] = value
                    if value > maximum { maximum = value }
                }
            case .float16:
                let ptr = rawPtr.assumingMemoryBound(to: UInt16.self)
                for token in 0..<vocabularySize {
                    let value = Float16Conversion.toFloat32(ptr[timeBase + token * tokenStride]) * invTemperature
                    logits[token] = value
                    if value > maximum { maximum = value }
                }
            case .float64:
                let ptr = rawPtr.assumingMemoryBound(to: Double.self)
                for token in 0..<vocabularySize {
                    let value = Float(ptr[timeBase + token * tokenStride]) * invTemperature
                    logits[token] = value
                    if value > maximum { maximum = value }
                }
            default:
                for token in 0..<vocabularySize {
                    let index: [NSNumber] =
                        rank == 3
                        ? [0, NSNumber(value: time), NSNumber(value: token)]
                        : [0, NSNumber(value: token), 0, NSNumber(value: time)]
                    let value = output[index].floatValue * invTemperature
                    logits[token] = value
                    if value > maximum { maximum = value }
                }
            }

            if !maximum.isFinite {
                maximum = 0
            }
            var expSum: Float = 0
            for token in 0..<vocabularySize {
                expSum += expf(logits[token] - maximum)
            }
            let logSum = logf(expSum)
            var row = [Float](repeating: 0, count: vocabularySize)
            for token in 0..<vocabularySize {
                row[token] = (logits[token] - maximum) - logSum
            }
            if blankBias != 0, row.indices.contains(blankId) {
                row[blankId] -= blankBias
            }
            result.append(row)
        }

        return result
    }

    /// The encoder input with `mel_length` set to the padded mel frame count,
    /// so the encoder treats the zero padding as valid audio (the
    /// `.encoderFull` recovery policy). Inputs without `mel`/`mel_length`
    /// (fused frontends) are returned unchanged.
    static func declaringFullMelLength(_ input: MLFeatureProvider) throws -> MLFeatureProvider {
        guard let mel = input.featureValue(for: "mel")?.multiArrayValue,
            let melLength = input.featureValue(for: "mel_length")?.multiArrayValue, mel.shape.count == 3
        else { return input }
        let full = try MLMultiArray(shape: melLength.shape, dataType: melLength.dataType)
        full[0] = NSNumber(value: mel.shape[2].intValue)
        var features: [String: MLFeatureValue] = [:]
        for name in input.featureNames {
            features[name] = input.featureValue(for: name)
        }
        features["mel_length"] = MLFeatureValue(multiArray: full)
        return try MLDictionaryFeatureProvider(dictionary: features)
    }

    /// The encoder input with `mel` cut to its first `frames` frames, for a
    /// ladder function shorter than the preprocessor's 15 s shape. The
    /// preprocessor zero-pads beyond `mel_length`, so the dropped frames are
    /// padding the function would have masked anyway. Inputs whose `mel`
    /// already has `frames` frames (or no `mel`) are returned unchanged.
    static func slicingMel(_ input: MLFeatureProvider, toFrames frames: Int) throws -> MLFeatureProvider {
        guard let mel = input.featureValue(for: "mel")?.multiArrayValue, mel.shape.count == 3,
            mel.shape[2].intValue != frames
        else { return input }
        let channels = mel.shape[1].intValue
        guard mel.shape[0].intValue == 1, frames <= mel.shape[2].intValue, mel.dataType == .float32 else {
            throw ASRError.processingFailed(
                "Cannot slice mel \(mel.shape) of type \(mel.dataType.rawValue) to \(frames) frames")
        }
        let sliced = try MLMultiArray(
            shape: [1, NSNumber(value: channels), NSNumber(value: frames)], dataType: .float32)
        let source = mel.dataPointer.assumingMemoryBound(to: Float.self)
        let destination = sliced.dataPointer.assumingMemoryBound(to: Float.self)
        let sourceChannelStride = mel.strides[1].intValue
        let sourceFrameStride = mel.strides[2].intValue
        for channel in 0..<channels {
            let row = source + channel * sourceChannelStride
            let out = destination + channel * frames
            if sourceFrameStride == 1 {
                out.update(from: row, count: frames)
            } else {
                for frame in 0..<frames {
                    out[frame] = row[frame * sourceFrameStride]
                }
            }
        }
        var features: [String: MLFeatureValue] = [:]
        for name in input.featureNames {
            features[name] = input.featureValue(for: name)
        }
        features["mel"] = MLFeatureValue(multiArray: sliced)
        return try MLDictionaryFeatureProvider(dictionary: features)
    }

    private func prepareEncoderInput(
        encoder: MLModel,
        preprocessorOutput: MLFeatureProvider,
        originalInput: MLFeatureProvider
    ) throws -> MLFeatureProvider {
        let inputDescriptions = encoder.modelDescription.inputDescriptionsByName

        let missingNames = inputDescriptions.keys.filter { name in
            preprocessorOutput.featureValue(for: name) == nil
        }

        if missingNames.isEmpty {
            return preprocessorOutput
        }

        var features: [String: MLFeatureValue] = [:]

        for name in inputDescriptions.keys {
            if let value = preprocessorOutput.featureValue(for: name) {
                features[name] = value
                continue
            }

            if let fallback = originalInput.featureValue(for: name) {
                features[name] = fallback
                continue
            }

            let availableInputs = preprocessorOutput.featureNames.sorted().joined(separator: ", ")
            let fallbackInputs = originalInput.featureNames.sorted().joined(separator: ", ")
            throw ASRError.processingFailed(
                "Missing required encoder input: \(name). Available inputs: \(availableInputs), "
                    + "fallback inputs: \(fallbackInputs)"
            )
        }

        return try MLDictionaryFeatureProvider(dictionary: features)
    }

    /// Align audio samples to encoder frame boundaries by zero-padding to the next frame boundary.
    /// Returns the aligned samples and the frame-aligned length.
    /// - Parameters:
    ///   - audioSamples: Raw audio samples
    ///   - allowAlignment: When false, skip alignment (e.g. when previous context exists)
    nonisolated internal func frameAlignedAudio(
        _ audioSamples: [Float], allowAlignment: Bool = true
    ) -> (samples: [Float], frameAlignedLength: Int) {
        let originalLength = audioSamples.count
        let frameAlignedCandidate =
            ((originalLength + ASRConstants.samplesPerEncoderFrame - 1)
                / ASRConstants.samplesPerEncoderFrame) * ASRConstants.samplesPerEncoderFrame
        if allowAlignment && frameAlignedCandidate > originalLength
            && frameAlignedCandidate <= ASRConstants.maxModelSamples
        {
            let aligned = audioSamples + Array(repeating: 0, count: frameAlignedCandidate - originalLength)
            return (aligned, frameAlignedCandidate)
        }
        return (audioSamples, originalLength)
    }

    nonisolated internal func padAudioIfNeeded(_ audioSamples: [Float], targetLength: Int) -> [Float] {
        guard audioSamples.count < targetLength else { return audioSamples }
        return audioSamples + Array(repeating: 0, count: targetLength - audioSamples.count)
    }

}
