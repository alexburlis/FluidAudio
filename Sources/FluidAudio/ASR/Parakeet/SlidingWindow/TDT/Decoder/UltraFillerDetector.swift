import CoreML
import Foundation

/// Ephemeral evidence from the joint inputs of a selected emission. A margin is not a probability.
struct UltraFillerSignal: Equatable, Sendable {
    enum Reading: Equatable, Sendable {
        case score(Float)
        case vocabularyBias
        case incompatible
    }

    let language: Language
    let reading: Reading
    var emission: UltraFillerEmission?

    // Only measured scores can qualify for removal.
    var score: Float {
        guard case .score(let value) = reading else { return .nan }
        return value
    }

    init(language: Language, score: Float) {
        self.language = language
        self.reading = .score(score)
    }

    init(language: Language, reading: Reading) {
        self.language = language
        self.reading = reading
    }
}

/// A linear readout of Ultra's encoder and predictor. Reads the prepared inputs at the instant
/// a token is accepted. Never changes the token, its probability, or the next predictor state.
struct UltraFillerDetector {
    let language: Language

    func emission(
        tokenID: Int, confidence: Float, biased: Bool, encoder: MLMultiArray, predictor: MLMultiArray
    ) -> UltraFillerSignal? {
        guard let scope = UltraFillerRemoval.scope, language == .english, scope.request.language == language
        else { return nil }
        let signal = biased ? nil : self.signal(encoder: encoder, predictor: predictor)
        let reading =
            signal
            ?? UltraFillerSignal(
                language: language, reading: biased ? .vocabularyBias : .incompatible)
        return reading.bound(to: scope, tokenID: tokenID, confidence: confidence)
    }

    func signal(encoder: MLMultiArray, predictor: MLMultiArray) -> UltraFillerSignal? {
        let weights = UltraFillerWeights.coefficients
        guard weights.count == 1664,
            let acoustic = dot(encoder, weights: weights.prefix(1024)),
            let history = dot(predictor, weights: weights.suffix(640))
        else { return nil }

        let score = acoustic + history + UltraFillerWeights.intercept
        return UltraFillerSignal(language: language, score: score)
    }

    /// Aligned Core ML tensors can have padding between channels. Never read or score that padding.
    private func dot(_ input: MLMultiArray, weights: ArraySlice<Float>) -> Float? {
        guard input.dataType == .float32, input.shape.map(\.intValue) == [1, weights.count, 1] else { return nil }
        return input.withUnsafeBufferPointer(ofType: Float.self) { buffer -> Float? in
            let strides = input.strides
            guard strides.count == 3, buffer.count > 0 else { return nil }
            let step = strides[1].intValue
            guard step > 0, step <= (buffer.count - 1) / (weights.count - 1) else { return nil }
            var sum: Float = 0
            for (index, weight) in weights.enumerated() {
                sum += buffer[index * step] * weight
            }
            return sum
        }
    }
}
