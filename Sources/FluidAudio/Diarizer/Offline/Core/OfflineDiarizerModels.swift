#if Diarizer
@preconcurrency import CoreML
import Foundation
import OSLog

@available(macOS 14.0, iOS 17.0, *)
public struct OfflineDiarizerModels: Sendable {
    public let segmentationModel: MLModel
    public let fbankModel: MLModel
    public let embeddingModel: MLModel
    public let speechComponentEmbeddingModel: MLModel?
    public let pldaRhoModel: MLModel
    public let pldaPsi: [Double]

    public let compilationDuration: TimeInterval

    /// Individual CoreML bundles loaded for offline speaker diarization.
    public enum Component: String, CaseIterable, Sendable {
        case segmentation
        case fbank
        case embedding
        case pldaRho

        public var fileName: String {
            switch self {
            case .segmentation: return ModelNames.OfflineDiarizer.segmentationPath
            case .fbank: return ModelNames.OfflineDiarizer.fbankPath
            case .embedding: return ModelNames.OfflineDiarizer.embeddingPath
            case .pldaRho: return ModelNames.OfflineDiarizer.pldaRhoPath
            }
        }
    }

    private static let logger = AppLogger(category: "OfflineDiarizerModels")

    /// Decode the PLDA `psi` diagonal vector from `plda-parameters.json` located inside
    /// `directory` (or one of the legacy speaker-diarization subdirectories beneath it).
    public static func loadPLDAPsi(from directory: URL) throws -> [Double] {
        let candidatePaths = [
            directory.appendingPathComponent("plda-parameters.json", isDirectory: false),
            directory.appendingPathComponent("speaker-diarization/plda-parameters.json", isDirectory: false),
            directory.appendingPathComponent("speaker-diarization-coreml/plda-parameters.json", isDirectory: false),
            directory.appendingPathComponent("speaker-diarization-offline/plda-parameters.json", isDirectory: false),
        ]
        guard let parametersURL = candidatePaths.first(where: { FileManager.default.fileExists(atPath: $0.path) })
        else {
            throw OfflineDiarizationError.processingFailed("PLDA parameters file not found in \(directory.path)")
        }

        let data = try Data(contentsOf: parametersURL)
        let jsonObject = try JSONSerialization.jsonObject(with: data, options: [])
        guard
            let root = jsonObject as? [String: Any],
            let tensors = root["tensors"] as? [String: Any],
            let psiInfo = tensors["psi"] as? [String: Any],
            let base64 = psiInfo["data_base64"] as? String,
            let decoded = Data(base64Encoded: base64, options: [.ignoreUnknownCharacters])
        else {
            throw OfflineDiarizationError.processingFailed("Failed to decode PLDA psi parameters")
        }

        let floatSize = MemoryLayout<Float>.size
        guard !decoded.isEmpty, decoded.count % floatSize == 0 else {
            throw OfflineDiarizationError.processingFailed("PLDA psi tensor has invalid byte length \(decoded.count)")
        }
        let floatCount = decoded.count / floatSize

        var floats = [Float](repeating: 0, count: floatCount)
        _ = floats.withUnsafeMutableBytes { destination in
            decoded.copyBytes(to: destination)
        }

        return floats.map { Double($0) }
    }

    public init(
        segmentationModel: MLModel,
        fbankModel: MLModel,
        embeddingModel: MLModel,
        pldaRhoModel: MLModel,
        pldaPsi: [Double],
        compilationDuration: TimeInterval,
        speechComponentEmbeddingModel: MLModel? = nil
    ) {
        self.segmentationModel = segmentationModel
        self.fbankModel = fbankModel
        self.embeddingModel = embeddingModel
        self.speechComponentEmbeddingModel = speechComponentEmbeddingModel
        self.pldaRhoModel = pldaRhoModel
        self.pldaPsi = pldaPsi
        self.compilationDuration = compilationDuration
    }

    public static func defaultModelsDirectory() -> URL {
        MLModelConfigurationUtils.defaultModelsDirectory()
    }

    /// Load compiled offline diarization CoreML bundles and PLDA `psi` parameters directly from
    /// a local repository directory without contacting HuggingFace or `ModelHub`.
    ///
    /// - Parameters:
    ///   - directory: Directory containing `Segmentation.mlmodelc`, `FBank.mlmodelc`,
    ///     `Embedding.mlmodelc`, `PldaRho.mlmodelc`, and `plda-parameters.json`.
    ///   - configuration: Configuration for segmentation, embedding, and PLDA-rho models.
    ///     Defaults to `MLModelConfigurationUtils.defaultConfiguration(computeUnits: .cpuAndNeuralEngine)`.
    ///   - fbankConfiguration: Configuration for `FBank.mlmodelc`.
    ///     Defaults to `MLModelConfigurationUtils.defaultConfiguration(computeUnits: .cpuOnly)`.
    ///   - speechComponentEmbeddingModel: Optional secondary speech-component embedding model.
    ///   - loadModel: Optional custom loader hook `(Component, URL, MLModelConfiguration) throws -> MLModel`
    ///     for wrapping individual `MLModel(contentsOf:configuration:)` calls (for example, diagnostics).
    /// - Returns: Loaded `OfflineDiarizerModels` instance.
    public static func loadLocal(
        from directory: URL,
        configuration: MLModelConfiguration? = nil,
        fbankConfiguration: MLModelConfiguration? = nil,
        speechComponentEmbeddingModel: MLModel? = nil,
        loadModel: ((Component, URL, MLModelConfiguration) throws -> MLModel)? = nil
    ) throws -> OfflineDiarizerModels {
        let loadStart = Date()
        let inferenceConfig =
            configuration ?? MLModelConfigurationUtils.defaultConfiguration(computeUnits: .cpuAndNeuralEngine)
        let fbankConfig =
            fbankConfiguration ?? MLModelConfigurationUtils.defaultConfiguration(computeUnits: .cpuOnly)
        let loader: (Component, URL, MLModelConfiguration) throws -> MLModel =
            loadModel ?? { _, url, config in
                try MLModel(contentsOf: url, configuration: config)
            }

        func loadComponent(_ component: Component, config: MLModelConfiguration) throws -> MLModel {
            let modelURL = directory.appendingPathComponent(component.fileName, isDirectory: true)
            guard FileManager.default.fileExists(atPath: modelURL.path) else {
                throw OfflineDiarizationError.modelNotLoaded(component.fileName)
            }
            return try loader(component, modelURL, config)
        }

        let segmentation = try loadComponent(.segmentation, config: inferenceConfig)
        let fbank = try loadComponent(.fbank, config: fbankConfig)
        let embedding = try loadComponent(.embedding, config: inferenceConfig)
        let pldaRho = try loadComponent(.pldaRho, config: inferenceConfig)
        let pldaPsi = try loadPLDAPsi(from: directory)

        let compilationDuration = Date().timeIntervalSince(loadStart)
        return OfflineDiarizerModels(
            segmentationModel: segmentation,
            fbankModel: fbank,
            embeddingModel: embedding,
            pldaRhoModel: pldaRho,
            pldaPsi: pldaPsi,
            compilationDuration: compilationDuration,
            speechComponentEmbeddingModel: speechComponentEmbeddingModel
        )
    }

    public static func load(
        from directory: URL? = nil,
        configuration: MLModelConfiguration? = nil,
        progressHandler: ProgressHandler? = nil
    ) async throws -> OfflineDiarizerModels {
        let modelsDirectory = directory ?? defaultModelsDirectory()
        let logger = Self.logger
        logger.info("Loading offline diarization models from \(modelsDirectory.path)")

        let loadStart = Date()
        // Honor the caller's requested compute units for the segmentation/embedding/PLDA
        // models; default to `.all` when no configuration is supplied. The fbank model
        // stays `.cpuOnly` regardless (below) since it runs faster on CPU.
        let inferenceComputeUnits: MLComputeUnits = configuration?.computeUnits ?? .all

        let segmentationAndEmbeddingNames: [String] = [
            ModelNames.OfflineDiarizer.segmentationPath,
            ModelNames.OfflineDiarizer.embeddingPath,
            ModelNames.OfflineDiarizer.pldaRhoPath,
        ]

        let segmentationEmbeddingModels = try await ModelHub.loadModels(
            .diarizer,
            modelNames: segmentationAndEmbeddingNames,
            directory: modelsDirectory,
            computeUnits: inferenceComputeUnits,
            variant: "offline",
            progressHandler: progressHandler
        )

        guard let segmentation = segmentationEmbeddingModels[ModelNames.OfflineDiarizer.segmentationPath] else {
            throw OfflineDiarizationError.modelNotLoaded(ModelNames.OfflineDiarizer.segmentation)
        }
        guard let embedding = segmentationEmbeddingModels[ModelNames.OfflineDiarizer.embeddingPath] else {
            throw OfflineDiarizationError.modelNotLoaded(ModelNames.OfflineDiarizer.embedding)
        }
        guard let plda = segmentationEmbeddingModels[ModelNames.OfflineDiarizer.pldaRhoPath] else {
            throw OfflineDiarizationError.modelNotLoaded(ModelNames.OfflineDiarizer.pldaRho)
        }

        // CPU is fastest for FBank. On macOS 14 this is the crash-prone BNNS
        // path (#878); whether FBank is the faulting prediction is unconfirmed —
        // the #878 harness reports no crash under GPU-enabled routing even though
        // FBank stays pinned here.
        let fbankComputeUnits: MLComputeUnits = .cpuOnly
        let fbankModels = try await ModelHub.loadModels(
            .diarizer,
            modelNames: [ModelNames.OfflineDiarizer.fbankPath],
            directory: modelsDirectory,
            computeUnits: fbankComputeUnits,
            variant: "offline",
            progressHandler: progressHandler
        )
        guard let fbank = fbankModels[ModelNames.OfflineDiarizer.fbankPath] else {
            throw OfflineDiarizationError.modelNotLoaded(ModelNames.OfflineDiarizer.fbank)
        }

        let pldaPsi = try loadPLDAPsi(from: modelsDirectory)
        let compilationDuration = Date().timeIntervalSince(loadStart)
        let compileString = String(format: "%.3f", compilationDuration)
        logger.info(
            "Offline diarization models ready (compile: \(compileString)s, computeUnits: segmentation/embedding/plda=\(inferenceComputeUnits.label), fbank=\(fbankComputeUnits.label))"
        )

        return OfflineDiarizerModels(
            segmentationModel: segmentation,
            fbankModel: fbank,
            embeddingModel: embedding,
            pldaRhoModel: plda,
            pldaPsi: pldaPsi,
            compilationDuration: compilationDuration
        )
    }
}

extension MLComputeUnits {
    fileprivate var label: String {
        switch self {
        case .cpuOnly:
            return ".cpuOnly"
        case .cpuAndGPU:
            return ".cpuAndGPU"
        case .cpuAndNeuralEngine:
            return ".cpuAndNeuralEngine"
        case .all:
            return ".all"
        @unknown default:
            return ".unknown"
        }
    }
}
#endif
