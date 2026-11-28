import Foundation
import OSLog
import os

/// Lightweight logger that writes to Unified Logging and, optionally, to console.
/// Use this instead of `OSLog.Logger` so CLI runs can surface logs without `print`.
public struct AppLogger: Sendable {
    public enum Level: Int, Sendable, Comparable {
        case debug = 0
        case info
        case notice
        case warning
        case error
        case fault

        public static func < (lhs: Level, rhs: Level) -> Bool {
            lhs.rawValue < rhs.rawValue
        }
    }

    struct Configuration: Sendable, Equatable {
        var defaultSubsystem: String = "com.fluidinference"
        var minimumLevel: Level = .debug
        var mirrorsToConsole: Bool = false
    }

    private static let configuration = OSAllocatedUnfairLock(initialState: Configuration())

    private static func formatTimestamp(_ date: Date = Date()) -> String {
        let interval = date.timeIntervalSince1970
        var seconds = time_t(interval.rounded(.towardZero))
        var millis = Int(((interval - Double(seconds)) * 1000.0).rounded(.towardZero))
        if millis < 0 {
            seconds -= 1
            millis += 1000
        }
        var localTime = tm()
        localtime_r(&seconds, &localTime)
        return String(
            format: "%02d:%02d:%02d.%03d",
            localTime.tm_hour, localTime.tm_min, localTime.tm_sec, millis
        )
    }

    /// Default subsystem for all loggers in FluidAudio.
    /// Keep this consistent; categories should vary per component.
    /// Note: Set this before creating any logger instances.
    public static var defaultSubsystem: String {
        get { configuration.withLock { $0.defaultSubsystem } }
        set { configuration.withLock { $0.defaultSubsystem = newValue } }
    }

    /// Messages below this level are dropped from every sink (console and unified log).
    /// Defaults to `.debug`. Set once at startup, e.g. `.warning` to keep ASR debug
    /// lines that contain transcript text out of Debug-build output.
    public static var minimumLevel: Level {
        get { configuration.withLock { $0.minimumLevel } }
        set { configuration.withLock { $0.minimumLevel = newValue } }
    }

    /// When `false` (default), nothing is written to stderr; messages go to the unified log
    /// only (where interpolated strings are private unless a debugger is attached). CLI
    /// entry points can opt in by setting this to `true`.
    public static var mirrorsToConsole: Bool {
        get { configuration.withLock { $0.mirrorsToConsole } }
        set { configuration.withLock { $0.mirrorsToConsole = newValue } }
    }

    struct Route: Equatable {
        var osLog: Bool
        var console: Bool
    }

    static func route(for level: Level) -> Route {
        let config = configuration.withLock { $0 }
        guard level >= config.minimumLevel else { return Route(osLog: false, console: false) }
        #if DEBUG
        // Debug builds mirror everything to the console when console mirroring is enabled.
        return config.mirrorsToConsole ? Route(osLog: false, console: true) : Route(osLog: true, console: false)
        #else
        return Route(osLog: true, console: config.mirrorsToConsole && level >= .warning)
        #endif
    }

    private let osLogger: Logger
    private let subsystem: String
    private let category: String

    /// Designated initializer allowing a custom subsystem if needed.
    public init(subsystem: String, category: String) {
        self.osLogger = Logger(subsystem: subsystem, category: category)
        self.subsystem = subsystem
        self.category = category
    }

    /// Convenience initializer that uses the shared default subsystem.
    public init(category: String) {
        self.init(subsystem: AppLogger.defaultSubsystem, category: category)
    }

    // MARK: - Public API

    public func debug(_ message: @autoclosure () -> String) {
        log(.debug, message)
    }

    public func info(_ message: @autoclosure () -> String) {
        log(.info, message)
    }

    public func notice(_ message: @autoclosure () -> String) {
        log(.notice, message)
    }

    public func warning(_ message: @autoclosure () -> String) {
        log(.warning, message)
    }

    public func error(_ message: @autoclosure () -> String) {
        log(.error, message)
    }

    public func fault(_ message: @autoclosure () -> String) {
        log(.fault, message)
    }

    // MARK: - Console Mirroring
    private func log(_ level: Level, _ message: () -> String) {
        let route = AppLogger.route(for: level)
        guard route.osLog || route.console else { return }
        let evaluated = message()
        if route.osLog {
            switch level {
            case .debug: osLogger.debug("\(evaluated)")
            case .info: osLogger.info("\(evaluated)")
            case .notice: osLogger.notice("\(evaluated)")
            case .warning: osLogger.warning("\(evaluated)")
            case .error: osLogger.error("\(evaluated)")
            case .fault: osLogger.fault("\(evaluated)")
            }
        }
        if route.console {
            logToConsole(level, evaluated)
        }
    }

    private func logToConsole(_ level: Level, _ message: String) {
        let capturedLevel = level
        let capturedCategory = category
        let capturedMessage = message

        // For errors/warnings/faults in release mode, log synchronously to ensure
        // the message appears before potential exit() calls
        #if !DEBUG
        if level.rawValue >= Level.warning.rawValue {
            logToConsoleSynchronously(level: capturedLevel, category: capturedCategory, message: capturedMessage)
            return
        }
        #endif

        Task.detached(priority: .utility) { [capturedLevel, capturedCategory, capturedMessage] in
            await LogConsole.shared.write(level: capturedLevel, category: capturedCategory, message: capturedMessage)
        }
    }

    private func logToConsoleSynchronously(level: Level, category: String, message: String) {
        let timestamp = Self.formatTimestamp()
        let levelLabel: String
        switch level {
        case .debug: levelLabel = "DEBUG"
        case .info: levelLabel = "INFO"
        case .notice: levelLabel = "NOTICE"
        case .warning: levelLabel = "WARN"
        case .error: levelLabel = "ERROR"
        case .fault: levelLabel = "FAULT"
        }
        let line = "[\(timestamp)] [\(levelLabel)] [FluidAudio.\(category)] \(message)\n"
        do {
            try FileHandle.standardError.write(contentsOf: Data(line.utf8))
        } catch {
            print("Failed to write to stderr: \(error.localizedDescription)")
        }
    }
}

// MARK: - Console Sink (thread-safe)

actor LogConsole {
    static let shared = LogConsole()

    private let dateFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss.SSS"
        return df
    }()

    func write(level: AppLogger.Level, category: String, message: String) {
        let timestamp = dateFormatter.string(from: Date())
        let line = "[\(timestamp)] [\(label(for: level))] [FluidAudio.\(category)] \(message)\n"
        if let data = line.data(using: .utf8) {
            do {
                try FileHandle.standardError.write(contentsOf: data)
            } catch {
                // If an I/O error occurs (e.g., the disk is full, the pipe is closed),
                // the program won't crash. Instead, you handle the error here.
                print("Fatal: Failed to write to standard error. Underlying error: \(error.localizedDescription)")
            }
        }
    }

    private func label(for level: AppLogger.Level) -> String {
        switch level {
        case .debug: return "DEBUG"
        case .info: return "INFO"
        case .notice: return "NOTICE"
        case .warning: return "WARN"
        case .error: return "ERROR"
        case .fault: return "FAULT"
        }
    }
}
