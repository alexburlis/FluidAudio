import Foundation
import os

/// HuggingFace HTTP plumbing for the download stack: the shared configured
/// session, offline-mode storage, token resolution, authorized request
/// building, and the single place where rate-limit (429/503) responses
/// become typed errors. `ModelHub` is the public surface over this.
enum HFClient {

    /// Shared URLSession with registry and proxy configuration; created
    /// lazily on first use. `ModelHub.session` is the public spelling.
    static let session: URLSession = ModelRegistry.configuredSession()

    private static let _offlineMode = OSAllocatedUnfairLock(initialState: false)

    /// Offline-mode storage; `ModelHub.offlineMode` is the public spelling.
    static var offlineMode: Bool {
        get { _offlineMode.withLock { $0 } }
        set { _offlineMode.withLock { $0 = newValue } }
    }

    /// Authenticated data fetch (`ModelHub.fetchWithAuth` is the public
    /// spelling): authorized request on the shared session.
    static func fetchWithAuth(from url: URL) async throws -> (Data, URLResponse) {
        let request = authorizedRequest(url: url)
        return try await session.data(for: request)
    }

    /// HuggingFace token from the environment, if available. Supports the env
    /// vars used by the official CLI (`HF_TOKEN`), the Python `huggingface_hub`
    /// library (`HUGGING_FACE_HUB_TOKEN`), and LangChain/older integrations
    /// (`HUGGINGFACEHUB_API_TOKEN`).
    static var huggingFaceToken: String? {
        ProcessInfo.processInfo.environment["HF_TOKEN"]
            ?? ProcessInfo.processInfo.environment["HUGGING_FACE_HUB_TOKEN"]
            ?? ProcessInfo.processInfo.environment["HUGGINGFACEHUB_API_TOKEN"]
    }

    private static let logger = AppLogger(category: "HFClient")

    /// Create a URLRequest with optional auth header and timeout.
    /// Only attaches `HF_TOKEN` when `url` is strictly HTTPS on the configured
    /// registry origin (or `huggingface.co`), preventing token exfiltration across
    /// untrusted origins or plaintext HTTP.
    static func authorizedRequest(
        url: URL, timeout: TimeInterval = DownloadConfig.default.timeout
    ) -> URLRequest {
        var request = URLRequest(url: url, timeoutInterval: timeout)
        if let token = huggingFaceToken, isTrustedAuthOrigin(url) {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return request
    }

    static func isSameHTTPSOrigin(_ candidate: URL, expected origin: URL) -> Bool {
        guard candidate.scheme?.lowercased() == "https",
            origin.scheme?.lowercased() == "https",
            candidate.user == nil,
            candidate.password == nil,
            let candidateHost = candidate.host?.lowercased(), !candidateHost.isEmpty,
            let expectedHost = origin.host?.lowercased(), !expectedHost.isEmpty
        else {
            return false
        }
        return candidateHost == expectedHost && (candidate.port ?? 443) == (origin.port ?? 443)
    }

    private static func isTrustedAuthOrigin(_ url: URL) -> Bool {
        if let configuredBase = URL(string: ModelRegistry.baseURL),
            isSameHTTPSOrigin(url, expected: configuredBase)
        {
            return true
        }
        if let defaultHF = URL(string: "https://huggingface.co"),
            isSameHTTPSOrigin(url, expected: defaultHF)
        {
            return true
        }
        return false
    }

    /// The one place 429/503 responses are turned into
    /// `DownloadError.rateLimited`. The message is deterministic
    /// ("Rate limited while <context> (HTTP <code>)"); the machine-readable
    /// `Retry-After` hint stays available via `retryAfter(from:)` for the
    /// retry layer to honor (Wave 5) rather than being flattened into text.
    static func checkRateLimit(
        _ response: HTTPURLResponse, context: @autoclosure () -> String
    ) throws {
        guard response.statusCode == 429 || response.statusCode == 503 else { return }
        throw DownloadError.rateLimited(
            statusCode: response.statusCode,
            message: "Rate limited while \(context()) (HTTP \(response.statusCode))")
    }

    /// `checkRateLimit` for call sites inside `RetryPolicy.withRetry`: when
    /// the response carries `Retry-After`, the thrown `rateLimited` error is
    /// wrapped in `RetryPolicy.RetryAfterHint` so backoff honors the server's
    /// pacing (#765 Wave 5). Never use outside a retry operation — the
    /// envelope must not escape to callers (unpaced sites like the tree
    /// lister keep plain `checkRateLimit`).
    static func checkRateLimitForRetry(
        _ response: HTTPURLResponse, context: @autoclosure () -> String
    ) throws {
        do {
            try checkRateLimit(response, context: context())
        } catch {
            if let delay = retryAfter(from: response) {
                throw RetryPolicy.RetryAfterHint(underlying: error, retryAfter: delay)
            }
            throw error
        }
    }

    /// Typed `Retry-After` from a response: delay-seconds, or an HTTP-date
    /// converted to seconds-from-now. Nil when absent or unparsable.
    static func retryAfter(from response: HTTPURLResponse) -> TimeInterval? {
        guard let value = response.value(forHTTPHeaderField: "Retry-After") else { return nil }
        if let seconds = TimeInterval(value) {
            return max(0, seconds)
        }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(identifier: "GMT")
        formatter.dateFormat = "EEE, dd MMM yyyy HH:mm:ss zzz"
        if let date = formatter.date(from: value) {
            return max(0, date.timeIntervalSinceNow)
        }
        return nil
    }

    /// Parse a pagination cursor from a `Link` header's `rel="next"` entry
    /// (the HF APIs paginate this way; verified live in #765 Wave 0).
    ///
    /// Tolerates the RFC 8288 shapes a naive split breaks on: target URLs
    /// containing `,`/`;` (legal inside `<…>`), unquoted `rel=next`, and
    /// multi-value `rel="next last"`. Enforces strictly `https` and same-origin
    /// against `expectedOrigin` (falling back to `response.url` or `ModelRegistry.baseURL`)
    /// so an untrusted pagination header can never redirect `HF_TOKEN` to another host.
    /// Returns nil when there is no valid next page.
    static func nextPageURL(
        from response: HTTPURLResponse,
        expectedOrigin: URL? = nil
    ) -> URL? {
        guard let link = response.value(forHTTPHeaderField: "Link") else { return nil }
        guard let origin = expectedOrigin ?? response.url ?? URL(string: ModelRegistry.baseURL) else {
            return nil
        }

        var rest = Substring(link)
        while let start = rest.firstIndex(of: "<") {
            guard let end = rest[start...].firstIndex(of: ">") else { return nil }
            let target = rest[rest.index(after: start)..<end]

            // Parameters run from after the target to the next top-level comma
            // (commas inside a later <…> can't be reached: we stop at the first).
            let afterTarget = rest[rest.index(after: end)...]
            let paramsEnd = afterTarget.firstIndex(of: ",") ?? afterTarget.endIndex
            let params = afterTarget[..<paramsEnd].lowercased()

            if let relRange = params.range(of: "rel=") {
                var value = params[relRange.upperBound...]
                if let paramBreak = value.firstIndex(of: ";") {
                    value = value[..<paramBreak]
                }
                let relations =
                    value
                    .trimmingCharacters(in: .whitespaces)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                    .split(separator: " ")
                if relations.contains("next") {
                    guard let candidate = URL(string: String(target), relativeTo: origin)?.absoluteURL else {
                        return nil
                    }
                    guard isSameHTTPSOrigin(candidate, expected: origin) else {
                        logger.warning(
                            "Ignoring cross-origin or non-HTTPS pagination Link target: \(candidate.absoluteString)")
                        return nil
                    }
                    return candidate
                }
            }

            rest = afterTarget[paramsEnd...].dropFirst()
        }
        return nil
    }

    /// `true` when `data` begins with HTML/XML markup — the single HTML
    /// sniffer for the download stack (error pages served with 200s).
    static func looksLikeHTML(_ data: Data) -> Bool {
        let prefix = data.prefix(512)
        let text = String(data: prefix, encoding: .utf8) ?? String(decoding: prefix, as: UTF8.self)
        let lowered = text.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        return lowered.hasPrefix("<!doctype html") || lowered.hasPrefix("<html") || lowered.hasPrefix("<?xml")
    }

    /// Reject 200-OK responses whose body is an HTML error page instead of the
    /// JSON the HF API was asked for (seen during rate limiting/timeouts).
    /// Delegates markup detection to `looksLikeHTML`, plus the JSON-specific
    /// check that a JSON document can never open with `<`.
    static func validateJSONResponse(_ data: Data, path: String) throws {
        let trimmed = String(data: data.prefix(512), encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed?.hasPrefix("<") == true || looksLikeHTML(data) {
            let snippet = String((trimmed ?? "").prefix(100))
            throw DownloadError.htmlErrorResponse(path: path, snippet: snippet)
        }
    }
}
