import Foundation

/// String and sequence utility functions
public enum StringUtils {
    /// Levenshtein (edit) distance between two sequences of equatable elements.
    /// Works for both character-level (String → [Character]) and word-level ([String]) comparisons.
    ///
    /// - Parameters:
    ///   - a: First sequence
    ///   - b: Second sequence
    /// - Returns: Minimum number of insertions, deletions, and substitutions to transform `a` into `b`
    public static func levenshteinDistance<T: Equatable>(_ a: [T], _ b: [T]) -> Int {
        let m = a.count
        let n = b.count

        guard m > 0 else { return n }
        guard n > 0 else { return m }

        // Keep only two rows and iterate over the longer sequence in the outer loop.
        if m < n {
            return levenshteinDistance(b, a)
        }

        var prev = Array(0...n)
        var curr = Array(repeating: 0, count: n + 1)

        for i in 1...m {
            curr[0] = i
            let ai = a[i - 1]
            for j in 1...n {
                let cost = ai == b[j - 1] ? 0 : 1
                let del = prev[j] + 1
                let ins = curr[j - 1] + 1
                let sub = prev[j - 1] + cost
                curr[j] = min(del, min(ins, sub))
            }
            swap(&prev, &curr)
        }

        return prev[n]
    }

    /// Convenience overload for String comparison (character-level distance)
    public static func levenshteinDistance(_ a: String, _ b: String) -> Int {
        return levenshteinDistance(Array(a), Array(b))
    }
}
