import CoreML
import Foundation

/// Thread-safe cache for MLMultiArray instances to reduce allocation overhead.
/// Enforces both total entry-count and total byte-footprint budgets with LRU eviction,
/// and evicts empty key buckets so varying audio lengths never disable caching.
actor MLArrayCache {
    static let defaultMaxCacheBytes: Int = 32 * 1024 * 1024

    private struct CachedEntry {
        let array: MLMultiArray
        let byteSize: Int
    }

    private var cache: [CacheKey: [CachedEntry]] = [:]
    private var lruOrder: [CacheKey] = []
    private let maxCacheSize: Int
    private let maxCacheBytes: Int
    private var currentCount: Int = 0
    private var currentBytes: Int = 0

    struct CacheKey: Hashable {
        let shape: [Int]
        let dataType: MLMultiArrayDataType
    }

    init(maxCacheSize: Int = 100, maxCacheBytes: Int = MLArrayCache.defaultMaxCacheBytes) {
        self.maxCacheSize = max(0, maxCacheSize)
        self.maxCacheBytes = max(0, maxCacheBytes)
    }

    /// Number of distinct shape/dataType buckets currently holding at least one array.
    var keyCount: Int { cache.count }

    /// Total number of cached `MLMultiArray` instances across all buckets.
    var totalCachedCount: Int { currentCount }

    /// Total estimated backing byte footprint currently held in the cache.
    var totalCachedByteCount: Int { currentBytes }

    /// Get a cached array or create a new one
    func getArray(shape: [NSNumber], dataType: MLMultiArrayDataType) throws -> MLMultiArray {
        let key = CacheKey(
            shape: shape.map { $0.intValue },
            dataType: dataType
        )

        if var entries = cache[key], !entries.isEmpty {
            let entry = entries.removeLast()
            currentCount -= 1
            currentBytes = max(0, currentBytes - entry.byteSize)
            if entries.isEmpty {
                cache.removeValue(forKey: key)
                removeKeyFromLRU(key)
            } else {
                cache[key] = entries
                touchLRU(key)
            }
            return entry.array
        }

        return try ANEMemoryUtils.createAlignedArray(shape: shape, dataType: dataType)
    }

    /// Return an array to the cache for reuse. Its contents are kept: every consumer of `getArray`
    /// overwrites the full extent before use, so clearing here would be wasted work.
    func returnArray(_ array: MLMultiArray) {
        guard maxCacheSize > 0, maxCacheBytes > 0 else { return }

        let byteSize = Self.estimatedByteSize(of: array)
        guard byteSize <= maxCacheBytes else { return }

        let key = CacheKey(
            shape: array.shape.map { $0.intValue },
            dataType: array.dataType
        )

        evictUntilCapacityAvailable(forIncomingBytes: byteSize)

        var entries = cache[key] ?? []
        entries.append(CachedEntry(array: array, byteSize: byteSize))
        cache[key] = entries
        currentCount += 1
        currentBytes += byteSize
        touchLRU(key)
    }

    /// Pre-warm the cache with commonly used shapes
    func prewarm(shapes: [(shape: [NSNumber], dataType: MLMultiArrayDataType)]) {
        guard !shapes.isEmpty, maxCacheSize > 0, maxCacheBytes > 0 else { return }
        let perShapeTarget = max(1, min(5, maxCacheSize / max(shapes.count, 1)))
        for (shape, dataType) in shapes {
            // Clones and recording snapshots share this pool. Fill only missing slots.
            let key = CacheKey(shape: shape.map { $0.intValue }, dataType: dataType)
            let available = cache[key]?.count ?? 0
            guard available < perShapeTarget else { continue }
            for _ in available..<perShapeTarget {
                do {
                    let array = try ANEMemoryUtils.createAlignedArray(shape: shape, dataType: dataType)
                    returnArray(array)
                } catch {
                    // Silently skip shapes that fail to allocate during pre-warm
                    break
                }
            }
        }
    }

    /// Clear the cache
    func clear() {
        cache.removeAll()
        lruOrder.removeAll()
        currentCount = 0
        currentBytes = 0
    }

    private func touchLRU(_ key: CacheKey) {
        if let idx = lruOrder.firstIndex(of: key) {
            lruOrder.remove(at: idx)
        }
        lruOrder.append(key)
    }

    private func removeKeyFromLRU(_ key: CacheKey) {
        if let idx = lruOrder.firstIndex(of: key) {
            lruOrder.remove(at: idx)
        }
    }

    private func evictUntilCapacityAvailable(forIncomingBytes incomingBytes: Int) {
        while currentCount >= maxCacheSize || currentBytes + incomingBytes > maxCacheBytes,
            let oldestKey = lruOrder.first
        {
            guard var entries = cache[oldestKey], !entries.isEmpty else {
                cache.removeValue(forKey: oldestKey)
                lruOrder.removeFirst()
                continue
            }
            let evicted = entries.removeFirst()
            currentCount -= 1
            currentBytes = max(0, currentBytes - evicted.byteSize)
            if entries.isEmpty {
                cache.removeValue(forKey: oldestKey)
                lruOrder.removeFirst()
            } else {
                cache[oldestKey] = entries
            }
        }
    }

    private static func estimatedByteSize(of array: MLMultiArray) -> Int {
        let elementSize = ANEMemoryUtils.getElementSize(for: array.dataType)
        let backingElements: Int
        if !array.shape.isEmpty, !array.strides.isEmpty {
            backingElements = max(array.count, array.strides[0].intValue * array.shape[0].intValue)
        } else {
            backingElements = array.count
        }
        let rawBytes = backingElements * elementSize
        let alignment = ANEMemoryUtils.aneAlignment
        return max(alignment, ((rawBytes + alignment - 1) / alignment) * alignment)
    }
}

/// Global shared cache instance
let sharedMLArrayCache = MLArrayCache()
