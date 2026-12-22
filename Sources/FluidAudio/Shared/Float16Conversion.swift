import Accelerate

/// Portable fp16 ↔ fp32 buffer conversions.
///
/// Swift's `Float16` is unavailable on macOS x86_64, so half-precision
/// buffers are addressed as `UInt16` bit patterns and converted with
/// vImage's Planar16F routines, which compile on every architecture.
enum Float16Conversion {

    /// Widen a single IEEE-754 binary16 bit pattern to Float32.
    ///
    /// Uses native `Float16` on arm64 and bit-exact IEEE-754 software decoding on
    /// x86_64 (where Swift's `Float16` is unavailable on macOS) so Universal macOS
    /// builds compile cleanly without losing strided `.float16` `MLMultiArray` support.
    @inline(__always)
    static func toFloat32(_ bits: UInt16) -> Float {
        #if arch(arm64)
        return Float(Float16(bitPattern: bits))
        #else
        return toFloat32Software(bits)
        #endif
    }

    @inline(__always)
    static func toFloat32Software(_ bits: UInt16) -> Float {
        let h = UInt32(bits)
        let sign = (h & 0x8000) << 16
        let exp = (h >> 10) & 0x1F
        let mant = h & 0x03FF
        if exp == 0 {
            if mant == 0 {
                return Float(bitPattern: sign)
            }
            var m = mant
            var e: UInt32 = 127 - 14
            while (m & 0x0400) == 0 {
                m <<= 1
                e &-= 1
            }
            m &= 0x03FF
            return Float(bitPattern: sign | (e << 23) | (m << 13))
        }
        if exp == 0x1F {
            return Float(bitPattern: sign | 0x7F80_0000 | (mant << 13))
        }
        return Float(bitPattern: sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }

    /// Widen `count` half-precision values (as raw bit patterns) to Float32.
    static func toFloat32(
        src: UnsafePointer<UInt16>, dst: UnsafeMutablePointer<Float>, count: Int
    ) {
        var srcBuf = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: src), height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<UInt16>.stride)
        var dstBuf = vImage_Buffer(
            data: dst, height: 1, width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<Float>.stride)
        vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
    }

    /// Widen `rows` rows of `columns` half-precision values, `srcRowStride`
    /// elements apart in `src`, to a packed row-major Float32 buffer.
    static func toFloat32(
        src: UnsafePointer<UInt16>, dst: UnsafeMutablePointer<Float>,
        rows: Int, columns: Int, srcRowStride: Int
    ) {
        var srcBuf = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: src), height: vImagePixelCount(rows),
            width: vImagePixelCount(columns),
            rowBytes: srcRowStride * MemoryLayout<UInt16>.stride)
        var dstBuf = vImage_Buffer(
            data: dst, height: vImagePixelCount(rows), width: vImagePixelCount(columns),
            rowBytes: columns * MemoryLayout<Float>.stride)
        vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
    }

    /// Narrow `count` Float32 values to half precision (as raw bit patterns).
    static func fromFloat32(
        src: UnsafePointer<Float>, dst: UnsafeMutablePointer<UInt16>, count: Int
    ) {
        var srcBuf = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: src), height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<Float>.stride)
        var dstBuf = vImage_Buffer(
            data: dst, height: 1, width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<UInt16>.stride)
        vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0)
    }
}
