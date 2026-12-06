import Foundation
import simd

/// Pinhole camera in ARKit's sensor (landscape) image coordinates.
struct PinholeCamera {
    var fx: Float, fy: Float, cx: Float, cy: Float
    var width: Int, height: Int
    /// ARKit camera-to-world. Camera axes: +x right, +y up, -z forward.
    var camToWorld: simd_float4x4
    var worldToCam: simd_float4x4

    init(intrinsics K: simd_float3x3, imageWidth: Int, imageHeight: Int, transform: simd_float4x4) {
        fx = K[0][0]; fy = K[1][1]; cx = K[2][0]; cy = K[2][1]
        width = imageWidth; height = imageHeight
        camToWorld = transform
        worldToCam = transform.inverse
    }

    /// Same camera, intrinsics rescaled to a different image resolution.
    func scaled(toWidth w: Int, height h: Int) -> PinholeCamera {
        var c = self
        let sx = Float(w) / Float(width), sy = Float(h) / Float(height)
        c.fx *= sx; c.cx *= sx; c.fy *= sy; c.cy *= sy
        c.width = w; c.height = h
        return c
    }

    /// World point -> (u, v, depth in metres along the viewing axis). nil if behind camera.
    @inline(__always)
    func project(_ pw: SIMD3<Float>) -> SIMD3<Float>? {
        let pc = worldToCam * SIMD4<Float>(pw, 1)
        let z = -pc.z
        if z <= 0.01 { return nil }
        return SIMD3<Float>(fx * pc.x / z + cx, -fy * pc.y / z + cy, z)
    }

    /// Pixel + metric depth -> world point.
    @inline(__always)
    func unproject(u: Float, v: Float, depth z: Float) -> SIMD3<Float> {
        let pc = SIMD4<Float>((u - cx) / fx * z, -(v - cy) / fy * z, -z, 1)
        let pw = camToWorld * pc
        return SIMD3<Float>(pw.x, pw.y, pw.z)
    }

    var position: SIMD3<Float> { SIMD3<Float>(camToWorld.columns.3.x, camToWorld.columns.3.y, camToWorld.columns.3.z) }
}

/// Converts relative model output into metric depth by fitting it to ARKit's
/// visual-inertial SLAM feature points (which have true metric scale).
/// Tries both "output is disparity" (m = a/z + b) and "output is depth" (m = a*z + b), keeps the better fit.
enum ScaleAligner {

    struct Fit {
        let isDisparity: Bool
        let a: Float
        let b: Float
        let medianRelError: Float
        let inliers: Int

        @inline(__always)
        func metricDepth(_ m: Float) -> Float {
            if isDisparity {
                let inv = (m - b) / a
                return inv > 1e-4 ? 1 / inv : 0
            } else {
                let z = (m - b) / a
                return z > 0 ? z : 0
            }
        }
    }

    /// samples: (model value, metric depth from SLAM)
    static func fit(_ samples: [(m: Float, z: Float)]) -> Fit? {
        guard samples.count >= 12 else { return nil }
        let d = robustFit(samples, disparity: true)
        let l = robustFit(samples, disparity: false)
        let best = [d, l].compactMap { $0 }.min { $0.medianRelError < $1.medianRelError }
        guard let best, best.medianRelError < 0.12, best.inliers >= 10 else { return nil }
        return best
    }

    private static func robustFit(_ s: [(m: Float, z: Float)], disparity: Bool) -> Fit? {
        var pts = s.map { (x: disparity ? 1 / $0.z : $0.z, y: $0.m, z: $0.z) }
        var fit: (a: Float, b: Float)?
        for _ in 0..<4 {   // iteratively reweighted: drop outliers, refit
            guard pts.count >= 10, let f = leastSquares(pts.map { ($0.x, $0.y) }) else { return nil }
            fit = f
            let res = pts.map { abs($0.y - (f.a * $0.x + f.b)) }
            let med = median(res)
            let thr = max(med * 2.5, 1e-6)
            let kept = zip(pts, res).filter { $0.1 <= thr }.map { $0.0 }
            if kept.count == pts.count { break }
            pts = kept
        }
        guard let f = fit, f.a > 0 else { return nil }   // model value must increase with x
        let candidate = Fit(isDisparity: disparity, a: f.a, b: f.b, medianRelError: 0, inliers: pts.count)
        let rel = pts.map { p -> Float in
            let zz = candidate.metricDepth(p.y)
            return zz > 0 ? abs(zz - p.z) / p.z : 1
        }
        return Fit(isDisparity: disparity, a: f.a, b: f.b, medianRelError: median(rel), inliers: pts.count)
    }

    private static func leastSquares(_ p: [(Float, Float)]) -> (a: Float, b: Float)? {
        let n = Float(p.count)
        var sx: Float = 0, sy: Float = 0, sxx: Float = 0, sxy: Float = 0
        for (x, y) in p { sx += x; sy += y; sxx += x * x; sxy += x * y }
        let den = n * sxx - sx * sx
        guard abs(den) > 1e-9 else { return nil }
        let a = (n * sxy - sx * sy) / den
        return (a, (sy - a * sx) / n)
    }

    static func median(_ v: [Float]) -> Float {
        guard !v.isEmpty else { return .infinity }
        let s = v.sorted()
        return s[s.count / 2]
    }
}
