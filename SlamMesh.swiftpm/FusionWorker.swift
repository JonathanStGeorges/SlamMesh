import Foundation
import UIKit
import SceneKit
import CoreVideo
import QuartzCore
import simd

/// Background half of the pipeline. Everything here runs on one serial queue.
/// Depth Anything (relative depth) -> scale fit to ARKit SLAM points -> TSDF fusion -> mesh.
final class FusionWorker: @unchecked Sendable {

    struct Job {
        let image: CVPixelBuffer
        let camera: PinholeCamera
        let featurePoints: [SIMD3<Float>]
    }

    struct Result {
        let fitError: Float?
        let geometry: SCNGeometry?
        let triangles: Int?
    }

    let depth = DepthEstimator()
    private let queue = DispatchQueue(label: "slammesh.fusion", qos: .userInitiated)
    private let lock = NSLock()
    private var _busy = false
    private var volume = TSDFVolume(voxelSize: 0.02)
    private var lastMeshTime: TimeInterval = 0

    // Tuning
    let workW = 192, workH = 144        // fusion resolution (4:3 like the sensor)
    let maxDepth: Float = 3.0           // monocular depth gets unreliable further out

    var busy: Bool { lock.lock(); defer { lock.unlock() }; return _busy }

    func reset(voxelSize: Float) {
        queue.async { self.volume = TSDFVolume(voxelSize: voxelSize); self.lastMeshTime = 0 }
    }

    /// Returns false if a job is already running (frame is skipped).
    func submit(_ job: Job, completion: @escaping (Result) -> Void) -> Bool {
        lock.lock()
        if _busy { lock.unlock(); return false }
        _busy = true
        lock.unlock()
        queue.async {
            let r = self.fuse(job)
            self.lock.lock(); self._busy = false; self.lock.unlock()
            completion(r)
        }
        return true
    }

    /// Final full mesh, on the worker queue.
    func finalMesh(_ completion: @escaping (TSDFVolume.BlockMesh) -> Void) {
        queue.async { completion(self.volume.extractMesh()) }
    }

    // MARK: - Fusion

    private func fuse(_ job: Job) -> Result {
        guard let out = depth.predict(job.image) else { return Result(fitError: nil, geometry: nil, triangles: nil) }
        let cam = job.camera

        // 1. Scale fit: project ARKit's metric SLAM points into the image, sample the model there
        var samples: [(m: Float, z: Float)] = []
        samples.reserveCapacity(job.featurePoints.count)
        for p in job.featurePoints {
            guard let uvz = cam.project(p), uvz.z < maxDepth * 1.5 else { continue }
            let mx = Int(uvz.x / Float(cam.width) * Float(out.width))
            let my = Int(uvz.y / Float(cam.height) * Float(out.height))
            if mx < 1 || my < 1 || mx >= out.width - 1 || my >= out.height - 1 { continue }
            samples.append((out.values[my * out.width + mx], uvz.z))
        }
        guard let fit = ScaleAligner.fit(samples) else { return Result(fitError: nil, geometry: nil, triangles: nil) }

        // 2. Metric depth at working resolution
        let w = workW, h = workH
        let wc = cam.scaled(toWidth: w, height: h)
        var depthMap = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            let my = min(out.height - 1, Int((Float(y) + 0.5) / Float(h) * Float(out.height)))
            for x in 0..<w {
                let mx = min(out.width - 1, Int((Float(x) + 0.5) / Float(w) * Float(out.width)))
                depthMap[y * w + x] = fit.metricDepth(out.values[my * out.width + mx])
            }
        }
        // Remove "flying pixels" at depth discontinuities and the image border
        var clean = [Float](repeating: 0, count: w * h)
        for y in 2..<(h - 2) {
            for x in 2..<(w - 2) {
                let z = depthMap[y * w + x]
                if z <= 0 { continue }
                let l = depthMap[y * w + x - 1], r = depthMap[y * w + x + 1]
                let u = depthMap[(y - 1) * w + x], d = depthMap[(y + 1) * w + x]
                let lim = z * 0.05
                if abs(l - z) > lim || abs(r - z) > lim || abs(u - z) > lim || abs(d - z) > lim { continue }
                clean[y * w + x] = z
            }
        }

        // 3. Fuse
        let rgb = Self.sampleRGB(job.image, width: w, height: h)
        volume.integrate(depth: clean, rgb: rgb, camera: wc, maxDepth: maxDepth)

        // 4. Re-mesh ~1.5x per second
        let now = CACurrentMediaTime()
        if now - lastMeshTime > 0.66 {
            lastMeshTime = now
            let mesh = volume.extractMesh()
            return Result(fitError: fit.medianRelError, geometry: Self.makeGeometry(mesh), triangles: mesh.indices.count / 3)
        }
        return Result(fitError: fit.medianRelError, geometry: nil, triangles: nil)
    }

    /// Nearest-sample the YCbCr (420f) camera image into RGB 0...1.
    private static func sampleRGB(_ pb: CVPixelBuffer, width w: Int, height h: Int) -> [SIMD3<Float>] {
        var out = [SIMD3<Float>](repeating: SIMD3(0.5, 0.5, 0.5), count: w * h)
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard CVPixelBufferGetPlaneCount(pb) >= 2,
              let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
              let cBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return out }
        let W = CVPixelBufferGetWidthOfPlane(pb, 0), H = CVPixelBufferGetHeightOfPlane(pb, 0)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        let yp = yBase.assumingMemoryBound(to: UInt8.self)
        let cp = cBase.assumingMemoryBound(to: UInt8.self)
        for y in 0..<h {
            let sy = min(H - 1, Int((Float(y) + 0.5) / Float(h) * Float(H)))
            for x in 0..<w {
                let sx = min(W - 1, Int((Float(x) + 0.5) / Float(w) * Float(W)))
                let Y = Float(yp[sy * yStride + sx])
                let ci = (sy / 2) * cStride + (sx / 2) * 2
                let Cb = Float(cp[ci]) - 128, Cr = Float(cp[ci + 1]) - 128
                let r = (Y + 1.402 * Cr) / 255
                let g = (Y - 0.344136 * Cb - 0.714136 * Cr) / 255
                let b = (Y + 1.772 * Cb) / 255
                out[y * w + x] = simd_clamp(SIMD3(r, g, b), SIMD3(repeating: 0), SIMD3(repeating: 1))
            }
        }
        return out
    }

    static func makeGeometry(_ m: TSDFVolume.BlockMesh) -> SCNGeometry? {
        guard !m.indices.isEmpty else { return nil }
        let pos = m.positions.map { SCNVector3($0.x, $0.y, $0.z) }
        let nrm = m.normals.map { SCNVector3($0.x, $0.y, $0.z) }
        // Pack colours as tightly packed float3
        var packed = [Float](); packed.reserveCapacity(m.colors.count * 3)
        for c in m.colors { packed += [c.x, c.y, c.z] }
        let colData = packed.withUnsafeBufferPointer { Data(buffer: $0) }
        let colors = SCNGeometrySource(data: colData, semantic: .color, vectorCount: m.colors.count,
                                       usesFloatComponents: true, componentsPerVector: 3,
                                       bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
                                       dataStride: MemoryLayout<Float>.size * 3)
        let element = SCNGeometryElement(indices: m.indices, primitiveType: .triangles)
        let g = SCNGeometry(sources: [SCNGeometrySource(vertices: pos), SCNGeometrySource(normals: nrm), colors],
                            elements: [element])
        let mat = SCNMaterial()
        mat.lightingModel = .lambert
        mat.diffuse.contents = UIColor.white
        mat.isDoubleSided = true
        g.materials = [mat]
        return g
    }
}
