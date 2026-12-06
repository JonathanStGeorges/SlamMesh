import Foundation
import simd

/// Writes the scan folder:
///   mesh.ply / mesh.obj        — fused colour mesh (metres, ARKit world, Y up)
///   images/IMG_xxxx.jpg        — sharp full-res keyframes
///   poses.json                 — ARKit intrinsics + camera-to-world per photo
///   colmap/sparse/0/*.txt      — same poses in COLMAP format (for COLMAP MVS / Gaussian splatting / nerfstudio)
enum Exporter {

    struct PhotoRecord: Codable {
        let file: String
        let width: Int, height: Int
        let fx: Float, fy: Float, cx: Float, cy: Float
        let cameraToWorld: [Float]   // column-major 4x4, ARKit camera axes (+x right, +y up, -z forward)
        let timestamp: Double
    }

    static func writePLY(_ m: TSDFVolume.BlockMesh, to url: URL) throws {
        var header = "ply\nformat binary_little_endian 1.0\ncomment SlamMesh export, units metres\n"
        header += "element vertex \(m.positions.count)\n"
        header += "property float x\nproperty float y\nproperty float z\n"
        header += "property float nx\nproperty float ny\nproperty float nz\n"
        header += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        header += "element face \(m.indices.count / 3)\nproperty list uchar int vertex_indices\nend_header\n"
        var data = Data(header.utf8)
        data.reserveCapacity(data.count + m.positions.count * 27 + m.indices.count / 3 * 13)
        func put<T>(_ v: T) { withUnsafeBytes(of: v) { data.append(contentsOf: $0) } }
        for i in 0..<m.positions.count {
            let p = m.positions[i], n = m.normals[i], c = m.colors[i]
            put(p.x); put(p.y); put(p.z); put(n.x); put(n.y); put(n.z)
            put(UInt8(min(255, max(0, c.x * 255)))); put(UInt8(min(255, max(0, c.y * 255)))); put(UInt8(min(255, max(0, c.z * 255))))
        }
        for t in stride(from: 0, to: m.indices.count, by: 3) {
            put(UInt8(3)); put(Int32(m.indices[t])); put(Int32(m.indices[t + 1])); put(Int32(m.indices[t + 2]))
        }
        try data.write(to: url)
    }

    /// OBJ with per-vertex colour ("v x y z r g b") — opens in Fusion, Blender, MeshLab.
    static func writeOBJ(_ m: TSDFVolume.BlockMesh, to url: URL) throws {
        var s = "# SlamMesh export, units metres\n"
        s.reserveCapacity(m.positions.count * 60 + m.indices.count * 8)
        for i in 0..<m.positions.count {
            let p = m.positions[i], c = m.colors[i]
            s += String(format: "v %.5f %.5f %.5f %.3f %.3f %.3f\n", p.x, p.y, p.z, c.x, c.y, c.z)
        }
        for n in m.normals { s += String(format: "vn %.4f %.4f %.4f\n", n.x, n.y, n.z) }
        for t in stride(from: 0, to: m.indices.count, by: 3) {
            let a = m.indices[t] + 1, b = m.indices[t + 1] + 1, c = m.indices[t + 2] + 1
            s += "f \(a)//\(a) \(b)//\(b) \(c)//\(c)\n"
        }
        try s.write(to: url, atomically: true, encoding: .utf8)
    }

    static func writePoses(_ records: [PhotoRecord], to dir: URL) throws {
        let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(records).write(to: dir.appendingPathComponent("poses.json"))

        // COLMAP text model: camera +x right, +y down, +z forward; stores world-to-camera.
        let sparse = dir.appendingPathComponent("colmap/sparse/0", isDirectory: true)
        try FileManager.default.createDirectory(at: sparse, withIntermediateDirectories: true)
        var cams = "# CAMERA_ID, MODEL, WIDTH, HEIGHT, fx, fy, cx, cy\n"
        var imgs = "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        for (i, r) in records.enumerated() {
            let id = i + 1
            cams += "\(id) PINHOLE \(r.width) \(r.height) \(r.fx) \(r.fy) \(r.cx) \(r.cy)\n"
            let m = r.cameraToWorld
            let c0 = SIMD3<Float>(m[0], m[1], m[2]), c1 = SIMD3<Float>(m[4], m[5], m[6]), c2 = SIMD3<Float>(m[8], m[9], m[10])
            let C = SIMD3<Float>(m[12], m[13], m[14])
            let Rwc = simd_float3x3(c0, -c1, -c2)        // flip y,z: ARKit cam -> COLMAP cam
            let Rcw = Rwc.transpose
            let t = -(Rcw * C)
            let q = simd_quatf(Rcw)
            imgs += "\(id) \(q.real) \(q.imag.x) \(q.imag.y) \(q.imag.z) \(t.x) \(t.y) \(t.z) \(id) \((r.file as NSString).lastPathComponent)\n\n"
        }
        try cams.write(to: sparse.appendingPathComponent("cameras.txt"), atomically: true, encoding: .utf8)
        try imgs.write(to: sparse.appendingPathComponent("images.txt"), atomically: true, encoding: .utf8)
        try "".write(to: sparse.appendingPathComponent("points3D.txt"), atomically: true, encoding: .utf8)
    }

    /// Zips the scan folder (system zipper via NSFileCoordinator) into tmp for sharing / AirDrop.
    static func zip(folder: URL) throws -> URL {
        var coordError: NSError?
        var result: Result<URL, Error> = .failure(CocoaError(.fileWriteUnknown))
        NSFileCoordinator().coordinate(readingItemAt: folder, options: .forUploading, error: &coordError) { zipped in
            let dest = FileManager.default.temporaryDirectory.appendingPathComponent(folder.lastPathComponent + ".zip")
            do {
                try? FileManager.default.removeItem(at: dest)
                try FileManager.default.copyItem(at: zipped, to: dest)
                result = .success(dest)
            } catch { result = .failure(error) }
        }
        if let coordError { throw coordError }
        return try result.get()
    }
}
