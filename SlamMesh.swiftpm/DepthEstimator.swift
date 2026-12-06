import Foundation
import CoreML
import Vision
import CoreVideo

/// Monocular depth from Apple's Core ML build of Depth Anything V2 (small, FP16).
/// The model is downloaded once (~50 MB) from Hugging Face, compiled on-device and cached.
/// Output is *relative* (unknown scale), so ScaleAligner fixes it to metres using ARKit's SLAM points.
final class DepthEstimator {

    struct Output {
        let width: Int
        let height: Int
        let values: [Float]   // row-major, model's native output (relative disparity or depth)
    }

    private static let base = "https://huggingface.co/apple/coreml-depth-anything-v2-small/resolve/main/DepthAnythingV2SmallF16.mlpackage/"
    private static let files = [
        "Manifest.json",
        "Data/com.apple.CoreML/model.mlmodel",
        "Data/com.apple.CoreML/weights/weight.bin"
    ]

    private var request: VNCoreMLRequest?

    var isReady: Bool { request != nil }

    // MARK: - Loading

    private static var supportDir: URL {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("DepthModel", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
    private static var compiledURL: URL { supportDir.appendingPathComponent("DepthAnythingV2SmallF16.mlmodelc") }
    private static var packageURL: URL { supportDir.appendingPathComponent("DepthAnythingV2SmallF16.mlpackage") }

    /// Loads the cached compiled model, or downloads + compiles it. `progress` reports 0...1.
    func load(progress: @escaping (Double, String) -> Void) async throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: Self.compiledURL.path) {
            // Download the three files that make up the .mlpackage
            for (i, rel) in Self.files.enumerated() {
                progress(Double(i) / Double(Self.files.count), "Downloading depth model (\(i + 1)/\(Self.files.count))…")
                let dest = Self.packageURL.appendingPathComponent(rel)
                if fm.fileExists(atPath: dest.path) { continue }
                try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
                guard let url = URL(string: Self.base + rel) else { throw URLError(.badURL) }
                let (tmp, response) = try await URLSession.shared.download(from: url)
                if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                    throw NSError(domain: "SlamMesh", code: http.statusCode,
                                  userInfo: [NSLocalizedDescriptionKey: "Model download failed (HTTP \(http.statusCode))"])
                }
                try fm.moveItem(at: tmp, to: dest)
            }
            progress(0.95, "Compiling depth model…")
            let compiledTmp = try await MLModel.compileModel(at: Self.packageURL)
            if fm.fileExists(atPath: Self.compiledURL.path) { try fm.removeItem(at: Self.compiledURL) }
            try fm.moveItem(at: compiledTmp, to: Self.compiledURL)
            try? fm.removeItem(at: Self.packageURL)
        }
        progress(1.0, "Loading depth model…")
        let config = MLModelConfiguration()
        config.computeUnits = .all   // Neural Engine on the A15
        let model = try MLModel(contentsOf: Self.compiledURL, configuration: config)
        let vnModel = try VNCoreMLModel(for: model)
        let req = VNCoreMLRequest(model: vnModel)
        req.imageCropAndScaleOption = .scaleFill   // stretch full sensor frame -> model input; intrinsics scale per-axis
        self.request = req
    }

    // MARK: - Inference

    /// Runs on the sensor-oriented (landscape) camera image. Blocking; call off the main thread.
    func predict(_ pixelBuffer: CVPixelBuffer) -> Output? {
        guard let request else { return nil }
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do { try handler.perform([request]) } catch { return nil }

        if let obs = request.results?.first as? VNPixelBufferObservation {
            return Self.read(obs.pixelBuffer)
        }
        if let obs = request.results?.first as? VNCoreMLFeatureValueObservation {
            if let pb = obs.featureValue.imageBufferValue { return Self.read(pb) }
            if let arr = obs.featureValue.multiArrayValue { return Self.read(arr) }
        }
        return nil
    }

    private static func read(_ pb: CVPixelBuffer) -> Output? {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        var out = [Float](repeating: 0, count: w * h)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes)
            switch fmt {
            case kCVPixelFormatType_OneComponent16Half, kCVPixelFormatType_DepthFloat16, kCVPixelFormatType_DisparityFloat16:
                let p = row.assumingMemoryBound(to: Float16.self)
                for x in 0..<w { out[y * w + x] = Float(p[x]) }
            case kCVPixelFormatType_OneComponent32Float, kCVPixelFormatType_DepthFloat32, kCVPixelFormatType_DisparityFloat32:
                let p = row.assumingMemoryBound(to: Float.self)
                for x in 0..<w { out[y * w + x] = p[x] }
            case kCVPixelFormatType_OneComponent8:
                let p = row.assumingMemoryBound(to: UInt8.self)
                for x in 0..<w { out[y * w + x] = Float(p[x]) }
            default:
                return nil
            }
        }
        return Output(width: w, height: h, values: out)
    }

    private static func read(_ arr: MLMultiArray) -> Output? {
        let shape = arr.shape.map { $0.intValue }
        guard shape.count >= 2 else { return nil }
        let h = shape[shape.count - 2], w = shape[shape.count - 1]
        var out = [Float](repeating: 0, count: w * h)
        for i in 0..<(w * h) { out[i] = arr[i].floatValue }
        return Output(width: w, height: h, values: out)
    }
}
