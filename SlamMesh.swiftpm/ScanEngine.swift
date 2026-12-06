import Foundation
import ARKit
import SceneKit
import CoreImage
import ImageIO
import simd

/// Front half of the pipeline (main thread): ARKit visual-inertial SLAM, keyframe selection,
/// sharp full-res photo capture, UI state. Heavy lifting is handed to FusionWorker.
@MainActor
final class ScanEngine: NSObject, ObservableObject {

    @Published var status = "Starting…"
    @Published var modelProgress: Double = 0
    @Published var modelReady = false
    @Published var isScanning = false
    @Published var trackingText = "—"
    @Published var fusedFrames = 0
    @Published var photoCount = 0
    @Published var triangleCount = 0
    @Published var fitError: Float = 0
    @Published var voxelCm: Int = 2
    @Published var showMesh = true { didSet { meshNode.isHidden = !showMesh } }
    @Published var savePhotos = true
    @Published var exportURL: URL?
    @Published var isExporting = false

    let sceneView = ARSCNView(frame: .zero)
    private let meshNode = SCNNode()
    private let worker = FusionWorker()

    private var lastFusedPose: simd_float4x4?
    private var lastPhotoPose: simd_float4x4?
    private var prevFramePose: simd_float4x4?
    private var photoInFlight = false
    private var scanDir: URL?
    private var photoRecords: [Exporter.PhotoRecord] = []
    private var hiResSupported = false
    private let ciContext = CIContext()

    override init() {
        super.init()
        sceneView.session.delegate = self
        sceneView.automaticallyUpdatesLighting = true
        sceneView.autoenablesDefaultLighting = true
        sceneView.debugOptions = [ARSCNDebugOptions.showFeaturePoints]
        sceneView.scene.rootNode.addChildNode(meshNode)
    }

    // MARK: - Lifecycle

    func start() {
        runSession(reset: false)
        Task {
            do {
                try await worker.depth.load { p, msg in
                    Task { @MainActor in self.modelProgress = p; self.status = msg }
                }
                self.modelReady = true
                self.status = "Ready — tap Scan and move slowly"
            } catch {
                self.status = "Depth model failed: \(error.localizedDescription). Check internet and relaunch."
            }
        }
    }

    private func runSession(reset: Bool) {
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        if let hi = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
            config.videoFormat = hi
            hiResSupported = true
        }
        sceneView.session.run(config, options: reset ? [.resetTracking, .removeExistingAnchors] : [])
    }

    func toggleScan() {
        if isScanning { isScanning = false; status = "Paused — tap Scan to continue"; return }
        guard modelReady else { return }
        if scanDir == nil { newScanFolder() }
        isScanning = true
        status = "Scanning — sweep slowly, cover every side"
    }

    func reset() {
        isScanning = false
        worker.reset(voxelSize: Float(voxelCm) / 100)
        lastFusedPose = nil; lastPhotoPose = nil; prevFramePose = nil
        fusedFrames = 0; photoCount = 0; triangleCount = 0; fitError = 0
        photoRecords = []; scanDir = nil; exportURL = nil
        meshNode.geometry = nil
        runSession(reset: true)
        status = modelReady ? "Reset — tap Scan" : status
    }

    func setVoxel(cm: Int) {
        guard cm != voxelCm else { return }
        voxelCm = cm
        reset()
    }

    private func newScanFolder() {
        let f = DateFormatter(); f.dateFormat = "yyyyMMdd-HHmmss"
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Scans/Scan-\(f.string(from: Date()))", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir.appendingPathComponent("images"), withIntermediateDirectories: true)
        scanDir = dir
    }

    // MARK: - Per frame

    fileprivate func handle(frame: ARFrame) {
        let cam = frame.camera
        switch cam.trackingState {
        case .normal: trackingText = "Tracking OK"
        case .notAvailable: trackingText = "Tracking unavailable"
        case .limited(let r):
            switch r {
            case .excessiveMotion: trackingText = "Slow down"
            case .insufficientFeatures: trackingText = "Need more texture / light"
            case .initializing: trackingText = "Initialising — move sideways a little"
            case .relocalizing: trackingText = "Relocalising"
            @unknown default: trackingText = "Limited"
            }
        }
        let pose = cam.transform
        let spinning = prevFramePose.map { Self.angle($0, pose) > 1.2 } ?? false   // blur rejection
        prevFramePose = pose
        guard isScanning, modelReady, case .normal = cam.trackingState, !spinning else { return }

        // 1) Depth keyframe for live fusion
        if Self.movedEnough(from: lastFusedPose, to: pose, trans: 0.03, deg: 3), !worker.busy {
            let job = FusionWorker.Job(
                image: frame.capturedImage,
                camera: PinholeCamera(intrinsics: cam.intrinsics,
                                      imageWidth: Int(cam.imageResolution.width),
                                      imageHeight: Int(cam.imageResolution.height),
                                      transform: pose),
                featurePoints: frame.rawFeaturePoints?.points ?? [])
            let accepted = worker.submit(job) { result in
                Task { @MainActor in self.apply(result) }
            }
            if accepted { lastFusedPose = pose }
        }

        // 2) Sharp full-res photo for the full-detail photogrammetry pass
        if savePhotos, !photoInFlight, Self.movedEnough(from: lastPhotoPose, to: pose, trans: 0.10, deg: 8) {
            photoInFlight = true
            lastPhotoPose = pose
            if hiResSupported {
                sceneView.session.captureHighResolutionFrame { hiFrame, _ in
                    Task { @MainActor in
                        if let hiFrame {
                            self.savePhoto(hiFrame.capturedImage, camera: hiFrame.camera, timestamp: hiFrame.timestamp)
                        } else {
                            self.photoInFlight = false
                        }
                    }
                }
            } else {
                savePhoto(frame.capturedImage, camera: cam, timestamp: frame.timestamp)
            }
        }
    }

    private func apply(_ r: FusionWorker.Result) {
        guard let err = r.fitError else {
            if isScanning { status = "Aim at textured surfaces so tracking points cover the view" }
            return
        }
        fusedFrames += 1
        fitError = err
        if isScanning { status = "Scanning — sweep slowly, cover every side" }
        if let tris = r.triangles {
            triangleCount = tris
            meshNode.geometry = r.geometry
        }
    }

    // MARK: - Photos

    private func savePhoto(_ pb: CVPixelBuffer, camera: ARCamera, timestamp: TimeInterval) {
        guard let dir = scanDir else { photoInFlight = false; return }
        let name = String(format: "IMG_%04d.jpg", photoRecords.count)
        let K = camera.intrinsics
        let t = camera.transform
        let rec = Exporter.PhotoRecord(
            file: "images/" + name,
            width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb),
            fx: K[0][0], fy: K[1][1], cx: K[2][0], cy: K[2][1],
            cameraToWorld: [t.columns.0, t.columns.1, t.columns.2, t.columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] },
            timestamp: timestamp)
        photoRecords.append(rec)
        photoCount = photoRecords.count
        let url = dir.appendingPathComponent(rec.file)
        let ctx = ciContext
        DispatchQueue.global(qos: .utility).async {
            let img = CIImage(cvPixelBuffer: pb)
            if let cs = CGColorSpace(name: CGColorSpace.sRGB),
               let data = ctx.jpegRepresentation(of: img, colorSpace: cs,
                                                 options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.93]) {
                try? data.write(to: url)
            }
            Task { @MainActor in self.photoInFlight = false }
        }
    }

    // MARK: - Export

    func export() {
        guard let dir = scanDir else { status = "Nothing scanned yet"; return }
        isScanning = false
        isExporting = true
        status = "Exporting…"
        let records = photoRecords
        worker.finalMesh { mesh in
            do {
                try Exporter.writePLY(mesh, to: dir.appendingPathComponent("mesh.ply"))
                try Exporter.writeOBJ(mesh, to: dir.appendingPathComponent("mesh.obj"))
                try Exporter.writePoses(records, to: dir)
                let zip = try Exporter.zip(folder: dir)
                let tris = mesh.indices.count / 3
                Task { @MainActor in
                    self.isExporting = false
                    self.status = "Exported \(tris) triangles + \(records.count) photos"
                    self.exportURL = zip
                }
            } catch {
                let msg = error.localizedDescription
                Task { @MainActor in
                    self.isExporting = false
                    self.status = "Export failed: \(msg)"
                }
            }
        }
    }

    // MARK: - Helpers

    nonisolated static func angle(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        let qa = simd_quatf(a), qb = simd_quatf(b)
        let d = abs(simd_dot(qa.vector, qb.vector))
        return 2 * acos(min(1, d)) * 180 / .pi
    }

    nonisolated static func movedEnough(from a: simd_float4x4?, to b: simd_float4x4, trans: Float, deg: Float) -> Bool {
        guard let a else { return true }
        let dt = simd_distance(SIMD3(a.columns.3.x, a.columns.3.y, a.columns.3.z),
                               SIMD3(b.columns.3.x, b.columns.3.y, b.columns.3.z))
        return dt > trans || angle(a, b) > deg
    }
}

extension ScanEngine: ARSessionDelegate {
    // ARKit calls this on the main queue (no custom delegateQueue is set).
    nonisolated func session(_ session: ARSession, didUpdate frame: ARFrame) {
        MainActor.assumeIsolated { self.handle(frame: frame) }
    }

    nonisolated func session(_ session: ARSession, didFailWithError error: Error) {
        let msg = error.localizedDescription
        Task { @MainActor in self.status = "AR error: \(msg)" }
    }
}
