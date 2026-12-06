// Full-detail reconstruction of a SlamMesh scan on your Mac (Apple silicon, macOS 12+).
// Uses Apple's Object Capture photogrammetry on the sharp photos the phone saved.
//
//   swift refine.swift <unzipped Scan folder> [detail]
//   detail: preview | reduced | medium | full (default) | raw
//
// Output: <Scan folder>/refined/  (OBJ + textures) and <Scan folder>/refined.usdz

import Foundation
import RealityKit

let args = CommandLine.arguments
guard args.count >= 2 else {
    print("Usage: swift refine.swift <Scan folder> [preview|reduced|medium|full|raw]")
    exit(1)
}
let scan = URL(fileURLWithPath: args[1], isDirectory: true)
let images = scan.appendingPathComponent("images", isDirectory: true)
let detailName = args.count >= 3 ? args[2] : "full"
let detail: PhotogrammetrySession.Request.Detail = {
    switch detailName {
    case "preview": return .preview
    case "reduced": return .reduced
    case "medium": return .medium
    case "raw": return .raw
    default: return .full
    }
}()

guard PhotogrammetrySession.isSupported else {
    print("Object Capture isn't supported on this Mac.")
    exit(1)
}

var config = PhotogrammetrySession.Configuration()
config.featureSensitivity = .high        // better on low-texture surfaces
config.sampleOrdering = .sequential      // photos were taken in order while walking around

let objDir = scan.appendingPathComponent("refined", isDirectory: true)
try? FileManager.default.createDirectory(at: objDir, withIntermediateDirectories: true)
let usdz = scan.appendingPathComponent("refined.usdz")

let session = try PhotogrammetrySession(input: images, configuration: config)
print("Reconstructing \(images.path) at '\(detailName)' detail… (this can take a while)")

Task {
    do {
        var remaining = detail == .raw ? 1 : 2
        for try await output in session.outputs {
            switch output {
            case .requestProgress(_, let fraction):
                print(String(format: "  %.0f%%", fraction * 100))
            case .requestComplete(_, let result):
                if case .modelFile(let url) = result { print("Saved \(url.path)") }
                remaining -= 1
            case .requestError(let req, let err):
                print("Request failed: \(req) — \(err)")
                remaining -= 1
            case .invalidSample(let id, let reason):
                print("  skipped image \(id): \(reason)")
            case .processingComplete:
                print(remaining == 0 ? "Done." : "Finished with errors.")
                exit(0)
            default:
                break
            }
        }
    } catch {
        print("Session error: \(error)")
        exit(1)
    }
}

var requests: [PhotogrammetrySession.Request] = [.modelFile(url: objDir, detail: detail)]  // folder => OBJ + MTL + textures
if detail != .raw { requests.append(.modelFile(url: usdz, detail: detail)) }               // raw is folder-only
try session.process(requests: requests)
RunLoop.main.run()
