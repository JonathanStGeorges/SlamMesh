import SwiftUI
import ARKit

@main
struct SlamMeshApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
                .preferredColorScheme(.dark)
        }
    }
}

struct ARViewContainer: UIViewRepresentable {
    let engine: ScanEngine
    func makeUIView(context: Context) -> ARSCNView { engine.sceneView }
    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

struct ContentView: View {
    @StateObject private var engine = ScanEngine()
    @State private var showShare = false

    var body: some View {
        ZStack {
            ARViewContainer(engine: engine)
                .ignoresSafeArea()

            VStack(spacing: 10) {
                // Top: status
                VStack(alignment: .leading, spacing: 4) {
                    Text(engine.status).font(.subheadline.weight(.semibold))
                    HStack(spacing: 12) {
                        Label(engine.trackingText, systemImage: "location.viewfinder")
                        Spacer()
                    }.font(.caption)
                    HStack(spacing: 12) {
                        stat("Fused", "\(engine.fusedFrames)")
                        stat("Photos", "\(engine.photoCount)")
                        stat("Tris", engine.triangleCount >= 1000 ? "\(engine.triangleCount / 1000)k" : "\(engine.triangleCount)")
                        stat("Scale err", String(format: "%.0f%%", engine.fitError * 100))
                    }
                    if !engine.modelReady {
                        ProgressView(value: engine.modelProgress).tint(.cyan)
                    }
                }
                .padding(12)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
                .padding(.horizontal)

                Spacer()

                // Bottom: controls
                VStack(spacing: 10) {
                    HStack {
                        Text("Voxel").font(.caption)
                        Picker("Voxel", selection: Binding(get: { engine.voxelCm }, set: { engine.setVoxel(cm: $0) })) {
                            Text("1 cm").tag(1); Text("2 cm").tag(2); Text("4 cm").tag(4)
                        }
                        .pickerStyle(.segmented)
                        .disabled(engine.isScanning)
                    }
                    HStack {
                        Toggle("Mesh", isOn: $engine.showMesh)
                        Toggle("Photos", isOn: $engine.savePhotos)
                    }.font(.caption)

                    HStack(spacing: 12) {
                        Button { engine.reset() } label: {
                            Image(systemName: "arrow.counterclockwise").frame(width: 50, height: 50)
                        }
                        .buttonStyle(.bordered)

                        Button { engine.toggleScan() } label: {
                            Label(engine.isScanning ? "Pause" : "Scan",
                                  systemImage: engine.isScanning ? "pause.fill" : "record.circle")
                                .frame(maxWidth: .infinity, minHeight: 50)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(engine.isScanning ? .orange : .cyan)
                        .disabled(!engine.modelReady)

                        Button { engine.export() } label: {
                            Group {
                                if engine.isExporting { ProgressView() } else { Image(systemName: "square.and.arrow.up") }
                            }.frame(width: 50, height: 50)
                        }
                        .buttonStyle(.bordered)
                        .disabled(engine.isExporting || engine.fusedFrames == 0)
                    }
                }
                .padding(12)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 18))
                .padding(.horizontal)
                .padding(.bottom, 8)
            }
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            engine.start()
        }
        .onChange(of: engine.exportURL) { _, url in showShare = url != nil }
        .sheet(isPresented: $showShare) {
            if let url = engine.exportURL { ShareSheet(items: [url]) }
        }
    }

    private func stat(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(value).font(.callout.monospacedDigit().weight(.bold))
            Text(title).font(.caption2).foregroundStyle(.secondary)
        }
    }
}

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
