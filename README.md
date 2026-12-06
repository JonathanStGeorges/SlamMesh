# SlamMesh — SLAM mesh mapper for iPhone (no LiDAR)

## ▶ Web app — runs in Safari on your iPhone, no install

**https://jonathanstgeorges.github.io/SlamMesh/**

Open it in Safari, tap **Start camera**, allow camera and motion access, and sweep slowly round the subject.
The first launch downloads the on-device depth model (~25–50 MB, cached afterwards).

How the web version works (all on the phone, nothing uploaded):
- **Depth**: Depth Anything V2 Small runs in the browser (WebGPU, falling back to WebAssembly).
- **SLAM**: dense frame-to-model tracking. Each frame's relative depth is scale-and-shift-fitted against the
  growing 3D model, then aligned by point-to-plane ICP. The gyroscope is used as a rotation prior and auto-calibrated
  (axes and units) during the first frames.
- **Mapping**: voxel-hashed colour TSDF fusion, with model ray casting and Surface Nets meshing, in a Web Worker.
- **Export**: a zip with `mesh.ply`, `mesh.obj`, sharp keyframe photos, `poses.json` and a COLMAP model.

Scale comes from the **Subject distance** setting on the start screen: set it roughly right and the units are about metres.

Tests: `node tests/synthetic.test.mjs frames=70` runs the SLAM core against a synthetic scene with ground truth
(per-frame unknown depth scale, drifting shift, warp bias, pixel noise, noisy gyro). It passes with about 8 mm
median mesh error over a 138° orbit.

---

## Native iOS app (ARKit) — needs a Mac/PC once to install

Two-stage scanner:

1. **Live, on the phone:** ARKit visual-inertial SLAM tracks the phone's 6-DoF pose. Each keyframe goes through
   Depth Anything V2 (Core ML, on the Neural Engine) for dense depth. That depth is relative, so every frame is
   scale-fitted to ARKit's metric SLAM feature points (robust least squares). It's then fused into a sparse,
   voxel-hashed colour TSDF, and a Surface Nets mesh is drawn over the camera view as you scan.
2. **Full detail, on the Mac:** while scanning, the app also saves sharp full-resolution photos with their SLAM
   poses. `Mac/refine.swift` runs Apple's Object Capture photogrammetry on them to get a dense, textured,
   millimetre-level model. That's the "every smallest detail" pass.

## Run it on your iPhone

Needs: a Mac with Xcode 16+ (your MacBook Air M1 is fine), the iPhone 13 on iOS 17+, and a USB cable.

1. Open `SlamMesh.swiftpm` in Xcode (double-click it).
2. Click the **SlamMesh** target → *Signing & Capabilities* → pick your Apple ID under **Team**
   (*Xcode → Settings → Accounts* to add one; a free account works, but the app then expires after 7 days).
3. Plug in the iPhone, pick it as the run destination, then press ▶.
   - On the phone, turn on *Settings → Privacy & Security → Developer Mode* if asked.
   - On the phone, trust your developer certificate under *Settings → General → VPN & Device Management* if asked.
4. First launch downloads the ~50 MB depth model from Hugging Face once, then it works offline.

## Scanning tips

- Wait for **Tracking OK**, tap **Scan**, then move slowly and steadily. Sideways motion helps SLAM more than turning on the spot.
- Keep 0.3–2 m from the subject. Monocular depth is cut off at 3 m.
- Textured, well-lit surfaces work best. Blank white walls and glass give SLAM nothing to track.
- Go all the way round and cover top and bottom angles, so you get about 60–200 photos.
- **Voxel:** 1 cm = finest live mesh (small objects), 2 cm = default, 4 cm = whole rooms. Changing it resets the scan.
- **Scale err** is the median mismatch between AI depth and SLAM depth. Under about 6% is good.
- Tap **Share** to zip the scan and AirDrop it to the Mac.

## What's in the export (`Scan-YYYYMMDD-HHMMSS.zip`)

| File | What |
|---|---|
| `mesh.ply` / `mesh.obj` | Live fused mesh with vertex colours, in metres, Y up. OBJ imports into Fusion and Blender. |
| `images/IMG_xxxx.jpg` | Sharp full-res keyframes |
| `poses.json` | Intrinsics and camera-to-world pose (ARKit) for each photo |
| `colmap/sparse/0/` | The same poses as a COLMAP text model, for COLMAP MVS, nerfstudio or Gaussian splatting on the G14's RTX 5070 |

## Full-detail reconstruction on the Mac

```bash
unzip Scan-*.zip -d Scan
swift Mac/refine.swift Scan full      # or: medium (faster) / raw (max detail, huge, OBJ only)
```

You get `Scan/refined/` (OBJ + textures) and `Scan/refined.usdz`. Quick Look opens the `.usdz`.

## Honest limits

- Without LiDAR, the **live** mesh comes from AI depth: smooth and good for layout and shape, but fine detail
  below about 1 cm comes from the photogrammetry pass, not the live mesh.
- Shiny, transparent and featureless surfaces are hard for every camera-only method.
- Very large spaces build up a little SLAM drift. Scan rooms in one continuous pass, without pausing for long.

## Code map

| File | Role |
|---|---|
| `ScanEngine.swift` | ARKit session, keyframe selection, blur rejection, photo capture, UI state |
| `FusionWorker.swift` | Background pipeline: depth → scale fit → fusion → mesh |
| `DepthEstimator.swift` | Downloads, compiles and runs Depth Anything V2 Small (Core ML) |
| `ScaleAligner.swift` | Camera model and the robust relative→metric depth fit against SLAM points |
| `TSDFVolume.swift` | Voxel-hashed colour TSDF and per-block Surface Nets meshing |
| `Exporter.swift` | PLY / OBJ / poses / COLMAP export and zipping |
