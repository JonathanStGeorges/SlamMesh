import Foundation
import simd

/// Sparse voxel-hashed TSDF (truncated signed distance field) with colour.
/// Fuses metric depth maps from many posed keyframes into one consistent surface,
/// then extracts a mesh with Surface Nets. Not thread-safe: use from one serial queue.
final class TSDFVolume {

    struct Voxel {
        var sdf: Float = 1      // normalised to [-1, 1]
        var weight: Float = 0
        var r: Float = 0, g: Float = 0, b: Float = 0
    }

    struct BlockKey: Hashable {
        var x: Int32, y: Int32, z: Int32
        @inline(__always) func offset(_ dx: Int32, _ dy: Int32, _ dz: Int32) -> BlockKey { BlockKey(x: x + dx, y: y + dy, z: z + dz) }
    }

    final class Block {
        var voxels = [Voxel](repeating: Voxel(), count: TSDFVolume.B * TSDFVolume.B * TSDFVolume.B)
    }

    struct BlockMesh {
        var positions: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var colors: [SIMD3<Float>] = []
        var indices: [UInt32] = []
    }

    static let B = 8                      // voxels per block edge
    let voxelSize: Float
    let truncation: Float                  // metres
    let maxWeight: Float = 64
    let maxBlocks = 40_000

    private(set) var blocks: [BlockKey: Block] = [:]
    private var dirty = Set<BlockKey>()
    private var meshCache: [BlockKey: BlockMesh] = [:]

    var blockCount: Int { blocks.count }

    init(voxelSize: Float) {
        self.voxelSize = voxelSize
        self.truncation = voxelSize * 4
    }

    private var blockSize: Float { voxelSize * Float(Self.B) }

    @inline(__always) private func blockKey(for p: SIMD3<Float>) -> BlockKey {
        let s = blockSize
        return BlockKey(x: Int32(floor(p.x / s)), y: Int32(floor(p.y / s)), z: Int32(floor(p.z / s)))
    }

    // MARK: - Integration

    /// depth: metric depth (0 = invalid), rgb: 0...1 per pixel, both at camera.width x camera.height.
    func integrate(depth: [Float], rgb: [SIMD3<Float>], camera cam: PinholeCamera, maxDepth: Float) {
        let w = cam.width, h = cam.height
        // 1. Allocate blocks around observed surface points
        var touched = Set<BlockKey>()
        let step = 2
        for v in stride(from: 0, to: h, by: step) {
            for u in stride(from: 0, to: w, by: step) {
                let z = depth[v * w + u]
                if z <= 0 || z > maxDepth { continue }
                for dz in [-truncation, 0, truncation] {
                    let p = cam.unproject(u: Float(u), v: Float(v), depth: z + dz)
                    touched.insert(blockKey(for: p))
                }
            }
        }
        for key in touched where blocks[key] == nil {
            if blocks.count >= maxBlocks { break }
            blocks[key] = Block()
        }

        // 2. Project every voxel of each touched block into the depth map and update it
        let B = Self.B
        let vs = voxelSize
        let bs = blockSize
        let trunc = truncation
        for key in touched {
            guard let block = blocks[key] else { continue }
            let origin = SIMD3<Float>(Float(key.x), Float(key.y), Float(key.z)) * bs
            var changed = false
            for iz in 0..<B {
                for iy in 0..<B {
                    for ix in 0..<B {
                        let pw = origin + SIMD3<Float>(Float(ix) + 0.5, Float(iy) + 0.5, Float(iz) + 0.5) * vs
                        guard let uvz = cam.project(pw) else { continue }
                        let ui = Int(uvz.x.rounded()), vi = Int(uvz.y.rounded())
                        if ui < 0 || vi < 0 || ui >= w || vi >= h { continue }
                        let idx = vi * w + ui
                        let zMeas = depth[idx]
                        if zMeas <= 0 || zMeas > maxDepth { continue }
                        let diff = zMeas - uvz.z
                        if diff < -trunc { continue }            // voxel is hidden behind the surface
                        let sdf = min(1, diff / trunc)
                        let i = (iz * B + iy) * B + ix
                        var vox = block.voxels[i]
                        // Weight down far + grazing observations a little
                        let obsW: Float = max(0.2, 1 - zMeas / (maxDepth * 1.5))
                        let nw = vox.weight + obsW
                        vox.sdf = (vox.sdf * vox.weight + sdf * obsW) / nw
                        if abs(diff) < trunc {
                            let c = rgb[idx]
                            vox.r = (vox.r * vox.weight + c.x * obsW) / nw
                            vox.g = (vox.g * vox.weight + c.y * obsW) / nw
                            vox.b = (vox.b * vox.weight + c.z * obsW) / nw
                        }
                        vox.weight = min(nw, maxWeight)
                        block.voxels[i] = vox
                        changed = true
                    }
                }
            }
            if changed {
                for dz: Int32 in -1...1 { for dy: Int32 in -1...1 { for dx: Int32 in -1...1 {
                    dirty.insert(key.offset(dx, dy, dz))
                } } }
            }
        }
    }

    // MARK: - Meshing (Surface Nets)

    /// Re-meshes changed blocks and returns the full mesh.
    func extractMesh(minWeight: Float = 2) -> BlockMesh {
        for key in dirty {
            if blocks[key] == nil { meshCache[key] = nil; continue }
            let m = meshBlock(key, minWeight: minWeight)
            meshCache[key] = m.indices.isEmpty ? nil : m
        }
        dirty.removeAll(keepingCapacity: true)

        var out = BlockMesh()
        let totalV = meshCache.values.reduce(0) { $0 + $1.positions.count }
        let totalI = meshCache.values.reduce(0) { $0 + $1.indices.count }
        out.positions.reserveCapacity(totalV); out.normals.reserveCapacity(totalV)
        out.colors.reserveCapacity(totalV); out.indices.reserveCapacity(totalI)
        for m in meshCache.values {
            let base = UInt32(out.positions.count)
            out.positions += m.positions
            out.normals += m.normals
            out.colors += m.colors
            out.indices += m.indices.map { $0 + base }
        }
        return out
    }

    private func meshBlock(_ key: BlockKey, minWeight: Float) -> BlockMesh {
        let B = Self.B
        let N = B + 2            // local samples -1 ... B
        // Gather SDF / colour / validity in a padded (B+2)^3 grid
        var nb = [Block?](repeating: nil, count: 27)
        for dz: Int32 in -1...1 { for dy: Int32 in -1...1 { for dx: Int32 in -1...1 {
            nb[Int((dz + 1) * 9 + (dy + 1) * 3 + (dx + 1))] = blocks[key.offset(dx, dy, dz)]
        } } }
        var sdf = [Float](repeating: 1, count: N * N * N)
        var col = [SIMD3<Float>](repeating: .zero, count: N * N * N)
        var ok = [Bool](repeating: false, count: N * N * N)
        @inline(__always) func gi(_ x: Int, _ y: Int, _ z: Int) -> Int { ((z + 1) * N + (y + 1)) * N + (x + 1) }
        for z in -1...B { for y in -1...B { for x in -1...B {
            let bx = x < 0 ? 0 : (x >= B ? 2 : 1)
            let by = y < 0 ? 0 : (y >= B ? 2 : 1)
            let bz = z < 0 ? 0 : (z >= B ? 2 : 1)
            guard let blk = nb[bz * 9 + by * 3 + bx] else { continue }
            let lx = (x + B) % B, ly = (y + B) % B, lz = (z + B) % B
            let v = blk.voxels[(lz * B + ly) * B + lx]
            let g = gi(x, y, z)
            if v.weight >= minWeight {
                sdf[g] = v.sdf; col[g] = SIMD3(v.r, v.g, v.b); ok[g] = true
            }
        } } }

        var mesh = BlockMesh()
        // Vertex per cell (cells -1 ... B-1; a cell spans samples c ... c+1)
        let C = B + 1
        var cellVert = [Int32](repeating: -1, count: C * C * C)
        @inline(__always) func ci(_ x: Int, _ y: Int, _ z: Int) -> Int { ((z + 1) * C + (y + 1)) * C + (x + 1) }
        let origin = SIMD3<Float>(Float(key.x), Float(key.y), Float(key.z)) * blockSize
        let vs = voxelSize
        let edges: [(Int, Int)] = [(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(4,6),(5,7),(0,4),(1,5),(2,6),(3,7)]

        for z in -1..<B { for y in -1..<B { for x in -1..<B {
            var c = [Float](repeating: 0, count: 8)
            var cc = [SIMD3<Float>](repeating: .zero, count: 8)
            var valid = true, anyNeg = false, anyPos = false
            for k in 0..<8 {
                let g = gi(x + (k & 1), y + ((k >> 1) & 1), z + ((k >> 2) & 1))
                if !ok[g] { valid = false; break }
                c[k] = sdf[g]; cc[k] = col[g]
                if c[k] < 0 { anyNeg = true } else { anyPos = true }
            }
            guard valid, anyNeg, anyPos else { continue }
            // Average of edge zero crossings
            var acc = SIMD3<Float>.zero, accC = SIMD3<Float>.zero, n: Float = 0
            for (a, b) in edges where (c[a] < 0) != (c[b] < 0) {
                let t = c[a] / (c[a] - c[b])
                let pa = SIMD3<Float>(Float(a & 1), Float((a >> 1) & 1), Float((a >> 2) & 1))
                let pb = SIMD3<Float>(Float(b & 1), Float((b >> 1) & 1), Float((b >> 2) & 1))
                acc += pa + (pb - pa) * t
                accC += cc[a] + (cc[b] - cc[a]) * t
                n += 1
            }
            let local = acc / n + SIMD3<Float>(Float(x), Float(y), Float(z)) + 0.5   // voxel centres sit at +0.5
            // SDF gradient -> normal (points out of the surface, toward free space)
            let gx = (c[1] + c[3] + c[5] + c[7]) - (c[0] + c[2] + c[4] + c[6])
            let gy = (c[2] + c[3] + c[6] + c[7]) - (c[0] + c[1] + c[4] + c[5])
            let gz = (c[4] + c[5] + c[6] + c[7]) - (c[0] + c[1] + c[2] + c[3])
            var nrm = SIMD3<Float>(gx, gy, gz)
            let len = simd_length(nrm)
            nrm = len > 1e-6 ? nrm / len : SIMD3(0, 1, 0)
            cellVert[ci(x, y, z)] = Int32(mesh.positions.count)
            mesh.positions.append(origin + local * vs)
            mesh.normals.append(nrm)
            mesh.colors.append(accC / n)
        } } }

        // Quads: one per sign-changing edge owned by this block (edges starting at samples 0..B-1)
        for z in 0..<B { for y in 0..<B { for x in 0..<B {
            let g0 = gi(x, y, z)
            guard ok[g0] else { continue }
            let s0 = sdf[g0] < 0
            for axis in 0..<3 {
                let (ex, ey, ez) = axis == 0 ? (1, 0, 0) : (axis == 1 ? (0, 1, 0) : (0, 0, 1))
                let g1 = gi(x + ex, y + ey, z + ez)
                guard ok[g1], (sdf[g1] < 0) != s0 else { continue }
                // The four cells sharing this edge
                let cells: [(Int, Int, Int)]
                switch axis {
                case 0:  cells = [(x, y - 1, z - 1), (x, y, z - 1), (x, y, z), (x, y - 1, z)]
                case 1:  cells = [(x - 1, y, z - 1), (x - 1, y, z), (x, y, z), (x, y, z - 1)]
                default: cells = [(x - 1, y - 1, z), (x, y - 1, z), (x, y, z), (x - 1, y, z)]
                }
                var q = [UInt32]()
                for (a, b, cz) in cells {
                    let vi = cellVert[ci(a, b, cz)]
                    if vi < 0 { break }
                    q.append(UInt32(vi))
                }
                guard q.count == 4 else { continue }
                if s0 {   // flip so triangles face the free-space side
                    mesh.indices += [q[0], q[1], q[2], q[0], q[2], q[3]]
                } else {
                    mesh.indices += [q[0], q[2], q[1], q[0], q[3], q[2]]
                }
            }
        } } }
        return mesh
    }

    // MARK: - Reset

    func reset() {
        blocks.removeAll(); dirty.removeAll(); meshCache.removeAll()
    }
}
