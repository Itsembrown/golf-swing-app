import Foundation
import CoreML
import AVFoundation
import CoreImage
import UIKit

// MARK: - Helpers

enum BenchError: Error {
    case missing(String)
    case noVideo
    case badOutput(String)
}

struct Expected: Decodable {
    let clip_id: Int
    let clip_len: Int
    let raw_keypoints_first5: [[Double]]
    let event_frames_true: [Int]
    let event_frames_pred: [Int]
}

// One validation clip: its id, label length, and the 8 true event frames.
struct ManifestEntry: Decodable {
    let id: Int
    let clip_len: Int
    let events: [Int]
}

func nowMs() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000 }

func mean(_ v: [Double]) -> Double { v.isEmpty ? 0 : v.reduce(0, +) / Double(v.count) }

func percentile(_ v: [Double], _ p: Double) -> Double {
    guard !v.isEmpty else { return 0 }
    let s = v.sorted()
    let idx = min(s.count - 1, max(0, Int((p * Double(s.count)).rounded(.up)) - 1))
    return s[idx]
}

func peakResidentMB() -> Double {
    var info = mach_task_basic_info()
    var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Double(info.resident_size_max) / 1_048_576 : 0
}

func footprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : 0
}

func thermalString() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

func machineId() -> String {
    var u = utsname()
    uname(&u)
    return withUnsafePointer(to: &u.machine) {
        $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
    }
}

struct ClipResult {
    var decodeMs = 0.0
    var poseMs: [Double] = []     // MoveNet time per processed frame (includes filling the input array)
    var cnnMs: [Double] = []      // 1D CNN time per 64-frame window
    var totalMs = 0.0             // decode + pose + normalize + CNN + event decoding
    var videoFrames = 0           // frames in the original clip
    var preds: [Int] = []         // predicted event frames in ORIGINAL frame numbers
    var rawKps: [[Float]] = []
}

// MARK: - Pipeline (MoveNet -> normalize -> 1D CNN)

final class Pipeline {
    let pose: MLModel
    let cnn: MLModel
    let poseInput: MLMultiArray
    let cnnInput: MLMultiArray

    init(units: MLComputeUnits) throws {
        pose = try Pipeline.load("MoveNetThunder", units)
        cnn = try Pipeline.load("GolfEventCNN", units)
        poseInput = try MLMultiArray(shape: [1, 256, 256, 3], dataType: .int32)
        cnnInput = try MLMultiArray(shape: [1, 64, 51], dataType: .float32)
    }

    static func load(_ name: String, _ units: MLComputeUnits) throws -> MLModel {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            throw BenchError.missing(name + ".mlmodelc")
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        return try MLModel(contentsOf: url, configuration: cfg)
    }

    // Decode the video. Every frame is always decoded (video codecs need that), but the expensive
    // resize-to-256x256 and RGB conversion is done either for every frame (lazy = false, the original
    // behaviour) or only for the frames that will actually be used (lazy = true, the optimization).
    // Returns the converted frames and the TOTAL number of frames in the clip.
    static func decodeFrames(url: URL, skip: Int, lazy: Bool, size: Int = 256) throws -> (frames: [[UInt8]], total: Int) {
        let asset = AVURLAsset(url: url)
        guard let track = asset.tracks(withMediaType: .video).first else { throw BenchError.noVideo }
        let reader = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        reader.add(out)
        reader.startReading()
        let ci = CIContext()
        let cs = CGColorSpaceCreateDeviceRGB()
        var frames: [[UInt8]] = []
        var index = -1
        while let sb = out.copyNextSampleBuffer() {
            index += 1
            if lazy && skip > 1 && index % skip != 0 { continue }
            guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
            let img = CIImage(cvPixelBuffer: pb)
            guard let cg = ci.createCGImage(img, from: img.extent) else { continue }
            var rgba = [UInt8](repeating: 0, count: size * size * 4)
            rgba.withUnsafeMutableBytes { raw in
                if let c = CGContext(data: raw.baseAddress, width: size, height: size,
                                     bitsPerComponent: 8, bytesPerRow: size * 4, space: cs,
                                     bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
                    c.interpolationQuality = .high
                    c.draw(cg, in: CGRect(x: 0, y: 0, width: size, height: size))
                }
            }
            var rgb = [UInt8](repeating: 0, count: size * size * 3)
            for i in 0..<(size * size) {
                rgb[3 * i] = rgba[4 * i]
                rgb[3 * i + 1] = rgba[4 * i + 1]
                rgb[3 * i + 2] = rgba[4 * i + 2]
            }
            frames.append(rgb)
        }
        return (frames, index + 1)
    }

    // MoveNet: one frame -> 51 numbers (17 joints x [y, x, score])
    func poseKeypoints(_ rgb: [UInt8]) throws -> [Float] {
        let n = rgb.count
        let p = poseInput.dataPointer.bindMemory(to: Int32.self, capacity: n)
        for i in 0..<n { p[i] = Int32(rgb[i]) }
        let fp = try MLDictionaryFeatureProvider(dictionary: ["input": MLFeatureValue(multiArray: poseInput)])
        let out = try pose.prediction(from: fp)
        let name = out.featureNames.contains("Identity") ? "Identity" : (out.featureNames.first ?? "")
        guard let arr = out.featureValue(for: name)?.multiArrayValue else {
            throw BenchError.badOutput("MoveNet output not found")
        }
        var kp = [Float](repeating: 0, count: 51)
        for j in 0..<17 {
            for c in 0..<3 {
                let idx: [NSNumber] = [NSNumber(value: 0), NSNumber(value: 0), NSNumber(value: j), NSNumber(value: c)]
                kp[j * 3 + c] = arr[idx].floatValue
            }
        }
        return kp
    }

    // Same normalization as in training: center on hip midpoint, scale by median torso length.
    func normalize(_ kps: [[Float]]) -> [[Float]] {
        func hip(_ k: [Float]) -> (Float, Float) { ((k[33] + k[36]) / 2, (k[34] + k[37]) / 2) }
        func sh(_ k: [Float]) -> (Float, Float) { ((k[15] + k[18]) / 2, (k[16] + k[19]) / 2) }
        var torso: [Float] = []
        for k in kps {
            let h = hip(k), s = sh(k)
            torso.append(((s.0 - h.0) * (s.0 - h.0) + (s.1 - h.1) * (s.1 - h.1)).squareRoot())
        }
        let sorted = torso.sorted()
        let m: Float = sorted.count % 2 == 1
            ? sorted[sorted.count / 2]
            : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
        let scale = m + 1e-6
        return kps.map { k in
            var o = k
            let h = hip(k)
            for j in 0..<17 {
                o[j * 3] = (k[j * 3] - h.0) / scale
                o[j * 3 + 1] = (k[j * 3 + 1] - h.1) / scale
            }
            return o
        }
    }

    // 1D CNN: 64 frames x 51 features -> 64 x 9 probabilities
    func cnnProbs(_ window: [[Float]]) throws -> [[Float]] {
        let p = cnnInput.dataPointer.bindMemory(to: Float.self, capacity: 64 * 51)
        var idx = 0
        for row in window { for v in row { p[idx] = v; idx += 1 } }
        let fp = try MLDictionaryFeatureProvider(dictionary: ["keypoints": MLFeatureValue(multiArray: cnnInput)])
        let out = try cnn.prediction(from: fp)
        let name = out.featureNames.contains("probs") ? "probs" : (out.featureNames.first ?? "")
        guard let arr = out.featureValue(for: name)?.multiArrayValue else {
            throw BenchError.badOutput("CNN output not found")
        }
        var res = [[Float]](repeating: [Float](repeating: 0, count: 9), count: 64)
        if arr.dataType == .float32 {
            let s = arr.strides.map { $0.intValue }
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for t in 0..<64 { for c in 0..<9 { res[t][c] = ptr[t * s[1] + c * s[2]] } }
        } else {
            for t in 0..<64 {
                for c in 0..<9 {
                    let idx: [NSNumber] = [NSNumber(value: 0), NSNumber(value: t), NSNumber(value: c)]
                    res[t][c] = arr[idx].floatValue
                }
            }
        }
        return res
    }

    // Whole clip: decode -> pose on every `skip`-th frame -> CNN windows -> event frames
    func processClip(url: URL, skip: Int, lazy: Bool) throws -> ClipResult {
        var r = ClipResult()
        let t0 = nowMs()
        let decoded = try Pipeline.decodeFrames(url: url, skip: skip, lazy: lazy)
        r.decodeMs = nowMs() - t0
        r.videoFrames = decoded.total
        let frames = decoded.frames
        // In lazy mode only every skip-th frame was converted already; otherwise pick every skip-th here.
        let step = lazy ? 1 : skip

        var kps: [[Float]] = []
        var i = 0
        while i < frames.count {
            let a = nowMs()
            kps.append(try poseKeypoints(frames[i]))
            r.poseMs.append(nowMs() - a)
            i += step
        }
        if kps.isEmpty { throw BenchError.noVideo }
        r.rawKps = kps

        var feats = normalize(kps)
        let L = feats.count
        while feats.count < 64 { feats.append(feats[feats.count - 1]) }
        let n = feats.count
        var probs = [[Float]](repeating: [Float](repeating: 0, count: 9), count: n)
        var cnt = [Float](repeating: 0, count: n)
        var starts = Array(stride(from: 0, through: n - 64, by: 16))
        if starts.last! != n - 64 { starts.append(n - 64) }
        for s in starts {
            let a = nowMs()
            let out = try cnnProbs(Array(feats[s..<(s + 64)]))
            r.cnnMs.append(nowMs() - a)
            for t in 0..<64 {
                for c in 0..<9 { probs[s + t][c] += out[t][c] }
                cnt[s + t] += 1
            }
        }
        for e in 0..<8 {
            var best = 0
            var bv = -Float.infinity
            for t in 0..<L {
                let v = probs[t][e] / cnt[t]
                if v > bv { bv = v; best = t }
            }
            r.preds.append(best * skip)
        }
        r.totalMs = nowMs() - t0
        return r
    }

    // MARK: Demo helpers

    // Turns a 256x256 RGB byte array into an image for display.
    static func image(fromRGB rgb: [UInt8], size: Int) -> UIImage? {
        guard let provider = CGDataProvider(data: Data(rgb) as CFData) else { return nil }
        let cs = CGColorSpaceCreateDeviceRGB()
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
        guard let cg = CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 24,
                               bytesPerRow: size * 3, space: cs, bitmapInfo: info, provider: provider,
                               decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return nil }
        return UIImage(cgImage: cg)
    }

    // Same event decoding as processClip, starting from raw keypoints. Returns frames in ORIGINAL frame numbers.
    func eventFrames(from kps: [[Float]], skip: Int) throws -> [Int] {
        var feats = normalize(kps)
        let L = feats.count
        while feats.count < 64 { feats.append(feats[feats.count - 1]) }
        let n = feats.count
        var probs = [[Float]](repeating: [Float](repeating: 0, count: 9), count: n)
        var cnt = [Float](repeating: 0, count: n)
        var starts = Array(stride(from: 0, through: n - 64, by: 16))
        if starts.last! != n - 64 { starts.append(n - 64) }
        for s in starts {
            let out = try cnnProbs(Array(feats[s..<(s + 64)]))
            for t in 0..<64 {
                for c in 0..<9 { probs[s + t][c] += out[t][c] }
                cnt[s + t] += 1
            }
        }
        var preds: [Int] = []
        for e in 0..<8 {
            var best = 0
            var bv = -Float.infinity
            for t in 0..<L {
                let v = probs[t][e] / cnt[t]
                if v > bv { bv = v; best = t }
            }
            preds.append(best * skip)
        }
        return preds
    }

    // Demo: decode, run MoveNet on every skip-th frame, find the events, then build images for display.
    // The timing is taken before the images are built, so it matches the pipeline cost only.
    func processForDemo(url: URL, skip: Int) throws -> DemoResult {
        var d = DemoResult()
        d.skip = skip
        let t0 = nowMs()
        let decoded = try Pipeline.decodeFrames(url: url, skip: skip, lazy: true)
        d.totalFrames = decoded.total
        var poseTimes: [Double] = []
        for rgb in decoded.frames {
            let a = nowMs()
            d.keypoints.append(try poseKeypoints(rgb))
            poseTimes.append(nowMs() - a)
        }
        if d.keypoints.isEmpty { throw BenchError.noVideo }
        d.preds = try eventFrames(from: d.keypoints, skip: skip)
        d.totalMs = nowMs() - t0
        d.poseMsMean = mean(poseTimes)
        for rgb in decoded.frames {
            if let img = Pipeline.image(fromRGB: rgb, size: 256) { d.frames.append(img) }
        }
        if d.frames.count != d.keypoints.count { throw BenchError.noVideo }
        return d
    }
}

// MARK: - Benchmark driver

final class Benchmark {
    static let units: [(String, MLComputeUnits)] = [
        ("CPU only", .cpuOnly),
        ("CPU+GPU", .cpuAndGPU),
        ("CPU+NeuralEngine", .cpuAndNeuralEngine),
        ("ALL", .all)
    ]

    let log: (String) -> Void
    let clipURL: URL
    let expected: Expected

    init(log: @escaping (String) -> Void) {
        self.log = log
        clipURL = Bundle.main.url(forResource: "test_clip", withExtension: "mp4")!
        let d = try! Data(contentsOf: Bundle.main.url(forResource: "test_clip_expected", withExtension: "json")!)
        expected = try! JSONDecoder().decode(Expected.self, from: d)
    }

    func header() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        log("Device: \(machineId()), iOS \(UIDevice.current.systemVersion)")
        log("Clip \(expected.clip_id): \(expected.clip_len) frames")
        log("Battery \(Int(UIDevice.current.batteryLevel * 100))%, thermal \(thermalString()), low-power mode: \(ProcessInfo.processInfo.isLowPowerModeEnabled)")
    }

    func run(unitIndex: Int, skip: Int, runs: Int, lazy: Bool) {
        let (name, cu) = Benchmark.units[unitIndex]
        log("--- \(name), skip=\(skip), convert-only-needed-frames=\(lazy), runs=\(runs)")
        do {
            let tl = nowMs()
            let p = try Pipeline(units: cu)
            let loadMs = nowMs() - tl
            let tw = nowMs()
            let warm = try p.processClip(url: clipURL, skip: skip, lazy: lazy)
            let warmMs = nowMs() - tw
            log(String(format: "model load %.0f ms; first run %.0f ms (includes Core ML specialization, not counted below)", loadMs, warmMs))
            if skip == 1 { log(keypointAgreement(warm.rawKps)) }
            var res: [ClipResult] = []
            var peakFoot = 0.0
            for _ in 0..<runs {
                res.append(try p.processClip(url: clipURL, skip: skip, lazy: lazy))
                peakFoot = max(peakFoot, footprintMB())
            }
            summarize(res, peakFoot: peakFoot)
        } catch {
            log("ERROR: \(error)")
        }
    }

    func summarize(_ res: [ClipResult], peakFoot: Double) {
        guard let first = res.first else { return }
        let pose = res.flatMap { $0.poseMs }
        let cnn = res.flatMap { $0.cnnMs }
        let tot = res.map { $0.totalMs }
        let dec = res.map { $0.decodeMs }
        let frames = Double(first.videoFrames)
        let meanTot = mean(tot)
        log(String(format: "MoveNet per frame: mean %.1f ms, p95 %.1f ms", mean(pose), percentile(pose, 0.95)))
        log(String(format: "CNN per 64-frame window: mean %.2f ms, p95 %.2f ms", mean(cnn), percentile(cnn, 0.95)))
        log(String(format: "video decode+resize per clip: mean %.0f ms", mean(dec)))
        log(String(format: "end-to-end per clip: mean %.0f ms, p95 %.0f ms (%.0f video frames)", meanTot, percentile(tot, 0.95), frames))
        log(String(format: "throughput: %.1f video frames/s (30 = real time)", frames / (meanTot / 1000)))
        log(String(format: "memory: footprint %.0f MB (sampled max), peak resident %.0f MB", peakFoot, peakResidentMB()))
        log("thermal: \(thermalString()), battery: \(Int(UIDevice.current.batteryLevel * 100))%")
        if let last = res.last { log(accuracy(last.preds)) }
    }

    func accuracy(_ preds: [Int]) -> String {
        let ev = expected.event_frames_true
        let tol = max(1, Int((Double(ev[5] - ev[0]) / 30.0).rounded(.toNearestOrEven)))
        var ok = 0, same = 0
        for i in 0..<8 {
            if abs(preds[i] - ev[i]) <= tol { ok += 1 }
            if preds[i] == expected.event_frames_pred[i] { same += 1 }
        }
        return "events: \(ok)/8 within tolerance \(tol) of truth; \(same)/8 identical to the Python prediction; pred=\(preds)"
    }

    func keypointAgreement(_ kps: [[Float]]) -> String {
        var maxD = 0.0, sum = 0.0, cnt = 0.0
        let n = min(5, kps.count, expected.raw_keypoints_first5.count)
        for f in 0..<n {
            for j in 0..<51 {
                let d = abs(Double(kps[f][j]) - expected.raw_keypoints_first5[f][j])
                maxD = max(maxD, d); sum += d; cnt += 1
            }
        }
        if cnt == 0 { return "keypoint check: no data" }
        return String(format: "MoveNet vs Python keypoints (first 5 frames): mean abs diff %.4f, max %.4f (coordinates are 0-1)", sum / cnt, maxD)
    }

    // On-device accuracy: runs every bundled validation clip and scores the 8 events with the
    // GolfDB tolerance (address-to-impact frames / 30, rounded, minimum 1).
    func accuracyRun(unitIndex: Int, skip: Int, lazy: Bool) {
        let (name, cu) = Benchmark.units[unitIndex]
        log("--- ACCURACY over bundled validation clips, \(name), skip=\(skip), convert-only-needed-frames=\(lazy)")
        guard let mURL = Bundle.main.url(forResource: "val_manifest", withExtension: "json"),
              let data = try? Data(contentsOf: mURL),
              let manifest = try? JSONDecoder().decode([ManifestEntry].self, from: data) else {
            log("ERROR: val_manifest.json missing or unreadable")
            return
        }
        do {
            let p = try Pipeline(units: cu)
            _ = try p.processClip(url: clipURL, skip: skip, lazy: lazy)   // warm-up, not scored
            var hits = [Int](repeating: 0, count: 8)
            var absErr = [Double](repeating: 0, count: 8)
            var used = 0
            var times: [Double] = []
            var frameSum = 0
            for m in manifest {
                guard let url = Bundle.main.url(forResource: "val_\(m.id)", withExtension: "mp4") else {
                    log("missing clip val_\(m.id).mp4")
                    continue
                }
                let r: ClipResult
                do {
                    r = try p.processClip(url: url, skip: skip, lazy: lazy)
                } catch {
                    log("clip \(m.id) failed: \(error)")
                    continue
                }
                let ev = m.events
                let tol = max(1, Int((Double(ev[5] - ev[0]) / 30.0).rounded(.toNearestOrEven)))
                for e in 0..<8 {
                    let d = abs(r.preds[e] - ev[e])
                    if d <= tol { hits[e] += 1 }
                    absErr[e] += Double(d)
                }
                used += 1
                times.append(r.totalMs)
                frameSum += r.videoFrames
            }
            guard used > 0 else {
                log("no clips processed")
                return
            }
            let n = Double(used)
            let per = hits.map { Double($0) / n }
            let overall = per.reduce(0, +) / 8
            let mid = per[1...6].reduce(0, +) / 6
            let errPer = absErr.map { $0 / n }
            let errAll = errPer.reduce(0, +) / 8
            let perStr = per.map { String(format: "%.3f", $0) }.joined(separator: ", ")
            let errStr = errPer.map { String(format: "%.1f", $0) }.joined(separator: ", ")
            let errAllStr = String(format: "%.2f", errAll)
            log("clips evaluated: \(used)")
            log("per-event PCE (dataset event order): [\(perStr)]")
            log(String(format: "overall PCE: %.3f; excluding address and finish: %.3f", overall, mid))
            log("mean abs frame error per event: [\(errStr)]; overall \(errAllStr) frames")
            let totalSec = times.reduce(0, +) / 1000
            log(String(format: "per-clip end-to-end: mean %.0f ms, p95 %.0f ms; %.1f video frames/s overall", mean(times), percentile(times, 0.95), Double(frameSum) / totalSec))
            log("thermal: \(thermalString()), battery: \(Int(UIDevice.current.batteryLevel * 100))%")
        } catch {
            log("ERROR: \(error)")
        }
    }

    // Repeats the clip for a fixed time; records battery, thermal state and throttling.
    func sustained(unitIndex: Int, skip: Int, seconds: Double, lazy: Bool) {
        let (name, cu) = Benchmark.units[unitIndex]
        log("--- SUSTAINED \(Int(seconds)) s, \(name), skip=\(skip), convert-only-needed-frames=\(lazy)")
        do {
            let p = try Pipeline(units: cu)
            _ = try p.processClip(url: clipURL, skip: skip, lazy: lazy)   // warm-up
            let b0 = UIDevice.current.batteryLevel
            let th0 = thermalString()
            var totals: [Double] = []
            let start = nowMs()
            while nowMs() - start < seconds * 1000 {
                totals.append(try p.processClip(url: clipURL, skip: skip, lazy: lazy).totalMs)
            }
            let b1 = UIDevice.current.batteryLevel
            let k = min(10, totals.count)
            let firstMean = mean(Array(totals.prefix(k)))
            let lastMean = mean(Array(totals.suffix(k)))
            log("clips processed: \(totals.count)")
            log(String(format: "per-clip time: first %d clips %.0f ms, last %d clips %.0f ms (higher later = throttling)", k, firstMean, k, lastMean))
            log("battery: \(Int(b0 * 100))% -> \(Int(b1 * 100))% (iOS reports about 5% steps here; too coarse to compare configurations)")
            log("thermal: \(th0) -> \(thermalString())")
        } catch {
            log("ERROR: \(error)")
        }
    }
}
