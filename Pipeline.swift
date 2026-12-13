import Foundation
import CoreML
import AVFoundation
import CoreImage
import UIKit

// MARK: - Helpers
//defines errors that can occur while loading model or processing video

enum BenchError: Error {
    case missing(String)
    case noVideo
    case badOutput(String)
}
//returns current time (ms)
//used to measure model inference and video processing speed
struct Expected: Decodable {
    let clip_id: Int
    let clip_len: Int
    let raw_keypoints_first5: [[Double]]
    let event_frames_true: [Int]
    let event_frames_pred: [Int]
}
//calculates the average value of an array
func nowMs() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000 }
//calculates a percentile, 95th percentile of inferce times
func mean(_ v: [Double]) -> Double { v.isEmpty ? 0 : v.reduce(0, +) / Double(v.count) }
//retrieves maximum resident memory use in app
func percentile(_ v: [Double], _ p: Double) -> Double {
    guard !v.isEmpty else { return 0 }
    let s = v.sorted()
    let idx = min(s.count - 1, max(0, Int((p * Double(s.count)).rounded(.up)) - 1))
    return s[idx]
}
//retrieves the max resident memeory used in app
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
//measures phsyical memeory footprint in app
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
//converts current iphone thermal state into text
//uses monitor possible thermial throttling during extended tests
func thermalString() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}
//gets hardware odenfidier of iphone running on benchmark
func machineId() -> String {
    var u = utsname()
    uname(&u)
    return withUnsafePointer(to: &u.machine) {
        $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
    }
}
//stores perfromave measuremnts and event prediions for one video
struct ClipResult {
    var decodeMs = 0.0
    var poseMs: [Double] = []     // MoveNet time per processed frame (includes filling the input array)
    var cnnMs: [Double] = []      // 1D CNN time per 64-frame window
    var totalMs = 0.0             // decode + pose + normalize + CNN + event decoding
    var videoFrames = 0           // frames in the original clip
    var preds: [Int] = []         // predicted event frames in ORIGINAL frame numbers
    var rawKps: [[Float]] = []
}

//pipeline (MoveNet -> normalize -> 1D CNN)

final class Pipeline {
    //core ml model pose estimation and temporal event detection
    let pose: MLModel
    let cnn: MLModel
    //reusable input arrays for both models
    //compute unti setting determines which hardware runs infernce
    let poseInput: MLMultiArray
    let cnnInput: MLMultiArray

    init(units: MLComputeUnits) throws {
        pose = try Pipeline.load("MoveNetThunder", units)
        cnn = try Pipeline.load("GolfEventCNN", units)
        //movenet expects 256x256 rgb input
        poseInput = try MLMultiArray(shape: [1, 256, 256, 3], dataType: .int32)
        //temporal cnn expects 64 frames with 51 features per frame
        cnnInput = try MLMultiArray(shape: [1, 64, 51], dataType: .float32)
    }
// loads complied core ml model from app video bundle
    static func load(_ name: String, _ units: MLComputeUnits) throws -> MLModel {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            throw BenchError.missing(name + ".mlmodelc")
        }
        //configures the hardware avaliable for model execution
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        return try MLModel(contentsOf: url, configuration: cfg)
    }

    // decode the video and resize every frame to 256x256 RGB (uint8).
    //every frame is resized 256x256 pixel for movent
    static func decodeFrames(url: URL, size: Int = 256) throws -> [[UInt8]] {
        let asset = AVURLAsset(url: url)
        //locates video track
        guard let track = asset.tracks(withMediaType: .video).first else { throw BenchError.noVideo }
        //AVAssestReader extracts frame from video
        let reader = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        reader.add(out)
        reader.startReading()
        //processes each decoded video frame
        let ci = CIContext()
        let cs = CGColorSpaceCreateDeviceRGB()
        var frames: [[UInt8]] = []
        while let sb = out.copyNextSampleBuffer() {
            guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
            let img = CIImage(cvPixelBuffer: pb)
            guard let cg = ci.createCGImage(img, from: img.extent) else { continue }
            //allocates a bugger for resized RGBA image
            var rgba = [UInt8](repeating: 0, count: size * size * 4)
            rgba.withUnsafeMutableBytes { raw in
                if let c = CGContext(data: raw.baseAddress, width: size, height: size,
                                     bitsPerComponent: 8, bytesPerRow: size * 4, space: cs,
                                     bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
                    c.interpolationQuality = .high
                    c.draw(cg, in: CGRect(x: 0, y: 0, width: size, height: size))
                }
            }
            // removes alpha channel only movenet needs rgb
            var rgb = [UInt8](repeating: 0, count: size * size * 3)
            for i in 0..<(size * size) {
                rgb[3 * i] = rgba[4 * i]
                rgb[3 * i + 1] = rgba[4 * i + 1]
                rgb[3 * i + 2] = rgba[4 * i + 2]
            }
            frames.append(rgb)
        }
        return frames
    }

    // moveNet: one frame -> 51 numbers (17 joints x [y, x, score])
    //runs movenet on one image and extracts 17 body keypoints
    //each keypont contains y, x, and confidnece values 
    func poseKeypoints(_ rgb: [UInt8]) throws -> [Float] {
        let n = rgb.count
        //copy RGB pixel values into core ml input array
        let p = poseInput.dataPointer.bindMemory(to: Int32.self, capacity: n)
        for i in 0..<n { p[i] = Int32(rgb[i]) }
        //prepare input of core ml
        let fp = try MLDictionaryFeatureProvider(dictionary: ["input": MLFeatureValue(multiArray: poseInput)])
        //run movenet inference
        let out = try pose.prediction(from: fp)
        let name = out.featureNames.contains("Identity") ? "Identity" : (out.featureNames.first ?? "")
        guard let arr = out.featureValue(for: name)?.multiArrayValue else {
            throw BenchError.badOutput("MoveNet output not found")
        }
        //extracts three values for each 17 keypoints
        var kp = [Float](repeating: 0, count: 51)
        for j in 0..<17 {
            for c in 0..<3 {
                let idx: [NSNumber] = [NSNumber(value: 0), NSNumber(value: 0), NSNumber(value: j), NSNumber(value: c)]
                kp[j * 3 + c] = arr[idx].floatValue
            }
        }
        return kp
    }

    //same normalization as in training: center on hip midpoint, scale by median torso length.
    //normalizes keypoint to reduce variation in golfer position and body scale
    func normalize(_ kps: [[Float]]) -> [[Float]] {
        //calculates midpoint between two hips 
        func hip(_ k: [Float]) -> (Float, Float) { ((k[33] + k[36]) / 2, (k[34] + k[37]) / 2) }
        //calcualtes midpoints between two shoulders
        func sh(_ k: [Float]) -> (Float, Float) { ((k[15] + k[18]) / 2, (k[16] + k[19]) / 2) }
        var torso: [Float] = []
        //calculates torso length for every frame
        for k in kps {
            let h = hip(k), s = sh(k)
            torso.append(((s.0 - h.0) * (s.0 - h.0) + (s.1 - h.1) * (s.1 - h.1)).squareRoot())
        }
        //find median torso length to reduce outlier efects
        let sorted = torso.sorted()
        let m: Float = sorted.count % 2 == 1
            ? sorted[sorted.count / 2]
            : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
        let scale = m + 1e-6
        //recenters and scales jint coordinates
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

    //1D CNN: 64 frames x 51 features -> 64 x 9 probabilities
    //runs temporal cnn on 64-frame keypoint window
    //output contains probabilities for eight swing events and background
    func cnnProbs(_ window: [[Float]]) throws -> [[Float]] {
        let p = cnnInput.dataPointer.bindMemory(to: Float.self, capacity: 64 * 51)
        //copies all 64 frames and their 51 features into CNN input array
        var idx = 0
        for row in window { for v in row { p[idx] = v; idx += 1 } }
        // prepare cnn input
        let fp = try MLDictionaryFeatureProvider(dictionary: ["keypoints": MLFeatureValue(multiArray: cnnInput)])
        //run temporal event detection
        let out = try cnn.prediction(from: fp)
        let name = out.featureNames.contains("probs") ? "probs" : (out.featureNames.first ?? "")
        guard let arr = out.featureValue(for: name)?.multiArrayValue else {
            throw BenchError.badOutput("CNN output not found")
        }
        //stores nine class prob. for each frame
        var res = [[Float]](repeating: [Float](repeating: 0, count: 9), count: 64)
        if arr.dataType == .float32 {
            //read float32 output directly using array strides
            let s = arr.strides.map { $0.intValue }
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for t in 0..<64 { for c in 0..<9 { res[t][c] = ptr[t * s[1] + c * s[2]] } }
        } else { // handle output stored uing supported data type
            for t in 0..<64 {
                for c in 0..<9 {
                    let idx: [NSNumber] = [NSNumber(value: 0), NSNumber(value: t), NSNumber(value: c)]
                    res[t][c] = arr[idx].floatValue
                }
            }
        }
        return res
    }

    //whole clip: decode -> pose on every `skip`-th frame -> CNN windows -> event frames
    //processes comlete video with two stage piepline
    //stage 1 extracts pose keypoints
    //stage 2 uses the CNN to indeify eight swing events
    func processClip(url: URL, skip: Int) throws -> ClipResult {
        var r = ClipResult()
        let t0 = nowMs()
        //decode and resize original video frames
        let frames = try Pipeline.decodeFrames(url: url)
        r.decodeMs = nowMs() - t0
        r.videoFrames = frames.count
        // extracts keypoint from every skip frame
        // a skip value of 1 processes every grame, 2 procceses every 2nd frame
        var kps: [[Float]] = []
        var i = 0
        while i < frames.count {
            let a = nowMs()
            kps.append(try poseKeypoints(frames[i]))
            r.poseMs.append(nowMs() - a)
            //record infernce time for movenet frame
            i += skip
        }
        r.rawKps = kps
        //normalize the extracted keypoints before CNN infernce

        var feats = normalize(kps)
        let L = feats.count
        //repeat final fame to reach cnn 64 frame input size
        while feats.count < 64 { feats.append(feats[feats.count - 1]) }
        let n = feats.count
        // creates arrays overlapping window
        var probs = [[Float]](repeating: [Float](repeating: 0, count: 9), count: n)
        var cnt = [Float](repeating: 0, count: n)
        //generates overlapping window with 16 frame stride
        var starts = Array(stride(from: 0, through: n - 64, by: 16))
        if starts.last! != n - 64 { starts.append(n - 64) }
        // run cnn on every window and get predcitions
        for s in starts {
            let a = nowMs()
            let out = try cnnProbs(Array(feats[s..<(s + 64)]))
            r.cnnMs.append(nowMs() - a) // records cnn infernce time
            //adds predicitons to correspoding frame
            for t in 0..<64 {
                for c in 0..<9 { probs[s + t][c] += out[t][c] }
                cnt[s + t] += 1
            }
        }
        //average overlapping predictions and highest probability
        //frame for each of the eight swing events
        for e in 0..<8 {
            var best = 0
            var bv = -Float.infinity
            for t in 0..<L {
                let v = probs[t][e] / cnt[t]
                if v > bv { bv = v; best = t }
            }
            //converts processed-frame index into originel frame index
            r.preds.append(best * skip)
        }
        r.totalMs = nowMs() - t0
        return r
    }
}

//benchmark driver
//records total processing time for complete pipelines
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
//loads test video and expcted results from app bundle
    init(log: @escaping (String) -> Void) {
        self.log = log
        clipURL = Bundle.main.url(forResource: "test_clip", withExtension: "mp4")!
        let d = try! Data(contentsOf: Bundle.main.url(forResource: "test_clip_expected", withExtension: "json")!)
        expected = try! JSONDecoder().decode(Expected.self, from: d)
    }
//displays device info before benchmark
    func header() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        log("Device: \(machineId()), iOS \(UIDevice.current.systemVersion)")
        log("Clip \(expected.clip_id): \(expected.clip_len) frames")
        log("Battery \(Int(UIDevice.current.batteryLevel * 100))%, thermal \(thermalString()), low-power mode: \(ProcessInfo.processInfo.isLowPowerModeEnabled)")
    }
//runs pipeline multiple times using selected compute unit
    func run(unitIndex: Int, skip: Int, runs: Int) {
        let (name, cu) = Benchmark.units[unitIndex]
        log("--- \(name), skip=\(skip), runs=\(runs)")
        do {
            let tl = nowMs()
            let p = try Pipeline(units: cu)
            let loadMs = nowMs() - tl
            //warm up run to account for initial core ml setup
            let tw = nowMs()
            let warm = try p.processClip(url: clipURL, skip: skip)
            let warmMs = nowMs() - tw
            log(String(format: "model load %.0f ms; first run %.0f ms (includes Core ML specialization, not counted below)", loadMs, warmMs))
            if skip == 1 { log(keypointAgreement(warm.rawKps)) }
            //collects repeated timing and memory measurements
            var res: [ClipResult] = []
            var peakFoot = 0.0
            for _ in 0..<runs {
                res.append(try p.processClip(url: clipURL, skip: skip))
                peakFoot = max(peakFoot, footprintMB())
            }
            summarize(res, peakFoot: peakFoot)
        } catch {
            log("ERROR: \(error)")
        }
    }
//calculates and prints avergae perfomance, thoughput, and memory usage
    func summarize(_ res: [ClipResult], peakFoot: Double) {
        guard let first = res.first else { return }
        let pose = res.flatMap { $0.poseMs }
        let cnn = res.flatMap { $0.cnnMs }
        let tot = res.map { $0.totalMs }
        let dec = res.map { $0.decodeMs }
        let frames = Double(first.videoFrames)
        let meanTot = mean(tot)
        //calcuates how many orignal video frames are processed per second.
        log(String(format: "MoveNet per frame: mean %.1f ms, p95 %.1f ms", mean(pose), percentile(pose, 0.95)))
        log(String(format: "CNN per 64-frame window: mean %.2f ms, p95 %.2f ms", mean(cnn), percentile(cnn, 0.95)))
        log(String(format: "video decode+resize per clip: mean %.0f ms", mean(dec)))
        log(String(format: "end-to-end per clip: mean %.0f ms, p95 %.0f ms (%.0f video frames)", meanTot, percentile(tot, 0.95), frames))
        log(String(format: "throughput: %.1f video frames/s (30 = real time)", frames / (meanTot / 1000)))
        log(String(format: "memory: footprint %.0f MB (sampled max), peak resident %.0f MB", peakFoot, peakResidentMB()))
        log("thermal: \(thermalString()), battery: \(Int(UIDevice.current.batteryLevel * 100))%")
        if let last = res.last { log(accuracy(last.preds)) }
    }
//checks predicted event positions against the labelled event freames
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
//compares first five swift keypont uputs against python refernce values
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

    //repeats the clip for a fixed time; records battery, thermal state and throttling.
    func sustained(unitIndex: Int, skip: Int, seconds: Double) {
        let (name, cu) = Benchmark.units[unitIndex]
        log("--- SUSTAINED \(Int(seconds)) s, \(name), skip=\(skip)")
        do {
            let p = try Pipeline(units: cu)
            _ = try p.processClip(url: clipURL, skip: skip)   // warm-up
            let b0 = UIDevice.current.batteryLevel
            let th0 = thermalString()
            var totals: [Double] = []
            let start = nowMs()
            while nowMs() - start < seconds * 1000 {
                totals.append(try p.processClip(url: clipURL, skip: skip).totalMs)
            }
            let b1 = UIDevice.current.batteryLevel
            let k = min(10, totals.count)
            let firstMean = mean(Array(totals.prefix(k)))
            let lastMean = mean(Array(totals.suffix(k)))
            //computes ealry and late processing time to idenifty possible throttling
            log("clips processed: \(totals.count)")
            log(String(format: "per-clip time: first %d clips %.0f ms, last %d clips %.0f ms (higher later = throttling)", k, firstMean, k, lastMean))
            log("battery: \(Int(b0 * 100))% -> \(Int(b1 * 100))% (1% steps, coarse)")
            log("thermal: \(th0) -> \(thermalString())")
        } catch {
            log("ERROR: \(error)")
        }
    }
}
