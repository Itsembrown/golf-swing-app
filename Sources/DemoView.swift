import SwiftUI
import UIKit

// GolfDB event order (confirm the names against the GolfDB paper before citing them in the report).
let demoEventNames = ["Address", "Toe-up", "Mid-backswing", "Top",
                      "Mid-downswing", "Impact", "Mid-follow-through", "Finish"]

// Everything the demo screen needs from one on-device run.
struct DemoResult {
    var frames: [UIImage] = []        // the frames that went through MoveNet (every skip-th frame)
    var keypoints: [[Float]] = []     // raw MoveNet output per shown frame: 17 x (y, x, score)
    var preds: [Int] = []             // predicted event frames, in ORIGINAL frame numbers
    var skip = 1
    var totalFrames = 0               // frames in the original clip
    var totalMs = 0.0                 // decode + MoveNet + CNN + event decoding
    var poseMsMean = 0.0
}

final class DemoViewModel: ObservableObject {
    @Published var result: DemoResult? = nil
    @Published var frameIndex = 0
    @Published var playing = false
    @Published var busy = false
    @Published var status = "Pick a clip, then tap Run on phone."
    @Published var truth: [Int] = []
    @Published var ranUnits = ""
    private var timer: Timer?
    let manifest: [ManifestEntry]

    init() {
        if let url = Bundle.main.url(forResource: "val_manifest", withExtension: "json"),
           let data = try? Data(contentsOf: url),
           let m = try? JSONDecoder().decode([ManifestEntry].self, from: data) {
            manifest = m
        } else {
            manifest = []
        }
    }

    var ids: [Int] { manifest.map { $0.id } }

    func run(clipId: Int, unitIndex: Int, skip: Int) {
        guard !busy else { return }
        stopPlayback()
        busy = true
        status = "Running MoveNet and the 1D CNN on this phone..."
        let entry = manifest.first(where: { $0.id == clipId })
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let (name, cu) = Benchmark.units[unitIndex]
                guard let url = Bundle.main.url(forResource: "val_\(clipId)", withExtension: "mp4") else {
                    throw BenchError.missing("val_\(clipId).mp4")
                }
                let p = try Pipeline(units: cu)
                _ = try p.processForDemo(url: url, skip: skip)      // warm-up (Core ML specialization)
                let r = try p.processForDemo(url: url, skip: skip)
                DispatchQueue.main.async {
                    self.result = r
                    self.truth = entry?.events ?? []
                    self.ranUnits = name
                    self.frameIndex = 0
                    self.busy = false
                    self.status = "Done. Tap Play."
                }
            } catch {
                DispatchQueue.main.async {
                    self.status = "ERROR: \(error)"
                    self.busy = false
                }
            }
        }
    }

    func startPlayback(speed: Double) {
        guard let r = result, r.frames.count > 1 else { return }
        stopPlayback()
        if frameIndex >= r.frames.count - 1 { frameIndex = 0 }
        playing = true
        let interval = (1.0 / 30.0) * Double(r.skip) / speed
        timer = Timer.scheduledTimer(withTimeInterval: interval, repeats: true) { [weak self] _ in
            guard let self = self, let res = self.result else { return }
            if self.frameIndex < res.frames.count - 1 {
                self.frameIndex += 1
            } else {
                self.stopPlayback()
            }
        }
    }

    func stopPlayback() {
        timer?.invalidate()
        timer = nil
        playing = false
    }
}

struct DemoView: View {
    @StateObject private var vm = DemoViewModel()
    @State private var clipId = 10
    @State private var unitIndex = 2
    @State private var skip = 2
    @State private var halfSpeed = true

    // MoveNet / COCO keypoint order: 0 nose, 1-2 eyes, 3-4 ears, 5-6 shoulders, 7-8 elbows,
    // 9-10 wrists, 11-12 hips, 13-14 knees, 15-16 ankles
    static let edges: [(Int, Int)] = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
                                      (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

    var body: some View {
        ScrollView {
            VStack(spacing: 10) {
                Text("On-device golf swing event detection").font(.headline)
                controls
                if let r = vm.result {
                    player(r)
                } else if vm.busy {
                    ProgressView()
                }
                Text(vm.status).font(.footnote).foregroundColor(.secondary)
            }
            .padding()
        }
    }

    private var controls: some View {
        VStack(spacing: 8) {
            HStack {
                Text("Clip")
                Picker("Clip", selection: $clipId) {
                    ForEach(vm.ids, id: \.self) { id in
                        Text("Clip \(id)").tag(id)
                    }
                }
                .pickerStyle(.menu)
                Spacer()
            }
            Picker("Compute units", selection: $unitIndex) {
                Text("CPU").tag(0)
                Text("GPU").tag(1)
                Text("Neural Engine").tag(2)
                Text("ALL").tag(3)
            }
            .pickerStyle(.segmented)
            Picker("Frames", selection: $skip) {
                Text("every frame").tag(1)
                Text("every 2nd frame").tag(2)
            }
            .pickerStyle(.segmented)
            Picker("Speed", selection: $halfSpeed) {
                Text("0.5x playback").tag(true)
                Text("1x playback").tag(false)
            }
            .pickerStyle(.segmented)
            HStack {
                Button("Run on phone") {
                    vm.run(clipId: clipId, unitIndex: unitIndex, skip: skip)
                }
                .disabled(vm.busy)
                Button(vm.playing ? "Pause" : "Play") {
                    if vm.playing {
                        vm.stopPlayback()
                    } else {
                        vm.startPlayback(speed: halfSpeed ? 0.5 : 1.0)
                    }
                }
                .disabled(vm.result == nil || vm.busy)
            }
            .buttonStyle(.bordered)
        }
    }

    private func player(_ r: DemoResult) -> some View {
        let i = min(vm.frameIndex, r.frames.count - 1)
        let cur = i * r.skip
        let latest = latestEvent(preds: r.preds, index: i, skip: r.skip)
        return VStack(spacing: 8) {
            Image(uiImage: r.frames[i])
                .resizable()
                .interpolation(.high)
                .aspectRatio(1, contentMode: .fit)
                .overlay(skeleton(r.keypoints[i]))
                .overlay(alignment: .top) {
                    if let e = latest, i - r.preds[e] / r.skip < 10 {
                        Text(demoEventNames[e].uppercased())
                            .font(.title2.bold())
                            .padding(.horizontal, 12)
                            .padding(.vertical, 4)
                            .background(Capsule().fill(Color.black.opacity(0.65)))
                            .foregroundColor(.yellow)
                            .padding(.top, 8)
                    }
                }
            Slider(value: Binding(get: { Double(vm.frameIndex) },
                                  set: { vm.stopPlayback(); vm.frameIndex = Int($0) }),
                   in: 0...Double(max(1, r.frames.count - 1)))
            Text("video frame \(cur) of \(r.totalFrames)").font(.footnote)
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 6), count: 2), spacing: 6) {
                ForEach(0..<8, id: \.self) { e in
                    chip(e, r, i)
                }
            }
            Text(summary(r))
                .font(.footnote)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func chip(_ e: Int, _ r: DemoResult, _ i: Int) -> some View {
        let passed = r.preds[e] / r.skip <= i
        let t: String = e < vm.truth.count ? "\(vm.truth[e])" : "-"
        return VStack(alignment: .leading, spacing: 1) {
            Text(demoEventNames[e]).font(.caption.bold())
            Text("predicted \(r.preds[e]) · labeled \(t)").font(.caption2)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(6)
        .background(RoundedRectangle(cornerRadius: 8).fill(passed ? Color.green.opacity(0.35) : Color.gray.opacity(0.2)))
    }

    private func summary(_ r: DemoResult) -> String {
        let fps = Double(r.totalFrames) / (r.totalMs / 1000)
        let totalStr = String(format: "%.0f", r.totalMs)
        let fpsStr = String(format: "%.0f", fps)
        let poseStr = String(format: "%.1f", r.poseMsMean)
        var s = "\(vm.ranUnits): \(r.frames.count) of \(r.totalFrames) frames through MoveNet. "
        s += "Whole pipeline \(totalStr) ms (\(fpsStr) video frames/s); MoveNet \(poseStr) ms per frame."
        if vm.truth.count == 8 {
            let ev = vm.truth
            let tol = max(1, Int((Double(ev[5] - ev[0]) / 30.0).rounded(.toNearestOrEven)))
            var ok = 0
            for e in 0..<8 where abs(r.preds[e] - ev[e]) <= tol { ok += 1 }
            s += "\n\(ok)/8 events within \(tol) frame(s) of the labeled frame."
        }
        return s
    }

    private func skeleton(_ k: [Float]) -> some View {
        Canvas { ctx, size in
            func pt(_ j: Int) -> CGPoint? {
                if k.count < 51 || k[j * 3 + 2] < 0.15 { return nil }
                return CGPoint(x: CGFloat(k[j * 3 + 1]) * size.width, y: CGFloat(k[j * 3]) * size.height)
            }
            for (a, b) in DemoView.edges {
                if let p = pt(a), let q = pt(b) {
                    var path = Path()
                    path.move(to: p)
                    path.addLine(to: q)
                    ctx.stroke(path, with: .color(.green), lineWidth: 3)
                }
            }
            for j in 0..<17 {
                if let p = pt(j) {
                    ctx.fill(Path(ellipseIn: CGRect(x: p.x - 4, y: p.y - 4, width: 8, height: 8)), with: .color(.red))
                }
            }
        }
    }

    private func latestEvent(preds: [Int], index: Int, skip: Int) -> Int? {
        var best: Int? = nil
        for e in 0..<preds.count where preds[e] / skip <= index {
            if let b = best {
                if preds[e] >= preds[b] { best = e }
            } else {
                best = e
            }
        }
        return best
    }
}
