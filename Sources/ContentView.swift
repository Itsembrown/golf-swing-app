import SwiftUI
import UIKit

final class BenchViewModel: ObservableObject {
    @Published var log = ""
    @Published var running = false

    func append(_ s: String) {
        DispatchQueue.main.async { self.log += s + "\n" }
    }

    func start(_ work: @escaping (Benchmark) -> Void) {
        guard !running else { return }
        running = true
        UIApplication.shared.isIdleTimerDisabled = true
        DispatchQueue.global(qos: .userInitiated).async {
            let b = Benchmark(log: { self.append($0) })
            b.header()
            work(b)
            self.append("=== done ===")
            DispatchQueue.main.async {
                self.running = false
                UIApplication.shared.isIdleTimerDisabled = false
            }
        }
    }
}

struct ContentView: View {
    var body: some View {
        TabView {
            DemoView()
                .tabItem { Label("Demo", systemImage: "play.rectangle") }
            BenchmarkView()
                .tabItem { Label("Benchmark", systemImage: "speedometer") }
        }
    }
}

struct BenchmarkView: View {
    @StateObject private var vm = BenchViewModel()
    @State private var unitsIdx = 3
    @State private var skip = 1
    @State private var runs = 10
    @State private var lazy = true

    var body: some View {
        VStack(spacing: 8) {
            Text("Golf swing event detection").font(.headline)
            Picker("Compute units", selection: $unitsIdx) {
                Text("CPU").tag(0)
                Text("CPU+GPU").tag(1)
                Text("CPU+NE").tag(2)
                Text("ALL").tag(3)
            }
            .pickerStyle(.segmented)
            Picker("Frames", selection: $skip) {
                Text("every frame").tag(1)
                Text("every 2nd frame").tag(2)
            }
            .pickerStyle(.segmented)
            Toggle("Convert only needed frames (optimized)", isOn: $lazy)
                .font(.footnote)
            Stepper("Runs: \(runs)", value: $runs, in: 1...50)
            VStack(spacing: 6) {
                HStack {
                    Button("Run selected") {
                        let u = unitsIdx, s = skip, r = runs, l = lazy
                        vm.start { $0.run(unitIndex: u, skip: s, runs: r, lazy: l) }
                    }
                    Button("Run all 12") {
                        let r = runs
                        vm.start { b in
                            for u in 0..<4 {
                                b.run(unitIndex: u, skip: 1, runs: r, lazy: true)
                                b.run(unitIndex: u, skip: 2, runs: r, lazy: false)
                                b.run(unitIndex: u, skip: 2, runs: r, lazy: true)
                            }
                        }
                    }
                }
                HStack {
                    Button("Accuracy (val clips)") {
                        let u = unitsIdx, s = skip, l = lazy
                        vm.start { $0.accuracyRun(unitIndex: u, skip: s, lazy: l) }
                    }
                    Button("Sustained 5 min") {
                        let u = unitsIdx, s = skip, l = lazy
                        vm.start { $0.sustained(unitIndex: u, skip: s, seconds: 300, lazy: l) }
                    }
                }
            }
            .buttonStyle(.bordered)
            .disabled(vm.running)
            if vm.running { ProgressView() }
            ScrollView {
                Text(vm.log)
                    .font(.system(size: 11, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            ShareLink(item: vm.log) {
                Label("Share log", systemImage: "square.and.arrow.up")
            }
        }
        .padding()
    }
}
