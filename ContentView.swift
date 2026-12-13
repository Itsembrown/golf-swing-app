import SwiftUI
import UIKit
//Mark benchmark view model
// manages the benchmark execution state and stores output log
// observalrObject allows swiftui view to update when benchmark properties change

final class BenchViewModel: ObservableObject {
    //stores text output generated during benchmark execution
    @Published var log = ""
    //tracks is a benchmark is currently running
    //used to prevent multiple benchmark sessions from starting
    @Published var running = false
    //appends new message to benchmark log
    //dispatchqueue.main.async ensure ui related state is updated on main thread
    func append(_ s: String) {
        DispatchQueue.main.async { self.log += s + "\n" }
    }
    //starts a benchmark on a background thera so user interface is responsive during model interfernece
    func start(_ work: @escaping (Benchmark) -> Void) {
        //prevents another benchmark from starting while one is active
        guard !running else { return }
        running = true
        //prevents iPhone from "sleeping" during testing
        UIApplication.shared.isIdleTimerDisabled = true
        //runs cimputational intensive benchmark operation away from main thread
        DispatchQueue.global(qos: .userInitiated).async {
            //creates a benchmark instance and connects to output to app log
            let b = Benchmark(log: { self.append($0) })
            //restores benchmark enviorment before execution
            b.header()
            //executes selected benchmark operation
            work(b)
            //marks the end of the benchmark session in the log
            self.append("=== done ===")
            //restores app status on main thread
            DispatchQueue.main.async {
                self.running = false
                UIApplication.shared.isIdleTimerDisabled = false
            }
        }
    }
}
// mark main application interface
// provides controls for selecting core ml compute units so frame processing and benchmark repetition counts
struct ContentView: View {
    //maintains benchmark vew model
    @StateObject private var vm = BenchViewModel()
    // selects core ml compute configs.
    // 0 = cpu, 1 = cpu + gpu, 2 = cpu+ neural engine, 3 = all
    @State private var unitsIdx = 3
    //conrols how frequent videos are processes
    //value 1 processes every frame, 2 processes every 2nd frame
    @State private var skip = 1
    //number of times a config repeats
    @State private var runs = 10

    //mark user interface
    var body: some View {
        VStack(spacing: 8) {
            //app title
            Text("Golf swing event detection").font(.headline)
            // mark compute unit selection
            //allows comparison of Core ML executions
            //selected index is passed into benchmark class
            Picker("Compute units", selection: $unitsIdx) {
                Text("CPU").tag(0)
                Text("CPU+GPU").tag(1)
                Text("CPU+NE").tag(2)
                Text("ALL").tag(3)
            }
            .pickerStyle(.segmented)
            //mark frame process selection
            //controlls frame-processing stride
            //processes fewer frams to reduce compuation time but affects detection accuracy
            Picker("Frames", selection: $skip) {
                Text("every frame").tag(1)
                Text("every 2nd frame").tag(2)
            }
            .pickerStyle(.segmented)
            //allows user to change number of benchmarks to improve measurements
            Stepper("Runs: \(runs)", value: $runs, in: 1...50)
            HStack {
                //runs benchmark using currently selected cumputes unit, frame strid, and repettion count
                Button("Run selected") {
                    let u = unitsIdx, s = skip, r = runs
                    vm.start { $0.run(unitIndex: u, skip: s, runs: r) }
                }
                //executes all eight benchmark configs for compute unit settings mutplied 2 frame processing stride
                Button("Run all 8") {
                    let r = runs
                    vm.start { b in
                        for u in 0..<4 { for s in [1, 2] { b.run(unitIndex: u, skip: s, runs: r) } }
                    }
                }
                //runs an extended benchmark for five min
                //uses currently selected compute configs and frame processing stride
                //investigates sustained performance and thermal slowdowns
                Button("Sustained 5 min") {
                    let u = unitsIdx, s = skip
                    vm.start { $0.sustained(unitIndex: u, skip: s, seconds: 300) }
                }
            }
            .buttonStyle(.bordered)
            //disables benchmark while another test runs
            .disabled(vm.running)
            //dispas progress while benchmark executes
            if vm.running { ProgressView() }
            //displays benchmark logs in a text area meausr timing and output for read and comparisons
            ScrollView {
                Text(vm.log)
                    .font(.system(size: 11, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            //exports resulrs to be shared externally for records
            ShareLink(item: vm.log) {
                Label("Share log", systemImage: "square.and.arrow.up")
            }
        }
        .padding()
    }
}
