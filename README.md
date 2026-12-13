Golf Swing Event Detection - iOS Application
1. Project Overview
This project investigates the performance of an ML model for golf swing event detection on an iPhone. The application uses Apple's CORE ML framework to run two machine learning models: MoveNet Thunder for human pose estimation and a custom 1D Convolutional Neural Network (CNN) for golf swing event classification/ The goal is to evaluate the on-device inference performance across different hardware acceleration configurations, measuring processing latency, memory usage, thermal behavior, and classification accuracy.
2. Project Objectives
The objectives are:
- Implement an on-device golf swing event detection pipeline.
- Evaluate human pose estimation using MoveNet Thunder.
- Perform event classification using a 1D CNN.
- Compare CPU, GPU, and Neural Engine execution.
- Investigate the effect of frame-processing stride on performance.
- Measure inference latency, memory usage, and thermal behaviour.
- Evaluate classification performance against expected test results.
3. System Architecture
The main components are the video input, which includes multiple MP4 videos used as benchmark inputs. The app processes the videos frame by frame. The human pose estimation uses MoveNet Thunder to identify human body landmarks for each video frame. The landmarks help provide positional information required for analysis. The golf event classification extracts pose information that is passed into a custom 1D CNN to predict golf swing events. The app records the results and performs measurements for every benchmark configuration.
4. Machine Learning Models
MoveNet Thunder is used for human pose estimation. It extracts body landmarks from video frames to represent the golfer's movement. Golf Event CNN is a one-dimensional neural network that processes pose information to classify golf swings. The frame-skip-aware CNN has reported PCE results of: Stride 1: 0.706, Stride 2: 0.726. These are reference model results and should be distinguished from the results obtained during on-device testing.
5. Benchmark Configurations
The app evaluates four CORE ML compute configurations, including CPU only to process using CPU, CPU + GPU, CPU + Neural Engine, and all available computations. The two frame-processing strides are evaluated at Stride 1: Processes every frame, and Stride 2: processes every second frame. This makes eight benchmark configurations. Each configuration is evaluated over multiple runs to examine consistency and performance.
6. Performance Metrics
The app records inference latency, which is the time required to process videos and perform the model inference. The app also uses memory usage, which is consumed during execution. The thermal state of the device is tracked during processing. Classification accuracy is the agreement between predicted events nd expected results/ The sustained performance changes in processing time during execution. The battery percentage changes are recorded as an indicator of energy consumption.
7. Build and Install
The project uses a GitHub Actions workflow to build the iOS application. The workflow can be triggered manually through the GitHub Actions interface. The IPA file can be downloaded from the workflow artifacts and installed on a compatible iPhone using an appropriate sideloading method.
8. Testing Methods
Testing uses the bundled golf swing videos and corresponding annotated events. For consistency, the test should be run under these conditions: Charge the device before testing, disable Low Power Mode, maintain consistent screen brightness, enable Airplane Mode, close unnecessary background apps, and allow the device to cool between benchmark configurations. Each configuration is tested repeatedly, with additional sustained testing used to examine thermal behaviour and performance changes over time. Raw benchmark logs should be retained for analysis.
9. Limitations
The battery percentage provides only a coarse estimate of energy consumption. Xcode Instruments energy profiling is not available in the current Windows-based development setup. Individual Core ML layer execution and CPU fallback behaviour cannot be directly inspected using the current measurement approach.SwingNet results are used as published reference results rather than being measured directly on the iPhone.Results may vary depending on device model, operating system, and thermal conditions.
10. Project Structure
  Sources/ – Swift application source files.
  assets/ – Machine learning models and test data.
  ContentView.swift – Main application interface.
  GolfSwingApp.swift – Application entry point.
  Pipeline.swift – Video processing and inference pipeline.
  project.yml – Project configuration.
  .github/workflows/ – Automated build configuration.
11. Project Summary
The project is an experimental framework for evaluating golf swing event detection using machine learning models running directly on an iPhone. Comparing different Core ML compute configurations and frame-processing strategies, the app aims to investigate the trade-offs between inference performance, classification accuracy, memory consumption, and sustained device operations. 
