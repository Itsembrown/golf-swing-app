# Golf swing event detection: iPhone benchmark app (cloud build, no Mac)

What it does: loads the bundled test clip, runs MoveNet Thunder then the 1D CNN with Core ML,
and prints latency, memory, thermal state and accuracy for each compute-unit setting
(CPU only / CPU+GPU / CPU+Neural Engine / ALL) at stride 1 and stride 2.

## 1. Put your files in `assets/`
Download these four files from your Google Drive and put them in the `assets/` folder of this repo
(do NOT unzip the zips):

- `GolfEventCNN_mlpackage.zip`
- `MoveNetThunder_mlpackage.zip`
- `test_clip.mp4`
- `test_clip_expected.json`

## 2. Create a GitHub repo and upload everything
1. On github.com click **New repository**. Make it **Private**. Name it e.g. `golf-swing-app`.
2. Click **uploading an existing file**. Unzip this package on your PC first, then drag the
   *contents* of the folder (`project.yml`, `Sources`, `assets`, `.github`, `README.md`) into the page.
   Make sure the `.github/workflows/build-ios.yml` path is preserved. (If Windows hides `.github`,
   turn on "Hidden items" in File Explorer > View.)
3. Click **Commit changes** (to the `main` branch).

GitHub's browser upload allows files up to 25 MB each. If the MoveNet zip is bigger, tell me.

## 3. Build
Repo > **Actions** tab > "Build iOS app" > **Run workflow**. It takes a few minutes.
When it turns green, open the run and download the artifact **GolfSwing-ipa** (a zip containing `GolfSwing.ipa`).
If it turns red, open the failed step, copy the last ~40 lines of the log, and paste them to Claude.
Compile errors in the Swift code are likely on a first try; they are usually a one-line fix.

## 4. Install on the iPhone from Windows (Sideloadly)
1. Install iTunes and iCloud from apple.com (not the Microsoft Store versions) so Windows can talk to the phone.
2. Install Sideloadly (sideloadly.io).
3. On the iPhone: Settings > Privacy & Security > Developer Mode > on (the phone restarts).
4. Plug the phone in with a cable, tap "Trust this computer".
5. In Sideloadly drag in `GolfSwing.ipa`, enter your Apple ID, press Start.
6. On the phone: Settings > General > VPN & Device Management > your Apple ID > Trust.
7. Free Apple ID apps expire after 7 days; that is enough for this project.

If Sideloadly does not work with iOS 27.x, tell Claude exactly what error appears.

## 5. How to measure (write this down in your report)
- Charge to at least 80%, Low Power Mode off, brightness fixed, airplane mode on, close other apps.
- Let the phone cool between configurations (a few minutes).
- Tap **Run all 8** (10 runs each). Use **Share log** to send the text to yourself, and take screenshots.
- For energy: unplug the cable, then use **Sustained 5 min** once per compute unit (stride 1 and 2 for the best one).
  Battery % is coarse (1% steps); the app also logs thermal state and whether per-clip time rises (throttling).
- Report on-device results only from this app's log. Keep the raw logs for the supplementary material.

## Notes
- No Instruments / Xcode energy graphs without a Mac; say so in the report and explain the substitute
  (battery drop + thermal state + sustained-run slowdown).
- Layer-by-layer CPU fallback is not shown without Xcode; infer from latency differences between compute units.
- The bundled CNN is the frame-skip-aware model (PCE 0.706 at stride 1, 0.726 at stride 2 on split 1).
- SwingNet is not run on the phone; compare against its published/repo accuracy (0.715 / 0.761) and say so.
