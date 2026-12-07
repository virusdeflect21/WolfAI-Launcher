# WolfAI Launcher

A Rust launcher and repeatable benchmark harness for **your own Wolfenstein 3D registered WL6 files**. Play manually, watch WolfAI live, or batch the same seeds against different checkpoints. The [WolfAI Navigation checkpoint](https://huggingface.co/DudePerson12/WolfAI-Navigation) is included. **No game files, commercial executable, or maps are included.**

## Getting started on Windows

1. Download the launcher ZIP from [GitHub Releases](https://github.com/virusdeflect21/WolfAI-Launcher/releases) and extract it as a folder. Keep the executable, backend and model together.
2. The game and spectator run inside **WSL2 with WSLg**. Use an Ubuntu WSL2 distribution as your default, with Linux GUI support. See [Microsoft’s WSL GUI setup](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gui-apps).
3. In Ubuntu, install the build prerequisites once:

   ~~~sh
   sudo apt update
   sudo apt install build-essential git cmake python3 python3-venv util-linux ca-certificates libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxi-dev libxinerama-dev libxss-dev libasound2-dev libpulse-dev libgl-dev
   ~~~

4. Open `wolfai-launcher.exe` from the Windows x64 ZIP. Alternatively run `Launch-WSL.cmd` from a Windows folder and open the printed localhost URL. Click **Install backend** once. It builds the pinned AutoWolf source and installs CPU inference dependencies in a private WSL cache; it needs an internet connection and some disk space. It never downloads or starts the original DOS executable.
5. Point the launcher at the **folder**, not a single file. It must contain all eight files below; file-name case does not matter. Choose mode, seed, episode, floor and difficulty, then click **Start**.

| Required files | Required files |
|---|---|
| AUDIOHED.WL6 | AUDIOT.WL6 |
| GAMEMAPS.WL6 | MAPHEAD.WL6 |
| VGADICT.WL6 | VGAGRAPH.WL6 |
| VGAHEAD.WL6 | VSWAP.WL6 |

Keep your original files untouched. The launcher temporarily links them into an isolated game directory and writes configuration outside your asset folder. AutoWolf’s registered data layout is pinned; unusual reissues, mods and alternate graphics/audio layouts may not be compatible.

### Linux / build from source

Use the Linux x64 ZIP in a Linux graphical session and install the equivalent compiler/CMake/Python packages for your distribution. Run `./wolfai-launcher` from the extracted release, or from source use `cargo run --locked --release` (Rust 1.75+). If no browser opens, open the printed localhost URL. The UI listens only on your loopback interface. Leave the launcher process running while the game is open.

### Controls

- **Play yourself**: launches the original engine controls with the bot disabled. Check the game’s in-window control menu for key bindings.
- **Watch WolfAI**: launches a separate live spectator window. **Space** pauses; **Esc** closes. Game audio is disabled in AI mode. Use the launcher’s **Stop** button to end a run.
- **Pace** changes spectator playback speed, not game physics or the benchmark clock. The engine’s legacy random state uses the lower eight bits of the supplied seed. Keep seeds in the range 0–255 if you need unique RNG start states within one sweep.

## Use it as a model harness

- Leave the model field blank for the **bundled checkpoint**, or supply a compatible WolfAI Navigation Safetensors file, shard index, or model directory. It must match the same architecture; this is not a generic LLM loader.
- Run **Benchmark** for 12 or 36 consecutive seeds. The log prints a JSON report path. The report records the checkpoint digest, asset-set fingerprint, exact seeds, difficulty, episode, floor, time limit, clear/death/timeout, in-game ticks, wall time, and completion status.
- A/B test by changing only the model field. Compare two completed reports with:

  ~~~sh
  python3 backend/compare.py old.json new.json
  ~~~

  The comparator refuses mismatched assets, seeds or game settings. It reports paired clears and median time among clears only. The benchmark is independent of the spectator speed and never runs AutoWolf’s scripted bot.

- To script a benchmark under Linux/WSL:

  ~~~sh
  bash backend/backend.sh benchmark --assets /path/to/wl6 --episode 1 --floor 1 --difficulty 0 --seed 40 --count 36 --session 129adf58779ab012
  ~~~

- Reports are generated locally; nothing uploads user files, game frames, paths, or telemetry. The launcher is not a leaderboard submission tool.

See [an actual benchmark report](examples/benchmark-shareware.json) from the bundled model. In a Linux smoke test with legitimate v1.4 WL1 assets, seed 153 cleared E1M1 in 44.63 game seconds. The Windows executable was cross-compiled; the registered WL6 data path and Windows/WSLg playback have not been tested on a real Windows installation yet.

The included model previously cleared **8/36** on an E1M1 easiest shareware test. That is **not** a WL6 campaign result, SpeedrunBench score, or JAXenstein score. It was trained and tested primarily on the first shareware level; performance on other levels or registered layouts is unverified. See the [model card and gameplay examples](https://huggingface.co/DudePerson12/WolfAI-Navigation).

## Licensing

GPL-2.0; see [LICENSE](LICENSE) and the [AutoWolf license](backend/LICENSE-AutoWolf.txt). The engine is built from [AutoWolf](https://github.com/ioan-chera/AutoWolf) at revision `e8dc1e9593b3becce2b87964dede5876ee2d0a2f` with the included bridge and video patches. WolfAI model files are from Hugging Face revision `8ad811eae5a6117461f5f200bfd68225f8e3c450`, with bundled checksums. Game data and trademarks remain the property of their respective owners. This is an unofficial project.
