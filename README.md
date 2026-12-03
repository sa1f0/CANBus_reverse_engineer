# Plug-in CAN Reverse Engineer

The prototype discovers CAN signals, compiles a DBC, and verifies decoded telemetry against independent measurements. It requires Python 3.10 or newer.

## Offline demo and full test suite

From the project root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m can_re_agent.main demo --output discovered.dbc
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

From the project root on Linux or macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m can_re_agent.main demo --output discovered.dbc
.venv/bin/python -m unittest discover -s tests -v
```

The seeded replay performs guided discovery and passive motion checks, saves a strictly reloaded DBC, then plays the capture in Rich at 8× speed. Use `--rate 1` for normal speed or `--rate 0` for unpaced verification. Flagged findings and their reasons are recorded in the global DBC comment. The vibration indicator is the recent RMS variation of longitudinal acceleration.

## Capture behavior

The checks stream seeded CAN frames through `python-can`'s in-process virtual bus into the same listener used by live capture. They check frame order, timestamps, ring buffer eviction, time-window slicing, and alignment between frames and ground truth. [python-can virtual bus documentation](https://python-can.readthedocs.io/en/stable/interfaces/virtual.html)

`CanListener` retains up to 100,000 frames by default, equivalent to about 167 seconds at 600 frames per second. `slice(t_start, t_end)` returns retained frames in receive order from the half-open timestamp window `[t_start, t_end)`.

`iter_mock_samples(seed=42)` yields CAN frames and synchronized ground truth at about 20 samples per second. The scenario includes idle RPM jitter, brake and gear holds, brief door-lock pulses, and separate left and right blinker sequences. Three seeded CAN IDs carry motion, status with a rolling counter and checksum, and a static payload. The motion frame includes unsigned 16-bit big-endian speed and signed 16-bit little-endian steering angle. The steering angle crosses zero during motion and drives the simulated IMU yaw rate.

## Discover and grade the standalone virtual vehicle on Linux

From the project root, install the Python requirements as above. Bring up a Linux virtual CAN interface (requires `iproute2` and the kernel `vcan` module).

```bash
sudo modprobe vcan
ip link show vcan0 >/dev/null 2>&1 || sudo ip link add dev vcan0 type vcan
sudo ip link set up vcan0
.venv/bin/python -m can_re_agent.sim.vcan_car --channel vcan0 --reference-csv live_ref.csv --truth-out truth.json
```

Keep the simulator running. Add `--seed 42` to reproduce a layout. Each launch writes the grading key and appends timestamped sensor readings to the CSV. A fresh CSV includes independent engine RPM, throttle percentage, and steering angle after the speed and IMU columns. Use a fresh path when an older file has only four columns. Discovery and live verification can still read those files. Interactive control uses a Linux terminal. With redirected input it transmits idle traffic. The `virtual` backend connects endpoints inside one Python process for tests.

In a second terminal, run discovery. The default buffer accommodates a full motion window at the simulator's 470–520 frames per second.

```bash
.venv/bin/python -m can_re_agent.main discover --channel vcan0 --countdown 5 --reference-csv live_ref.csv --output discovered.dbc
```

Leave the controls at idle during baseline capture. For each countdown, press Enter in discovery and perform the requested action in the simulator at Go.

| Key | Action |
| --- | --- |
| D | Toggle the door open or closed |
| L / U | Lock or unlock with a 200 ms pulse |
| Left / Right | Toggle the selected blinker. Press the same arrow again to turn it off |
| B | Toggle the brake |
| G | Cycle P → R → N → D → P. Pause at each requested state and finish the gear trial in N |
| R / S | Rev the engine in neutral / sweep the steering through center |
| A | Start the 20-second acceleration, turning, and braking maneuver at the passive-capture prompt |
| Q | Quit the simulator |

After the DBC is written, grade it against the key from that simulator session.

```bash
.venv/bin/python -m can_re_agent.main grade --dbc discovered.dbc --truth truth.json
```

The score counts exact recoveries among the eleven named signals. Each requires a unique active signal, the correct standard CAN ID, start bit, width, byte order, signedness, scale and offset. Scale and offset comparisons allow floating-point roundoff (relative and absolute tolerance `1e-9`). For a zero truth offset, the table shows absolute error when the offset differs. Byte order counts even on single-bit signals, where either order can produce identical wire data. A calibrated decoder can also score a mismatch when the captured values never exercised the full field width.

## Discover a DBC from randomized ICSim on Linux

1. On Ubuntu or Debian, install the dependencies in a desktop session. Run these commands from the project root. [ICSim build instructions](https://github.com/zombieCraig/ICSim#compiling)

```bash
sudo apt-get update
sudo apt-get install -y python3-venv git build-essential pkg-config meson ninja-build libsdl2-dev libsdl2-image-dev can-utils iproute2
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
git clone https://github.com/zombieCraig/ICSim.git "$HOME/ICSim"
meson setup "$HOME/ICSim/builddir" "$HOME/ICSim"
meson compile -C "$HOME/ICSim/builddir"
```

2. Create and bring up the virtual CAN interface. The `ip link show` check lets you reuse an existing `vcan0`. [python-can SocketCAN documentation](https://python-can.readthedocs.io/en/stable/interfaces/socketcan.html)

```bash
sudo modprobe vcan
ip link show vcan0 >/dev/null 2>&1 || sudo ip link add dev vcan0 type vcan
sudo ip link set up vcan0
```

3. In a second terminal, launch the randomized cluster. [ICSim randomized usage](https://github.com/zombieCraig/ICSim#can-hacking-training-usage)

```bash
cd "$HOME/ICSim/builddir"
./icsim -r vcan0
```

4. In a third terminal, enter the numeric seed printed by the cluster and launch the controls at difficulty 2.

```bash
cd "$HOME/ICSim/builddir"
read -r -p 'Seed printed by ICSim: ' SEED
./controls -s "$SEED" -l 2 vcan0
```

5. Return to the project root in the first terminal and start discovery. Leave the controls untouched during the five-second idle capture.

```bash
.venv/bin/python -m can_re_agent.main discover --channel vcan0 --output discovered.dbc --idle-seconds 5
```

Perform each supported action in the controls window, then return to the discovery terminal and press `y`. Press Enter or `n` for unsupported trials. For each blinker, hold the corresponding arrow in the controls window for three complete cycles, then release it. Stock ICSim reports persistent door-lock states, which may remain flagged by the guided door and pulse trials. The command compiles and verifies the DBC, prints the verified and flagged counts, and opens the live dashboard on the same bus. Press Ctrl+C to exit it. [ICSim control logic](https://github.com/zombieCraig/ICSim/blob/master/controls.c)

Add `--countdown 4` to arm each guided trial with Enter or skip it with `s`. Switch to the controls during the three-second countdown. The trial starts at Go and confirms automatically after four seconds of capture.

Add `--prior ref.dbc` to check discoveries against a reference DBC. Add `--reference-csv ref.csv --motion-seconds 20` to capture a passive speed sweep after the stationary trials. Start the simulated sweep when the terminal announces passive capture. The CSV should contain independent speed and IMU samples taken during that window. Without it, discovery ends after the stationary trials and velocity remains unavailable.

To reopen verification or inspect raw frames on the same bus:

```bash
.venv/bin/python -m can_re_agent.main live --channel vcan0 --dbc discovered.dbc
.venv/bin/python -m can_re_agent.main capture --channel vcan0 --seconds 5 --capacity 128
```

The offline demo DBC matches the seeded mock bus. For independent references in `discover` or `live`, append CSV rows in timestamp order using this header. Use Unix timestamps in seconds on the same clock as SocketCAN.

```csv
timestamp,speed_mps,longitudinal_accel_mps2,yaw_rate_deg_s
```
