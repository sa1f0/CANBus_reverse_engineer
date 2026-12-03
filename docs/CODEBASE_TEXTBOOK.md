# CAN reverse engineering codebase textbook

## 1. System Map & Frame Lifecycle

This guide describes the working-tree implementation under `can_re_agent/`. Function references are navigation anchors and describe current behavior. Design rationale below follows from the implementation and its tradeoffs.

```text
vcan_car.Traffic ------------------> Linux vcan0 / python-can virtual
      |                                             |
      | physical CSV                        python-can.Notifier
      v                                             |
sensors.reference_csv ------------------+     ingestion.CanListener
      |                                 |       |               |
      | timestamped observations        |   idle + trial slices  snapshots
      |                                 |       v               |
      |                             agent.Orchestrator <--------+
      |                               |         |
      |                               |     hygiene.profile_idle
      |                               |         |
      |                               +-> discrete + continuous solvers
      |                               |
      |                         DiscoveryReport
      |                               |
      |                     compiler.compile_dbc
      |                               |
      |                        discovered.dbc -------------+
      |                               |                    |
      +--------------------> telemetry dashboard          grade
                                  ^                        ^
                                  |                        |
                             CAN snapshots      vcan_car -> truth.json
```

- `can_re_agent/main.py` owns IO lifetimes and CLI flows. `_discover` opens SocketCAN with FD enabled or the in-process virtual backend, attaches a notifier, and calls `_discover_session`. The session captures stationary evidence, optionally captures passive motion if a CSV is present, compiles the report, then opens telemetry over the same running listener. Defaults are `vcan0`, 5 seconds idle, 20 seconds motion, and `discovered.dbc`. `_capture` is a Linux frame-count and last-five-frame diagnostic. `_live` loads an existing DBC and returns failure if it decodes zero frames. `grade` dispatches to the simulator grader.
- `can_re_agent/ingestion/` owns transport-neutral capture records and offline fixtures. `can_listener.py` does no signal decoding. `mock_bus.py` and `demo_scenario.py` supply offline frames and reference observations. `main._discover_mock` feeds the same listener and agent with injected prompts, waits and fixture segments, then `_replay_updates` replays snapshots against monotonic elapsed time. Replay pacing uses its rate multiplier while preserving capture timestamps.
- `can_re_agent/hygiene/baseline.py` turns a quiet window into per-message bit masks, raw noise statistics and cadence. `can_re_agent/solvers/discrete.py` and `continuous.py` rank observed hypotheses without semantic signal names embedded in their searches. `can_re_agent/agent/orchestrator.py` owns the trial semantics, acceptance, cross-checks and reasons to withhold a candidate.
- `can_re_agent/sensors/` defines timestamped observations, CSV streaming, prompt timing, and optional DBC hypotheses. `SpeedStream` and `IMUStream` wrap iterables. `streams_from_mock` materializes repeatable lists without changing the fixture timestamps. They do not open sensor hardware themselves.
- `can_re_agent/compiler/` is the actual DBC and telemetry package. `dbc_builder.py` writes verified layouts. `telemetry_ui.py` decodes and renders them. `can_re_agent/sim/` owns the synthetic vehicle, private layout generator and post-discovery grader. Package `__init__.py` files contain package descriptions.

## 2. Ingestion & Bus Hygiene

### Capture, memory and time

`can_re_agent/ingestion/can_listener.py` defines frozen `CanFrame` and `CaptureSnapshot`. In `CanListener.on_message_received`, a notifier receiver thread hands off a python-can message. The callback copies `data` to immutable `bytes`, keeps the backend timestamp, arbitration ID, DLC, and extended, remote, error and FD flags. Linux capture and discovery pass `RECEIVE_TIMEOUT_S = 0.1` to the notifier. The callback stores even non-data frames so raw diagnostics can see them. Interpretation filters them downstream.

Excerpt from `CanListener.on_message_received` and `snapshot` after the frame copy:

```python
with self._lock:
    self._frames.append(frame)
    self._received_count += 1

# snapshot()
with self._lock:
    return CaptureSnapshot(tuple(self._frames), self._received_count)
```

1. The lock couples the append to the counter increment. Readers cannot see a newly appended frame with an older count.
2. The bounded `deque(maxlen=capacity)` overwrites the oldest arrival when full. A snapshot's `evicted_count` is lifetime arrivals minus retained frames. Frames dropped outside the listener never increment that count.
3. The tuple lets consumers iterate independently of future writes. `slice` snapshots, then filters outside the lock using `t_start <= timestamp < t_end`. It preserves arrival order, validates ordered bounds, and scans the retained ring. Later analysis sorts by timestamp per message.
4. `can_re_agent/config.py` sets `FRAME_BUFFER_CAPACITY = 100_000`. At 500–600 frames/s, 10,000 frames cover only 20–16.7 seconds. A 20-second motion window alone needs 10,000–12,000 frames, leaving no margin at the low end. The current ring covers roughly 200–167 seconds at those rates. Memory is bounded, but snapshot copies and slice walks scale with retained arrivals.

### What the idle profile proves

`can_re_agent/hygiene/baseline.py::profile_idle` drops error and remote frames, rejects nonfinite or negative timestamps and lengths inconsistent with the payload or beyond 8 classic/64 FD bytes, groups by `MessageKey(arbitration_id, is_extended_id, dlc, is_fd)` and sorts each group. The full key prevents mixing separate wire formats or payload shapes. `_profile_message` outputs `MessageBaseline` with sample count, byte and field profiles, and median and population standard deviation of adjacent timestamp intervals. `NoiseFloor` stores min, max, mean and population standard deviation in raw counts. Its peak-to-peak value is max minus min.

Excerpt from `_profile_message`:

```python
varying_bits = 0
for value in values:
    varying_bits |= value ^ values[0]
static_mask = (~varying_bits & 0xFF) if enough_static_samples else 0
exclusion_mask = 0
```

1. Compare each byte to the first observation by XOR. OR accumulates every physical bit which differed at least once.
2. Complement and limit to 8 bits. With `BASELINE_STATIC_MIN_SAMPLES = 2`, a set static bit means the bit did not change in that window. Static bits are retained for later action tests, since a real switch is often quiet in idle.
3. Exclusion starts clear. Classification order is static byte, checksum, counter, jitter, then unknown. The whole message is `STATIC` only when at least two complete payloads agree.

| Evidence | Actual test and implication |
|---|---|
| Trailing checksum | At least `BASELINE_MIN_SAMPLES = 8` frames, payload longer than one byte, at least four distinct trailing-byte values, and every trailing byte equals `sum(payload[:-1]) % 256`. Exclude `0xFF` there. This signature is specific to a simple trailing checksum. |
| Counter | `_counter_fields` tests byte, low nibble, then high nibble. For modulus `M = 2**width`, every adjacent difference must equal one modulo `M`, all `M` states must occur, and at least one numerical drop must establish wrap. A byte match supersedes nibble checks. Exclude only proven positions. A skipped frame or too short an idle window can defeat detection. At 50 Hz, five seconds cannot show all 256 states. |
| Analog jitter | `_is_analog_jitter` needs eight samples, `BASELINE_JITTER_MIN_UNIQUE = 4` distinct values, peak-to-peak at most `BASELINE_JITTER_MAX_RANGE = 32` and both positive and negative steps. Adjacent unexcluded byte pairs are also tried as unsigned 16-bit little- and big-endian integers. Overlapping pair hypotheses do not prove boundaries. |
| Unknown | A slow one-way step, an unfamiliar CRC, or inadequate evidence can remain unclassified. Unknown bytes remain searchable. |

`MessageBaseline.exclusion_mask` concatenates the per-byte counter and checksum masks. Both solvers receive it. Discrete matching additionally removes **idle-varying** bits that intersect jitter hypotheses through `_discrete_exclusions`. Applying the whole pair mask would discard quiet switches next to a noisy signal. Continuous matching keeps jitter bits available because the same signal may have a large, useful sweep outside idle.

## 3. Discrete Signal Recovery

`can_re_agent/solvers/discrete.py::match_discrete` uses the half-open window from prompt minus `DISCRETE_LOOKBACK_S = 2.0` to confirmation plus `DISCRETE_SETTLE_S = 4.5`. It estimates cadence from a positive idle median when there are at least three idle samples and period standard deviation is at most 25% of that median. Otherwise it uses the median positive trial interval. Groups with no positive interval contribute nothing. Split at gaps greater than three periods so loss cannot be counted as a stable hold. Segments shorter than three frames are skipped, except the sparse path when idle cadence is unreliable and every segment has at most three frames.

Excerpt from `_match_segment` and the extraction inside `_runs`:

```python
words = [int.from_bytes(frame.data, "little") for frame in frames]
varying = 0
for word in words:
    varying |= word ^ words[0]
available = varying & ~excluded

# _runs(), for a proposed start and mask
values = [(word >> start) & mask for word in words]
```

1. Give physical bit 0 the meaning “LSB of byte 0.” For each start, expand contiguous widths up to `DISCRETE_MAX_FIELD_BITS = 4` by default.
2. Every bit in that width must vary and be allowed. A blocked or constant bit ends expansion from that start, since every wider hypothesis would still include it.
3. Right shift and mask with `(1 << width) - 1`. `_runs` groups equal adjacent values and saves first and last timestamps and count. Supported duration is last minus first, with no inferred time after the last sample.

### Signatures and score

`_best_signature` needs at least two pre-transition samples. The preceding run must start no later than the prompt, and onset must be between prompt and confirmation plus one cadence. It can skip early bounce if a different stable value persists through confirmation, retaining the original baseline. It preserves an onset already recognized as periodic.

- **Periodic toggle.** For a one-bit field, `_periodic_quality` needs five edge runs. Take the median distance between edges two apart, which estimates period across both phases of the cycle. Accept `1/3.1 <= period <= 1/0.48` seconds and fractional spread `(max - min)/period <= 0.20`. Normally four complete runs each have at least two samples. A sparse but cyclic exception allows exactly one sample per run when each edge interval is within 20% of cadence. Quality is `1 - spread`, and strength is `0.73 + 0.10 * quality`.
- **Brief pulse.** If periodic classification fails, a one-bit excursion returning to its prior value in greater than zero and less than 0.5 seconds with two or more return samples is a pulse. Strength is `0.69 + 0.06 * min(active.count / 3, 1)`. A pulse inside a larger sequence loses 0.14.
- **Step and hold.** If neither applies, the active run must span `DISCRETE_MIN_HOLD_S = 0.5` seconds. Base strength is `0.66 + 0.08 * min(active_duration / (2 * min_hold_s), 1)`. A clean single-bit shape beginning on the first edge with at most three runs earns up to 0.09 for holding toward confirmation. A multi-bit boundary is supported when both outer bits change together between two settled runs. Without that evidence the solver needs at least three distinct settled plateaus and every run settled, allowing one-bit-at-a-time Gray-like changes. Multi-bit strength gains 0.09 for a joint boundary plus three plateaus, or loses 0.04 otherwise. Hold strength is multiplied by `0.5 + 0.5 * settled_samples / all_samples`.
- **Timing and return.** Add up to 0.10 for baseline duration and `0.07/(1 + onset_delay)` for prompt proximity. A one-bit step with a first or corrected onset and a final run settled back at the original value uses `0.94 + 0.05/(1 + onset_delay)` instead, with 0.04 subtracted if release is later than confirmation plus one cadence. A nonreturning one-bit step loses 0.08 and is capped at 0.89. A held control that returns, in either polarity, strictly outranks one-way drift in the regular sampled scoring path. A decoy that also returns can still tie closely enough to trigger a retry.
- **Event-driven fallback.** `_match_sparse` uses the last pre-prompt observation or idle-static bits as its reference. A single edge scores 0.45, or 0.60 if its observed duration supports a hold. A second edge returning after at least the minimum hold earns 0.65 and the return flag, and a sub-0.5-second pulse also scores 0.65. These are tentative observations, below the orchestration threshold of 0.75. A sparse return can therefore score below a stronger one-way observation from a regularly sampled group.

The best segment candidate per key/start/width survives. The global sort starts with descending confidence and uses message identity and bit position for deterministic ties. `can_re_agent/agent/orchestrator.py::_switch_fields` applies the trial types and idle-static proof where available. It prefers a periodic match for an indicator and observed returns where available. Gear requires multi-bit candidates, at least three distinct values in the action window and at most one distinct value after confirmation. Gear is interpreted as an unsigned Intel field with scale 1 and offset 0. For a one-bit trial, the last pre-prompt value of 1 yields `scale=-1, offset=1`, so physical `1 - raw` labels the starting state inactive and the excursion active. If no pre-prompt sample exists in the decoded series, the default identity conversion remains.

## 4. Continuous Signal Recovery

`can_re_agent/solvers/continuous.py::match_continuous` accepts an iterable of objects with timestamps and a selected physical attribute, default `speed_mps`. Last reference wins at duplicate timestamps. Nonfinite values fail validation. Fewer than eight unique readings return no candidates. Frame groups use the same full key as hygiene, skip remote/error/empty frames and validate timestamp finiteness and payload length. Sort before aligning and packing the group into an unsigned-byte matrix.

### Intel and Motorola

Core lines from `_scan`, with surrounding search loops omitted:

```python
bits = np.unpackbits(payloads, axis=1, bitorder=order)
blocked = np.unpackbits(np.frombuffer(excluded, dtype=np.uint8), bitorder=order)
# position = start + width - 1
bit = bits[:, position].astype(np.int64)
if order == "little":
    raw |= bit << (width - 1)
else:
    raw = (raw << 1) | bit
signed = np.where(raw >= 1 << (width - 1), raw - (1 << width), raw)
start_bit = start if order == "little" else start ^ 7
```

1. Unpack **within each byte**, leaving the sequence of bytes alone. Intel reads bit 0 through bit 7 in each byte. Motorola reads bit 7 through bit 0. Unpack the exclusion mask identically so an excluded physical bit stops growth in either order.
2. Start each window with a vector of zeros, one slot per CAN frame. At width `w` add its next bit. Intel appends a new high bit at position `w-1`. Motorola shifts the prior prefix up and inserts the newly visited low bit.
3. A signed width-`w` integer with its top bit set denotes `raw - 2**w`. Fit both unsigned and signed interpretations. If the sign bit never changes, the experiments may not distinguish them because an intercept can absorb a constant shift.
4. Intel's DBC start is its least significant bit. Motorola's DBC start is its most significant bit expressed in per-byte LSB numbering. XOR with 7 reverses only the low three index bits. A Motorola 16-bit field beginning at linear position 0 has DBC start 7 and consumes wire positions `7..0, 15..8`. Bytes `12 34` decode to `0x1234` there, or `0x3412` for Intel start 0. In the Motorola example `FF FF` gives signed −1.
5. The default search spans widths 2–32, with 32 the validated maximum. Widths of at least eight are skipped if **either outer group of eight bits in traversal order** has no varying bit over aligned samples. Those groups can straddle byte boundaries and can overlap for widths below 16. This prunes whole static padding. It does not strip partial padding or sign extension in general. Constant raw vectors are skipped and `_fit` also requires four distinct raw counts.

### Alignment, OLS and ranking

The reference file reaches discovery through `can_re_agent/sensors/reference_csv.py::read_samples` and `main._discover_session`. The header must be exactly the ordered first four fields, or all seven, of `ReferenceSample`: `timestamp,speed_mps,longitudinal_accel_mps2,yaw_rate_deg_s` followed in the full version by `engine_rpm,throttle_pct,steering_angle_deg`. Rows must contain the expected finite floats. The reader backs up on an incomplete line or a future timestamp so a growing file can finish the row or catch up to its timestamp. It discards already-read rows older than the requested bound. It assumes chronological writes and performs no conversion between clock domains. `reference_writer` validates the existing header and rejects a truncated final line before appending. A new file uses the full header, and the simulator requires it when appending.

`_align` constructs queries at `CAN timestamp + lag_ms/1000`. Lags are −300 through +300 ms in 10 ms increments, sorted by absolute magnitude. Positive lag means a later reference timestamp for the same event. A CAN sample enters the common comparison set only if **every** lag is in reference coverage and none would interpolate inside a gap greater than three times the median reference interval, except an exact sample at a gap endpoint. Then `np.interp` linearly resamples the reference onto each queried time. Using the same CAN observations at every lag prevents a lag from winning simply by dropping inconvenient samples. At least eight CAN observations must survive and flat reference rows are removed. This solves a constant offset within a finite search grid, with no drift or timestamp synchronization model.

Core excerpt from `_fit`:

```python
mean = raw.mean()
centered = raw - mean
energy = np.dot(centered, centered)
correlations = np.einsum("ij,j->i", grid.unit_vectors, centered)
r2 = np.minimum(correlations ** 2 / energy, 1.0)
peak = np.flatnonzero(r2 >= r2.max() - 1e-12)[0]
# after rejecting peaks below the requested R²
scale = np.dot(centered, grid.centered[peak]) / energy
offset = grid.means[peak] - scale * mean
```

1. Center raw counts `x` to get `xc` and compute `E = Σ xc²`. The reference grid already stores centered physical values `yc` and unit vectors `yc / ||yc||` per lag.
2. Dot each unit reference with `xc`, square and divide by `E`. This is squared Pearson correlation. Clamp to 1 for floating-point overshoot. Both scale polarities can score well because the correlation is squared.
3. Select the first lag within `1e-12` of the maximum. Magnitude ordering prefers zero or a closer lag on ties. The lower-level default R² floor is 0.5. The agent calls with 0.95.
4. OLS with intercept minimizes `Σ(y - ax - b)²`. The fitted slope is `a = Σ(xc·yc) / Σxc²` and the intercept is `b = mean(y) - a·mean(x)`. Thus DBC physical value is `raw * scale + offset`. The scale units are physical units per raw count.
5. **Normalized RMSE interpretation.** For this OLS model and this same aligned, nonconstant sample set, `R² = 1 - SSE/SST`. Population standard deviation normalization gives `sqrt(SSE/n) / sqrt(SST/n) = sqrt(1 - R²)`. For example, R² of 0.9996 implies 0.02 of a reference standard deviation. The code neither stores nor separately ranks by normalized RMSE. A range-normalized RMSE would use a different denominator.

`_variation` takes absolute adjacent steps `d`, travel `T = Σd`, and cap `c = 3 * median(d[d>0])`. Its output is `(T / peak_to_peak) * (T / Σmin(d,c))`. The first factor measures path length relative to excursion, while the second penalizes isolated jumps. `_fit` reports `score = R² * min(1, 1.02 * reference_variation / raw_variation)`. A wrong byte order or wrapped unsigned interpretation can be highly correlated yet make implausible jumps. The penalty is scale invariant and allows a 2% margin on variation.

`_rank` sorts by descending score rounded to five decimals, then favors a varying LSB and larger R² rounded to ten decimals. Subsequent preferences are byte-aligned 8/16/32-bit packing, membership in widths 8/12/16/32, shorter width, unsigned interpretation, then smaller absolute lag and deterministic identity/start/order. Dropping the true LSB approximately halves raw counts and doubles the fitted slope. The fit usually loses residual accuracy even if its rounded score formerly tied at three decimals. Five decimals preserve that difference in the addressed case. If the lost bit never changes, a ranking preference cannot recover information absent from the capture. `Orchestrator._fit_fields` accepts score at least 0.94, stops below the top retained score minus 0.005, and collapses overlapping variants or excludes already occupied fields. Separate high-scoring locations remain ambiguous.

## 5. Orchestration, Safety & Guardrails

`can_re_agent/agent/orchestrator.py::Orchestrator` runs `IDLE → STATIONARY → PASSIVE → COMPLETE`. `run_stationary` waits for a caller-selected idle window, checks stationarity before and after, and requires a key with two idle samples before starting. `main._discover_session.stationary` accepts fresh reference speed of magnitude at most 0.5 m/s. With no sample or one older than a second, it relies on the operator. It polls at trial boundaries and does not continuously interlock motion. The caller's wait loop checks receiver exceptions at most every 0.1 seconds while waiting.

| `GUIDED` order | Evidence and prerequisite |
|---|---|
| Door, lock, unlock | Door held and released. Separate lock and unlock pulse trials with no code prerequisite on a successful door trial. |
| Left, right | Three isolated cycles requested for each side. Toggle or step signature is eligible. |
| Brake | Press, hold and release. |
| Gear | Requires a brake finding without reasons. Prompt says vehicle secured, brake held, pause at each allowed gear and finish in neutral. The decoded value at or before confirmation is remembered as neutral. This is an operator-provided semantic anchor. |
| Neutral RPM, throttle | Requires a gear finding without reasons. Gear must remain at the anchored neutral value across the sweep, RPM excursion must be at least 100, and RPM needs eight independent reference readings during the action. After RPM succeeds, throttle is fitted separately against its own reference with the RPM field occupied. |
| Steering | Eight independent steering readings during the action and extrema strictly below −3° and above +3°. The fit window includes settle samples but excludes the pre-prompt part. |

`can_re_agent/sensors/ground_truth.py::UserPromptAdapter.confirm` records prompt time before manual input and accepts `y`/`yes`. Countdown mode accepts Enter to arm, `s` to skip, then waits one second each for 3, 2 and 1. It timestamps the cue and starts the capture interval at Go. Both modes timestamp confirmation, reject reversed clocks and return no confirmation on EOF. The injectable clock and delay let a test replay exact timing. The agent verifies the action and window order, waits another 4.5 seconds after confirmation, checks stationarity, and slices from two seconds before the prompt.

### Retry and isolation

Excerpt from `_switch_fields`, after signature and width checks:

```python
if previous:
    original = {(p.message_key, p.start_bit, p.bit_length) for p in previous}
    matches = [m for m in matches if (m.message_key, m.start_bit, m.bit_length) in original]
```

1. `_guided_trial` permits at most two attempts per invocation. If several first-attempt candidates survive the 0.05 score band and overlap filtering, it records the identities in the reason and asks to repeat the action. Single-bit hold retries request varying the hold duration and returning to the starting state. Countdown changes the timing adapter, so the same retry logic still runs.
2. The retry uses the observed bit identity, including full message key. It intersects **before** selecting preferred signatures or returns on attempt two, so a strong new decoy cannot evict the original surviving bit. The first-attempt score-band cutoff is disabled on an intersecting retry. Signature, idle and overlap filters still apply. A different fitted scale is not itself a different discrete location.
3. A first attempt with zero candidates supplies no set to intersect, so the retry can recover a missed action. If a nonempty first set yields no surviving retry candidate, the report records failure to reproduce it. A surviving tie remains flagged, as does a sole discrete candidate below 0.75. The score is heuristic, not probability. `Attempt.alternatives` stores the candidates surviving the current filtering.
4. `_verify_blinkers` decodes each candidate into the opposite side's stored post-prompt window. It needs at least three observations there and all must be physical zero. Missing accepted windows or failed isolation flag both sides. When both windows existed and isolation failed, `run_stationary` clears them and tries the pair again starting with both indicators off. Each such invocation has its own retry budget.

### Passive verification and publication

`run_passive` requires a subsequent finite motion window. It fits speed against an independent reference with accepted stationary fields occupied. It needs eight in-window readings and at least 0.5 m/s excursion. Multiple separate fits mean confounding. `SignalField.series` decodes from the full message key using the appropriate shift, modulus and two's-complement rule, and applies scale and offset. `SignalField.mask` converts Motorola footprints to the same physical mask coordinates as Intel so overlap checks compare wire bits.

`_motion_check` uses `_aligned`, a separate unshifted linear interpolation with NaN outside coverage and across gaps larger than three median intervals unless exactly sampled. It keeps only observations with reference speed above 0.5 m/s and finite IMU values. Steering and yaw must each have both signs in at least eight samples, with signed Pearson correlation at least 0.75. This tests physical polarity. Brake is active above 0.5 and throttle above 5%. Each needs at least three active and inactive samples. Let `direction = −1` for brake and `+1` for throttle. Both `direction * mean(active acceleration)` and `direction * (mean(active) - mean(inactive))` must exceed 0.3 m/s². Exactly one passing throttle alternative resolves a prior throttle tie, otherwise the reason remains visible.

`PriorLoader.load` optionally loads a strict DBC with provenance and `verified=False`. `_prior_conflicts` checks normalized names and selected aliases, then compares key, fields and calibration, plus units when both are present. Scale and offset use relative tolerance 0.005, with absolute tolerance `1e-8` for scale and `0.1 * abs(observed_scale)` for offset. A prior can flag a conflict even after successful discovery. It does not supply candidate layouts.

`report` produces `DiscoveryReport` with accepted and flagged findings and attempt records. Before passive completion, steering, brake and throttle carry “Awaiting passive motion verification.” A reason or missing candidate keeps the signal out of the compiled layout. This avoids publishing a guess that downstream telemetry would present as measured. The discovery path consumes bus frames, and the simulator restricts its transmit path to virtual interfaces.

## 6. DBC Compilation, Live Verification & Zero-Knowledge Simulator

### Publish only a checked DBC

`can_re_agent/compiler/dbc_builder.py::build_database` rejects overlap between the accepted and flagged name sets, missing or flagged candidates in the accepted set, invalid DBC identifiers, nonfinite coefficients and invalid bit positions or lengths. Given width `w`, unsigned endpoints are 0 and `2**w - 1`. Signed endpoints are `-2**(w-1)` and `2**(w-1) - 1`. It transforms both endpoints through the linear conversion and sorts them for the signal bounds, which also handles negative scale. These are representable bounds rather than observed physical limits.

`build_database` groups accepted signals by message key and creates strict cantools `Signal` definitions inside strict `Message` objects. Multiple layouts with the same numeric ID and extended flag are rejected, even if DLC or FD differs. Standard and extended identifiers with the same numeric value are separate. Messages are named `CAN_S_<HEX>` or `CAN_X_<HEX>`. Strict cantools checks catch out-of-bounds or overlapping signals. Flagged entries become a global `CM_` comment with the prefix `CAN discovery report: ` and JSON mapping names to reasons. Attempt evidence and tentative locations are not serialized as signal definitions.

Excerpt from `compile_dbc` after creating a temporary file in the destination directory:

```python
dump_file(database, staged, database_format="dbc", encoding=encoding)
verified = load_dbc(staged)
if _layouts(verified) != _layouts(database) or flagged_reasons(verified) != flagged_reasons(database):
    raise ValueError("DBC round trip changed signal fields or flagged reasons")
staged.replace(path)
```

1. Serialize first to the staging path. The writer uses Windows-1252 unless a unit requires UTF-8.
2. `load_dbc` detects a UTF-8-decodable file and reads as UTF-8 with optional BOM, otherwise uses Windows-1252. Parsing is strict.
3. Readback compares message length and FD flag, signal layout including order and sign, exact coefficients and unit, plus flagged reasons. This checks serialization fidelity independently of whether discovery inferred the correct field. It is not a byte-for-byte DBC comparison.
4. Publish only after the checks. The `finally` block removes the staging file if it remains. Staging beside the destination avoids replacing an existing output before verification.

### Live view and offline replay

`can_re_agent/compiler/telemetry_ui.py::TelemetryDashboard.ingest` subtracts the previously seen listener count from the incoming snapshot count and visits at most that many retained tail frames. It detects a decreasing count, not listener identity by itself. This prevents repeated decoding of the same snapshots, but cannot recover overwritten frames. The dashboard checks the full message key, skips malformed/remote/error frames and decode failures, decodes with choices disabled, and ignores per-signal updates from older timestamps. The last lock/unlock event is latched on decoded 1 and ordered by timestamp. The held CAN values have no expiry. By contrast, `main._live_updates` refreshes at about 0.1 seconds and expires reference data after one second.

`TelemetryDashboard.render` displays CAN speed in m/s and km/h (×3.6), RPM, gear, physical door/brake and blinker states, steering and last lock event. Gear is numeric unless a label map is supplied, as in `main._demo`. The IMU buffer retains up to a one-second time span and ignores repeated or older samples. With at least four samples, the vibration proxy is population standard deviation of longitudinal acceleration, equivalent to RMS after removing the mean. It is not raw acceleration RMS. When no IMU is supplied on an update, the buffer clears. `run_dashboard` uses explicit Rich refreshes, and the header counts verified/flagged signals when discovery metadata is available.

The offline fixture is distinct from the randomized live simulator. `can_re_agent/ingestion/mock_bus.py::iter_mock_samples` uses three seeded IDs in `range(0x100, 0x700)`, a nominal 20 Hz clock with ±0.002 s jitter after the initial tick, and a separately seeded RPM noise generator. It emits speed as big-endian unsigned and acceleration, yaw and steering as signed 16-bit values, each scaled by 100 before rounding. Acceleration and steering are Intel, yaw is Motorola. The status frame carries packed flags and gear, a low nibble modulo-16 counter under `0xB0`, RPM, optional throttle and a trailing sum checksum. The static ID sends every fifth tick. `demo_scenario.demo_measurements` overrides the base observation for guided scenarios while preserving timestamp. Its scripted cues occur after the two-second pretrial lead-in. `main._discover_mock` uses seed 17, a 40-sample baseline, 210 samples per scripted action and a 240-sample motion segment.

### Synthetic vehicle and decoys

`can_re_agent/sim/layout.py::generate_layout` uses `random.Random(seed)` or a seed drawn via `secrets.randbits(64)`. It samples distinct standard IDs from `range(0x80, 0x780)` for four core groups and 20–25 decoys. The 25-decoy tests exercise the upper configured bound. `Layout.messages` uses strict cantools 8-byte messages for body at 20 Hz, indicators/brake at 20 Hz, RPM/throttle at 20 Hz and steering/speed at 50 Hz. `_positions` enumerates legal footprints in each byte order and `generate_layout` chooses among masks disjoint from already occupied bits. Random one-bit polarity uses scale/offset (1,0) or (−1,1). Gear is explicitly byte-aligned Intel, unsigned two bits, codes P/R/N/D = 0/1/2/3.

| Signal | Width and signedness | Random scale choices |
|---|---|---|
| Speed | 16 unsigned | 0.00025, 0.00032, 0.0004 |
| Neutral RPM | 16 unsigned | 0.125, 0.25, 0.5 |
| Steering | 16 signed | 0.014, 0.0175, 0.02 |
| Throttle | 12 unsigned | 0.05, 0.1, 0.125 |

For these four signals, offset is a negative integer from −1 to −200 times the chosen scale. Intel/Motorola placement is randomized. A 14 m/s peak at these speed scales crosses bit 15 and fits unsigned 16 bits. At steering extrema of ±400°, even the coarsest scale yields counts beyond signed 15-bit range [−16,384, 16,383] in both directions, while the finest fits signed 16 bits. If observations stay within signed 12-bit range [−2,048, 2,047], extra high bits of the signed 16-bit field simply repeat the sign. An aligned shorter interpretation can produce identical values. Payload width requires excitation, external schema information, or a hypothesis. Very wide windows also need to survive the outer-eight-bit variation rule.

`can_re_agent/sim/vcan_car.py::_run` schedules nominal 100 Hz ticks on `time.monotonic()` and skips late slots rather than accumulating a send backlog. `Traffic.frames` sends at tick multiples or a randomized phase within a decoy's period. `Traffic.transmit` uses `time.time()` supplied by the run loop for the generated frame timestamp and the paired reference sample, and writes a row every even tick if configured. The in-process virtual bus preserves outgoing timestamps. SocketCAN reception uses backend time, so transmission and acquisition timestamps can differ even on one host. Interactive curses uses nonblocking keys and refreshes about every 0.1 seconds, with both streams required to be TTYs. Without a TTY the main loop sends idle traffic. `open_bus` verifies Linux `vcan` through `ip -json -details link show dev` or opens python-can's in-process backend.

`_decoy_payload` emits four slow temperature bytes of the form `round(base + 40 + 4*sin(phase + elapsed/divisor))`, with base/divisor pairs (88,9), (97,17), (36,7), (22,31). Battery is `round(13850 + 95*sin(phase + 0.4*elapsed))` in a two-byte Intel field. Byte six is the per-ECU transmission counter, alternating low-nibble modulo 16 under `0xB0` and full-byte modulo 256 across ECUs. Byte seven is the sum of the preceding bytes modulo 256. Shuffled rates of 100, 50, three ×20 and remaining ×10 Hz give 360–410 decoy frames/s plus 110 core frames/s, or 470–520 nominal. Skipped slots can lower actual traffic.

`Vehicle.control` toggles door and brake, pulses lock/unlock for 0.2 s, selects one indicator at a time, cycles gear and starts neutral rev, stationary sweep or Auto-Drive. The indicator is on for 0.4 s of every 0.8 s. Rev is neutral-only, and brake/gear/rev/sweep/Auto-Drive keys are gated during the 20-second drive. `Vehicle.sample` models idle RPM as `760 + 2.8 sin(7t) + 1.8 sin(13t)`. A neutral rev adds `2300 sin²(πt/4)` for four seconds. Pedal uses `65 sin²(π min(1,t/3))` over that same window, creating a different shape from RPM. The four-second stationary sweep is `400 sin(2πt/4)`. The moving sweep uses `400 sin³(2π(t-7)/6)` for drive seconds 7–13.

Auto-Drive speed moves through 0 → 12 → 2 → 14 → 0 m/s over four legs ending at 6, 10, 15 and 20 seconds. For local leg time `t` and duration `D`, speed is `low + (high-low)(1-cos(πt/D))/2` and acceleration is its derivative `(high-low)π sin(πt/D)/(2D)`. The derivative reaches zero at leg boundaries. Multiple acceleration and braking legs excite speed in both directions and help reject slow drift. Brake is asserted on descending legs. Moving pedal is `18 * max(0, acceleration)` and RPM gains `65*speed + 10*pedal`. Simulated yaw in degrees per second is `degrees(speed / 2.7 * tan(radians(steering_angle / 15)))`, a simplified wheelbase/steering-ratio calculation. The independent inputs to discovery are physical reference columns. The simulator builds them from its model before encoding the matching CAN fields. `Layout.truth()` exports version, seed, layout and decoys to a separate JSON file. Discovery takes no truth-file argument, and the solvers do not import the simulator layout.

### What grade means

`can_re_agent/sim/grading.py::grade` strictly loads the compiled DBC and requires version 1 JSON with exactly `CORE_NAMES`. Per name, require one active occurrence, matching standard CAN ID, DBC start, width, signedness and byte order. Byte order is considered a match for a one-bit truth signal because its sole weight and physical position are identical with either encoding. Multi-bit order and width still matter. For speed, steering, neutral RPM and throttle, scale absolute error must be at most `0.01 * abs(truth_scale)`, and offset absolute error at most `max(0.1, 0.01 * abs(truth_offset))`. Discrete calibration uses `math.isclose` with both tolerances `1e-9`. The error columns display percentage of absolute truth where defined, and absolute difference for a mismatched zero truth value. The denominator is the 11 truth signals. Missing or duplicate names fail their rows. Extra unrelated names do not enlarge the denominator. The grader does not evaluate decoded waveforms, accept equivalent shortened sign-extended widths, or use the result as the CLI exit status. Successful grading returns CLI status zero even for a mismatch.

The executable evidence for these distinctions is in `tests/test_phase4.py::test_returned_switch_strictly_outranks_one_way_drift`, `tests/test_phase5.py::test_motorola_rpm_retains_the_observed_low_bit`, and `tests/test_phase6.py::test_countdown_intersects_door_candidates_across_exactly_two_attempts`. `tests/test_sim.py::test_randomized_vehicle_discovery_with_25_decoys` runs seeds 42, 68 and 69 through simulated frames on python-can's virtual bus, the reference CSV writer and reader, orchestration, DBC compilation and the grade command. It requires zero flagged findings and 11/11 for each seed.

## 7. Technical Defense Cheat Sheet (10 Tough Questions)

1. **How much CAN-FD and multiplexing support exists?** `main._discover` and `_live` request FD support on SocketCAN. `profile_idle` accepts up to 64 native payload bytes and the full message key carries FD and length. Search width caps are independent of payload length. Discovery does not infer mux selectors or conditional layouts, and `build_database` rejects multiple layouts for the same identifier and format. A multiplexed stream can confound stats by pooling subtypes.
2. **What if the CAN and GPS/IMU clocks drift?** `continuous._align` scans a constant ±300 ms lag and excludes extrapolation and large gaps. `Orchestrator._aligned` uses unshifted times for passive checks. A drifting clock or a lag outside the search can reject an otherwise valid signal or favor a spurious fit. Synchronizing acquisition timestamps is a caller responsibility.
3. **How do I distinguish loss on the bus from loss in the app?** `CaptureSnapshot.evicted_count` measures only overwrites after delivery. `match_discrete` splits gaps at three periods and `_counter_fields` requires consecutive increments. Both can detect symptoms, neither can attribute a drop to the controller, kernel, driver or listener.
4. **Can you infer a CRC or even all rolling counters?** `baseline._profile_message` recognizes a single trailing sum pattern. `_counter_fields` needs consecutive modulo-one steps and an entire cycle with wrap. Application-specific CRCs, irregular counters and silent periods require different evidence. Unknown bytes remain candidates.
5. **Why deterministic statistics instead of ML?** The hypotheses are bit offsets, widths, order and sign, plus an affine conversion. `_scan` enumerates them and `_fit` directly fits the two DBC coefficients with reproducible thresholds. The architecture exposes why an alternative won. It can still be fooled by correlated fields and has no learned model or training corpus.
6. **Can throttle or steering have nonlinear conversion?** `continuous._fit` fits one affine mapping. Its R² and variation checks can reject poor fits, but a locally linear part of a nonlinear curve can pass. `_motion_check` adds a physical cross-check without learning a nonlinear mapping. A piecewise or lookup-table model lies outside the current solver.
7. **Can you recover the OEM's true start and width from any good correlation?** No general guarantee. Constant padding, sign extension and unexercised low bits can make two hypotheses observationally equivalent. `_rank` is a heuristic and `grade` checks schema agreement. The simulator deliberately excites high speed and steering bits to exercise observability.
8. **What if two bits mirror a real door switch?** `_guided_trial` repeats the action and `_switch_fields` intersects measured bit identities. A transient decoy can disappear. A persistent mirror can survive twice and remain flagged. The report preserves the reasons and the compiler omits an active signal definition for it.
9. **Is the test circular because the simulator writes the CAN and its own references?** The physical trajectories share a model and are intentionally synchronized. Discovery never reads the layout JSON, so it must infer packing from data and physical values. The three-seed gate tests recovery with generated interference, not generalization to real ECUs with independent clock, noise and sensor failures.
10. **What does “verified” actually authorize on a real vehicle?** `Orchestrator.report` and `compile_dbc` mean the candidate passed the implemented evidence and strict serialization checks. Discovery is receive-only. Operator instructions and sampled speed checks do not constitute a safety interlock. Missing references, persistent correlation, undocumented gear coding and unusual message formats can all limit the result.
