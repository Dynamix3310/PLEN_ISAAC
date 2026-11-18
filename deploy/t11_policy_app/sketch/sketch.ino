/*
 * T10 -- the real firmware. Arduino UNO Q, STM32U585 side.
 *
 * T1-T9 answered questions. This one runs the robot: every 10 ms it reads the ten instrumented
 * joints and the three IMUs, hands the frame to the Linux side, and writes back whatever joint
 * angles the policy asked for. It is T7's servo drive, T8's IMU stack and T9's mux/ADC front end
 * fused into one loop, plus the two things a bench rig never needed -- a fixed 100 Hz tick and a
 * watchdog short enough to matter.
 *
 * DIVISION OF LABOUR (deliberate, and the opposite of what feels natural):
 *
 *   MCU  -> raw ADC counts and raw counts-per-second, IMU values in SI units.
 *   Linux -> all calibration. ADC->deg interpolation, deg->rad sign and linkage ratio, and the
 *            inverse for commands, all out of ~/plen_pot_calibration.json (T9's export).
 *
 * The calibration table is per-joint, piecewise, and gets re-fitted whenever a servo is opened.
 * Keeping it on the side that can reload a file without a firmware flash is what makes that cheap.
 * The MCU therefore never knows what a radian is: it moves counts up and degrees down.
 *
 * TIMING (measured budget, T4/T7/T8; 100 kHz I2C):
 *   3 IMU reads      ~4.3 ms   (14 bytes each + AD0 settle, the T8 path unchanged)
 *   10 pot channels  ~1.5 ms   (120 us settle + 4x oversample each)
 *   servo writes     ~2.7 ms   (HALF the channels per tick, see servoStep -- writing all twelve
 *                               costs ~5.4 ms and blows the 10 ms tick)
 *   ------------------------------------------------------------------
 *   worst tick       ~8.5 ms of 10 ms
 * `overruns` in the status word counts ticks that missed anyway. Watch it; if it climbs, drop the
 * pot oversample first (cheapest), then move the IMUs to Wire1 (HARDWARE_UNOQ.md section 2.1).
 *
 * The servos are written at 6 channels/tick because PWM_HZ is 50: a channel updated every 20 ms is
 * updated every PWM period, which is as often as an analogue MG90S can act on anything. Nothing is
 * lost by the split; the EMA command chain that shapes the motion runs on the Linux side at the
 * trained 1 kHz-equivalent rate (pi5_run.py servo_substeps).
 *
 * SAFETY, in the order it happens:
 *   1. OE HIGH before anything else in setup() -- servos limp until someone asks otherwise.
 *   2. WATCHDOG_MS = 150 (was 50; see the measurement at its definition). If the Linux side dies
 *      must go limp in one or two ticks, not in a second. This is the only thing standing between a
 *      crashed Python process and a stalled MG90S cooking itself.
 *   3. t10_stop() is a hard kill with no argument to get wrong.
 *   4. Command clamp: every incoming target is clamped to CMD_CLAMP_DECI around that channel's
 *      DEFAULT_DEG here as well as on the host. A host-side bug cannot drive a joint into its stop.
 *
 * Paste into an App Lab app together with python/main.py.
 */

#include <Arduino_RouterBridge.h>
#include <Wire.h>
/* Heap watermark for the frame's tail. Neither mallinfo() nor _sbrk() links in this Zephyr build,
 * so the heap is measured the only way that needs nothing from the platform: ask it for blocks and
 * see what it still gives back. The doubling probe runs once every HEAP_PROBE_TICKS ticks (~13
 * allocations, all freed immediately); the 64-byte probe runs every tick and is the instant
 * exhaustion flag. A leak shows up as the doubling probe stepping down and never recovering. */
static const uint32_t HEAP_PROBE_TICKS = 50;
static int32_t heapBiggest = 0;

static int32_t heapProbeBiggest() {
  int32_t best = 0;
  for (size_t sz = 32; sz <= 65536; sz *= 2) {
    void* p = malloc(sz);
    if (!p) break;
    free(p);
    best = (int32_t)sz;
  }
  return best;
}

/* ======================================================================================
 * PART A -- SERVO DRIVE (ported from T7 via T9; do not "improve" it, it is field-tested)
 * ====================================================================================== */

#define PIN_OE 2
#define BRIDGE_BAUD 1000000

#define MIN_US 600
#define MAX_US 2400

/* PWM rate, I2C rate and "how many channels per tick" are RUNTIME knobs, not compile-time ones.
 *
 * All three are latency cuts the walk test left on the table (2026-07-27: the operating point was
 * mcu_tick 11.5-14 ms against a 10 ms budget, and max_cmd_gap_ms grew 63 -> 100 ms the moment the
 * servos started driving). They are knobs rather than new defaults because each one can be wrong
 * in a way only the hardware can tell us, and reflashing this board to find out is a 90 s cycle
 * that silently fails about every other time:
 *
 *   - 400 kHz I2C was tried in T7 and produced a first-read 0xFF on this bus. That may well have
 *     been the separate "first transfer issued too early" defect (fixed since -- see the deferred
 *     first transfer in setup()), but the only way to know is to switch it live and watch i2c_err.
 *   - PWM_HZ 100 is outside an analogue MG90S's nominal 50 Hz. Faster is the point (a channel can
 *     act on a new pulse every 10 ms instead of 20), but if it buzzes, heats or jitters, the answer
 *     has to be one RPC call away, not one reflash away.
 *   - Writing all 12 channels every tick is only affordable if the I2C speed-up holds.
 *
 * Their live values ride in the uplink frame ([57][58][59]) so `/api/state` always shows what the
 * board is actually doing -- and so the frame length itself (raw_len 71, was 68) proves a reflash
 * took, which this board's flaky flash makes necessary.
 *
 * DEFAULTS CHANGED 2026-07-27 (50 -> 100 Hz, 100 -> 400 kHz, half -> all) after the numbers below
 * were measured on the moving robot, because the old defaults came back on every MCU reset and had
 * to be re-applied by hand each boot -- which is exactly the kind of step that gets forgotten
 * before a run and then explains a bad result an hour later.
 *
 *   metric          50 Hz/100 kHz/half     100 Hz/400 kHz/all
 *   mcu_tick        11.5-14 ms             8.3-8.6 ms
 *   push_hz         65-68                  91-93
 *   mcu_overruns    64/s                   0.55/s
 *   max_cmd_gap_ms  100 (pinned)           74 at 25 s, 111 at 3 min
 *   rx_discard      14/s                   40-49/s   <- the one thing that got worse
 *
 * Verified over a 3 min soak at cmd_vx 0.04, 17867 control steps, zero watchdog trips and zero
 * gaps over the watchdog window, i2c_err 0, all three IMUs present throughout. The knobs stay so
 * any of it can be walked back live. */
#define PWM_HZ_DEFAULT 100
#define I2C_HZ_DEFAULT 400000

static uint32_t pwmHz = PWM_HZ_DEFAULT;
static uint32_t i2cHz = I2C_HZ_DEFAULT;

/* false = the original alternating halves (8 channels/tick, each channel refreshed every 20 ms,
 * which is exactly one PWM period at 50 Hz). true = every channel every tick, which is what 100 Hz
 * PWM wants, and the default since 2026-07-27. servoStep() scales the slew limit by whichever is
 * in force -- get that wrong and the runaway limiter is off by 2x. */
static bool writeAllChannels = true;

/* Slew cap. The trained command path already smooths (EMA, alpha 0.6, on the host); this is not
 * shaping, it is a runaway limiter. 600 deg/s is about the MG90S's own no-load speed
 * (10.5 rad/s in sim), so in normal operation it never engages -- it only bounds how fast a
 * corrupted target can travel. */
#define SLEW_DEG_PER_S_DEFAULT 600

/* 50 ms, not T7/T9's 1000 ms. See the header. */
/* WIDENED 50 -> 150 on 2026-07-26, from measurement, not from taste.
 *
 * The downlink has a latency tail the averages do not show: over 60 s of 100 Hz `t10_targets`,
 * 5745 frames arrived at 95.7/s -- essentially no loss -- but SEVEN inter-arrival gaps exceeded
 * 50 ms, the worst 60 ms. At WATCHDOG_MS = 50 the MCU therefore cut the drivers roughly once a
 * second and the robot could not hold a stand. 150 ms clears the measured worst case by 2.5x while
 * still going limp within a sixth of a second of a genuinely dead host.
 *
 * This is tolerance, not a cure. The gaps come from byte damage upstream of the Arduino serial
 * ring -- ~14 decoder resynchronisations per second, while the ring itself is never close to full
 * (rx_drains stayed 0 across ~260k in-tick samples), which points at the USART FIFO overrunning
 * while its interrupt is delayed. Two software fixes were tried and measured: servicing inbound on
 * the tick thread made it WORSE (gaps 7 -> 23, overruns 196 -> 3601), and skipping the write_mutex
 * for notifications changed nothing (gaps 7 -> 7). The real fix is DMA receive or a FIFO threshold
 * in the Zephyr UART driver.
 *
 * `max_cmd_gap_ms` and `cmd_gaps_over_wd` ride in the uplink frame so a regression is visible
 * immediately. If those grow, do not widen this further -- go and fix the UART. */
#define WATCHDOG_MS 150
#define FIRST_INIT_DELAY_MS 1000

#define TICK_US 10000        /* 100 Hz control tick, MCU's own clock (section 3.3) */
#define N_CH 16
#define N_LEG 12

/* Maximum deviation from DEFAULT_DEG a target may command, in deci-degrees. Mirrors --clip_rad on
 * the host (1.6 rad ~= 91.7 deg). Belt and braces: the host clamps in radians, this clamps in
 * degrees, and neither trusts the other. */
#define CMD_CLAMP_DECI 900

/* Mechanical origins, RE-MEASURED 2026-07-25 after the wiper surgery -- opening every servo is
 * mechanical work and the old 2026-07-23 origins moved by up to 52 deg (CH4). This robot's numbers,
 * not a spec; re-measure again after any further mechanical work, and re-fit the T9 calibration
 * with them, because default_deg is the zero the ADC->rad conversion is built on.
 * AS-WIRED order: CH0-5 right leg, CH6-11 left leg, CH12-15 arms. */
static const int16_t DEFAULT_DEG[N_CH] = {
   85,  60,  95, 135, 135, 107,   /* CH0-5   right leg  */
  110,  75, 120,  50, 115,  95,   /* CH6-11  left leg   */
   84, 105,  10, 165,             /* CH12-15 arms       */
};

/* POLICY_TO_CHANNEL[p] = PCA9685 channel carrying policy joint p. The robot is not wired in the
 * policy's order and nothing errors if you ignore that -- it just walks with permuted joints.
 * Mirror of POLICY_TO_CHANNEL in python/main.py. */
static const uint8_t POLICY_TO_CHANNEL[N_LEG] = {
   6,  0,  7,  1,  8,  2,  9,  3, 10,  4, 11,  5,
};

static const uint8_t PCA_ADDR      = 0x40;
static const uint8_t REG_MODE1     = 0x00;
static const uint8_t REG_LED0_ON_L = 0x06;
static const uint8_t REG_PRESCALE  = 0xFE;
static const uint8_t MODE1_ALLCALL = 0x01;
static const uint8_t MODE1_SLEEP   = 0x10;
static const uint8_t MODE1_AI      = 0x20;
static const uint8_t MODE1_RESTART = 0x80;

static int16_t targetDeci[N_CH];
static int16_t currentDeci[N_CH];
static int16_t slewDegPerS = SLEW_DEG_PER_S_DEFAULT;

static bool     outputsEnabled = false;
static bool     pcaInitOk = false;
static uint8_t  mode1AtBoot = 0xFF;
static uint8_t  lastI2cErr = 0;
static uint8_t  probeErr = 0xFF;
static uint32_t pcaInitAttempts = 0;
static uint32_t lastInitTryMs = 0;
static uint32_t lastCmdMs = 0;        /* last accepted target frame -- the watchdog's clock */
static bool     watchdogTripped = false;
static uint32_t watchdogTrips = 0;    /* sticky count -- see t10_targets() for why the bit is not */
/* Inter-arrival statistics for the target stream. The averages hide the failure: 96 of every 100
 * frames arrive, which looks fine, while a rare multi-tick gap is what actually trips the 50 ms
 * watchdog and drops the robot. These count the tail directly, and they work with the drivers off,
 * so the gap can be characterised without ever energising a servo. */
static uint32_t maxCmdGapMs = 0;
static uint32_t cmdGapsOverWd = 0;
static uint32_t cmdSeq = 0;           /* last target-frame sequence number seen */
static uint32_t cmdCount = 0;
static uint32_t noopCount = 0;        /* reported by t10_prof and by the frame's diagnostic tail */
static uint32_t tickCount = 0;
static uint32_t overruns = 0;
static uint32_t lastTickUs = 0;
static uint16_t lastTickDurUs = 0;
static uint8_t  writeHalf = 0;        /* which six servo channels this tick writes */

static void pcaWrite8(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(PCA_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

static uint8_t pcaProbe() {
  Wire.beginTransmission(PCA_ADDR);
  return Wire.endTransmission();
}

static uint8_t pcaRead8(uint8_t reg) {
  Wire.beginTransmission(PCA_ADDR);
  Wire.write(reg);
  uint8_t err = Wire.endTransmission();
  if (err != 0) { lastI2cErr = err; return 0xFF; }
  if (Wire.requestFrom((int)PCA_ADDR, 1) != 1) { lastI2cErr = 6; return 0xFF; }
  lastI2cErr = 0;
  return Wire.read();
}

static void setOutputs(bool on) {
#if PIN_OE >= 0
  digitalWrite(PIN_OE, on ? LOW : HIGH);
#endif
  outputsEnabled = on;
}

static void pcaSetPulse(uint8_t ch, uint16_t us) {
  /* Pulse width is absolute microseconds; the COUNT that produces it depends on the PWM period, so
   * this has to read the live pwmHz, not a constant. Changing the rate without re-deriving this
   * would halve or double every servo's commanded angle. */
  uint32_t counts = ((uint32_t)us * 4096UL) / (1000000UL / pwmHz);
  if (counts > 4095) counts = 4095;
  Wire.beginTransmission(PCA_ADDR);
  Wire.write(REG_LED0_ON_L + 4 * ch);
  Wire.write(0x00);
  Wire.write(0x00);
  Wire.write((uint8_t)(counts & 0xFF));
  Wire.write((uint8_t)(counts >> 8));
  Wire.endTransmission();
}

static void writeAngleDeci(uint8_t ch, int16_t deci) {
  uint32_t us = MIN_US + ((uint32_t)deci * (MAX_US - MIN_US)) / 1800UL;
  pcaSetPulse(ch, (uint16_t)us);
}

static bool pcaInit() {
  pcaInitAttempts++;
  probeErr = pcaProbe();
  if (probeErr != 0) { lastI2cErr = probeErr; return false; }

  mode1AtBoot = pcaRead8(REG_MODE1);
  uint8_t base = (mode1AtBoot == 0xFF) ? 0x11 : mode1AtBoot;

  uint8_t m = (base & ~MODE1_ALLCALL) | MODE1_SLEEP;
  pcaWrite8(REG_MODE1, m);

  uint8_t prescale = (uint8_t)((25000000UL + (4096UL * pwmHz) / 2) / (4096UL * pwmHz) - 1);
  pcaWrite8(REG_PRESCALE, prescale);

  pcaWrite8(REG_MODE1, m | MODE1_AI);
  for (uint8_t ch = 0; ch < N_CH; ch++) {
    targetDeci[ch] = DEFAULT_DEG[ch] * 10;
    currentDeci[ch] = DEFAULT_DEG[ch] * 10;
    writeAngleDeci(ch, currentDeci[ch]);
  }

  m = (m & ~MODE1_SLEEP) | MODE1_AI;
  pcaWrite8(REG_MODE1, m);
  delayMicroseconds(500);
  pcaWrite8(REG_MODE1, m | MODE1_RESTART);
  return true;
}

/* Advance and write the servo channels.
 *
 * Default (writeAllChannels == false): HALF the channels per tick, 0-7 and 8-15 alternately, so a
 * channel updates every 20 ms = one PWM period at 50 Hz, which is as often as an analogue MG90S can
 * act on anything. That keeps the I2C cost of a tick at ~2.7 ms instead of ~5.4 ms.
 *
 * With writeAllChannels == true every channel is written every tick, which is what 100 Hz PWM is
 * for -- and it only fits the budget if the I2C clock went up too.
 *
 * The slew integration must use the interval a channel ACTUALLY waited (20 ms when halving, 10 ms
 * when not), or the runaway limiter is off by 2x in one direction or the other. */
static inline void bridgeDrain();   /* defined with the ADC rules in PART B; counted for profiling */

static void servoStep() {
  const int32_t perTick = writeAllChannels ? 1 : 2;
  int16_t maxStep = (int16_t)(((int32_t)slewDegPerS * 10 * perTick) / (1000000 / TICK_US));
  if (maxStep < 1) maxStep = 1;
  const uint8_t lo = writeAllChannels ? 0 : (writeHalf ? 8 : 0);
  const uint8_t hi = writeAllChannels ? N_CH : (uint8_t)(lo + 8);
  for (uint8_t ch = lo; ch < hi; ch++) {
    int16_t d = targetDeci[ch] - currentDeci[ch];
    if (d == 0) continue;   /* the six locked arm channels never move, so "all" costs 12, not 16 */
    if (d > maxStep) d = maxStep;
    if (d < -maxStep) d = -maxStep;
    currentDeci[ch] += d;
    writeAngleDeci(ch, currentDeci[ch]);
    bridgeDrain();       /* same starvation rule as the ADC: drain between I2C transactions */
  }
  writeHalf ^= 1;
}

/* ======================================================================================
 * PART B -- MUX + ADC + joint velocity (from T9; the velocity estimator is new)
 * ====================================================================================== */

/* As wired on this robot, 2026-07-25: S0=D6, S1=D5, S2=D4, S3=D3 (reversed from the first guess --
 * S0 is the LSB, so swapping the order makes the mux select the bit-reversed channel). */
#define MUX_S0_DEFAULT   6
#define MUX_S1_DEFAULT   5
#define MUX_S2_DEFAULT   4
#define MUX_S3_DEFAULT   3
#define MUX_SIG_DEFAULT  A0
#define ADC_BITS 14
#define N_MUX 16
#define RAIL_CH 12

/* Control-loop read parameters. T9's calibration path used 800 us / 8x because it had a whole
 * afternoon per point; a 100 Hz loop has ~1.5 ms for all ten channels. 120 us settle is T9's live
 * scan value, proven not to starve the bridge; 4x oversample halves the ADC noise that the
 * velocity difference then amplifies. */
#define POT_SETTLE_US 120
#define POT_OVERSAMPLE 4

/* 2026-08-09: the pot block is 3.05 ms of a 5.5 ms idle tick -- 59 % of it, and the single biggest
 * item by a factor of two. Measured with /api/prof under a live 100 Hz downlink:
 *
 *     tick 5560 us = pot 3080 + imu 1274 + push 1143 + frame 19 + servo 3
 *     41 ADC conversions at 37.4 us each = 1554 us, and 11 x 120 us of settle = 1320 us
 *
 * The tick budget is what decides whether the inbound-service fix below is affordable, so these
 * three become RUNTIME KNOBS rather than edited constants (the standing rule: add a flag, do not
 * edit a constant, and change what ships only when the measurement says to). Defaults are the OLD
 * values, so this reflash changes NOTHING until a knob is turned.
 *
 * What each costs, from the measured per-conversion and per-settle numbers:
 *   potOversample 4 -> 2   -20 conversions = -748 us   (ADC noise x1.41; VEL_ALPHA already filters)
 *   potSettleUs 120 -> 80  -11 x 40 us     = -440 us   (mux crosstalk is the risk -- compare reads)
 *   potRailDiv 1 -> 8      -1 conversion and -1 settle on 7 ticks in 8 = -138 us average
 *                          (the rail moves with supply sag, a multi-tick effect; the sketch already
 *                           says so where railRaw is read)
 *
 * NOT included, and deliberately: round-robining the pot CHANNELS. It would save ~1.3 ms more, but
 * the pots are the policy's joint-position observation, so halving their rate makes that observation
 * 20 ms old instead of 10 -- trading observation latency for command latency, which is no trade at
 * all. */
static uint8_t  potOversample = POT_OVERSAMPLE;
static uint16_t potSettleUs   = POT_SETTLE_US;
static uint8_t  potRailDiv    = 1;      /* read the rail every Nth tick; 1 = every tick (old) */
/* 0 = do not scan the potentiometers AT ALL: the mux is never addressed and the ADC never
 * converts on a wiper. The shake is caused by that scanning (logs/stages/2026-08-21_ovs_ab),
 * and before this flag there was no way to switch it off and confirm it. potPos/potVel FREEZE
 * while it is 0 -- fine for a policy with no joint inputs, fatal for one that has them. */
static uint8_t  potScanOn     = 1;

/* Rail (mux ch 12) is read once per tick, not per channel: it moves with supply sag, which is a
 * multi-tick effect, and a second read per channel would cost another 1.5 ms. */

/* POLICY_TO_MUX[p] = mux channel carrying policy joint p's wiper, -1 if that joint has no pot.
 * Derived from SERVO_TO_MUX o POLICY_TO_CHANNEL and mirrored in python/main.py -- both sides keep
 * their own copy so a mismatch shows up as a startup check failure, not as a silent permutation.
 *
 * The two -1s are the hip yaws. They were never instrumented: bench comparison of the 10-pot build
 * against a 12-pot build showed no meaningful difference, so those two joints run open-loop from
 * the command chain on the host (python/main.py, _fill_open_loop). */
static const int8_t POLICY_TO_MUX[N_LEG] = {
  -1, -1,  0,  5,  1,  6,  2, 10,  3,  8,  4,  9,
};

static int8_t   muxSel[4] = { MUX_S0_DEFAULT, MUX_S1_DEFAULT, MUX_S2_DEFAULT, MUX_S3_DEFAULT };
static int8_t   muxSig = MUX_SIG_DEFAULT;
static int32_t  adcMax = (1L << ADC_BITS) - 1;

/* Per policy joint: filtered position in counts, filtered velocity in counts/s. */
static float potPos[N_LEG];
static float potVel[N_LEG];
static bool  potPrimed = false;
static int32_t railRaw = 0;

/* Velocity filter. The pot is sampled once per 10 ms tick, so the raw difference carries the full
 * ADC noise divided by dt -- a couple of counts of noise becomes several deg/s of phantom velocity,
 * and the no-encoder ablation showed the velocity channel is the fragile one. A one-pole EMA at
 * alpha 0.6 (about a 25 Hz corner at 100 Hz) is the same smoothing the trained command chain uses,
 * and it costs ~4 ms of group delay, well inside the 0-30 ms the delay sweep cleared.
 *
 * Position gets a much lighter filter (0.25): position noise is small relative to joint travel and
 * over-filtering it would lag the observation the policy actually leans on. */
#define VEL_ALPHA 0.6f
#define POS_ALPHA 0.25f

/* ---- UART starvation rule (measured on this board, 2026-07-25) ------------------------------
 * analogRead() on this core starves the bridge's UART: at 1 Mbaud a byte lands every ~10 us, and a
 * burst of conversions loses enough of them to desynchronise the MessagePack stream permanently.
 * The host then reports
 *     Bridge: Unexpected error in read loop: 'utf-8' codec can't decode byte 0x91 ...
 *     Bridge: Response for unknown msgid 15197 received
 * and every later request times out until the app restarts.
 *
 * T4's phase-7/8 probes measured the boundary exactly:
 *     8 conversions / 20 ms, no drain                     -> dead within ~1 min
 *     same, Bridge.update() after EVERY conversion        -> 7500 calls clean
 *     same, Bridge.update() every 4th conversion          -> dead in under 2 s
 *     background I2C alone (1 PCA9685 read / 20 ms)       -> clean
 *
 * So: drain after EVERY conversion, not in batches. adcRead() below is the only way this sketch is
 * allowed to touch the ADC.
 *
 * ---- WHY THAT RULE IS WRONG, and what is really going on (2026-07-26, measured + library source)
 * The first T10 run on the board ticked at ~12 Hz with lastTickDurUs pinned at its 65535 ceiling.
 * The profile below split it up:
 *     tick 78.3 ms = Bridge.update() 70.7 ms (66 calls, 1071 us each)
 *                  + IMU I2C ~4.6 ms + pots ~1.5 ms + ADC 1.5 ms (41 conversions, 37 us each)
 * Dropping the host's poll rate from 143 Hz to 1 Hz changed nothing, so it is not request service.
 * Arduino_RouterBridge 0.4.3, bridge.h:
 *
 *     void update() {
 *         if (k_mutex_lock(&read_mutex, K_MSEC(10)) != 0 ) return;
 *         RPCRequest<...> req;
 *         if (!server->get_rpc(req)) { k_mutex_unlock(&read_mutex); k_msleep(1); return; }
 *         ...
 *     }
 *
 * **When nothing is pending, update() sleeps 1 ms.** It is written to be the body of a polling
 * loop, not a drain primitive -- and begin() already spawns exactly that loop:
 *
 *     upd_tid = k_thread_create(..., updateEntryPoint, ..., UPDATE_THREAD_PRIORITY, ...);
 *     #define UPDATE_THREAD_PRIORITY 5
 *     inline void updateEntryPoint(void*,void*,void*) { while (true) { Bridge.update(); k_yield(); } }
 *
 * So the bridge already services itself on its own thread. What starves it is PRIORITY: that thread
 * runs at 5, the Arduino sketch thread runs higher (numerically lower), and Zephyr will not preempt
 * a running higher-priority thread. A loop() that never blocks therefore never lets the bridge
 * thread run at all, the UART RX ring overflows, and the MessagePack stream desynchronises for
 * good. Calling Bridge.update() from the sketch masked that -- not by "draining", but because its
 * k_msleep(1) BLOCKS the sketch thread. The 1 ms sleep was the whole mechanism, and paying it 66
 * times per tick is what destroyed the tick budget.
 *
 * DRAIN_MODE below exists to A/B the alternatives on the real board without a reflash per point.
 * k_yield() is NOT a substitute on its own: yielding from a higher-priority thread reschedules the
 * same thread. The bridge thread has to be raised instead -- t10_set_bridge_prio does that, found
 * by name through k_thread_foreach. */
#include <zephyr/kernel.h>

/* Set to 1 only after the k_thread_* calls are proven to survive LLEXT loading on this image.
 * 2026-07-26 bisect: the sketch stopped registering with the router the moment these went in, and
 * a sketch that fails to load is silent -- it looks exactly like a bridge fault. */
#define USE_ZEPHYR_PRIO 0

#define BRIDGE_THREAD_PRIORITY 5   /* UPDATE_THREAD_PRIORITY in Arduino_RouterBridge 0.4.3 */

#define DRAIN_UPDATE 0     /* Bridge.update() -- correct, costs 1071 us when idle */
#define DRAIN_NONE   1     /* nothing -- relies entirely on the library's own bridge thread */
#define DRAIN_YIELD  2     /* k_yield() -- only useful once the bridge thread outranks us */
#define DRAIN_IFFULL 3     /* Bridge.update() ONLY when the RX ring is close to overflowing */

/* Why DRAIN_IFFULL is the default (2026-07-26, this is the byte-loss root cause).
 *
 * The bridge's UART receive ring is CONFIG_ARDUINO_API_SERIAL_BUFFER_SIZE = **64 bytes**, and one
 * `t10_targets` frame encodes to **53**. The ring therefore holds barely one message. At the 100 Hz
 * control rate a message lands every 10 ms, so any tick that runs long -- and `overruns` said more
 * than half of them do -- lets the next message overwrite the tail of the one still sitting there.
 * Bytes go missing from the MIDDLE of a message, which is exactly the observed damage: a lost
 * `0x93 0x02` leaving `fixstr(11) "t10_targets"` at the head of the decoder's buffer.
 *
 * Consequences measured before this: the decoder resynchronises (it can, since the deadlocks were
 * fixed) but each resync costs about 50 ms of lost downlink -- and WATCHDOG_MS is 50, so the MCU
 * cut the drivers roughly once a second and the robot could not hold a stand.
 *
 * DRAIN_UPDATE was rejected years-of-session ago for costing 1071 us per idle call (its `k_msleep(1)`
 * when there is nothing to do). Gating on the ring's fill level keeps that cost off the idle path
 * entirely: when nothing is waiting this is one `available()`, and it only pays for `update()` when
 * the alternative is losing bytes. `t10_noop` never suffered because 13-byte messages fit four to a
 * ring -- which is also why the 100 Hz noop soak "proved" a downlink that could not carry targets. */
#define RX_DRAIN_AT 32     /* half the 64-byte ring: past this, one more message overflows it */
/* DRAIN_NONE is the measured-correct default: it is what takes the tick from 78.3 ms to 6.5 ms and
 * the tick rate from ~12 Hz to ~94 Hz. DRAIN_UPDATE is kept only so the old behaviour can be
 * reproduced from the UI for comparison -- it is not a fallback, it is the bug. */
static uint8_t drainMode = DRAIN_IFFULL;

/* ---- Tick profiling (added 2026-07-26) -------------------------------------------------------
 * Reported through t10_status (slow path), never through the sensor frame. */
static uint32_t tAdcUs = 0, tBridgeUs = 0, tImuUs = 0, tPotUs = 0, tServoUs = 0, tFrameUs = 0;
static uint32_t nAdc = 0, nBridge = 0;
/* Last COMPLETED tick's copy -- what t10_status reports. lastTickDurUs saturates at 65535 because
 * it rides in the sensor frame; this one is a full uint32 so a 100 ms tick is still readable. */
static uint32_t pAdcUs = 0, pBridgeUs = 0, pImuUs = 0, pPotUs = 0, pServoUs = 0, pFrameUs = 0;
static uint32_t pAdcN = 0, pBridgeN = 0, lastTickFullUs = 0;

static uint32_t rxDrains = 0;      /* how often the ring got close enough to full to need help */

static inline void bridgeDrain() {
  if (drainMode == DRAIN_NONE) return;
  if (drainMode == DRAIN_IFFULL && Serial1.available() < RX_DRAIN_AT) return;
  const uint32_t t = micros();
  if (drainMode == DRAIN_YIELD) k_yield();
  else Bridge.update();
  if (drainMode == DRAIN_IFFULL) rxDrains++;
  tBridgeUs += micros() - t;
  nBridge++;
}

/* Raising the library's thread would be the direct fix, but its k_tid_t is private to BridgeClass
 * and this Zephyr image is built without CONFIG_THREAD_MONITOR -- k_thread_foreach does not even
 * link ("undefined reference to `k_thread_foreach'"). The same relative ordering is reachable from
 * our end: LOWER this thread below the bridge thread's 5. A thread may always change its own
 * priority, no config option involved. */

static inline int32_t adcRead(uint8_t pin) {
  const uint32_t t = micros();
  const int32_t v = analogRead(pin);
  tAdcUs += micros() - t;
  nAdc++;
  bridgeDrain();
  return v;
}

/* Settling waits get the same treatment: a 800 us delay is 80 bytes of UART the MCU is not
 * collecting. Chop it up and drain between the pieces. */
static inline void adcSettle(uint16_t us) {
  while (us > 0) {
    const uint16_t chunk = us > 100 ? 100 : us;
    delayMicroseconds(chunk);
    bridgeDrain();
    us -= chunk;
  }
}

static void muxSelect(uint8_t ch) {
  for (uint8_t b = 0; b < 4; b++) {
    if (muxSel[b] >= 0) digitalWrite((uint8_t)muxSel[b], (ch >> b) & 1 ? HIGH : LOW);
  }
}

static int32_t muxReadRaw(uint8_t ch, uint8_t n, uint16_t settleUs) {
  if (n < 1) n = 1;
  muxSelect(ch);
  adcSettle(settleUs);
  uint32_t acc = 0;
  for (uint8_t i = 0; i < n; i++) acc += (uint32_t)adcRead((uint8_t)muxSig);
  return (int32_t)(acc / n);
}

/* One pass over the instrumented joints. dtS is the measured tick interval, not the nominal one:
 * if a tick runs long the velocity must be divided by the time that actually elapsed or every
 * overrun becomes a velocity spike into the policy. */
static void potSample(float dtS) {
  if (!potScanOn) return;   /* nothing touches a wiper this tick */
  /* The rail is a supply-sag reading, not a joint reading: it changes over many ticks, so sampling
   * it every tick buys nothing and costs one conversion plus one settle. `potRailDiv` 1 keeps the
   * old behaviour exactly. */
  if (potRailDiv <= 1 || (tickCount % potRailDiv) == 0) {
    railRaw = muxReadRaw(RAIL_CH, 1, potSettleUs);
  }
  for (uint8_t p = 0; p < N_LEG; p++) {
    if (POLICY_TO_MUX[p] < 0) continue;
    const float x = (float)muxReadRaw((uint8_t)POLICY_TO_MUX[p], potOversample, potSettleUs);
    if (!potPrimed) {
      potPos[p] = x;
      potVel[p] = 0.0f;
      continue;
    }
    const float prev = potPos[p];
    potPos[p] += POS_ALPHA * (x - prev);
    const float v = (dtS > 1e-6f) ? (potPos[p] - prev) / dtS : 0.0f;
    potVel[p] += VEL_ALPHA * (v - potVel[p]);
  }
  potPrimed = true;
}

/* ======================================================================================
 * PART C -- IMUs (ported from T8, including the measured axis correction)
 * ====================================================================================== */

#define N_IMU 3
#define IMU_TORSO 0
#define IMU_LEFT  1
#define IMU_RIGHT 2

/* Measured wiring, 2026-07-24: torso AD0 -> D17 (A3), left foot AD0 -> D16 (A2), right foot's
 * module ignores AD0 and is permanently 0x68. */
#define PIN_AD0_T_DEFAULT 17
#define PIN_AD0_L_DEFAULT 16
#define PIN_AD0_R_DEFAULT -1
#define AD0_SETTLE_US 50

static int8_t  ad0Pin[N_IMU] = { PIN_AD0_T_DEFAULT, PIN_AD0_L_DEFAULT, PIN_AD0_R_DEFAULT };
static uint8_t ad0Fixed[N_IMU] = { 0, 0, 0 };

static const uint8_t REG_SMPLRT_DIV    = 0x19;
static const uint8_t REG_CONFIG        = 0x1A;
static const uint8_t REG_GYRO_CONFIG   = 0x1B;
static const uint8_t REG_ACCEL_CONFIG  = 0x1C;
static const uint8_t REG_ACCEL_CONFIG2 = 0x1D;
static const uint8_t REG_ACCEL_XOUT_H  = 0x3B;
static const uint8_t REG_PWR_MGMT_1    = 0x6B;
static const uint8_t REG_WHO_AM_I      = 0x75;

/* Ranges chosen from measured training data (deploy/plen_champion/README.md "Sensor ranges"):
 * +-2 g everywhere, gyro +-250 dps on the torso and +-1000 dps on the feet. */
static const uint8_t ACCEL_FS_SEL = 0;
static const uint8_t GYRO_FS_SEL[N_IMU] = { 0, 2, 2 };

/* Axis correction, measured by the T8 tilt test: the feet already sit in the simulator's frame,
 * the torso module is mounted 180 deg about Y (upside down and facing backwards). Accelerometer and
 * gyro agreed independently, determinant +1 -- a rotation, not a fudge.
 *
 * Residual known error: the torso reads grav x ~= -0.23 standing (~13 deg physical tilt). Sign
 * correction cannot fix a tilt; either shim the module or replace this with a real rotation matrix
 * and redo the tilt test. Until then the policy sees a 13 deg torso lean it does not have. */
static const int8_t axisSign[N_IMU][3] = {
  { -1, +1, -1 },   /* torso */
  { +1, +1, +1 },   /* left foot */
  { +1, +1, +1 },   /* right foot */
};

static const float G_MPS2 = 9.80665f;
static const float DEG2RAD = 0.017453292f;

struct Imu {
  uint8_t addr;
  float   accScale;
  bool    present;
  uint8_t whoami;
  uint8_t accelConfig;
  uint8_t gyroConfig;
  int16_t raw[6];
  int32_t gyroBias[3];
};

static Imu imus[N_IMU];
static bool imuInitOk = false;
static uint32_t imuInitAttempts = 0;
static uint32_t imuReadFail = 0;

static bool movable(uint8_t i) { return ad0Pin[i] >= 0; }

static bool knownWhoAmI(uint8_t id) {
  return id == 0x68 || id == 0x70 || id == 0x71 || id == 0x73 || id == 0x75;
}
static bool hasAccelConfig2(uint8_t id) { return id != 0x68; }

static float accLsbPerG(uint8_t accelConfig) {
  switch ((accelConfig >> 3) & 0x03) {
    case 0:  return 16384.0f;
    case 1:  return 8192.0f;
    case 2:  return 4096.0f;
    default: return 2048.0f;
  }
}

static float gyroLsbPerDps(uint8_t gyroConfig) {
  switch ((gyroConfig >> 3) & 0x03) {
    case 0:  return 131.0f;
    case 1:  return 65.5f;
    case 2:  return 32.8f;
    default: return 16.4f;
  }
}

static uint8_t selectImu(uint8_t which) {
  uint8_t targetLevel = movable(which) ? 1 : ad0Fixed[which];
  for (uint8_t i = 0; i < N_IMU; i++) {
    if (!movable(i)) {
      if (i != which && ad0Fixed[i] == targetLevel) return 0;
      continue;
    }
    digitalWrite((uint8_t)ad0Pin[i], (i == which) ? (targetLevel != 0) : (targetLevel == 0));
  }
  delayMicroseconds(AD0_SETTLE_US);
  return targetLevel ? 0x69 : 0x68;
}

static void writeReg(uint8_t addr, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(val);
  lastI2cErr = Wire.endTransmission();
}

static bool readRegs(uint8_t addr, uint8_t reg, uint8_t *buf, uint8_t n) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  lastI2cErr = Wire.endTransmission();
  if (lastI2cErr != 0) return false;
  if (Wire.requestFrom((int)addr, (int)n) != n) { lastI2cErr = 6; return false; }
  for (uint8_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}

static bool imuInit(uint8_t which) {
  Imu &m = imus[which];
  uint8_t addr = selectImu(which);
  if (addr == 0) { m.present = false; m.whoami = 0xFF; return false; }
  m.addr = addr;

  uint8_t id = 0;
  if (!readRegs(m.addr, REG_WHO_AM_I, &id, 1)) { m.present = false; m.whoami = 0xFF; return false; }
  m.whoami = id;
  if (!knownWhoAmI(id)) { m.present = false; return false; }

  writeReg(m.addr, REG_PWR_MGMT_1, 0x80);
  delay(100);
  m.addr = selectImu(which);
  writeReg(m.addr, REG_PWR_MGMT_1, 0x01);
  writeReg(m.addr, REG_CONFIG, 0x03);
  writeReg(m.addr, REG_SMPLRT_DIV, 0x00);
  writeReg(m.addr, REG_ACCEL_CONFIG, ACCEL_FS_SEL << 3);
  writeReg(m.addr, REG_GYRO_CONFIG, GYRO_FS_SEL[which] << 3);
  if (hasAccelConfig2(id)) writeReg(m.addr, REG_ACCEL_CONFIG2, 0x03);

  uint8_t cfg = 0;
  m.accelConfig = readRegs(m.addr, REG_ACCEL_CONFIG, &cfg, 1) ? cfg : 0xFF;
  m.gyroConfig  = readRegs(m.addr, REG_GYRO_CONFIG, &cfg, 1) ? cfg : 0xFF;
  m.present = true;
  return true;
}

static bool readImu(uint8_t which) {
  Imu &m = imus[which];
  if (!m.present) return false;
  uint8_t addr = selectImu(which);
  if (addr == 0) return false;
  m.addr = addr;
  uint8_t b[14];
  if (!readRegs(m.addr, REG_ACCEL_XOUT_H, b, 14)) { imuReadFail++; return false; }
  m.raw[0] = (int16_t)((b[0]  << 8) | b[1]);
  m.raw[1] = (int16_t)((b[2]  << 8) | b[3]);
  m.raw[2] = (int16_t)((b[4]  << 8) | b[5]);
  m.raw[3] = (int16_t)((b[8]  << 8) | b[9]);
  m.raw[4] = (int16_t)((b[10] << 8) | b[11]);
  m.raw[5] = (int16_t)((b[12] << 8) | b[13]);
  return true;
}

/* PATCHED 2026-07-26: returns ALL, not ANY, and only retries the sensors that are still missing.
 *
 * The old `any` was why `左足 IMU 沒回應` never cleared. Two of three coming up set imuInitOk true,
 * loop()'s retry is gated on !imuInitOk, so the third was never tried again -- its presence bit
 * stayed false, the enable gate stayed shut, and restarting the app just bought one more single
 * attempt. Confirmed not to be hardware: T8's AD0 diagnostic reported all three healthy
 * (torso/left/right each answering alone at the right address) minutes after T10 had given up.
 *
 * Skipping sensors that are already up matters as much as the return value: imuInit() resets the
 * part and waits 100 ms, so re-running it on all three would stall the tick for ~300 ms. */
static bool imuInitAll() {
  imuInitAttempts++;
  bool all = true;
  for (uint8_t i = 0; i < N_IMU; i++) {
    if (imus[i].present) continue;
    all &= imuInit(i);
  }
  return all;
}

/* Scaled values for the uplink frame: accel m/s^2 * 1000, gyro rad/s * 1000, corrections applied in
 * the fixed T8 order (accScale and gyroBias on the raw axes, then axisSign). */
static void imuScaled(uint8_t i, int32_t *out6) {
  Imu &m = imus[i];
  const float aLsb = accLsbPerG(m.accelConfig);
  const float gLsb = gyroLsbPerDps(m.gyroConfig);
  for (uint8_t k = 0; k < 3; k++) {
    const float a = (float)m.raw[k] / aLsb * G_MPS2 * m.accScale;
    out6[k] = (int32_t)(a * axisSign[i][k] * 1000.0f);
  }
  for (uint8_t k = 0; k < 3; k++) {
    const float g = ((float)m.raw[3 + k] - (float)m.gyroBias[k]) / gLsb * DEG2RAD;
    out6[3 + k] = (int32_t)(g * axisSign[i][k] * 1000.0f);
  }
}

/* ======================================================================================
 * PART D -- the tick, and the RPC surface
 * ====================================================================================== */

static int32_t frame[7 + 2 * N_LEG + 6 * N_IMU + 22];   /* built in the tick, shipped by t10_sense */
static const size_t FRAME_LEN = sizeof(frame) / sizeof(frame[0]);

/* Uplink frame layout (mirrored in python/main.py _parse_frame -- change both or neither):
 *   [0] tickCount           [1] status bits   [2] overruns
 *   [3] lastTickDurUs       [4] lastI2cErr    [5] railRaw          [6] adcMax
 *   [7 .. 7+11]             filtered pot position, ADC counts, policy order (-1 = no pot)
 *   [19 .. 19+11]           filtered pot velocity, ADC counts/s, policy order (0 where no pot)
 *   [31 .. 48]              torso/left/right x (ax ay az gx gy gz), *1000
 *   [49] largest malloc still served (sampled every 50 ticks)   [50] 1 if malloc(64) still works
 *   [51] cmdCount           [52] decoder bytes buffered   [53] decoder head packet size
 *   [54] decoder discards   [55] pop_packet refusals      [56] noopCount
 *   [57] total bytes read   [58..60] first 12 buffered bytes  [61] last leading_value_len verdict
 *   [62] that value's length [63] feed() refusals  [64] watchdog trips  [65] rx ring drains
 *   [66] worst target-frame gap, ms   [67] how many of those exceeded the watchdog
 *   [68] pwmHz              [69] i2cHz / 1000     [70] writeAllChannels
 *   (the tail is what grew: three latency knobs added 2026-07-27, so the array's spare count went
 *   19 -> 22 and raw_len 68 -> 71 -- getting that count wrong writes past the end of frame[] and
 *   corrupts whatever follows it)
 *
 * [52]-[55] come from the diagnostic globals added to the patched RPClite decoder.h. They are the
 * only view into the receive path once it stalls, which is precisely when every RPC call stops
 * answering and t10_prof can no longer be asked.
 *
 * The two heap fields ride in the FRAME, not in t10_prof, on purpose: t10_prof is an RPC call and
 * the failure being chased kills the call path while the frames keep flowing. A leak has to be
 * watchable across exactly that event.
 *
 * Status bits: 0 pcaInitOk, 1 outputsEnabled, 2 watchdogTripped, 3 imuInitOk, 4 potPrimed,
 *              5 torso present, 6 left present, 7 right present. */
static void buildFrame() {
  size_t i = 0;
  frame[i++] = (int32_t)tickCount;
  int32_t st = 0;
  st |= (pcaInitOk ? 1 : 0) << 0;
  st |= (outputsEnabled ? 1 : 0) << 1;
  st |= (watchdogTripped ? 1 : 0) << 2;
  st |= (imuInitOk ? 1 : 0) << 3;
  st |= (potPrimed ? 1 : 0) << 4;
  for (uint8_t k = 0; k < N_IMU; k++) st |= (imus[k].present ? 1 : 0) << (5 + k);
  frame[i++] = st;
  frame[i++] = (int32_t)overruns;
  frame[i++] = (int32_t)lastTickDurUs;
  frame[i++] = (int32_t)lastI2cErr;
  frame[i++] = railRaw;
  frame[i++] = adcMax;
  for (uint8_t p = 0; p < N_LEG; p++)
    frame[i++] = (POLICY_TO_MUX[p] < 0) ? -1 : (int32_t)potPos[p];
  for (uint8_t p = 0; p < N_LEG; p++)
    frame[i++] = (POLICY_TO_MUX[p] < 0) ? 0 : (int32_t)potVel[p];
  int32_t six[6];
  for (uint8_t k = 0; k < N_IMU; k++) {
    imuScaled(k, six);
    for (uint8_t j = 0; j < 6; j++) frame[i++] = six[j];
  }

  /* Heap watermark. std::vector arguments on inbound RPCs allocate per message; if that allocation
   * is not returned, this climbs and the receive path eventually dies with no other symptom. */
  if (tickCount % HEAP_PROBE_TICKS == 0) heapBiggest = heapProbeBiggest();
  frame[i++] = heapBiggest;
  void* probe = malloc(64);
  frame[i++] = probe ? 1 : 0;
  free(probe);
  frame[i++] = (int32_t)cmdCount;
  frame[i++] = (int32_t)brk_bytes_stored;
  frame[i++] = (int32_t)brk_packet_size;
  frame[i++] = (int32_t)brk_discarded;
  frame[i++] = (int32_t)brk_pop_refused;
  frame[i++] = (int32_t)noopCount;
  frame[i++] = (int32_t)brk_total_read;
  frame[i++] = (int32_t)brk_head[0];
  frame[i++] = (int32_t)brk_head[1];
  frame[i++] = (int32_t)brk_head[2];
  frame[i++] = (int32_t)brk_lv_last;
  frame[i++] = (int32_t)brk_lv_len;
  frame[i++] = (int32_t)brk_feed_fail;
  frame[i++] = (int32_t)watchdogTrips;
  frame[i++] = (int32_t)rxDrains;
  frame[i++] = (int32_t)maxCmdGapMs;
  frame[i++] = (int32_t)cmdGapsOverWd;
  /* The three latency knobs. In the frame rather than in t10_prof so `/api/state` always shows what
   * the board is really running -- and so the frame LENGTH proves a reflash took. */
  frame[i++] = (int32_t)pwmHz;
  frame[i++] = (int32_t)(i2cHz / 1000UL);
  frame[i++] = writeAllChannels ? 1 : 0;
}

/* ---- PUSH mode: the MCU sends frames, nobody asks for them (added 2026-07-26) ----------------
 * WHY. Under the pull design the host called t10_sense continuously and the MCU stopped answering
 * after tens of seconds and never came back -- silently, no bytes on the wire, unrecoverable
 * without a reflash. It is not the payload (a one-value t10_ping reply dies the same way) and not
 * the ADC (both drain modes die); survival tracks the number of requests SERVICED. So stop
 * servicing requests in steady state.
 *
 * WHAT CHANGES in the library's code path -- this is the point of the exercise:
 *   pull:  inbound CALL -> get_rpc (read_mutex, RPCRequest<256> on the stack) -> process_request
 *          -> handler -> send_response (write_mutex, UART write)
 *   push:  outbound NOTIFY -> notify() (write_mutex, UART write). No RPCRequest, no read_mutex,
 *          no response. And RPCServer::send_response returns early for NOTIFY_MSG, so the
 *          host's target frames never take the response path either.
 * Steady state therefore services zero requests and writes zero responses.
 *
 * The host registers `t10_frame` with Bridge.provide(), which is what tells the router to route
 * this notification to the app; app_utils' _handle_msg dispatches msg_type 2 to that handler and
 * sends nothing back. Verified in the library source on this board.
 *
 * pushEnabled is runtime (t10_set_push) so push and pull can be compared without a reflash, and so
 * a bench session can fall back if push turns out to have its own failure mode. */
static bool pushEnabled = true;
static uint32_t pushSeq = 0;

/* ---- Why the tick services inbound messages itself (2026-07-26, second measurement) -----------
 * Push mode alone soaked for 10 minutes flawlessly (96.9 Hz, zero gaps). Then the downlink was
 * loaded -- `t10_noop` notifications at the control rate, which is what walking does with
 * `t10_targets` -- and the MCU STRANGLED: after ~50 s the tick went from 8 ms to >65 ms, the uplink
 * fell from 96.9 to 0.6 frames/s, overruns climbed forever and it never recovered. **50 Hz did it
 * too** (uplink 49.8 fps, tick saturated), so it is not the rate.
 *
 * The mechanism is write_mutex. Both of these live in Arduino_RouterBridge 0.4.3:
 *
 *     notify():  while (true) { if (k_mutex_lock(&write_mutex, K_MSEC(10)) == 0) {...break;}
 *                              k_yield(); }
 *     update():  ... while (true) { if (k_mutex_lock(&write_mutex, K_MSEC(10)) == 0) {
 *                                      server->send_response(req); ...break; } k_yield(); }
 *
 * Every serviced inbound message makes update() take write_mutex -- even a NOTIFY, where
 * send_response is a no-op. So the tick's pushFrame() fights the library's own bridge thread for the
 * same mutex, and every lost round costs a full 10 ms timeout. A long tick means fewer loop()
 * iterations, which means a bigger inbound backlog, which means more contention: positive feedback,
 * which is exactly the sudden onset and the refusal to recover.
 *
 * The fix is to stop fighting: service inbound OURSELVES, on this thread, immediately before
 * pushing. Same thread cannot contend with itself for write_mutex, and once the backlog is drained
 * the library's thread finds nothing to do and never takes the mutex at all.
 *
 * PRE_DRAIN_N is small on purpose. Under load each update() finds work and returns quickly; idle it
 * costs the k_msleep(1) -- ~1071 us measured -- so this is a direct trade against tick budget. 2 is
 * enough for a 100 Hz downlink (one message per tick, plus one spare for catch-up). */
/* 2026-08-09: WHERE THE COMMAND LATENCY ACTUALLY IS, and it is not the UART.
 *
 * Measured on the board: 54.9 bytes per command at 1 Mbaud = 0.55 ms of wire time, against three
 * 100 Hz clocks (host, this tick, the PCA9685 frame) whose phasing is ~15 ms. Transport is 3.7 % of
 * the delay. Within this tick, `servoStep()` runs LAST -- after imu, pot, buildFrame and pushFrame,
 * i.e. 5.5 ms of work -- while inbound is serviced only by `Bridge.update()` at the top of loop(),
 * which cannot run while the tick is running (preDrainN is 0 and DRAIN_IFFULL's 32-byte threshold
 * is never reached: bridge_n and rx_drains both read 0 under a live 100 Hz downlink).
 *
 * So a command that arrives during the tick waits for the tick to end, and then for the NEXT tick's
 * servoStep. Averaged over arrival phase:
 *
 *     servo LAST  (today)          10.5 ms
 *     servo FIRST (this flag)       5.1 ms
 *     preDrainN=1, servo last       6.1 ms   -- and it costs 1.1 ms of tick, measured
 *
 * `servoFirst` moves the servo write to the TOP of the tick, where it acts on whatever loop()'s own
 * Bridge.update() dispatched a moment earlier. It needs no extra drain and costs no tick time. The
 * sensor block and pushFrame keep their order relative to each other, so the uplink frame is built
 * from sensors read at the same point in the tick as before -- the whole block just shifts by the
 * ~3 us servoStep takes.
 *
 * A knob, not a rewrite, so the old order is one call away and the A/B is live. */
static bool servoFirst = false;

static uint8_t preDrainN = 0;   /* 0 by default: it did NOT fix the downlink collapse (100 Hz still
                                 * died, uplink 19.5 fps by 20 s) and each idle call costs ~1090 us,
                                 * taking the tick 8.0 -> 10.3 ms and the uplink 96.9 -> 79.6 Hz.
                                 * Kept as a knob (t10_set_predrain) because it is the right place to
                                 * service inbound if a future fix needs one. */
static uint32_t pPushUs = 0, tPushUs = 0;
static uint32_t tPreDrainUs = 0, pPreDrainUs = 0;

/* Unconditional drain -- ignores drainMode, which only governs the per-ADC-conversion drains. This
 * is the tick's own inbound service point and must happen whatever drainMode says. */
static void bridgeDrainAlways() {
  const uint32_t t = micros();
  Bridge.update();
  tBridgeUs += micros() - t;
  nBridge++;
}

static void pushFrame() {
  /* std::vector because that is what MsgPack serialises; built fresh each tick from the frame the
   * tick just filled in. Sent as (seq, frame) so the host can spot gaps and reordering the same way
   * the pull path used its echoed seq. */
  std::vector<int32_t> v;
  v.reserve(FRAME_LEN);
  for (size_t i = 0; i < FRAME_LEN; i++) v.push_back(frame[i]);
  Bridge.notify("t10_frame", (int32_t)pushSeq, v);
  pushSeq++;
}

/* The 100 Hz tick. Sensors first (they are what the host is waiting for), servo writes last (they
 * act on the previous tick's command either way, and putting them last keeps the sensor timestamp
 * as close to the frame the host reads as possible). */
static void tick(uint32_t nowUs) {
  const uint32_t dtUs = (lastTickUs == 0) ? TICK_US : (nowUs - lastTickUs);
  lastTickUs = nowUs;
  tickCount++;

  tAdcUs = tBridgeUs = tImuUs = tPotUs = tServoUs = tFrameUs = tPushUs = tPreDrainUs = 0;
  nAdc = nBridge = 0;
  uint32_t t0;

  /* servoFirst: act on the newest command BEFORE spending 5.5 ms on sensors. See the flag's note --
   * this is worth 5.4 ms of command latency and costs nothing. */
  if (servoFirst) {
    t0 = micros();
    if (pcaInitOk) servoStep();
    tServoUs = micros() - t0;
  }

  t0 = micros();
  for (uint8_t i = 0; i < N_IMU; i++) {
    readImu(i);
    bridgeDrain();       /* a 14-byte I2C read at 100 kHz is ~1.4 ms of uncollected UART */
  }
  tImuUs = micros() - t0;

  t0 = micros();
  potSample((float)dtUs * 1e-6f);
  tPotUs = micros() - t0;

  t0 = micros();
  buildFrame();
  tFrameUs = micros() - t0;

  /* Service inbound FIRST, on this thread, then push. See the write_mutex note above: pushing while
   * the library's own thread is servicing inbound is what strangled the board. Draining here also
   * means the host's target frame for this tick is applied before the servo writes below. */
  t0 = micros();
  for (uint8_t k = 0; k < preDrainN; k++) bridgeDrainAlways();
  tPreDrainUs = micros() - t0;

  /* Push before the servo writes: the frame the host acts on should be as fresh as possible, and
   * the servos are working on the PREVIOUS tick's command either way. */
  if (pushEnabled) {
    t0 = micros();
    pushFrame();
    tPushUs = micros() - t0;
  }

  if (!servoFirst) {
    t0 = micros();
    if (pcaInitOk) servoStep();
    tServoUs = micros() - t0;
  }

  const uint32_t dur = micros() - nowUs;
  lastTickDurUs = (uint16_t)((dur > 65535) ? 65535 : dur);
  if (dur > TICK_US) overruns++;

  /* Publish the profile only once the tick is complete. t10_status can be served from inside any
   * bridgeDrain() above, i.e. mid-tick, and a half-accumulated counter would read as a fast tick. */
  lastTickFullUs = dur;
  pAdcUs = tAdcUs; pBridgeUs = tBridgeUs; pImuUs = tImuUs;
  pPotUs = tPotUs; pServoUs = tServoUs; pFrameUs = tFrameUs; pPushUs = tPushUs;
  pPreDrainUs = tPreDrainUs;
  pAdcN = nAdc; pBridgeN = nBridge;
}

/* ---- RPC. All parameters int32_t: MessagePack picks the encoding by VALUE, so a uint8_t
 * parameter rejects everything under 128 (the T4 bug). ---- */

/* Sensor frame. The host PULLS it -- Bridge.call("t10_sense") -- because the MCU-side RouterBridge
 * in this image has no verified way to push (T4 only proved the Linux->MCU direction, notify(),
 * at 0.219 ms). A pull costs a ~6-7 ms round trip, which does not fit inside a 10 ms control step.
 *
 * The host solves that on its side, not this one: a dedicated thread pulls continuously and the
 * control loop reads whatever frame is newest (python/main.py SensorPoller). So this call is never
 * on the critical path, and the cost shows up as frame age (~7 ms) instead of loop time. Section
 * 3.3's pipelining, with the pipe running the other way round.
 *
 * The frame is built by the tick and only copied here, so a call never blocks the tick on I2C, and
 * two calls landing between ticks return the same frame rather than two half-updated ones. `seq` is
 * echoed back so the host can drop a stale or interleaved reply instead of feeding it to the
 * policy. */
static std::vector<int32_t> t10_sense(int32_t seq) {
  std::vector<int32_t> out;
  out.reserve(FRAME_LEN + 1);
  out.push_back(seq);
  for (size_t i = 0; i < FRAME_LEN; i++) out.push_back(frame[i]);
  return out;
}

/* Target frame, one-way (host uses notify -- 0.219 ms, measured, zero loss over 2000 frames).
 * `deci` is 12 absolute joint angles in DECI-DEGREES, policy order. The host does every radian
 * conversion; this side only remaps to servo channels and clamps.
 *
 * Accepting a frame is what feeds the watchdog. A host that stops sending -- crashed, blocked,
 * killed -- goes limp within WATCHDOG_MS whether or not it managed to send a "stop". */
static void t10_targets(int32_t seq, std::vector<int32_t> deci) {
  if (deci.size() < N_LEG) return;
  for (uint8_t p = 0; p < N_LEG; p++) {
    const uint8_t ch = POLICY_TO_CHANNEL[p];
    int32_t d = deci[p];
    const int32_t lo = (int32_t)DEFAULT_DEG[ch] * 10 - CMD_CLAMP_DECI;
    const int32_t hi = (int32_t)DEFAULT_DEG[ch] * 10 + CMD_CLAMP_DECI;
    if (d < lo) d = lo;
    if (d > hi) d = hi;
    if (d < 0) d = 0;
    if (d > 1800) d = 1800;
    targetDeci[ch] = (int16_t)d;
  }
  cmdSeq = (uint32_t)seq;
  cmdCount++;
  {
    const uint32_t nowMs2 = millis();
    const uint32_t gap = nowMs2 - lastCmdMs;
    if (cmdCount > 1) {
      if (gap > maxCmdGapMs) maxCmdGapMs = gap;
      if (gap > WATCHDOG_MS) cmdGapsOverWd++;
    }
    lastCmdMs = nowMs2;
  }
  /* PATCHED 2026-07-26: do NOT clear watchdogTripped here.
   *
   * It used to, and that hid the failure that ended the first stand test. A gap in the target
   * stream trips the watchdog, which cuts OE and sets this flag -- but the very next target frame
   * cleared the flag WITHOUT restoring OE. The host then saw `watchdog_tripped: false` and a
   * happily running control loop while the robot hung limp, and kept streaming commands into a
   * disabled driver for a full minute. Latching until an explicit t10_enable() is what makes the
   * event visible; watchdogTrips counts them even across a re-enable. */
}

/* Enable/disable the drivers. Enabling also stamps the watchdog: without that, an enable issued
 * more than WATCHDOG_MS after the last target frame would trip instantly. */
static int32_t t10_enable(int32_t on) {
  if (!pcaInitOk) return -1;
  if (on != 0) {
    for (uint8_t ch = 0; ch < N_CH; ch++) targetDeci[ch] = DEFAULT_DEG[ch] * 10;
    lastCmdMs = millis();
    watchdogTripped = false;
  }
  setOutputs(on != 0);
  return outputsEnabled ? 1 : 0;
}

/* Hard stop. No argument to get wrong, no state to be in. */
static int32_t t10_stop() {
  setOutputs(false);
  for (uint8_t ch = 0; ch < N_CH; ch++) targetDeci[ch] = DEFAULT_DEG[ch] * 10;
  return 1;
}

static int32_t t10_default_pose() {
  for (uint8_t ch = 0; ch < N_CH; ch++) targetDeci[ch] = DEFAULT_DEG[ch] * 10;
  lastCmdMs = millis();
  return N_CH;
}

/* Load the IMU corrections measured by T8 (gyro bias in raw LSB, accel scale * 1000). Passing them
 * in rather than hard-coding keeps one number in one place: T8's UI measured them, its export is
 * the record, and re-zeroing after a battery swap does not need a reflash. Called per sensor. */
static std::vector<int32_t> t10_set_imu_cal(int32_t which, int32_t bx, int32_t by, int32_t bz) {
  std::vector<int32_t> v;
  if (which < 0 || which >= N_IMU) { v.push_back(-1); return v; }
  imus[which].gyroBias[0] = bx;
  imus[which].gyroBias[1] = by;
  imus[which].gyroBias[2] = bz;
  for (uint8_t k = 0; k < 3; k++) v.push_back(imus[which].gyroBias[k]);
  return v;
}

static int32_t t10_set_acc_scale(int32_t which, int32_t scaleMilli) {
  if (which < 0 || which >= N_IMU) return -1;
  if (scaleMilli < 800 || scaleMilli > 1200) return -2;   /* >20 % is a fault, not tolerance */
  imus[which].accScale = (float)scaleMilli / 1000.0f;
  return scaleMilli;
}

/* Same on-the-fly gyro zeroing T8 had: the robot must be completely still. Returns samples used and
 * the resulting bias per sensor. Blocks ~2 x samples ms, so it stamps the command clock; do not
 * call it with the outputs enabled and the robot standing on its own feet. */
static std::vector<int32_t> t10_zero_gyro(int32_t samples) {
  if (samples < 1) samples = 1;
  if (samples > 1000) samples = 1000;
  int64_t acc[N_IMU][3] = {{0}};
  int32_t got[N_IMU] = {0};
  for (int32_t s = 0; s < samples; s++) {
    for (uint8_t i = 0; i < N_IMU; i++) {
      if (!imus[i].present || !readImu(i)) continue;
      for (uint8_t k = 0; k < 3; k++) acc[i][k] += imus[i].raw[3 + k];
      got[i]++;
    }
    lastCmdMs = millis();
    delay(2);
  }
  std::vector<int32_t> out;
  for (uint8_t i = 0; i < N_IMU; i++) {
    if (got[i] > 0) for (uint8_t k = 0; k < 3; k++) imus[i].gyroBias[k] = (int32_t)(acc[i][k] / got[i]);
    out.push_back(got[i]);
    for (uint8_t k = 0; k < 3; k++) out.push_back(imus[i].gyroBias[k]);
  }
  return out;
}

static int32_t t10_reinit() {
  pcaInitOk = pcaInit();
  imuInitOk = imuInitAll();
  return (pcaInitOk ? 1 : 0) | (imuInitOk ? 2 : 0);
}

static int32_t t10_set_slew(int32_t degPerS) {
  if (degPerS < 1) degPerS = 1;
  if (degPerS > 2000) degPerS = 2000;
  slewDegPerS = (int16_t)degPerS;
  return slewDegPerS;
}

/* Status without the sensor payload -- for the UI, which polls slowly and does not want to race the
 * control loop for bridge time. Also the identity dump T8/T9 learned to demand. */
static std::vector<int32_t> t10_status() {
  std::vector<int32_t> s;
  s.push_back(pcaInitOk ? 1 : 0);
  s.push_back(imuInitOk ? 1 : 0);
  s.push_back(outputsEnabled ? 1 : 0);
  s.push_back(watchdogTripped ? 1 : 0);
  s.push_back((int32_t)lastI2cErr);
  s.push_back((int32_t)tickCount);
  s.push_back((int32_t)overruns);
  s.push_back((int32_t)lastTickDurUs);
  s.push_back((int32_t)cmdCount);
  s.push_back((int32_t)cmdSeq);
  s.push_back((int32_t)imuReadFail);
  s.push_back((int32_t)slewDegPerS);
  s.push_back(railRaw);
  s.push_back(adcMax);
  for (uint8_t i = 0; i < N_IMU; i++) {
    s.push_back(imus[i].present ? 1 : 0);
    s.push_back((int32_t)imus[i].whoami);
    s.push_back((int32_t)(imus[i].accScale * 1000.0f));
  }
  for (uint8_t ch = 0; ch < N_CH; ch++) s.push_back(currentDeci[ch] / 10);
  return s;
}

/* Tick profile + scheduling facts. Its OWN call, not appended to t10_status: the RPC buffer is
 * DEFAULT_RPC_BUFFER_SIZE = DECODER_BUFFER_SIZE/4 = **256 bytes**, and t10_status was already at 39
 * values. Adding twelve more (several of them five-byte integers) pushed the reply past it, and the
 * failure mode is not an error -- the MCU simply stops answering, so the app sat in _wait_for_mcu
 * timing out at 10 s a go. Keep every reply well inside 256 bytes; t10_sense's 50 values are the
 * high-water mark and must not grow either.
 *
 * Order: full tick us, ADC us / count, Bridge.update us / count, IMU us, pot us, servo us,
 * buildFrame us, drain mode, this thread's priority, the bridge thread's priority. IMU/pot/servo
 * are wall time for that section and therefore INCLUDE the ADC and bridge time spent inside them;
 * the two totals are what attribute it. */
/* Minimal handler: same call rate, same code path, one-value reply and almost no stack. Exists to
 * separate "the request path kills the MCU" from "the 50-value reply kills the MCU" -- the sketch
 * dies by going completely silent (the router sees no bytes at all, not garbage), so the suspect is
 * a fault inside a handler, and reply size is the biggest lever we control. */
static std::vector<int32_t> t10_ping(int32_t seq) {
  std::vector<int32_t> out;
  out.push_back(seq);
  return out;
}

static std::vector<int32_t> t10_prof() {
  std::vector<int32_t> s;
  s.reserve(12);
  s.push_back((int32_t)lastTickFullUs);
  s.push_back((int32_t)pAdcUs);
  s.push_back((int32_t)pAdcN);
  s.push_back((int32_t)pBridgeUs);
  s.push_back((int32_t)pBridgeN);
  s.push_back((int32_t)pImuUs);
  s.push_back((int32_t)pPotUs);
  s.push_back((int32_t)pServoUs);
  s.push_back((int32_t)pFrameUs);
  s.push_back((int32_t)pPushUs);
  s.push_back((int32_t)pPreDrainUs);
  s.push_back((int32_t)preDrainN);
  s.push_back((int32_t)pushSeq);
  s.push_back((int32_t)noopCount);
  s.push_back(pushEnabled ? 1 : 0);
  s.push_back((int32_t)drainMode);
#if USE_ZEPHYR_PRIO
  s.push_back((int32_t)k_thread_priority_get(k_current_get()));
#else
  s.push_back(-99);
#endif
  s.push_back(BRIDGE_THREAD_PRIORITY);
  return s;
}

/* Bench knobs for the scheduling investigation. Both are deliberately runtime rather than compile
 * time: a reflash is ~90 s and the interesting question is a 2x2 of drain mode against bridge
 * priority. */
/* 1 = MCU pushes frames (the design), 0 = silent, host must pull t10_sense (the old path, kept for
 * A/B and as a bench fallback). */
static int32_t t10_set_push(int32_t on) {
  pushEnabled = (on != 0);
  pushSeq = 0;
  return pushEnabled ? 1 : 0;
}

/* Inbound-notify sink. The host hammers this to measure whether the MCU survives inbound NOTIFY
 * traffic at control rate -- the same decode+dispatch path t10_targets uses, minus every side
 * effect. If this survives where t10_sense/t10_ping died, the killer is the CALL path (response
 * write + RPCRequest) and push mode is the right fix. Counts only, no reply. */
static void t10_noop(int32_t seq) {
  (void)seq;
  noopCount++;
}

/* ======================================================================================
 * PARSE BENCHMARK -- is RpcDecoder::parse_packet() O(n^2) in buffered bytes? (2026-07-26)
 *
 * The downlink collapse (see the write_mutex / strangulation note above) has the fingerprint of a
 * cost that explodes once a receive backlog forms: sudden onset, positive feedback, no recovery.
 * The suspect is parse_packet() in Arduino_RPClite 0.3.0, which re-parses its whole buffer one byte
 * at a time, feeding a FRESH MsgPack::Unpacker per additional byte:
 *
 *     while (bytes_checked + offset < _bytes_stored){
 *         bytes_checked++;
 *         unpacker.clear();
 *         if (!unpacker.feed(_raw_buffer + offset, bytes_checked)) continue;
 *
 * This measures it on this MCU, with the real library, at real clock speed. `DecoderTester` is
 * declared a friend of RpcDecoder by the library and never defined by it, so defining it here is the
 * intended way in -- no library edit, no guessing.
 *
 * Two buffer contents, because they answer different questions:
 *   VALID   back-to-back notify messages -- what a real backlog looks like. parse_packet should find
 *           the packet at offset 0 after ~13 bytes and stop, so this should be roughly FLAT in n.
 *   GARBAGE bytes that never parse -- what a desynchronised or partially-received buffer looks like.
 *           Nothing is ever found, so the scan runs to _bytes_stored every call: the quadratic case.
 * If VALID is flat and GARBAGE is quadratic, the collapse needs a backlog that does not start at a
 * message boundary; if VALID is also quadratic, any backlog at all is fatal.
 * ====================================================================================== */

class NullTransport : public ITransport {
public:
  size_t write(const uint8_t*, size_t size) override { return size; }
  size_t read(uint8_t*, size_t) override { return 0; }
  size_t read_byte(uint8_t&) override { return 0; }
  bool available() override { return false; }
};

/* One valid NOTIFY: [2, "t10_noop", [1]] -- fixarray(3), 2, fixstr(8)"t10_noop", fixarray(1), 1. */
static const uint8_t NOTIFY_BYTES[] = {
  0x93, 0x02, 0xA8, 't', '1', '0', '_', 'n', 'o', 'o', 'p', 0x91, 0x01,
};
static const size_t NOTIFY_LEN = sizeof(NOTIFY_BYTES);

class DecoderTester {
public:
  /* Time one parse_packet() over a buffer of exactly n bytes of the chosen content. State is reset
   * every round so each measurement is independent. */
  static uint32_t timeParse(RpcDecoder<>& d, size_t n, bool valid) {
    for (size_t i = 0; i < n; i++) {
      /* 0xC0 = nil: a COMPLETE one-byte MessagePack element, so Unpacker::feed advances normally,
       * but never a typed array, so parse_packet finds nothing and scans all the way to
       * _bytes_stored. That is the quadratic case, reachable safely.
       * Do NOT use 0xC1 ("never used"): getElementSize returns 0 for it and feed()'s
       *   for (i = 0; i < size; i += getElementSize(...))
       * never advances -- it hangs the MCU forever. That cost a board wedge to find. */
      d._raw_buffer[i] = valid ? NOTIFY_BYTES[i % NOTIFY_LEN] : (uint8_t)0xC0;
    }
    d._bytes_stored = n;
    d._packet_type = NO_MSG;
    d._packet_size = 0;
    d._response_offset = 0;
    d._response_size = 0;
    const uint32_t t0 = micros();
    d.parse_packet();
    return micros() - t0;
  }
};

/* ONE size per call, returning (n, valid, us). Sweeping all of it in a single handler blocked the
 * MCU past the host's 10 s RPC timeout and stalled the uplink -- which is itself a hint about the
 * cost, but it makes the measurement unreadable. One point per call keeps every handler short.
 *
 * Runs against its own decoder instance on synthetic data; it never touches the live bridge. */
static std::vector<int32_t> t10_parsebench(int32_t n, int32_t valid) {
  static NullTransport nullTransport;
  static RpcDecoder<>* bench = nullptr;
  if (bench == nullptr) bench = RpcDecoderManager::getInstance().getDecoder(nullTransport);

  std::vector<int32_t> out;
  if (bench == nullptr) { out.push_back(-1); return out; }
  if (n < 1) n = 1;
  if (n > 1024) n = 1024;      /* DECODER_BUFFER_SIZE -- past this it would write out of bounds */

  const uint32_t us = DecoderTester::timeParse(*bench, (size_t)n, valid != 0);
  out.push_back(n);
  out.push_back(valid != 0 ? 1 : 0);
  out.push_back((int32_t)us);
  return out;
}

/* 2026-08-09 knobs. Both default to the OLD behaviour, so this reflash is a no-op until called. */
static int32_t t10_set_servo_first(int32_t on) {
  servoFirst = (on != 0);
  return servoFirst ? 1 : 0;
}

/* oversample, settle microseconds, rail divisor. -1 on any argument leaves that one alone, so a
 * one-at-a-time sweep does not have to restate the others. Returns the three values in force. */
static std::vector<int32_t> t10_set_pot(int32_t ovs, int32_t settle_us, int32_t rail_div) {
  if (ovs == 0)      potScanOn = 0;                 /* stop scanning; potPos/potVel freeze */
  else if (ovs > 0) { potScanOn = 1;
                      potOversample = (uint8_t)(ovs > 16 ? 16 : ovs); }
  if (settle_us >= 0) potSettleUs  = (uint16_t)(settle_us > 2000 ? 2000 : settle_us);
  if (rail_div > 0)  potRailDiv    = (uint8_t)(rail_div > 64 ? 64 : rail_div);
  std::vector<int32_t> out;
  out.push_back(potScanOn ? (int32_t)potOversample : 0);   /* 0 = scanning is OFF */
  out.push_back((int32_t)potSettleUs);
  out.push_back((int32_t)potRailDiv);
  return out;
}

static int32_t t10_set_predrain(int32_t n) {
  if (n < 0) n = 0;
  if (n > 8) n = 8;
  preDrainN = (uint8_t)n;
  return preDrainN;
}

static int32_t t10_set_drain(int32_t mode) {
  if (mode < 0 || mode > 2) return -1;
  drainMode = (uint8_t)mode;
  return mode;
}

/* ---- The three latency knobs (2026-07-27) ----------------------------------------------------
 * All three change how hard the tick works, which is the thing that feeds the downlink latency
 * tail: a long tick delays servicing the receive path, and max_cmd_gap_ms grew 63 -> 100 ms the
 * moment the servos started driving. Watch mcu_tick_us, i2c_err and max_cmd_gap_ms after each. */

/* PCA9685 PWM rate. Rewriting PRESCALE requires SLEEP, so the outputs are momentarily not being
 * refreshed -- the OE line is untouched and the chip holds its last widths, so nothing jumps, but
 * do not call this while the robot is standing on one leg. Every channel is rewritten afterwards
 * because the count that produces a given pulse width scales with the period. Refused while the
 * outputs are live, for exactly that reason. */
static int32_t t10_set_pwm(int32_t hz) {
  if (hz < 40 || hz > 400) return -1;
  if (outputsEnabled) return -2;          /* disable the drivers first; this is not a live knob */
  if (!pcaInitOk) { pwmHz = (uint32_t)hz; return (int32_t)pwmHz; }

  const uint8_t m = pcaRead8(REG_MODE1);
  const uint8_t base = (m == 0xFF) ? 0x11 : m;
  pcaWrite8(REG_MODE1, (base & ~MODE1_ALLCALL) | MODE1_SLEEP);
  pwmHz = (uint32_t)hz;
  const uint8_t prescale = (uint8_t)((25000000UL + (4096UL * pwmHz) / 2) / (4096UL * pwmHz) - 1);
  pcaWrite8(REG_PRESCALE, prescale);
  const uint8_t wake = ((base & ~MODE1_ALLCALL) & ~MODE1_SLEEP) | MODE1_AI;
  pcaWrite8(REG_MODE1, wake);
  delayMicroseconds(500);
  pcaWrite8(REG_MODE1, wake | MODE1_RESTART);
  for (uint8_t ch = 0; ch < N_CH; ch++) writeAngleDeci(ch, currentDeci[ch]);
  return (int32_t)pwmHz;
}

/* I2C bus clock. 400 kHz is the point of the exercise (the IMU reads and servo writes are the two
 * biggest slices of the tick); 100 kHz is the documented-safe fallback after T7's first-read 0xFF.
 * Takes effect on the next transfer -- no re-init needed -- so an unhappy bus can be walked back
 * immediately. Check i2c_err and the IMU present bits after raising it. */
static int32_t t10_set_i2c(int32_t hz) {
  if (hz != 100000 && hz != 400000) return -1;
  i2cHz = (uint32_t)hz;
  Wire.setClock(i2cHz);
  return (int32_t)(i2cHz / 1000UL);
}

/* Write every channel each tick instead of alternating halves. Only worth it above 50 Hz PWM, and
 * only affordable at 400 kHz. servoStep() adjusts the slew limit to match, so this cannot silently
 * halve the runaway limiter. */
static int32_t t10_set_writeall(int32_t on) {
  writeAllChannels = (on != 0);
  return writeAllChannels ? 1 : 0;
}

/* Set THIS thread's Zephyr priority. Anything numerically greater than BRIDGE_THREAD_PRIORITY (5)
 * puts the sketch below the library's update thread, so the bridge preempts us the moment a byte
 * needs collecting -- which is what the 1 ms drains were badly approximating. Returns the priority
 * in force afterwards. */
static int32_t t10_set_sketch_prio(int32_t prio) {
#if USE_ZEPHYR_PRIO
  if (prio < -16) prio = -16;
  if (prio > 15) prio = 15;
  k_thread_priority_set(k_current_get(), (int)prio);
  return k_thread_priority_get(k_current_get());
#else
  (void)prio;
  return -99;
#endif
}

void setup() {
  /* Outputs off first -- before I2C, before the bridge. Every later failure is then a safe one. */
#if PIN_OE >= 0
  pinMode(PIN_OE, OUTPUT);
  digitalWrite(PIN_OE, HIGH);
#endif
  outputsEnabled = false;

  for (uint8_t ch = 0; ch < N_CH; ch++) {
    targetDeci[ch] = DEFAULT_DEG[ch] * 10;
    currentDeci[ch] = DEFAULT_DEG[ch] * 10;
  }
  for (uint8_t i = 0; i < N_IMU; i++) {
    imus[i].accScale = 1.0f;
    imus[i].present = false;
    imus[i].whoami = 0xFF;
    for (uint8_t k = 0; k < 3; k++) imus[i].gyroBias[k] = 0;
  }
  for (uint8_t i = 0; i < N_IMU; i++) if (movable(i)) pinMode((uint8_t)ad0Pin[i], OUTPUT);

  for (uint8_t b = 0; b < 4; b++) if (muxSel[b] >= 0) pinMode((uint8_t)muxSel[b], OUTPUT);
  muxSelect(0);
  analogReadResolution(ADC_BITS);

  Wire.begin();
  /* T7's margin: 400 kHz produced a first-read 0xFF on this bus. That was probably the separate
   * "first transfer issued too early" defect (the deferred first transfer below is the fix), but it
   * was never re-tested, so the default stays 100 kHz and t10_set_i2c moves it live. */
  Wire.setClock(i2cHz);
  lastInitTryMs = 0;            /* loop() defers the first transfer -- the T7 lesson */

  Bridge.begin(BRIDGE_BAUD);
  Bridge.provide("t10_sense", t10_sense);
  Bridge.provide("t10_targets", t10_targets);
  Bridge.provide("t10_enable", t10_enable);
  Bridge.provide("t10_stop", t10_stop);
  Bridge.provide("t10_default_pose", t10_default_pose);
  Bridge.provide("t10_status", t10_status);
  Bridge.provide("t10_set_imu_cal", t10_set_imu_cal);
  Bridge.provide("t10_set_acc_scale", t10_set_acc_scale);
  Bridge.provide("t10_zero_gyro", t10_zero_gyro);
  Bridge.provide("t10_reinit", t10_reinit);
  Bridge.provide("t10_set_slew", t10_set_slew);
  Bridge.provide("t10_prof", t10_prof);
  Bridge.provide("t10_ping", t10_ping);
  Bridge.provide("t10_noop", t10_noop);
  Bridge.provide("t10_set_push", t10_set_push);
  Bridge.provide("t10_parsebench", t10_parsebench);
  Bridge.provide("t10_set_predrain", t10_set_predrain);
  Bridge.provide("t10_set_servo_first", t10_set_servo_first);
  Bridge.provide("t10_set_pot", t10_set_pot);
  Bridge.provide("t10_set_drain", t10_set_drain);
  Bridge.provide("t10_set_pwm", t10_set_pwm);
  Bridge.provide("t10_set_i2c", t10_set_i2c);
  Bridge.provide("t10_set_writeall", t10_set_writeall);
  Bridge.provide("t10_set_sketch_prio", t10_set_sketch_prio);

  lastCmdMs = millis();
}

void loop() {
  Bridge.update();
  const uint32_t nowMs = millis();

  /* Watchdog before anything else: 50 ms without a target frame and the servos go limp. This is the
   * only protection against a dead host leaving a joint stalled against its stop. */
  if (outputsEnabled && (nowMs - lastCmdMs) > WATCHDOG_MS) {
    setOutputs(false);
    watchdogTripped = true;
    watchdogTrips++;
  }

  if ((!pcaInitOk || !imuInitOk) && !outputsEnabled) {
    /* Retry only while the drivers are OFF. Each imuInit() costs a 100 ms reset wait, which would
     * blow the 10 ms tick and trip the watchdog mid-stride. Nothing is lost by waiting: the enable
     * gate refuses to start until every sensor is present anyway. */
    if (nowMs < FIRST_INIT_DELAY_MS) return;   /* defer the first I2C transfer -- the T7 lesson */
    if (nowMs - lastInitTryMs >= 500) {
      lastInitTryMs = nowMs;
      if (!pcaInitOk) pcaInitOk = pcaInit();
      if (!imuInitOk) imuInitOk = imuInitAll();
    }
    /* Deliberately NOT returning: the tick still runs with whatever initialised. A dead PCA9685
     * must not also blind the pots and IMUs -- the host then sees an empty bridge and blames the
     * transport, which is exactly the wrong place to look. servoStep() is gated on pcaInitOk,
     * and the status bits in every frame say which half is missing. */
  }

  const uint32_t nowUs = micros();
  if (lastTickUs != 0 && (uint32_t)(nowUs - lastTickUs) < TICK_US) return;
  tick(nowUs);
}
