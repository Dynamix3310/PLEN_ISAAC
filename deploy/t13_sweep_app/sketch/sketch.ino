/*
 * T13 -- lying-flat joint sweep, for comparing the real servos with the simulator's.
 * Arduino UNO Q, STM32U585 side. Built from T7 (deploy/unoq_bringup/t7_servo_app, board copy of
 * 2026-09-21): same PCA9685 init, same OE pin, same watchdog, same slewed moves to the zero pose.
 *
 * What is new: t13_sweep() runs ONE channel through a sine about its zero pose, generated here in
 * firmware at the 50 Hz PWM rate, so the motion's timing does not depend on Python or the bridge.
 * Python (python/main.py) only sequences segments from python/sweep_schedule.py -- the same file
 * the simulator reads -- so robot and sim run the identical motion.
 *
 * Safety, in order of trust:
 *   1. OE HIGH (outputs off) is the first statement in setup().
 *   2. Heartbeat watchdog: the web page polls every 200 ms; WATCHDOG_MS of silence drops OE and
 *      cancels any sweep. Closing the tab stops the robot.
 *   3. SAFE_LO / SAFE_HI: every sweep target is clamped to T11's marked mechanical stops minus 3 deg,
 *      regardless of what Python asked for.
 *   4. A sweep is refused unless its channel is already at the zero pose (no jump at the start), and
 *      it starts and ends at zero by construction (whole sine cycles).
 *
 * Prerequisite: the body is hung up / lying on its back with every leg in free air.
 */

#include <Arduino_RouterBridge.h>
#include <Wire.h>
#include <math.h>

#define PIN_OE 2
#define BRIDGE_BAUD 1000000
#define MIN_US 600
#define MAX_US 2400
#define PWM_HZ 50
/* Used only for moves to the zero pose (start, STOP, after a sweep is cancelled). Sweeps bypass it:
 * the 0.6 s block peaks at 314 deg/s, which is the whole point of that block. */
#define SLEW_DEG_PER_S 60
#define WATCHDOG_MS 1000
#define FIRST_INIT_DELAY_MS 1000
#define N_CH 16
#define N_LEG 12

/* Zero pose = T10 calibration default_deg on the board as of 2026-09-21 (knees R 135 / L 50,
 * operator override). Identical to T7's pose A. Mirrors CHANNELS in python/sweep_schedule.py. */
static const int16_t DEFAULT_DEG[N_CH] = {
   85,  60,  95, 135, 135, 107,   /* CH0-5   right leg  */
  110,  75, 120,  50, 115,  95,   /* CH6-11  left leg   */
   84, 105,  10, 165,             /* CH12-15 arms       */
};

/* T11 marked mechanical stops (plen_rom_limits.json, 2026-07-29) shrunk by 3 deg, servo degrees.
 * Mirrors servo_lo / servo_hi in python/sweep_schedule.py. */
static const int16_t SAFE_LO[N_LEG] = { 33, 33, 38,   3, 63,   3,    8, 53, 23, 28, 48,  68 };
static const int16_t SAFE_HI[N_LEG] = {157, 82, 142, 162, 177, 132, 137, 112, 177, 157, 157, 177 };

static const uint8_t PCA_ADDR     = 0x40;
static const uint8_t REG_MODE1    = 0x00;
static const uint8_t REG_LED0_ON_L = 0x06;
static const uint8_t REG_PRESCALE = 0xFE;
static const uint8_t MODE1_ALLCALL = 0x01;
static const uint8_t MODE1_SLEEP   = 0x10;
static const uint8_t MODE1_AI      = 0x20;
static const uint8_t MODE1_RESTART = 0x80;

static int16_t targetDeci[N_CH];
static int16_t currentDeci[N_CH];

static bool outputsEnabled = false;
static bool initOk = false;
static uint8_t mode1AtBoot = 0xFF;
static uint8_t lastI2cErr = 0;
static uint8_t probeErr = 0xFF;
static uint32_t initAttempts = 0;
static uint32_t lastInitTryMs = 0;
static uint32_t lastBeatMs = 0;
static uint32_t lastStepMs = 0;
static bool watchdogTripped = false;

/* ---- sweep state ---- */
static bool sweepActive = false;
static int32_t sweepCh = -1;
static int32_t sweepAmpPos = 0;   /* servo-space deci-degrees applied when sin >= 0 (signed) */
static int32_t sweepAmpNeg = 0;   /* servo-space deci-degrees applied when sin <  0 (signed) */
static uint32_t sweepPeriodMs = 1000;
static uint32_t sweepDurMs = 0;
static uint32_t sweepStartMs = 0;
static uint32_t sweepElapsedMs = 0;
static uint32_t sweepsDone = 0;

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

/* STOP between pointer write and read -- see T7 for why not a repeated start. */
static uint8_t pcaRead8(uint8_t reg) {
  Wire.beginTransmission(PCA_ADDR);
  Wire.write(reg);
  uint8_t err = Wire.endTransmission();
  if (err != 0) { lastI2cErr = err; return 0xFF; }
  if (Wire.requestFrom((int)PCA_ADDR, 1) != 1) { lastI2cErr = 6; return 0xFF; }
  lastI2cErr = 0;
  return Wire.read();
}

static std::vector<int32_t> t13_scan() {
  std::vector<int32_t> found;
  for (uint8_t addr = 0x08; addr <= 0x77; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) found.push_back((int32_t)addr);
  }
  return found;
}

static void setOutputs(bool on) {
#if PIN_OE >= 0
  digitalWrite(PIN_OE, on ? LOW : HIGH);
#else
  if (!on) {
    for (uint8_t ch = 0; ch < N_CH; ch++) {
      Wire.beginTransmission(PCA_ADDR);
      Wire.write(REG_LED0_ON_L + 4 * ch);
      Wire.write(0x00); Wire.write(0x00);
      Wire.write(0x00); Wire.write(0x10);
      Wire.endTransmission();
    }
  }
#endif
  outputsEnabled = on;
}

static void pcaSetPulse(uint8_t ch, uint16_t us) {
  uint32_t counts = ((uint32_t)us * 4096UL) / (1000000UL / PWM_HZ);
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
  if (deci < 0) deci = 0;
  if (deci > 1800) deci = 1800;
  uint32_t us = MIN_US + ((uint32_t)deci * (MAX_US - MIN_US)) / 1800UL;
  pcaSetPulse(ch, (uint16_t)us);
}

static bool pcaInit() {
  initAttempts++;
  probeErr = pcaProbe();
  if (probeErr != 0) { lastI2cErr = probeErr; return false; }
  mode1AtBoot = pcaRead8(REG_MODE1);
  uint8_t base = (mode1AtBoot == 0xFF) ? 0x11 : mode1AtBoot;
  uint8_t m = (base & ~MODE1_ALLCALL) | MODE1_SLEEP;
  pcaWrite8(REG_MODE1, m);
  uint8_t prescale = (uint8_t)((25000000UL + (4096UL * PWM_HZ) / 2) / (4096UL * PWM_HZ) - 1);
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

static void cancelSweep() {
  if (sweepActive && sweepCh >= 0) targetDeci[sweepCh] = DEFAULT_DEG[sweepCh] * 10;
  sweepActive = false;
}

/* ---- RPC surface. Every parameter is int32_t (MessagePack encodes by value; see T7). ---- */

static int32_t t13_default_pose() {
  cancelSweep();
  for (uint8_t ch = 0; ch < N_CH; ch++) targetDeci[ch] = DEFAULT_DEG[ch] * 10;
  return N_CH;
}

/* Start a sweep on leg channel `ch`.
 *   ampPosDeci / ampNegDeci : servo-space amplitude in deci-degrees for the sin >= 0 and sin < 0
 *                             halves, SIGNED (a sign -1 joint passes negative values).
 *   periodCycles            : period_ms * 10 + cycles (cycles 1..9). Packed so the call stays at
 *                             four arguments, the most this bridge has been exercised with (T9).
 * Returns 1 on start; -1 bad args, -2 outputs off, -3 joint not at zero yet, -4 sweep running. */
static int32_t t13_sweep(int32_t ch, int32_t ampPosDeci, int32_t ampNegDeci, int32_t periodCycles) {
  if (ch < 0 || ch >= N_LEG) return -1;
  int32_t cycles = periodCycles % 10;
  int32_t periodMs = periodCycles / 10;
  if (cycles < 1 || periodMs < 200 || periodMs > 20000) return -1;
  if (ampPosDeci < -600 || ampPosDeci > 600 || ampNegDeci < -600 || ampNegDeci > 600) return -1;
  if (!outputsEnabled) return -2;
  if (sweepActive) return -4;
  int32_t d = currentDeci[ch] - DEFAULT_DEG[ch] * 10;
  if (d > 20 || d < -20) return -3;
  currentDeci[ch] = DEFAULT_DEG[ch] * 10;
  targetDeci[ch] = currentDeci[ch];
  sweepCh = ch;
  sweepAmpPos = ampPosDeci;
  sweepAmpNeg = ampNegDeci;
  sweepPeriodMs = (uint32_t)periodMs;
  sweepDurMs = (uint32_t)periodMs * (uint32_t)cycles;
  sweepStartMs = millis();
  sweepElapsedMs = 0;
  sweepActive = true;
  return 1;
}

static int32_t t13_stop() {
  cancelSweep();
  for (uint8_t ch = 0; ch < N_CH; ch++) targetDeci[ch] = DEFAULT_DEG[ch] * 10;
  return 1;
}

static int32_t t13_enable(int32_t on) {
  if (!initOk) return -1;
  lastBeatMs = millis();
  watchdogTripped = false;
  if (on == 0) cancelSweep();
  setOutputs(on != 0);
  return outputsEnabled ? 1 : 0;
}

/* {initOk, mode1AtBoot, outputsEnabled, watchdogTripped, lastI2cErr, initAttempts, probeErr,
 *  sweepActive, sweepCh, sweepElapsedMs, sweepsDone, then 16 current angles in DECI-degrees}. */
static std::vector<int32_t> t13_heartbeat() {
  lastBeatMs = millis();
  std::vector<int32_t> s;
  s.push_back(initOk ? 1 : 0);
  s.push_back((int32_t)mode1AtBoot);
  s.push_back(outputsEnabled ? 1 : 0);
  s.push_back(watchdogTripped ? 1 : 0);
  s.push_back((int32_t)lastI2cErr);
  s.push_back((int32_t)initAttempts);
  s.push_back((int32_t)probeErr);
  s.push_back(sweepActive ? 1 : 0);
  s.push_back(sweepCh);
  s.push_back((int32_t)sweepElapsedMs);
  s.push_back((int32_t)sweepsDone);
  for (uint8_t ch = 0; ch < N_CH; ch++) s.push_back(currentDeci[ch]);
  return s;
}

void setup() {
#if PIN_OE >= 0
  pinMode(PIN_OE, OUTPUT);
  digitalWrite(PIN_OE, HIGH);
#endif
  outputsEnabled = false;

  for (uint8_t ch = 0; ch < N_CH; ch++) {
    targetDeci[ch] = DEFAULT_DEG[ch] * 10;
    currentDeci[ch] = DEFAULT_DEG[ch] * 10;
  }

  Wire.begin();
  Wire.setClock(100000);
  lastInitTryMs = 0;

  Bridge.begin(BRIDGE_BAUD);
  Bridge.provide("t13_sweep", t13_sweep);
  Bridge.provide("t13_stop", t13_stop);
  Bridge.provide("t13_default_pose", t13_default_pose);
  Bridge.provide("t13_enable", t13_enable);
  Bridge.provide("t13_heartbeat", t13_heartbeat);
  Bridge.provide("t13_scan", t13_scan);

  lastBeatMs = millis();
  lastStepMs = millis();
}

void loop() {
  Bridge.update();

  uint32_t now = millis();

  if (outputsEnabled && (now - lastBeatMs) > WATCHDOG_MS) {
    cancelSweep();
    setOutputs(false);
    watchdogTripped = true;
  }

  if (!initOk) {
    if (now < FIRST_INIT_DELAY_MS) return;
    if (now - lastInitTryMs >= 500) {
      lastInitTryMs = now;
      initOk = pcaInit();
    }
    return;
  }

  const uint32_t stepMs = 1000 / PWM_HZ;
  if (now - lastStepMs < stepMs) return;
  lastStepMs = now;

  /* Sweep channel: commanded directly from the sine, no slew. */
  if (sweepActive) {
    uint32_t el = now - sweepStartMs;
    sweepElapsedMs = el;
    int32_t deci = DEFAULT_DEG[sweepCh] * 10;
    if (el >= sweepDurMs) {
      sweepActive = false;
      sweepsDone++;
    } else {
      float s = sinf(6.2831853f * (float)(el % sweepPeriodMs) / (float)sweepPeriodMs);
      float a = (s >= 0.0f) ? (float)sweepAmpPos : (float)sweepAmpNeg;
      float v = a * s;
      deci += (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
    }
    int32_t lo = SAFE_LO[sweepCh] * 10, hi = SAFE_HI[sweepCh] * 10;
    if (deci < lo) deci = lo;
    if (deci > hi) deci = hi;
    currentDeci[sweepCh] = (int16_t)deci;
    targetDeci[sweepCh] = (int16_t)deci;
    writeAngleDeci((uint8_t)sweepCh, currentDeci[sweepCh]);
  }

  /* Every other channel: slew toward its target, as in T7. */
  int16_t maxStep = (int16_t)((SLEW_DEG_PER_S * 10) / PWM_HZ);
  if (maxStep < 1) maxStep = 1;
  for (uint8_t ch = 0; ch < N_CH; ch++) {
    if (sweepActive && ch == sweepCh) continue;
    int16_t d = targetDeci[ch] - currentDeci[ch];
    if (d == 0) continue;
    if (d > maxStep) d = maxStep;
    if (d < -maxStep) d = -maxStep;
    currentDeci[ch] += d;
    writeAngleDeci(ch, currentDeci[ch]);
  }
}
