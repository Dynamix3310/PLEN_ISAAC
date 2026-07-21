/*
 * T4 (App Lab version) -- MCU side of the bridge latency test. Arduino UNO Q, STM32U585.
 *
 * Provides one RPC method, `plen_pingpong`, carrying the payload the real control loop will carry:
 *   in : seq (uint8) + 12 joint targets (int16, rad * 10000)
 *   out: seq + 12 joint angles + 12 joint velocities + 3 IMUs x 6 values
 *
 * Sensor values are constants -- this measures the transport, not the sensors. The point is that
 * the payload is the real size, so the number is usable as a time budget.
 *
 * Paste into the sketch of an App Lab app together with python/main.py.
 */

#include <Arduino_RouterBridge.h>

/* Uplink payload: 1 seq + 12 pos + 12 vel + 18 IMU = 43 values */
static const size_t REPLY_LEN = 43;
static int16_t reply[REPLY_LEN];

static uint32_t callCount = 0;

/* Echo seq back so the Linux side can prove the reply is not stale. */
static void buildReply(int32_t seq) {
  size_t i = 0;
  reply[i++] = (int16_t)seq;
  for (int j = 0; j < 12; j++) reply[i++] = 0;      /* joint pos, rad * 10000 */
  for (int j = 0; j < 12; j++) reply[i++] = 0;      /* joint vel, rad/s * 1000 */
  for (int imu = 0; imu < 3; imu++) {               /* torso, left foot, right foot */
    reply[i++] = 0; reply[i++] = 0; reply[i++] = 9810;   /* ax ay az, m/s^2 * 1000 */
    reply[i++] = 0; reply[i++] = 0; reply[i++] = 0;      /* gx gy gz, rad/s * 1000 */
  }
}

/* seq is int32_t, NOT uint8_t, and that is not cosmetic.
 *
 * MessagePack encodes small integers by value, not by the declared C type: 0..127 become a
 * positive fixint, 128..255 become an explicit uint8. Declaring `uint8_t seq` made RPClite accept
 * only the second form, so exactly the calls with seq < 128 were rejected with
 * "Wrong type parameter in position: 0" -- 3056 of 6000, identically at every baud rate, which is
 * what gave the bug away. int32_t accepts both encodings.
 *
 * Lesson for the real firmware: never let a bridge parameter's valid range depend on the value.
 *
 * If this image's RouterBridge cannot bind a vector argument, drop `targets` and pass only `seq`.
 * The reply size dominates the timing, so the measurement stays meaningful -- but write down that
 * you had to do it: the real protocol needs both directions. */
static std::vector<int16_t> plen_pingpong(int32_t seq, std::vector<int16_t> targets) {
  (void)targets;   /* the real firmware would EMA these into the servo command chain */
  callCount++;
  buildReply(seq);
  return std::vector<int16_t>(reply, reply + REPLY_LEN);
}

/* Must match arduino-router's --serial-baudrate on the Linux side. Mismatch = no communication
 * at all. Default is 115200 (DEFAULT_SERIAL_BAUD), which T4 measured as too slow: 90-ish bytes per
 * exchange at 11.5 kB/s cannot sustain 100 Hz. MCU side is LPUART1, so very high rates may not be
 * reachable depending on its clock source -- if 1000000 does not work, try 460800 then 230400. */
#define BRIDGE_BAUD 1000000

/* --- phase 2: is 5.6 ms the payload, or a fixed cost? -----------------------------------------
 * Same call shape, near-zero payload. If this is also ~5.6 ms, the payload is irrelevant and the
 * cost is fixed (router hop / poll interval), which no amount of protocol trimming will fix. */
static int32_t plen_ping_tiny(int32_t seq) {
  return seq;
}

/* --- phase 3: one-way push ---------------------------------------------------------------------
 * A blocking request/response serialises MPU and MCU. The real loop does not have to: the MCU can
 * push sensor frames while Python pushes targets back, each direction one-way. Count what actually
 * arrives so loss is visible -- a dropped target frame in the real robot means a stale servo
 * command. */
static uint32_t pushCount = 0;

static void plen_target_push(int32_t seq, std::vector<int16_t> targets) {
  (void)seq; (void)targets;
  pushCount++;
}

static std::vector<int32_t> plen_get_stats() {
  std::vector<int32_t> s;
  s.push_back((int32_t)callCount);
  s.push_back((int32_t)pushCount);
  return s;
}

void setup() {
  Bridge.begin(BRIDGE_BAUD);
  Bridge.provide("plen_pingpong", plen_pingpong);
  Bridge.provide("plen_ping_tiny", plen_ping_tiny);
  Bridge.provide("plen_target_push", plen_target_push);
  Bridge.provide("plen_get_stats", plen_get_stats);
}

void loop() {
  /* Some RouterBridge versions dispatch from an internal task and need nothing here; others
   * require an explicit pump. If this line does not compile, delete it -- and if it compiles but
   * calls never arrive, that is the opposite symptom and it is required. Keep loop() otherwise
   * empty: any delay() here lands directly in the latency you are trying to measure. */
  Bridge.update();
}
