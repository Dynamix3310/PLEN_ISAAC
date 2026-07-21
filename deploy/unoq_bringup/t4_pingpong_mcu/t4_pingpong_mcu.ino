/*
 * T4 -- MCU side of the bridge latency test (Arduino UNO Q, STM32U585 core).
 *
 * Receives the 30-byte downlink frame from the Linux side and replies with the 90-byte uplink
 * frame defined in deploy/HARDWARE_ESP32.md section 5. Sensor fields are filled with plausible
 * constants -- this measures the transport, not the sensors.
 *
 * It is deliberately the real packet layout, not a 1-byte ping: the CRC pass over 88 bytes and the
 * 90-byte write are part of what the final firmware will pay every 10 ms.
 *
 * Also demonstrates the watchdog required by section 5: no valid downlink for WATCHDOG_MS and the
 * status byte reports it. In the real firmware that same branch pulls PCA9685 OE high.
 *
 * If Arduino App Lab connects the two brains through its own bridge object rather than a serial
 * device, keep the frame layout and the CRC and replace only the read/write calls.
 */

#include <Arduino.h>

static const uint8_t  DOWN_HDR0 = 0x5A, DOWN_HDR1 = 0xA5;
static const uint8_t  UP_HDR0   = 0xA5, UP_HDR1   = 0x5A;
static const uint16_t DOWN_LEN  = 30;
static const uint16_t UP_LEN    = 90;
static const uint32_t WATCHDOG_MS = 50;
static const uint32_t BAUD = 1000000;

static uint8_t  downBuf[DOWN_LEN];
static uint16_t downFill = 0;
static uint32_t lastValidMs = 0;
static bool     watchdogTripped = false;

static uint16_t crc16_ccitt(const uint8_t *data, uint16_t len) {
  uint16_t crc = 0xFFFF;
  for (uint16_t i = 0; i < len; i++) {
    crc ^= (uint16_t)data[i] << 8;
    for (uint8_t b = 0; b < 8; b++) {
      crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
  }
  return crc;
}

static void putI16(uint8_t *p, uint16_t &i, int16_t v) {
  p[i++] = (uint8_t)(v & 0xFF);
  p[i++] = (uint8_t)((v >> 8) & 0xFF);
}

/* Uplink: hdr(2) seq(1) 12x pos(24) 12x vel(24) 3x IMU 6x int16(36) status(1) crc(2) = 90 */
static void sendUplink(uint8_t seq, uint8_t status) {
  uint8_t f[UP_LEN];
  uint16_t i = 0;
  f[i++] = UP_HDR0;
  f[i++] = UP_HDR1;
  const uint16_t bodyStart = i;
  f[i++] = seq;
  for (uint8_t j = 0; j < 12; j++) putI16(f, i, 0);           /* joint pos, rad * 10000 */
  for (uint8_t j = 0; j < 12; j++) putI16(f, i, 0);           /* joint vel, rad/s * 1000 */
  for (uint8_t imu = 0; imu < 3; imu++) {                     /* torso, left foot, right foot */
    putI16(f, i, 0); putI16(f, i, 0); putI16(f, i, 9810);     /* ax ay az, m/s^2 * 1000 */
    putI16(f, i, 0); putI16(f, i, 0); putI16(f, i, 0);        /* gx gy gz, rad/s * 1000 */
  }
  f[i++] = status;
  const uint16_t crc = crc16_ccitt(&f[bodyStart], (uint16_t)(i - bodyStart));
  f[i++] = (uint8_t)(crc & 0xFF);
  f[i++] = (uint8_t)((crc >> 8) & 0xFF);

  Serial.write(f, UP_LEN);   /* i == UP_LEN here; keep the two in sync if fields change */
}

void setup() {
  Serial.begin(BAUD);
  while (!Serial) { /* native USB CDC: wait for the host to open the port */ }
  lastValidMs = millis();
}

void loop() {
  while (Serial.available() > 0) {
    const uint8_t b = (uint8_t)Serial.read();

    /* resynchronise on the 2-byte header instead of trusting stream alignment */
    if (downFill == 0) { if (b == DOWN_HDR0) downBuf[downFill++] = b; continue; }
    if (downFill == 1) {
      if (b == DOWN_HDR1) { downBuf[downFill++] = b; }
      else { downFill = (b == DOWN_HDR0) ? 1 : 0; downBuf[0] = DOWN_HDR0; }
      continue;
    }

    downBuf[downFill++] = b;
    if (downFill < DOWN_LEN) continue;
    downFill = 0;

    const uint16_t crcRx = (uint16_t)downBuf[DOWN_LEN - 2] | ((uint16_t)downBuf[DOWN_LEN - 1] << 8);
    if (crc16_ccitt(&downBuf[2], DOWN_LEN - 4) != crcRx) continue;  /* host counts it as corrupt */

    lastValidMs = millis();
    const uint8_t seq = downBuf[2];
    sendUplink(seq, watchdogTripped ? 0x08 : 0x00);  /* bit3 = link dropped out at least once */
  }

  /* section 5 watchdog: in the real firmware this branch also pulls PCA9685 OE high (servos limp).
   * Here it only latches a flag, reported to the host on the next reply. */
  if (millis() - lastValidMs > WATCHDOG_MS) {
    watchdogTripped = true;
  }
}
