// Sign-language glove: ESP32 + 5 flex sensors + Bosch BMI323 6-axis IMU (7semi breakout)
// Output line format (one per sample, ~50 Hz):
//   DATA:f0,f1,f2,f3,f4,ax,ay,az,gx,gy,gz
//   f0..f4  = flex readings minus calibration baseline (12-bit ADC counts)
//   ax..az  = acceleration in g (gravity kept: it encodes hand orientation)
//   gx..gz  = angular rate in deg/s, with gyro bias removed

#include <Wire.h>

// ---------- Pins ----------
// ADC1 pins only (ADC2 cannot be used while WiFi is active).
// NOTE: confirm these match your wiring.
const int NUM_FLEX = 5;
const int SENSOR_PINS[NUM_FLEX] = {32, 33, 34, 35, 36};

const int I2C_SDA = 21;
const int I2C_SCL = 22;

// ---------- Settings ----------
const long BAUD_RATE = 115200;              // 9600 is too slow for 11 values @ 50 Hz
const unsigned long SAMPLE_PERIOD_MS = 20;  // 50 Hz
const int CALIB_SAMPLES = 50;

// ---------- BMI323 ----------
// I2C address: 0x68 if SDO is tied to GND, 0x69 if tied to VDDIO.
// The code tries both automatically.
uint8_t imuAddr = 0x68;

const uint8_t BMI_CHIP_ID   = 0x00;  // low byte should read 0x43
const uint8_t BMI_ERR_REG   = 0x01;
const uint8_t BMI_ACC_DATA_X = 0x03; // 0x03..0x05 accel X/Y/Z, 0x06..0x08 gyro X/Y/Z
const uint8_t BMI_ACC_CONF  = 0x20;
const uint8_t BMI_GYR_CONF  = 0x21;
const uint8_t BMI_CMD       = 0x7E;
const uint16_t BMI_SOFT_RESET = 0xDEAF;
const uint8_t BMI_CHIP_ID_VALUE = 0x43;

// ACC_CONF bits: [14:12] mode, [10:8] avg, [7] bw, [6:4] range, [3:0] ODR
//   mode 0b100 = normal, range 0b001 = +/-4 g, ODR 0x8 = 100 Hz, bw = ODR/2, no averaging
const uint16_t ACC_CONF_VALUE = (0x4 << 12) | (0x1 << 4) | 0x8;  // 0x4018
// GYR_CONF bits: same layout; range 0b010 = +/-500 deg/s
const uint16_t GYR_CONF_VALUE = (0x4 << 12) | (0x2 << 4) | 0x8;  // 0x4028

const float ACCEL_LSB_PER_G  = 8192.0;  // +/-4 g
const float GYRO_LSB_PER_DPS = 65.6;    // +/-500 deg/s

float flexBaseline[NUM_FLEX] = {0};
float gyroBias[3] = {0};
bool imuOk = false;

unsigned long nextSampleMs = 0;

// ---------- BMI323 I2C helpers ----------
// Registers are 16 bits wide, sent/received LSB first.
// Every I2C read returns 2 dummy bytes before the real data.

bool bmiWrite16(uint8_t reg, uint16_t val) {
  Wire.beginTransmission(imuAddr);
  Wire.write(reg);
  Wire.write((uint8_t)(val & 0xFF));  // LSB
  Wire.write((uint8_t)(val >> 8));    // MSB
  return Wire.endTransmission() == 0;
}

// Reads `count` consecutive 16-bit registers starting at `reg` into out[]
bool bmiReadRegs(uint8_t reg, uint16_t *out, uint8_t count) {
  uint8_t len = 2 + 2 * count;  // 2 dummy bytes + data
  Wire.beginTransmission(imuAddr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(imuAddr, len) != len) return false;

  Wire.read();  // dummy
  Wire.read();  // dummy
  for (uint8_t i = 0; i < count; i++) {
    uint8_t lsb = Wire.read();
    uint8_t msb = Wire.read();
    out[i] = ((uint16_t)msb << 8) | lsb;
  }
  return true;
}

bool probeChipId(uint8_t addr) {
  imuAddr = addr;
  uint16_t id = 0;
  if (!bmiReadRegs(BMI_CHIP_ID, &id, 1)) return false;
  return (id & 0xFF) == BMI_CHIP_ID_VALUE;
}

bool initIMU() {
  if (!probeChipId(0x68) && !probeChipId(0x69)) return false;

  Serial.print("STATUS:BMI323_FOUND_AT_0x");
  Serial.println(imuAddr, HEX);

  bmiWrite16(BMI_CMD, BMI_SOFT_RESET);
  delay(5);  // datasheet: ~1.5 ms after soft reset

  if (!probeChipId(imuAddr)) return false;

  bmiWrite16(BMI_ACC_CONF, ACC_CONF_VALUE);
  bmiWrite16(BMI_GYR_CONF, GYR_CONF_VALUE);
  delay(50);  // let sensors start up

  uint16_t err = 0;
  if (bmiReadRegs(BMI_ERR_REG, &err, 1) && err != 0) {
    Serial.print("STATUS:BMI323_ERR=0x");
    Serial.println(err, HEX);  // non-zero usually means a bad config value
  }
  return true;
}

// Reads accel (g) and gyro (deg/s, bias NOT removed) into out[6]
bool readIMU(float out[6]) {
  uint16_t raw[6];
  if (!bmiReadRegs(BMI_ACC_DATA_X, raw, 6)) return false;

  out[0] = (int16_t)raw[0] / ACCEL_LSB_PER_G;
  out[1] = (int16_t)raw[1] / ACCEL_LSB_PER_G;
  out[2] = (int16_t)raw[2] / ACCEL_LSB_PER_G;
  out[3] = (int16_t)raw[3] / GYRO_LSB_PER_DPS;
  out[4] = (int16_t)raw[4] / GYRO_LSB_PER_DPS;
  out[5] = (int16_t)raw[5] / GYRO_LSB_PER_DPS;
  return true;
}

// ---------- Setup ----------
void setup() {
  Serial.begin(BAUD_RATE);
  delay(500);  // give the USB-serial bridge time to settle

  // ESP32 ADC: 12-bit (0-4095), 11 dB attenuation for ~0-3.3 V input range
  analogReadResolution(12);
  for (int s = 0; s < NUM_FLEX; s++) {
    analogSetPinAttenuation(SENSOR_PINS[s], ADC_11db);
  }

  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(400000);  // 400 kHz fast mode
  imuOk = initIMU();
  if (!imuOk) {
    Serial.println("STATUS:IMU_NOT_FOUND");
  }

  Serial.println("STATUS:CALIBRATING");  // keep hand flat and still

  float imu[6];
  int imuSamples = 0;
  for (int i = 0; i < CALIB_SAMPLES; i++) {
    for (int s = 0; s < NUM_FLEX; s++) {
      flexBaseline[s] += analogRead(SENSOR_PINS[s]);
    }
    if (imuOk && readIMU(imu)) {
      gyroBias[0] += imu[3];
      gyroBias[1] += imu[4];
      gyroBias[2] += imu[5];
      imuSamples++;
    }
    delay(20);
  }

  for (int s = 0; s < NUM_FLEX; s++) {
    flexBaseline[s] /= (float)CALIB_SAMPLES;
  }
  if (imuSamples > 0) {
    for (int a = 0; a < 3; a++) gyroBias[a] /= (float)imuSamples;
  }

  Serial.println("STATUS:READY");
  nextSampleMs = millis();
}

// ---------- Loop ----------
void loop() {
  // Fixed-rate sampling: keeps a steady 50 Hz regardless of print time
  unsigned long now = millis();
  if ((long)(now - nextSampleMs) < 0) return;
  nextSampleMs += SAMPLE_PERIOD_MS;

  float flex[NUM_FLEX];
  for (int s = 0; s < NUM_FLEX; s++) {
    flex[s] = analogRead(SENSOR_PINS[s]) - flexBaseline[s];
  }

  float imu[6] = {0, 0, 0, 0, 0, 0};
  if (imuOk && readIMU(imu)) {
    imu[3] -= gyroBias[0];
    imu[4] -= gyroBias[1];
    imu[5] -= gyroBias[2];
  }

  Serial.print("DATA:");
  for (int s = 0; s < NUM_FLEX; s++) {
    Serial.print(flex[s], 1);
    Serial.print(",");
  }
  for (int a = 0; a < 6; a++) {
    Serial.print(imu[a], 3);
    if (a < 5) Serial.print(",");
  }
  Serial.println();
}
