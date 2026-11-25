#include <Arduino.h>
#include <LiquidCrystal.h>

// =====================================================
// MACHINE INFORMATION
// =====================================================

const char* machineId = "Machine-01";
const char* productType = "L";

// =====================================================
// LCD
// RS, E, D4, D5, D6, D7
// =====================================================

LiquidCrystal lcd(14, 27, 26, 25, 18, 17);

// =====================================================
// POTENTIOMETERS
// =====================================================

const int airTempPin = 32;
const int processTempPin = 33;
const int rpmPin = 34;
const int torquePin = 35;
const int toolWearPin = 13;

// =====================================================
// RGB LED - COMMON ANODE
// LOW = ON
// HIGH = OFF
// =====================================================

const int redLedPin = 22;
const int greenLedPin = 23;
const int blueLedPin = 19;

// =====================================================
// STABLE ANALOG READING
// =====================================================

int readStableAnalog(int pin) {
  long total = 0;

  for (int i = 0; i < 30; i++) {
    total += analogRead(pin);
    delay(2);
  }

  return total / 30;
}

// =====================================================
// CONVERT ADC VALUE TO FLOAT RANGE
// =====================================================

float mapFloat(
  int value,
  int fromLow,
  int fromHigh,
  float toLow,
  float toHigh
) {
  return (float)(value - fromLow) *
         (toHigh - toLow) /
         (float)(fromHigh - fromLow) +
         toLow;
}

// =====================================================
// RGB FUNCTIONS
// =====================================================

void showLowRisk() {
  // Green
  digitalWrite(redLedPin, HIGH);
  digitalWrite(greenLedPin, LOW);
  digitalWrite(blueLedPin, HIGH);
}

void showMediumRisk() {
  // Red + Green = Orange/Yellow
  digitalWrite(redLedPin, LOW);
  digitalWrite(greenLedPin, LOW);
  digitalWrite(blueLedPin, HIGH);
}

void showHighRisk() {
  // Red
  digitalWrite(redLedPin, LOW);
  digitalWrite(greenLedPin, HIGH);
  digitalWrite(blueLedPin, HIGH);
}

// =====================================================
// SETUP
// =====================================================

void setup() {

  Serial.begin(115200);

  lcd.begin(16, 2);

  pinMode(redLedPin, OUTPUT);
  pinMode(greenLedPin, OUTPUT);
  pinMode(blueLedPin, OUTPUT);

  // Turn RGB off initially
  digitalWrite(redLedPin, HIGH);
  digitalWrite(greenLedPin, HIGH);
  digitalWrite(blueLedPin, HIGH);

  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("Machine Monitor");

  lcd.setCursor(0, 1);
  lcd.print("Starting...");

  delay(2000);
}

// =====================================================
// LOOP
// =====================================================

void loop() {

  // ---------------------------------------------------
  // 1. READ ALL FIVE INPUTS
  // ---------------------------------------------------

  int rawAir = readStableAnalog(airTempPin);
  int rawProcess = readStableAnalog(processTempPin);
  int rawRPM = readStableAnalog(rpmPin);
  int rawTorque = readStableAnalog(torquePin);
  int rawWear = readStableAnalog(toolWearPin);

  // ---------------------------------------------------
  // 2. CONVERT RAW ADC VALUES TO AI4I RANGES
  // ---------------------------------------------------

  float airTemperature =
      mapFloat(rawAir, 0, 4095, 295.0, 305.0);

  float processTemperature =
      mapFloat(rawProcess, 0, 4095, 305.0, 315.0);

  int rotationalSpeed =
      (int)mapFloat(rawRPM, 0, 4095, 1100.0, 2900.0);

  float torque =
      mapFloat(rawTorque, 0, 4095, 3.0, 77.0);

  int toolWear =
      (int)mapFloat(rawWear, 0, 4095, 0.0, 253.0);

  // ---------------------------------------------------
  // 3. CALCULATE RISK LEVEL
  // ---------------------------------------------------

  // ===================================================
  // OLD VERSION - KEPT FOR REFERENCE
  // ===================================================

  /*
  String riskLevel;

  if (
      torque > 60.0 ||
      toolWear > 200 ||
      rotationalSpeed < 1300
  ) {

    riskLevel = "HIGH";
    showHighRisk();

  }
  else if (torque >= 45.0) {

    riskLevel = "MEDIUM";
    showMediumRisk();

  }
  else {

    riskLevel = "LOW";
    showLowRisk();
  }
  */

  // ===================================================
  // NEW VERSION - UPDATED RISK RULES
  // ===================================================

  float temperatureDifference =
      processTemperature - airTemperature;

  String riskLevel;

  // HIGH RISK
  if (
      torque > 60.0 ||
      toolWear > 240 ||
      (
          rotationalSpeed < 1380 &&
          temperatureDifference < 8.6
      )
  ) {

    riskLevel = "HIGH";
    showHighRisk();

  }

  // MEDIUM RISK
  else if (
      torque >= 40.0 ||
      (toolWear > 200 && toolWear <= 240)
  ) {

    riskLevel = "MEDIUM";
    showMediumRisk();

  }

  // LOW RISK
  else {

    riskLevel = "LOW";
    showLowRisk();
  }

  // ---------------------------------------------------
  // 4. SERIAL OUTPUT
  // ---------------------------------------------------

  Serial.println("================================");

  Serial.print("Machine ID: ");
  Serial.println(machineId);

  Serial.print("Type: ");
  Serial.println(productType);

  Serial.print("Air Temperature: ");
  Serial.print(airTemperature, 1);
  Serial.println(" K");

  Serial.print("Process Temperature: ");
  Serial.print(processTemperature, 1);
  Serial.println(" K");

  // Temperature Difference
  Serial.print("Temperature Difference: ");
  Serial.print(temperatureDifference, 1);
  Serial.println(" K");

  Serial.print("Rotational Speed: ");
  Serial.print(rotationalSpeed);
  Serial.println(" rpm");

  Serial.print("Torque: ");
  Serial.print(torque, 1);
  Serial.println(" Nm");

  Serial.print("Tool Wear: ");
  Serial.print(toolWear);
  Serial.println(" min");

  Serial.print("Risk Level: ");
  Serial.println(riskLevel);

  // ---------------------------------------------------
  // 5. LCD SCREEN 1
  // MACHINE + TYPE
  // ---------------------------------------------------

  lcd.clear();

  lcd.setCursor(0, 0);
  lcd.print("Machine-01");

  lcd.setCursor(0, 1);
  lcd.print("Type: L");

  delay(2000);

  // ---------------------------------------------------
  // 6. LCD SCREEN 2
  // TEMPERATURES
  // ---------------------------------------------------

  lcd.clear();

  lcd.setCursor(0, 0);
  lcd.print("Air:");
  lcd.print(airTemperature, 1);
  lcd.print("K");

  lcd.setCursor(0, 1);
  lcd.print("Proc:");
  lcd.print(processTemperature, 1);
  lcd.print("K");

  delay(2000);

  // ---------------------------------------------------
  // 7. LCD SCREEN 3
  // RPM + TORQUE
  // ---------------------------------------------------

  lcd.clear();

  lcd.setCursor(0, 0);
  lcd.print("RPM:");
  lcd.print(rotationalSpeed);

  lcd.setCursor(0, 1);
  lcd.print("TQ:");
  lcd.print(torque, 1);
  lcd.print("Nm");

  delay(2000);

  // ---------------------------------------------------
  // 8. LCD SCREEN 4
  // TOOL WEAR
  // ---------------------------------------------------

  lcd.clear();

  lcd.setCursor(0, 0);
  lcd.print("Tool Wear:");

  lcd.setCursor(0, 1);
  lcd.print(toolWear);
  lcd.print(" min");

  delay(2000);

  // ---------------------------------------------------
  // 9. LCD SCREEN 5
  // RISK LEVEL
  // ---------------------------------------------------

  lcd.clear();

  lcd.setCursor(0, 0);
  lcd.print("Risk Level:");

  lcd.setCursor(0, 1);
  lcd.print(riskLevel);

  delay(2000);
}
