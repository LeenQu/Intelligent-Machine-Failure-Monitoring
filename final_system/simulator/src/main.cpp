#include <Arduino.h>
#include <LiquidCrystal.h>

// =====================================================
// FYP Machine Simulator
// Intelligent Machine Failure Monitoring System
//
// One simulated machine with five AI4I parameters:
// 1. Air Temperature (K)
// 2. Process Temperature (K)
// 3. Rotational Speed (RPM)
// 4. Torque (Nm)
// 5. Tool Wear (min)
//
// RGB Status:
// Blue  = Simulator running / waiting for AI
// Green = Normal (later from AI)
// Red   = Failure (later from AI)
// =====================================================


// =====================================================
// LCD
// =====================================================
LiquidCrystal lcd(14, 27, 26, 25, 33, 32);


// =====================================================
// Potentiometer Pins
// =====================================================
const int airTempPin = 34;
const int processTempPin = 35;
const int rpmPin = 36;
const int torquePin = 39;
const int toolWearPin = 4;


// =====================================================
// RGB LED Pins
// Existing wiring from the Wokwi diagram
// Common Anode: LOW = ON, HIGH = OFF
// =====================================================
const int redLedPin = 22;
const int greenLedPin = 23;
const int blueLedPin = 19;


// =====================================================
// RGB Status Functions
// =====================================================

void turnOffRGB() {
  digitalWrite(redLedPin, HIGH);
  digitalWrite(greenLedPin, HIGH);
  digitalWrite(blueLedPin, HIGH);
}

void showWaitingStatus() {
  // Blue = waiting for AI prediction
  digitalWrite(redLedPin, HIGH);
  digitalWrite(greenLedPin, HIGH);
  digitalWrite(blueLedPin, LOW);
}

void showNormalStatus() {
  // Green = Normal
  digitalWrite(redLedPin, HIGH);
  digitalWrite(greenLedPin, LOW);
  digitalWrite(blueLedPin, HIGH);
}

void showFailureStatus() {
  // Red = Failure
  digitalWrite(redLedPin, LOW);
  digitalWrite(greenLedPin, HIGH);
  digitalWrite(blueLedPin, HIGH);
}


// =====================================================
// Convert analog reading to sensor range
// =====================================================
float mapFloat(int value, float minValue, float maxValue) {
  return minValue +
         ((float)value / 4095.0) *
         (maxValue - minValue);
}


// =====================================================
// SETUP
// =====================================================
void setup() {

  Serial.begin(115200);

  // -----------------------------
  // RGB setup
  // -----------------------------
  pinMode(redLedPin, OUTPUT);
  pinMode(greenLedPin, OUTPUT);
  pinMode(blueLedPin, OUTPUT);

  turnOffRGB();

  // Current status:
  // simulator is working but AI is not connected yet
  showWaitingStatus();


  // -----------------------------
  // LCD setup
  // -----------------------------
  lcd.begin(16, 2);

  lcd.clear();
  lcd.print("FYP Simulator");

  lcd.setCursor(0, 1);
  lcd.print("Machine-01");

  delay(2000);

  lcd.clear();
}


// =====================================================
// MAIN LOOP
// =====================================================
void loop() {

  // ===================================================
  // Read five parameters from the SAME machine
  // ===================================================

  int rawAirTemp =
      analogRead(airTempPin);

  int rawProcessTemp =
      analogRead(processTempPin);

  int rawRPM =
      analogRead(rpmPin);

  int rawTorque =
      analogRead(torquePin);

  int rawToolWear =
      analogRead(toolWearPin);


  // ===================================================
  // Convert to AI4I-compatible ranges
  // ===================================================

  float airTemperature =
      mapFloat(
          rawAirTemp,
          295.0,
          305.0
      );

  float processTemperature =
      mapFloat(
          rawProcessTemp,
          305.0,
          315.0
      );

  int rotationalSpeed =
      map(
          rawRPM,
          0,
          4095,
          1100,
          2900
      );

  float torque =
      mapFloat(
          rawTorque,
          3.0,
          77.0
      );

  int toolWear =
      map(
          rawToolWear,
          0,
          4095,
          0,
          253
      );


  // ===================================================
  // Serial Monitor
  // One complete reading for Machine-01
  // ===================================================

  Serial.println();
  Serial.println("================================");

  Serial.println("Machine ID: Machine-01");

  Serial.print("Air Temperature: ");
  Serial.print(airTemperature, 1);
  Serial.println(" K");

  Serial.print("Process Temperature: ");
  Serial.print(processTemperature, 1);
  Serial.println(" K");

  Serial.print("Rotational Speed: ");
  Serial.print(rotationalSpeed);
  Serial.println(" RPM");

  Serial.print("Torque: ");
  Serial.print(torque, 1);
  Serial.println(" Nm");

  Serial.print("Tool Wear: ");
  Serial.print(toolWear);
  Serial.println(" min");

  Serial.println("Status: WAITING FOR AI");

  Serial.println("================================");


  // ===================================================
  // LCD Screen 1
  // Air + Process Temperature
  // ===================================================

  lcd.clear();

  lcd.setCursor(0, 0);
  lcd.print("Air:");
  lcd.print(airTemperature, 1);
  lcd.print("K");

  lcd.setCursor(0, 1);
  lcd.print("Proc:");
  lcd.print(processTemperature, 1);
  lcd.print("K");

  delay(2500);


  // ===================================================
  // LCD Screen 2
  // RPM + Torque
  // ===================================================

  lcd.clear();

  lcd.setCursor(0, 0);
  lcd.print("RPM:");
  lcd.print(rotationalSpeed);

  lcd.setCursor(0, 1);
  lcd.print("Torque:");
  lcd.print(torque, 1);

  delay(2500);


  // ===================================================
  // LCD Screen 3
  // Tool Wear
  // ===================================================

  lcd.clear();

  lcd.setCursor(0, 0);
  lcd.print("Tool Wear:");

  lcd.setCursor(0, 1);
  lcd.print(toolWear);
  lcd.print(" min");

  delay(2500);


  // ===================================================
  // LCD Screen 4
  // Current System Status
  // ===================================================

  lcd.clear();

  lcd.setCursor(0, 0);
  lcd.print("Machine-01");

  lcd.setCursor(0, 1);
  lcd.print("Waiting for AI");

  delay(2000);
}