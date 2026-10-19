#include <WiFi.h>
#include <PubSubClient.h>
#include <LiquidCrystal.h>

// إعدادات الشاشة التقليدية
LiquidCrystal lcd(14, 27, 26, 25, 33, 32);

const char* ssid = "Wokwi-GUEST";
const char* password = "";
const char* thingsboardServer = "thingsboard.cloud";
const char* token = "h3hjj6qu7ocsbkuxsmdc"; 

WiFiClient espClient;
PubSubClient client(espClient);

const int redPin = 22;
const int greenPin = 23;
const int bluePin = 19;

// جدول البيانات (Dataset) المرتب من الصف 1 إلى 10 للحساسات الخمسة
int dataset[10][5] = {
  {25, 30, 22, 28, 24}, // Row 1
  {45, 50, 48, 42, 46}, // Row 2
  {75, 70, 72, 68, 71}, // Row 3
  {85, 82, 80, 88, 83}, // Row 4
  {30, 35, 32, 31, 33}, // Row 5
  {60, 55, 58, 62, 59}, // Row 6
  {90, 92, 88, 95, 91}, // Row 7
  {40, 42, 39, 41, 40}, // Row 8
  {78, 81, 79, 76, 80}, // Row 9
  {50, 48, 52, 49, 51}  // Row 10
};

int dataIndex = 0; 

void setup() {
  Serial.begin(115200);

  lcd.begin(16, 2);
  lcd.clear();
  lcd.print("Dataset Ready");
  delay(1000);
  lcd.clear();

  pinMode(redPin, OUTPUT);
  pinMode(greenPin, OUTPUT);
  pinMode(bluePin, OUTPUT);
  
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  client.setServer(thingsboardServer, 1883);
}

void reconnect() {
  while (!client.connected()) {
    if (client.connect("ESP32_Wokwi_Client", token, "")) {
      // Connected
    } else {
      delay(5000);
    }
  }
}

void loop() {
  if (!client.connected()) {
    reconnect();
  }
  client.loop();

  float sensorValues[5];
  float totalVal = 0;

  // قراءة الصف الحالي بالترتيب من الـ Dataset
  for (int i = 0; i < 5; i++) {
    sensorValues[i] = dataset[dataIndex][i];
    totalVal += sensorValues[i];
  }

  // حساب المتوسط الحسابي للصف الحالي
  float avgVal = totalVal / 5;

  // التحكم بإضاءة لمبة الـ RGB حسب المتوسط
  if (avgVal > 80) {
    digitalWrite(redPin, LOW);   // أحمر (خطر)
    digitalWrite(greenPin, HIGH);
    digitalWrite(bluePin, HIGH);
  } 
  else if (avgVal > 50 && avgVal <= 80) {
    digitalWrite(redPin, LOW);   // أصفر (تحذير)
    digitalWrite(greenPin, LOW);  
    digitalWrite(bluePin, HIGH);
  } 
  else {
    digitalWrite(redPin, HIGH);  // أخضر (آمن)
    digitalWrite(greenPin, LOW);  
    digitalWrite(bluePin, HIGH);
  }

  // تنظيم العرض على الشاشة لضمان ظهور المتوسط بوضوح
  lcd.clear();
  
  // السطر الأول: رقم الصف + الحساسات 1 و 2
  lcd.setCursor(0, 0);
  lcd.print("R");
  lcd.print(dataIndex + 1);
  lcd.print(" S1:");
  lcd.print((int)sensorValues[0]);
  lcd.print(" S2:");
  lcd.print((int)sensorValues[1]);

  // السطر الثاني: الحساسات 3 و 4 + المتوسط (A)
  lcd.setCursor(0, 1);
  lcd.print("S3:");
  lcd.print((int)sensorValues[2]);
  lcd.print(" S4:");
  lcd.print((int)sensorValues[3]);
  lcd.print(" A:");
  lcd.print((int)avgVal);

  // إرسال البيانات المرتبة مع المتوسط إلى ThingsBoard
  String payload = "{";
  payload += "\"row_number\":" + String(dataIndex + 1) + ",";
  payload += "\"sensor1\":" + String(sensorValues[0]) + ",";
  payload += "\"sensor2\":" + String(sensorValues[1]) + ",";
  payload += "\"sensor3\":" + String(sensorValues[2]) + ",";
  payload += "\"sensor4\":" + String(sensorValues[3]) + ",";
  payload += "\"sensor5\":" + String(sensorValues[4]) + ",";
  payload += "\"average\":" + String(avgVal);
  payload += "}";

  client.publish("v1/devices/me/telemetry", payload.c_str());
  Serial.println("Sent Row " + String(dataIndex + 1) + " : " + payload);

  // الانتقال للـ Row التالي بترتيب تصاعدي (من 1 إلى 10)
  dataIndex = (dataIndex + 1) % 10;

  delay(10000); // ⏱️ تم زيادة مدة الانتظار إلى 6 ثوانٍ لكل صف (يمكنك زيادتها أكثر إذا أردتِ مثل 8000 أو 10000)
}