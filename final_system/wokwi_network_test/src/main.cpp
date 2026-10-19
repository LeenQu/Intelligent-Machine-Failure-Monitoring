
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>

const char* ssid = "Wokwi-GUEST";
const char* password = "";

const char* apiUrl =
  "https://intelligent-machine-failure-monitoring.onrender.com/predict";

void setup() {
  Serial.begin(115200);

  WiFi.begin(ssid, password, 6);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    attempts++;
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WIFI_FAILED");
    return;
  }

  WiFiClientSecure client;
  client.setInsecure();  // تشخيص مؤقت فقط

  HTTPClient http;
  http.setTimeout(20000);

  if (!http.begin(client, apiUrl)) {
    Serial.println("HTTP_BEGIN_FAILED");
    return;
  }

  http.addHeader("Content-Type", "application/json");

  // استبدلي هذا بمثال JSON ناجح من Swagger
  String payload = R"json(
  {
    "REPLACE_WITH_REAL_FIELDS": 0
  }
  )json";

  int code = http.POST(payload);

  Serial.printf("HTTP_STATUS=%d\n", code);
  if (code > 0) {
    Serial.println(http.getString());
  } else {
    Serial.println(http.errorToString(code));
  }

  http.end();
}

void loop() {
  delay(1000);
}
