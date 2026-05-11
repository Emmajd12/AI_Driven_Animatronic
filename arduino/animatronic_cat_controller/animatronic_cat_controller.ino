#include <Servo.h>

// Serial protocol, one command per line at 115200 baud:
//   EYE_H:90
//   LID_L:120
//   LID_R:60
//   MOUTH:40
//
// The Arduino only clamps and drives servos. Chatbot logic, TTS, audio
// analysis, and animation timing stay on the Python laptop.

Servo eyeHorizontalServo;
Servo leftEyelidServo;
Servo rightEyelidServo;
Servo mouthServo;

const int EYE_H_PIN = 3;
const int LID_L_PIN = 5;
const int LID_R_PIN = 6;
const int MOUTH_PIN = 9;

const int EYE_H_MIN = 48;
const int EYE_H_MAX = 132;
const int LID_L_MIN = 21;
const int LID_L_MAX = 129;
const int LID_R_MIN = 24;
const int LID_R_MAX = 144;
const int MOUTH_MIN = 96;
const int MOUTH_MAX = 105;

const int EYE_H_NEUTRAL = 90;
const int LID_L_NEUTRAL = 90;
const int LID_R_NEUTRAL = 63;
const int MOUTH_NEUTRAL = 105;

String inputLine = "";

int clampAngle(int value, int minAngle, int maxAngle) {
  if (value < minAngle) {
    return minAngle;
  }
  if (value > maxAngle) {
    return maxAngle;
  }
  return value;
}

void setServoTarget(const String &name, int value) {
  if (name == "EYE_H") {
    eyeHorizontalServo.write(clampAngle(value, EYE_H_MIN, EYE_H_MAX));
  } else if (name == "LID_L") {
    leftEyelidServo.write(clampAngle(value, LID_L_MIN, LID_L_MAX));
  } else if (name == "LID_R") {
    rightEyelidServo.write(clampAngle(value, LID_R_MIN, LID_R_MAX));
  } else if (name == "MOUTH") {
    mouthServo.write(clampAngle(value, MOUTH_MIN, MOUTH_MAX));
  }
}

void parseLine(String line) {
  line.trim();
  int separator = line.indexOf(':');
  if (separator <= 0 || separator >= line.length() - 1) {
    return;
  }

  String name = line.substring(0, separator);
  String valueText = line.substring(separator + 1);
  int value = valueText.toInt();

  setServoTarget(name, value);
}

void setup() {
  Serial.begin(115200);

  eyeHorizontalServo.attach(EYE_H_PIN);
  leftEyelidServo.attach(LID_L_PIN);
  rightEyelidServo.attach(LID_R_PIN);
  mouthServo.attach(MOUTH_PIN);

  eyeHorizontalServo.write(EYE_H_NEUTRAL);
  leftEyelidServo.write(LID_L_NEUTRAL);
  rightEyelidServo.write(LID_R_NEUTRAL);
  mouthServo.write(MOUTH_NEUTRAL);
}

void loop() {
  while (Serial.available() > 0) {
    char incoming = (char)Serial.read();

    if (incoming == '\n') {
      parseLine(inputLine);
      inputLine = "";
    } else if (incoming != '\r') {
      inputLine += incoming;
      if (inputLine.length() > 32) {
        inputLine = "";
      }
    }
  }
}
