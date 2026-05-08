#define _CRT_SECURE_NO_WARNINGS 
#include <iostream>
#include <vector> 
#include <string>
#include <cmath>
#include <fstream>
#include <ctime>
#include <windows.h>
#include <mmsystem.h>
#include <opencv2/opencv.hpp>

#include <dlib/opencv.h>
#include <dlib/image_processing.h>
#include <dlib/image_processing/frontal_face_detector.h>

#pragma comment(lib, "winmm.lib")
using namespace std;

volatile bool beep_active = false;
const double EAR_THRESHOLD = 0.20;
const double MAR_THRESHOLD = 0.80;
const double MAR_RESET_THRESHOLD = 0.60;
const int NOSE_DROP_THRESHOLD = 25;
const int EYE_CLOSED_LIMIT = 25;



double calculate_EAR(const dlib::full_object_detection& shape, int start_idx) {
    auto p = [&](int i) { return cv::Point2d(shape.part(i).x(), shape.part(i).y()); };
    double A = cv::norm(p(start_idx + 1) - p(start_idx + 5));
    double B = cv::norm(p(start_idx + 2) - p(start_idx + 4));
    double C = cv::norm(p(start_idx + 0) - p(start_idx + 3));
    return (A + B) / (2.0 * C);
}

double calculate_MAR(const dlib::full_object_detection& shape) {
    auto p = [&](int i) { return cv::Point2d(shape.part(i).x(), shape.part(i).y()); };
    double h1 = cv::norm(p(51) - p(59));
    double h2 = cv::norm(p(53) - p(57));
    double w = cv::norm(p(48) - p(54));
    return (h1 + h2) / (2.0 * w);
}

void write_log(string message) {
    time_t now = time(0);
    struct tm* ltm = localtime(&now);
    ofstream logFile("drowsguard_report.txt", ios::app);
    if (logFile.is_open()) {
        logFile << "[" << ltm->tm_hour << ":" << ltm->tm_min << ":" << ltm->tm_sec << "] " << message << endl;
        logFile.close();
    }
}



DWORD WINAPI CriticalAlarmThread(LPVOID) {
    while (beep_active) {
        Beep(1200, 200);
        Sleep(100);
        if (!beep_active) break;
    }
    return 0;
}

void start_alarm() {
    if (!beep_active) {
        beep_active = true;
        CreateThread(NULL, 0, CriticalAlarmThread, NULL, 0, NULL);
    }
}

void stop_alarm() {
    beep_active = false;
    PlaySoundA(NULL, NULL, 0);
}




int main() {
    dlib::frontal_face_detector detector = dlib::get_frontal_face_detector();
    dlib::shape_predictor predictor;

    try {
        dlib::deserialize("shape_predictor_68_face_landmarks.dat") >> predictor;
    }
    catch (...) {
        cerr << "Error: Model file not found!" << endl;
        return -1;
    }

    cv::VideoCapture cap(0);
    if (!cap.isOpened()) return -1;

    int calibrationCount = 0;
    double noseBaselineY = 0;
    int yawnCount = 0;
    bool canCountNextYawn = true;
    bool yawnWarningTriggered = false;
    int eyeClosedCounter = 0;
    string lastStatus = "AWAKE";

    clock_t yawnAlarmStartTime = 0;
    const int YAWN_ALARM_DURATION = 7000;

    write_log("SYSTEM_START: DrowsGuard Ready.");
    PlaySoundA("startup.wav", NULL, SND_FILENAME | SND_ASYNC);

    while (true) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) break;

        dlib::cv_image<dlib::bgr_pixel> dlibImg(frame);
        std::vector<dlib::rectangle> faces = detector(dlibImg);

        for (auto& face : faces) {
            dlib::full_object_detection shape = predictor(dlibImg, face);

            double avgEAR = (calculate_EAR(shape, 36) + calculate_EAR(shape, 42)) / 2.0;
            double mar = calculate_MAR(shape);
            int currentNoseY = shape.part(30).y();



            if (calibrationCount < 50) {
                noseBaselineY += currentNoseY;
                calibrationCount++;
                if (calibrationCount == 50) noseBaselineY /= 50.0;
                cv::putText(frame, "Calibrating Head Position...", cv::Point(150, 200), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 0), 2);
            }



            bool eyesClosed = (avgEAR < EAR_THRESHOLD);
            bool headDropped = (calibrationCount == 50 && (currentNoseY - noseBaselineY) > NOSE_DROP_THRESHOLD);

            if (eyesClosed) eyeClosedCounter++;
            else eyeClosedCounter = 0;

            string currentStatus = "AWAKE";
            cv::Scalar statusColor = cv::Scalar(0, 255, 0);



            if (mar > MAR_THRESHOLD) {
                if (canCountNextYawn) {
                    yawnCount++;
                    write_log("EVENT: Yawn " + to_string(yawnCount));
                    canCountNextYawn = false;
                }
            }
            else if (mar < MAR_RESET_THRESHOLD) {
                canCountNextYawn = true;
            }



            if (eyeClosedCounter >= EYE_CLOSED_LIMIT) {
                if (headDropped) {
                    currentStatus = "CRITICAL";
                    statusColor = cv::Scalar(0, 0, 255);
                }
                else {
                    currentStatus = "DROWSY";
                    statusColor = cv::Scalar(0, 165, 255);
                }
            }
            else if (yawnCount >= 3) {
                currentStatus = "YAWN_WARNING";
                statusColor = cv::Scalar(0, 255, 255);
                yawnWarningTriggered = true;



                if (yawnAlarmStartTime == 0) {
                    yawnAlarmStartTime = clock();
                    write_log("YAWN_ALARM_STARTED");
                }
            }



            if (currentStatus != lastStatus) {
                if (currentStatus == "AWAKE") {
                    stop_alarm();
                    PlaySoundA("alert_cancelled.wav", NULL, SND_FILENAME | SND_ASYNC);
                }
                else {
                    start_alarm();
                    string soundFile;
                    if (currentStatus == "CRITICAL") {
                        soundFile = "critical_alert.wav";
                    }
                    else if (currentStatus == "YAWN_WARNING") {
                        soundFile = "yawn_warning.wav";
                    }
                    else if (currentStatus == "DROWSY") {
                        soundFile = "drowsy_warning.wav";
                    }
                    else {
                        soundFile = "drowsy_warning.wav";
                    }
                    PlaySoundA(soundFile.c_str(), NULL, SND_FILENAME | SND_ASYNC);
                }
                write_log("STATUS_CHANGE: " + currentStatus);
            }



            if (yawnWarningTriggered && yawnAlarmStartTime > 0) {
                clock_t currentTime = clock();
                double elapsedMs = (double)(currentTime - yawnAlarmStartTime) * 1000 / CLOCKS_PER_SEC;



                if (elapsedMs >= YAWN_ALARM_DURATION && mar < MAR_RESET_THRESHOLD) {
                    yawnCount = 0;
                    yawnWarningTriggered = false;
                    yawnAlarmStartTime = 0;
                    write_log("RESET: Yawn counter reset after alarm finished");
                    stop_alarm();
                }
            }



            lastStatus = currentStatus;


            for (int i = 0; i < 68; i++) {
                cv::circle(frame, cv::Point(shape.part(i).x(), shape.part(i).y()), 2, cv::Scalar(0, 255, 0), -1);
            }

            cv::rectangle(frame, cv::Rect(0, 0, 320, 160), cv::Scalar(0, 0, 0), -1);
            cv::putText(frame, "STATUS: " + currentStatus, cv::Point(10, 35), cv::FONT_HERSHEY_SIMPLEX, 0.8, statusColor, 2);
            cv::putText(frame, "EAR: " + to_string(avgEAR).substr(0, 4), cv::Point(10, 70), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
            cv::putText(frame, "MAR (Mouth): " + to_string(mar).substr(0, 4), cv::Point(10, 100), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
            cv::putText(frame, "Yawns: " + to_string(yawnCount), cv::Point(10, 130), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
        }

        cv::imshow("DrowsGuard Final Project", frame);
        if (cv::waitKey(1) == 27) break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}