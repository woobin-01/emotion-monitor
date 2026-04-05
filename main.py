# main.py
import cv2
from modules.detector import FaceDetector
from modules.classifier import EmotionClassifier

def main():
    # 1. 객체 초기화
    detector = FaceDetector()
    classifier = EmotionClassifier()
    
    cap = cv2.VideoCapture(0) # 웹캠 연결
    
    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return

    print("--- 정서 모니터링 시스템 가동 중 (종료: ESC) ---")

    while True:
        success, frame = cap.read()
        if not success: break

        # 2. 얼굴 검출
        faces = detector.find_faces(frame)

        for (x, y, w, h) in faces:
            # 3. 얼굴 영역 추출 (Crop) 및 안전 범위 체크
            if w > 0 and h > 0:
                face_img = frame[y:y+h, x:x+w]
                
                # 4. 정서 분석 (현재는 랜덤 샘플링)
                emotion = classifier.predict(face_img)

                # 5. 화면 표시 (UI)
                color = (0, 255, 0) if emotion != 'Negative' else (0, 0, 255)
                # 얼굴 박스
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                # 정서 텍스트 표시
                cv2.putText(frame, f"Emotion: {emotion}", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # 6. 전체 화면 출력
        cv2.imshow('Real-time Emotion Monitor', frame)

        if cv2.waitKey(1) & 0xFF == 27: # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()