# modules/classifier.py
import random # 나중에 실제 모델 결과로 대체

class EmotionClassifier:
    def __init__(self):
        # 실제 개발 시: self.model = torch.load('models/emotion_model.pth')
        self.emotions = ['Neutral', 'Happy', 'Negative', 'Surprise']

    def predict(self, face_image):
        """
        입력받은 얼굴 이미지(Crop된 이미지)를 분석하여 정서를 반환합니다.
        현재는 테스트를 위해 랜덤하게 반환하도록 설정되어 있습니다.
        """
        # [TODO] PyTorch 모델 추론 로직 삽입
        # 1. 이미지 전처리 (Resize, Normalization)
        # 2. model(input) 실행
        # 3. 결과 반환
        return random.choice(self.emotions)