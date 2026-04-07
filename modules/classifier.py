# modules/classifier.py
import cv2
import numpy as np
from PIL import Image
from hsemotion.facial_emotions import HSEmotionRecognizer
from transformers import pipeline

# 최소 얼굴 크기 (이하면 분류 건너뜀)
MIN_FACE_SIZE = 64


class EmotionClassifier:
    def __init__(self):
        # 모델 1: HSEmotion (EfficientNet-B0, AffectNet 상위)
        self.hs_model = HSEmotionRecognizer(
            model_name='enet_b0_8_best_afew', device='cpu'
        )
        self.hs_labels = [
            'Anger', 'Contempt', 'Disgust', 'Fear',
            'Happiness', 'Neutral', 'Sadness', 'Surprise',
        ]
        self.hs_label_map = {
            'Anger': 'Angry', 'Contempt': 'Disgust', 'Disgust': 'Disgust',
            'Fear': 'Fear', 'Happiness': 'Happy', 'Neutral': 'Neutral',
            'Sadness': 'Sad', 'Surprise': 'Surprise',
        }

        # 모델 2: ViT (Vision Transformer)
        self.vit_pipe = pipeline(
            "image-classification",
            model="trpakov/vit-face-expression",
            framework="pt",
        )
        self.vit_label_map = {
            'happy': 'Happy', 'sad': 'Sad', 'angry': 'Angry',
            'disgust': 'Disgust', 'fear': 'Fear',
            'surprise': 'Surprise', 'neutral': 'Neutral',
        }

        # 앙상블 가중치: HSEmotion 60%, ViT 40%
        self.hs_weight = 0.6
        self.vit_weight = 0.4

        # CLAHE 조명 보정기
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # 통합 감정 라벨
        self.emotions = ['Happy', 'Sad', 'Angry', 'Disgust', 'Fear', 'Surprise', 'Neutral']

    def _preprocess(self, face_image):
        lab = cv2.cvtColor(face_image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _hs_predict(self, rgb_image):
        """HSEmotion 예측 → 확률 딕셔너리 반환"""
        _, scores = self.hs_model.predict_emotions(rgb_image, logits=True)
        scores = np.array(scores)
        probs = np.exp(scores - scores.max()) / np.exp(scores - scores.max()).sum()

        prob_dict = {e: 0.0 for e in self.emotions}
        for i, label in enumerate(self.hs_labels):
            mapped = self.hs_label_map[label]
            prob_dict[mapped] += float(probs[i])
        return prob_dict

    def _vit_predict(self, pil_image):
        """ViT 예측 → 확률 딕셔너리 반환"""
        results = self.vit_pipe(pil_image)
        prob_dict = {e: 0.0 for e in self.emotions}
        for r in results:
            mapped = self.vit_label_map.get(r['label'].lower())
            if mapped:
                prob_dict[mapped] += r['score']
        return prob_dict

    def predict(self, face_image):
        """
        앙상블 예측: HSEmotion + ViT 결합.
        Returns: (emotion, confidence, prob_dict)
        """
        h, w = face_image.shape[:2]

        # 너무 작은 얼굴은 건너뜀
        if h < MIN_FACE_SIZE or w < MIN_FACE_SIZE:
            return 'Neutral', 0.0, {e: 0.0 for e in self.emotions}

        face_image = self._preprocess(face_image)
        rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        # 두 모델 예측
        hs_probs = self._hs_predict(rgb)
        vit_probs = self._vit_predict(pil_img)

        # 가중 앙상블
        combined = {}
        for e in self.emotions:
            combined[e] = self.hs_weight * hs_probs[e] + self.vit_weight * vit_probs[e]

        top_emotion = max(combined, key=combined.get)
        confidence = combined[top_emotion]

        # 두 모델이 일치하면 신뢰도 부스트
        hs_top = max(hs_probs, key=hs_probs.get)
        vit_top = max(vit_probs, key=vit_probs.get)
        if hs_top == vit_top:
            confidence = min(1.0, confidence * 1.15)

        return top_emotion, float(confidence), combined
