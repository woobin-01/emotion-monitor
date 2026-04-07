# modules/face_tracker.py
import time
from collections import deque

# 깜빡임 감지 상수
EAR_BLINK_THRESHOLD = 0.21   # 이 값 이하면 눈 감음으로 판정
BLINK_WINDOW_SEC = 60.0      # 분당 깜빡임 계산 윈도우
PROLONGED_CLOSE_SEC = 0.4    # 이 시간 이상 눈 감으면 졸음


RAPID_CHANGE_SEC = 1.0        # 이 시간 내 감정 전환 = 급변
GROUP_SYNC_WINDOW = 3.0       # 이 시간 내 같은 감정 전환 = 그룹 동기화


class FaceTracker:
    """위치 기반 다중 얼굴 추적: 얼굴마다 ID를 부여하고 개별 감정 히스토리 유지"""

    def __init__(self, max_distance=120, smoothing_window=5, expire_seconds=2.0, decay=0.55):
        self.tracks = {}          # face_id -> track info
        self.next_id = 1
        self.max_distance = max_distance
        self.smoothing_window = smoothing_window
        self.expire_seconds = expire_seconds
        self.decay = decay
        # 그룹 동기화 감지용: 최근 전환 기록
        self.recent_changes = deque(maxlen=50)  # (timestamp, face_id, emotion)

    def update(self, faces):
        """
        현재 프레임의 얼굴 목록을 받아 기존 트랙과 매칭.
        faces: list of (x, y, w, h, left_eye, right_eye)
        Returns: list of (face_id, (x, y, w, h, left_eye, right_eye))
        """
        now = time.time()

        # 현재 얼굴들의 중심점 계산
        current = []
        for face in faces:
            x, y, w, h = face[0], face[1], face[2], face[3]
            cx, cy = x + w // 2, y + h // 2
            current.append((cx, cy, face))

        # 기존 트랙과 매칭 (가장 가까운 것끼리)
        used_tracks = set()
        used_current = set()
        matched = []

        # 거리 기반 매칭
        pairs = []
        for ci, (cx, cy, _) in enumerate(current):
            for tid, track in self.tracks.items():
                tx, ty = track['center']
                dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
                if dist < self.max_distance:
                    pairs.append((dist, ci, tid))
        pairs.sort()

        for dist, ci, tid in pairs:
            if ci in used_current or tid in used_tracks:
                continue
            cx, cy, face = current[ci]
            self.tracks[tid]['center'] = (cx, cy)
            self.tracks[tid]['last_seen'] = now
            matched.append((tid, face))
            used_tracks.add(tid)
            used_current.add(ci)

        # 매칭되지 않은 새 얼굴 → 새 트랙 생성
        for ci, (cx, cy, face) in enumerate(current):
            if ci not in used_current:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'center': (cx, cy),
                    'history': deque(maxlen=self.smoothing_window),
                    'last_emotion': 'Neutral',
                    'last_seen': now,
                    'negative_since': None,
                    # 깜빡임 / 피로도
                    'eye_closed': False,
                    'eye_closed_since': None,
                    'blink_times': deque(maxlen=100),
                    'prolonged_closes': 0,
                    # 시선 / 집중도
                    'looking_at_screen': True,
                    'gaze_score': 1.0,
                    # 급변 감지
                    'last_transition_time': None,
                }
                matched.append((tid, face))

        # 오래된 트랙 제거
        expired = [tid for tid, t in self.tracks.items() if now - t['last_seen'] > self.expire_seconds]
        for tid in expired:
            del self.tracks[tid]

        return matched

    def add_emotion(self, face_id, emotion, confidence):
        """
        감정 추가 + 전환/급변/그룹동기화 감지.
        Returns: dict with keys:
            'transition': (from, to) or None
            'rapid': bool — 급변 여부
            'group_sync': list of face_ids — 동시 전환한 다른 얼굴들
        """
        result = {'transition': None, 'rapid': False, 'group_sync': []}
        if face_id not in self.tracks:
            return result

        track = self.tracks[face_id]
        prev_emotion = track['last_emotion']
        track['history'].append((emotion, confidence))
        track['last_emotion'] = self.get_smoothed_emotion(face_id)
        new_emotion = track['last_emotion']
        now = time.time()

        # 부정 감정 추적
        negative = {'Sad', 'Angry', 'Disgust', 'Fear'}
        if new_emotion in negative:
            if track['negative_since'] is None:
                track['negative_since'] = now
        else:
            track['negative_since'] = None

        # 감정 전환 감지 (Neutral 제외)
        if prev_emotion != new_emotion and prev_emotion != 'Neutral' and new_emotion != 'Neutral':
            result['transition'] = (prev_emotion, new_emotion)

            # 급변 감지: 직전 전환이 1초 이내였으면
            if track['last_transition_time'] and now - track['last_transition_time'] < RAPID_CHANGE_SEC:
                result['rapid'] = True
            track['last_transition_time'] = now

            # 그룹 동기화 감지: 최근 N초 내 다른 얼굴이 같은 감정으로 전환했는지
            self.recent_changes.append((now, face_id, new_emotion))
            sync_faces = []
            for t, fid, emo in self.recent_changes:
                if fid != face_id and emo == new_emotion and now - t < GROUP_SYNC_WINDOW:
                    sync_faces.append(fid)
            if sync_faces:
                result['group_sync'] = sync_faces

        return result

    def get_smoothed_emotion(self, face_id):
        if face_id not in self.tracks:
            return "Neutral"
        history = self.tracks[face_id]['history']
        if not history:
            return "Neutral"
        scores = {}
        n = len(history)
        for i, (emotion, confidence) in enumerate(history):
            weight = confidence * (self.decay ** (n - 1 - i))
            scores[emotion] = scores.get(emotion, 0.0) + weight
        return max(scores, key=scores.get)

    def get_last_emotion(self, face_id):
        if face_id not in self.tracks:
            return "Neutral"
        return self.tracks[face_id]['last_emotion']

    def update_gaze(self, face_id, looking, gaze_score):
        if face_id not in self.tracks:
            return
        self.tracks[face_id]['looking_at_screen'] = looking
        self.tracks[face_id]['gaze_score'] = gaze_score

    def get_focus_score(self, face_id):
        """집중도 점수 (0~100). 감정+피로+시선 종합."""
        if face_id not in self.tracks:
            return 50
        track = self.tracks[face_id]
        # 시선 (40%)
        gaze = track['gaze_score'] * 40
        # 피로도 역수 (30%)
        fatigue_level, _, _ = self.get_fatigue_level(face_id)
        fatigue_map = {'normal': 30, 'mild': 20, 'high': 10, 'drowsy': 0}
        fatigue = fatigue_map.get(fatigue_level, 15)
        # 감정 (30%): 긍정/중립이면 높고, 부정이면 낮음
        emotion = track['last_emotion']
        emotion_map = {'Happy': 30, 'Surprise': 25, 'Neutral': 22,
                       'Sad': 10, 'Fear': 8, 'Disgust': 5, 'Angry': 5}
        emo_score = emotion_map.get(emotion, 15)
        return min(100, int(gaze + fatigue + emo_score))

    def update_blink(self, face_id, ear):
        """EAR 값으로 깜빡임 감지. 매 프레임 호출."""
        if face_id not in self.tracks:
            return
        track = self.tracks[face_id]
        now = time.time()

        if ear < EAR_BLINK_THRESHOLD:
            # 눈 감김
            if not track['eye_closed']:
                track['eye_closed'] = True
                track['eye_closed_since'] = now
        else:
            # 눈 떠짐
            if track['eye_closed']:
                track['eye_closed'] = False
                closed_dur = now - (track['eye_closed_since'] or now)
                if closed_dur < PROLONGED_CLOSE_SEC:
                    # 정상 깜빡임
                    track['blink_times'].append(now)
                else:
                    # 장시간 눈 감음 (졸음)
                    track['prolonged_closes'] += 1
                track['eye_closed_since'] = None

    def get_blinks_per_minute(self, face_id):
        if face_id not in self.tracks:
            return 0
        now = time.time()
        blinks = track = self.tracks[face_id]['blink_times']
        # 최근 60초 내 깜빡임만 카운트
        recent = [t for t in blinks if now - t <= BLINK_WINDOW_SEC]
        return len(recent)

    def get_fatigue_level(self, face_id):
        """
        피로도 단계 반환.
        Returns: (level_name, bpm, prolonged_closes)
            level_name: 'normal', 'mild', 'high', 'drowsy'
        """
        if face_id not in self.tracks:
            return 'normal', 0, 0
        track = self.tracks[face_id]
        bpm = self.get_blinks_per_minute(face_id)
        prolonged = track['prolonged_closes']

        # 현재 눈 감고 있고 오래됐으면 → 졸음
        if track['eye_closed'] and track['eye_closed_since']:
            if time.time() - track['eye_closed_since'] > PROLONGED_CLOSE_SEC:
                return 'drowsy', bpm, prolonged

        if prolonged >= 3 or bpm > 30:
            return 'high', bpm, prolonged
        elif bpm > 20:
            return 'mild', bpm, prolonged
        return 'normal', bpm, prolonged

    def get_negative_duration(self, face_id):
        """부정 감정 지속 시간(초) 반환. 부정 감정이 아니면 0."""
        if face_id not in self.tracks:
            return 0
        since = self.tracks[face_id]['negative_since']
        if since is None:
            return 0
        return time.time() - since
