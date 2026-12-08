# 🎸 Air Guitar (Streamlit)

웹캠으로 **왼손 코드 모양**을 인식하고, **오른손을 위/아래로 휘두르면** 해당 코드의 기타 소리가 납니다.

## 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```
1. 카메라 **START** → 2. **▶ 연주** → 3. 왼손으로 코드 → 4. 오른손 스트로크

> 처음 실행 때 MediaPipe 손 인식 모델(`dataset/hand_landmarker.task`)을 자동 다운로드합니다.

## 구성
| 파일 | 역할 |
|---|---|
| `1_collect_data.py` | 코드별 손 모양 데이터 수집 (CSV) |
| `2_train_model.py` | SVM 학습 → `dataset/air_guitar_svm_v2.pkl` |
| `3_realtime.py` | OpenCV 창에서 코드 인식만 확인 (소리 없음) |
| `air_guitar_common.py` | 설정, 92개 특징 추출 |
| `guitar_audio.py` | **기타 소리 엔진** (SoundFont → 실패 시 Karplus-Strong 합성) |
| `air_guitar_engine.py` | **손 인식 → 코드 분류 → 스트로크 감지 → 소리** |
| `app.py` | **Streamlit 최종 앱** |

## 소리
- `soundfont/GeneralUser GS v1.472.sf2` 로 실제 기타 음색(스틸/나일론/일렉 등)을 렌더링합니다.
  FluidSynth 가 없으면(`libfluidsynth`) 합성음으로 자동 대체됩니다.
- 출력은 기본 **PC 스피커**(pygame). 서버에 오디오 장치가 없으면(Codespaces 등) **브라우저**로 자동 전환됩니다.

## 모델이 없을 때
`dataset/air_guitar_svm_v2.pkl` 이 없으면 ⚙ 기타 설정의 **수동 코드**로 스트로크 연주를 체험할 수 있습니다.
