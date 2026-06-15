# Dark Forest Exoplanet Project

## Project Theme

삼체 시나리오는 현실에서 가능할까?

NASA 외계행성 raw 데이터와 Transiting Planets 데이터를 합쳐서, 생명 가능성, 거리, Transit 신호 강도를 기준으로 외계 교신 후보이자 위험 후보를 점수화한다.

## Files

- `project_utils.py`: 공통 데이터 로딩, 정제, 점수 계산 함수
- `part_a_story_overview.py`: 발표 A 파트용 데이터 개요 수치 추출
- `part_b_clean_score_analysis.py`: 발표 B 파트용 정제, 병합, 점수 계산
- `part_c_streamlit_app.py`: 발표 C 파트용 Streamlit 대시보드
- `requirements.txt`: 필요한 패키지

## Run Order

```bash
python part_a_story_overview.py
python part_b_clean_score_analysis.py
streamlit run part_c_streamlit_app.py
```

## Team Roles

- A: 기획, 삼체 스토리 연결, 데이터 출처, 발표 1-5장
- B: 데이터 확인, 정제, 병합, 파생 변수, 점수 공식, 발표 6-10장
- C: 시각화, Streamlit 대시보드, 결과 시연, 발표 11-15장

