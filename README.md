# KBO 투수 피로 신호와 교체 의사결정 분석

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) [![코드 라이선스: MIT](https://img.shields.io/badge/License-MIT-3DA639)](LICENSE) [![검증](https://github.com/jinwon25/KBO-pitcher-fatigue/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jinwon25/KBO-pitcher-fatigue/actions/workflows/ci.yml)

KBO 투수의 투구 부담(workload), 회복 여건, 경기 중 투구 변화를 분석했습니다. 피로도 점수와 보조 지표로 **언제 교체나 휴식을 검토할지** 살펴봤습니다.

제4회 중앙대학교 데이터 분석 학회 DArt-B 학술제에서 **대상**을 수상했으며, 발표에서 제시한 피로도 지수와 “역전점” 아이디어를 선발·불펜, 같은 경기·다음 등판, 구속·제구·릴리스 포인트까지 확장했습니다.

## 문서 읽기 안내

[분석 문서 안내](docs/README.md)에서 읽는 순서와 용어 풀이를 확인할 수 있습니다.

## 프로젝트 한눈에 보기

| 항목 | 내용 |
|---|---|
| 의사결정 문제 | 현장의 투수 교체·휴식 판단을 객관적 신호로 보조할 수 있는가? |
| 분석 단위 | 2020–2024 KBO 17,528등판·163명·선발/불펜 |
| 외부 확장 데이터 | 2023–2024 투구 단위 7,924등판 매칭 |
| 주요 기법 | EDA·가설검정·앙상블·SHAP·시계열 검증·RE24·cluster bootstrap |
| 산출물 | [분석 노트북](./notebooks/analysis.ipynb) · [모니터링 앱](./app/역전점_앱.py) · [학술제 발표자료](./docs/최강이세용_발표_자료.pdf) |
| 성과 | 제4회 DArt-B 학술제 대상 ([상장](./docs/상장.jpg)) |
| 본인 역할 | EDA·전처리·모델링·해석·시각화, 팀 기여도 40% |

## 핵심 결론과 활용 방식

| 분석 결론 | 관측 결과 | 의사결정 해석 |
|---|---|---|
| 피로도 지수는 당일 경기 상태를 요약 | 점수가 높을수록 FIP·ERA·WHIP 상승, GS 하락 | 경기 중 workload와 성과 악화를 함께 보는 모니터링 신호 |
| `72.6`은 추가 확인 구간 | 표본 약 상위 20% | 자동 교체선이 아니라 휴식·구속·제구를 함께 확인할 후보선 |
| 선발은 다음 등판까지 약한 신호가 존재 | 현재 점수–다음 선발 GS `r = −0.124`, 72.6 기준 중앙값 `64 → 60` | 선발 휴식·다음 등판 준비 점검의 보조 지표 |
| 불펜은 등판 맥락과 투구 메커닉이 중요 | 같은 등판 RE24/BF `−0.255 → +0.280`, 고점수 불펜의 릴리스 분산도 `+0.104 inch` | GS 대신 주자·아웃 상태와 릴리스 일관성을 함께 확인 |
| 다음 등판은 점수 하나로 예측하지 않음 | 다음 불펜 RE24/BF `r = −0.003`, 구간 차이 CI에 0 포함 | 회복·구위·상대타선을 추가한 다변량 판단이 필요 |

## 분석 설계

```mermaid
flowchart LR
    A[경기별 workload·환경·성과 통합] --> B[가설검정·EDA]
    B --> C[피로도 지수·72.6 후보선]
    C --> D[선발·불펜 / 같은·다음 등판 분리]
    D --> E[구속·CSW·존·RE24·릴리스 포인트]
    E --> F[교체·휴식 의사결정 보조 화면]
```

### 1. workload를 하나의 지수로 요약

투구 강도, 최근 구종 운용, 연투·휴식 상태를 결합했습니다.

```text
Fatigue Index
= 0.490 × z(NP/IP)
+ 0.098 × z(변화구 구사율)
+ 0.266 × z(혹사 정도)
+ 0.146 × z(누적 연투일수)
```

가중치는 RandomForest·XGBoost·LightGBM 스태킹으로 FIP를 모델링한 뒤 SHAP 중요도로 구성했습니다. 0–100 점수는 발생 확률이 아니라 전체 표본 내 상대적 백분위입니다.

![점수 정의](./reports/figures/01_score_definition.png)

### 2. 당일 성과와 사례 분석

점수가 높을수록 같은 경기의 FIP·ERA·WHIP은 높고 GS는 낮았습니다. 발표에서 다룬 2024년 8월 24일 김택연 선수의 기록은 점수 `99.98`, ERA `54.00`, WHIP `9.00`이었습니다.

![김택연 사례](./reports/figures/05_kim_taekyeon_case.png)

점수와 당일 성과에 같은 경기 기록이 반영되므로 이 관계만으로 피로가 경기력을 떨어뜨렸다고 판단할 수 없습니다.

### 3. 선발과 불펜, 당일과 다음 등판을 분리

선발 등판을 현재 점수 72.6 미만과 이상으로 나누면 다음 선발 GS 중앙값은 각각 `64`와 `60`이었습니다. 2020–2022 학습, 2023 하이퍼파라미터 선택, 2024 테스트로 고정한 Ridge 기준 모델은 다음 선발 GS MAE `9.73`, R² `0.084`였고 과거 평균 기준선보다 MAE를 `4.3%` 개선했습니다.

![보직과 시점](./reports/figures/04_role_and_horizon.png)

### 4. 투구 과정과 불펜 맥락을 추가

CC BY 4.0 공개 PBP에서 강한 공 구속, 후반 구속 변화, CSW%, 존 통과율, 초구 스트라이크율을 파생했습니다. 정본과의 매칭률은 `97.5%`, 투구수 상관은 `0.9995`입니다.

불펜은 GS 대신 24개 주자·아웃 상태의 기대득점 변화를 사용한 RE24/BF로 비교했습니다. 같은 등판에서는 점수 구간에 따라 `−0.255→+0.280`으로 구분됐지만, 다음 등판에서는 상관 `−0.003`으로 유지되지 않았습니다.

![불펜 RE24](./reports/figures/08_reliever_re24.png)

### 5. 릴리스 포인트로 메커닉 일관성을 확인

직구·투심·커터가 5구 이상 추적된 등판에서 중앙 릴리스 포인트로부터의 방사형 RMS 거리를 계산했습니다. 불펜은 72.6 이상 구간에서 당일 분산도가 `+0.104 inch` 높았습니다. 선수 단위로 재표집한 95% CI는 `+0.072~+0.136`으로 0을 포함하지 않았습니다. 다음 불펜 등판의 차이는 `+0.023 inch`, 95% CI `−0.013~+0.053`으로 작았습니다.

![릴리스 포인트 일관성](./reports/figures/09_release_point_consistency.png)

## 의사결정 화면

Streamlit 앱은 두 투수의 점수 추이를 비교하고, 특정 등판의 workload·성과·구속·CSW·존·RE24·릴리스 일관성을 함께 보여 줍니다. 점수가 당일 투구 상태를 얼마나 잘 설명하는지와 다음 등판까지 예측하는지는 따로 확인합니다.

```bash
python -m streamlit run app/역전점_앱.py
```

## 제안하는 활용 원칙

`72.6`은 코치·트레이너가 투구 상태를 더 살펴볼 참고선입니다. 선발은 휴식일과 최근 workload를, 불펜은 진입 상황과 RE24, 릴리스 일관성을 함께 봅니다. 다음 선발 GS는 실제로 다음 등판을 마친 뒤에야 점수와 대조할 수 있습니다. 교체 여부는 현장 관찰을 우선해 판단합니다.

## 바로 보기

- [실행 결과가 저장된 분석 노트북](./notebooks/analysis.ipynb)
- [학술제 발표 자료](./docs/최강이세용_발표_자료.pdf)
- [학술제 프로젝트 요약서](./docs/최강이세용_프로젝트_요약서.pdf)
- [분석 방법과 지표 정의](./docs/METHODOLOGY.md)
- [공개 PBP 출처·라이선스](./data/external/README.md)
- [핵심 수치·검증 결과](./reports/metrics.json)

## 데이터 범위와 해석 제한

- 실제 부상·회복·트레이닝 라벨이 없습니다. 이 점수는 투구 부담을 요약한 값이어서 생리적 피로나 부상 확률을 직접 측정하거나 점수만으로 교체 시점을 정할 수 없습니다.
- 로컬 2025 자료는 7월 10일까지의 부분 시즌이고 더블헤더 경기 ID가 없어 외부 시즌 검증에서 제외했습니다.
- 7회 이후 2점차 이내 진입은 투명한 상황 필터이며, 승리확률 기반 공식 gmLI로 표현하지 않습니다.

## 프로젝트 실행

Python 3.11 기준입니다. 상세 데이터 생성 방법은 [데이터 안내](./data/README.md)와 [PBP 안내](./data/external/README.md)에 분리했습니다.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell에서는 .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
make check
```

`make check`는 테스트, 보고서·차트 생성, 데이터 검증, 노트북 전체 실행을 수행합니다. Make가 없는 Windows 환경에서는 아래 순서로 같은 검증을 실행합니다.

```powershell
python -m pytest -q
python scripts/build_report.py
python scripts/validate_repo.py
python scripts/execute_notebook.py
```

## 라이선스와 팀

학술제 분석은 강경희, 강세범, 이정연, 조용호, 최진원의 5인 팀 프로젝트입니다. 코드는 [MIT License](./LICENSE)를 따르며 원천 데이터 권리는 각 제공처에 있습니다.

---

최진원 · [GitHub](https://github.com/jinwon25)
