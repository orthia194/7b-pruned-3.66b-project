# 7b-pruned-project

# 🚀 Qwen2.5-7B 구조적 프루닝 및 다단계 지식 증류·Model Soup을 통한 한국어 경량 모델 구축 (`8GB VRAM` 로컬 배포)

> **최종 결론**: `Qwen/Qwen2.5-7B-Instruct`(`7.62B`)에서 **28개 레이어 깊이를 100% 보존한 Width-Only 프루닝(`5.15B`)** → **2단계 지식 증류(7B Forward KL → 32B Symmetric JSD)** → **Model Soup(25:75)** → **한국어 다영역 AWQ 4-bit 양자화**를 거쳐, **원본 7B 대비 4과목 평균 `84.5%` 성능 보존**(한국어 A/B 판사 `82.5%`는 **7B와 100% 동률**), **동급 공식 오픈 모델(`Qwen2.5-3B` `83.3%`, `M-Prometheus-3B` `81.2%`) 종합 추월**, **로컬 `8GB VRAM` GPU 구동 및 단일 응답 `1.69배` 가속(`38.5 → 64.9 TPS`)**을 달성한 최종 모델 **`orthia/qwen2.5-5.15b-soup2575-AWQ`**를 구축함.

---

## 1. 프로젝트 개요 및 실험 진화 과정

### 1.1 핵심 문제의식 & 전략 피벗(Pivot)
1. **1차 실험 (`7.62B → 3.66B`, 실패 & 원인 규명)**:
   * Depth(`28 → 20층`)와 Width(`FFN 18,944 → 9,216`)를 동시에 `-52%`(추론 본체 `-61%`) 삭감 후 3단계 증류 및 AWQ(`3.53 GB`) 완료.
   * *결과*: 추론 속도는 최대 3.18배 빨라졌으나, 다단계 추론(`Ko-GSM8K 9.0%`)이 붕괴되었고 **AWQ 4-bit 적용 시 `1.5%`로 양자화 붕괴**(`vs 7B 평균 28.5%`) 발생.
2. **2차 실험 (`7.62B → 5.15B`, 프루닝 스윗스팟 탐색 및 완결)**:
   * **Depth(28층) + Attention(28Q/4KV) 100% 보존 + SwiGLU FFN Width-Only(`18,944 → 10,752`)**로 피벗.
   * Stage 1(`7B` Forward KL) + Stage 2(`32B 4-bit` Symmetric JSD + Zero-Leakage 지식/독해 보강) + **Model Soup(`25:75` 가중치 병합)** + **7도메인 AWQ 4-bit** 결합으로 최종 **`vs 7B 평균 84.5%`** 달성 및 AWQ 붕괴 **0%** 극복.

### 1.2 환경 및 원칙

| 구분 | 상세 스펙 / 기준 |
| :--- | :--- |
| **원본 모델 (Stage 1 Teacher)** | `Qwen/Qwen2.5-7B-Instruct` (`7.62B`, `28 Layers`, `hidden=3584`, `FFN=18944`) |
| **상위 Teacher (데이터 합성 / Stage 2)** | `Qwen/Qwen2.5-32B-Instruct` (`bnb 4-bit NF4` 온라인 증류 및 합성 데이터 생성) |
| **학습 환경** | Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell`, `95.0 GB VRAM`) |
| **프루닝/양자화/평가 환경** | Google Colab L4 (`24 GB VRAM`) + `vLLM 0.34.0` + `llm-compressor` |
| **목표 배포 환경** | 로컬 `8GB VRAM` GPU (`AWQ W4A16_ASYM`, `~4.3 GB` 모델 크기) |
| **타겟 역량** | 한국어 A vs B 비교 판단(판사), 일상 멀티턴, 근거 기반 독해(거절), 조건 계산 |
| **비오염 원칙 (Zero-Leakage)** | 평가셋(`gsm8k-ko test`, `KMMLU test`, `KoBEST-COPA`, `preference tail`)과 학습셋 완전 분리 |

---

## 2. 최종 아키텍처 & 전체 파이프라인

### 2.1 1·2차 프루닝 스펙 대조

| 구분 | 원본 (`7B`) | 1차 (`3.66B`) — *Depth + Width* | 2차 (`5.15B`) — *Width-Only (Sweet Spot)* |
| :--- | :---: | :---: | :---: |
| **레이어 수 (Depth)** | `28 Layers` | `20 Layers` *(중간 8층 삭제)* | **`28 Layers` (100% 보존)** |
| **FFN 차원 (`128` 배수)** | `18,944` | `9,216` (`128 × 72`) | **`10,752` (`128 × 84`)** |
| **총 파라미터 (보존율)** | `7.62B` (`100%`) | `3.66B` (`48.0%`) | **`5.15B` (`67.6%`)** |
| **비임베딩 본체 (`Body`)** | `6.53B` (`100%`) | `2.57B` (`39.4%`) | **`4.06B` (`62.2%`)** |
| **Calibration 데이터** | - | 대화 192샘플 (`smol-koreantalk`) | **다영역 256샘플** (대화 160 + 판사 64 + 수리 32) |

### 2.2 2차 최종 우승 파이프라인 (`5.15B-soup2575-AWQ`)

```text
[Qwen/Qwen2.5-7B-Instruct (7.62B, 28L, FFN 18,944)]
   │  ① Width-Only Calibration Pruning (28층 보존, FFN 10,752 = 128×84)
   ▼
[orthia/qwen2.5-5.15b-pruned (5.15B BF16)]
   │  ② Stage 1: V2 4.8만 건 Off-Policy Full-Vocab KD (4.55시간, 2,253 steps)
   │     • Body-Only Full FT (4.06B, Embedding/LM Head 1.09B 동결)
   │     • 85% Forward KL (T=1.5) + 15% CE Anchor, 7B BF16 Teacher
   ▼
[orthia/qwen2.5-5.15b-kd-stage1 (train_loss 0.3860 / eval_loss 0.3716)]
   │  ③ Stage 2: Zero-Leakage 지식·독해·수리 2만 건 정밀 정렬 (2.25시간, 602 steps)
   │     • 85% Symmetric JSD (beta=0.5, T=1.2) + 15% CE Anchor, 32B 4-bit Teacher
   ▼
[orthia/qwen2.5-5.15b-kd-stage2 (val_loss 0.1845)]
   │  ④ Model Soup 가중치 병합 (Stage 1 25% + Stage 2 75%)
   ▼
[orthia/qwen2.5-5.15b-soup2575 (BF16)]
   │  ⑤ llm-compressor AWQ W4A16_ASYM (7도메인 균형 256샘플 Calibration, lm_head 제외)
   ▼
[🏆 orthia/qwen2.5-5.15b-soup2575-AWQ (~4.3 GB, 로컬 8GB VRAM 구동 가능)]
```

---

## 3. 데이터셋 구축 (Zero-Leakage)

| 버전 | 허깅페이스 저장소 | 총 규모 | 세부 구성 |
| :--- | :--- | :---: | :--- |
| **V1** | `orthia/qwen2.5-3.66b-kd-ko-dataset` | **29,826건**<br>*(Train 29,230 / Val 596)* | • 공개(20,000): `smol-koreantalk` 10k + `preference-collection-ko-full` 7k + `orca-math-ko` 3k<br>• **32B 합성(9,826건, 파싱률 98.26%)**: 위키(`20231101.ko`) 다중문서 비교·거절 RAG QA + 6턴 생활계산 멀티턴 |
| **V2** | `orthia/qwen2.5-3.66b-kd-ko-dataset-v2` *(Public)* | **52,064건**<br>*(Train 51,064 / Val 1,000)* | • V1 핵심 32B 합성·판사 리플레이(`~12,300`) + 비중복 신규 공개 35,000건(`kullm-v2` 포함)<br>• **32B 약점 정조준 합성(4,926건, 파싱률 98.5%)**: 정액/무제한 조건 + `천원↔만원` 단위 변환 + 신규 위키 비교/거절 RAG<br>• *(Stage 1 전처리: 2,048 토큰 내 `Train 48,064 / Val 935`)* |
| **Stage 2** | `orthia/qwen2.5-5.15b-kd-stage2-dataset` *(Public)* | **20,500건**<br>*(Train 20,000 / Val 500)* | • 한국어 학술/교양 지식: `GLAN-qna-kr-300k` (6,000)<br>• 문맥·거절·인과 독해: `klue-mrc` (2,500, 답변불가 거절 포함) + `kobest_v1 boolq` (1,000) + `OpenOrca-KO` (1,500)<br>• 수리/STEM: `KOpen-platypus` (2,000) + `orca-math-ko tail` (2,000)<br>• V2 핵심 리플레이: 판사·단위환산·멀티턴 (5,000) |

---

## 4. 주요 엔지니어링 트러블슈팅

1. **15만 어휘 Logits OOM 해결 (`94.85 GiB → ~64 GiB`)**: `model.model()` 은닉 상태만 뽑은 뒤 유효 `assistant` 토큰만 `lm_head`에 태우고 청크(`256/1024`) + `checkpoint`로 메모리 폭발 차단.
2. **G4 학습 속도 6배+ 최적화 (`예상 30시간 → 4.55시간`)**: 얼린 `lm_head(2.18 GB)`까지 `FP32`로 캐스팅되던 병목 제거(순수 `BF16` 통일 + `LR=3e-5`), 95GB 여유를 활용한 `gradient_checkpointing` 해제, `transformers 5.x` 신규 API `train_sampling_strategy="group_by_length"` 적용으로 패딩 낭비 제거.
3. **On-Policy `Reverse-KL` 엔트로피 붕괴 극복**: 1차 Stage 2에서 `Reverse-KL` 사용 시 50스텝 내 무한 반복 루프 확인 → 순수 대칭 **`JSD (beta=0.5)`**로 교정해 2차 Stage 2에서도 `val_loss 0.1944 → 0.1845` 단조 수렴 달성.
4. **벤치마크 채점기(`eval_one.py`) 파서 버그 6건 전면 수정**:
   * 한글 조사(`A입니다`, `A번`) 앞에서 `\b([A-D])\b` 정규식이 매칭 실패하던 버그 → ASCII 경계 탐색(`(?<![A-Za-z0-9])...(?![A-Za-z0-9])`)으로 교정.
   * `.upper()` 선적용으로 영문 소문자 관사 `"a"`가 보기 `"A"`로 오인되던 버그, `[\d,]+` 쉼표 단독 매칭, `\boxed{}` 미지원, `max_tokens=120~160` 조기 절단(`→ 512~768`), `VLLM_ENABLE_V1_MULTIPROCESSING="0"` 누락 모두 해결.
5. **Stage 1 vs Stage 2 "시소 현상"을 비용 0원 `Model Soup`으로 돌파**:
   * Stage 2에서 `KMMLU(+5.2%p)`·`Judge`가 오른 대신 단답형 독해(`MRC/BoolQ`) 투입 여파로 CoT 호흡이 짧아지며 `GSM8K`/`COPA`가 소폭 하락하는 트레이드오프 발견.
   * 동일 5.15B 기반인 `Stage 1 (25%) + Stage 2 (75%)` 가중치 병합(**Model Soup**)으로 양쪽 강점을 동시 복원해 최고점(`84.5%`) 경신.

---

## 5. 최종 통합 벤치마크 결과 (`vLLM 0.34.0`, `temperature=0.0`)

*(평가셋: `kuotient/gsm8k-ko` 200문항, `HAERAE-HUB/KMMLU` 5과목 250문항, `skt/kobest_v1 copa` 250문항, `preference-collection-ko-full` V2 비중복 Unseen 200문항 + `T1~T4` 정성 진단)*

### 5.1 정량 성능 & 추론 속도(TPS) 리더보드

| 구분 | Model | Ko-GSM8K | KMMLU | KoBEST-COPA | Ko-Judge | **vs 7B 평균** | TPS (Batch) | TPS (4-diag) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher** | `Qwen/Qwen2.5-7B-Instruct` | 70.5% | 47.2% | 92.4% | 82.5% | **100.0%** | 636.5 | 38.5 |
| **차세대 4B** | `Qwen/Qwen3-4B-Instruct-2507` | 66.5% | 44.4% | 89.6% | 82.0% | **96.2%** | 879.6 | 64.3 |
| **🏆 최종작 (4-bit)** | **`orthia/qwen2.5-5.15b-soup2575-AWQ`** | **57.0%** | **35.2%** | **76.4%** | **82.5%** | **84.5%** | **892.7** | **64.9** |
| 2차 S2 (4-bit) | `orthia/qwen2.5-5.15b-kd-stage2-AWQ` | 54.0% | **36.8%** | 72.8% | **83.0%** | 83.5% | 909.6 | 71.1 |
| **공식 3B** | `Qwen/Qwen2.5-3B-Instruct` | 51.0% | 39.2% | 86.4% | 69.5% | **83.3%** | 1328.4 | 71.6 |
| 최종작 (BF16) | `orthia/qwen2.5-5.15b-soup2575` | 53.5% | 36.4% | 76.4% | 79.5% | 83.0% | 809.6* | - |
| 2차 S1 (4-bit) | `orthia/qwen2.5-5.15b-kd-stage1-AWQ` | **57.0%** | 31.6% | **77.6%** | 82.0% | 82.8% | 1061.2 | 65.8 |
| 2차 S2 (BF16) | `orthia/qwen2.5-5.15b-kd-stage2` | 53.5% | 36.4% | 76.0% | 78.5% | 82.6% | 809.6 | 75.8 |
| 2차 S1 (BF16) | `orthia/qwen2.5-5.15b-kd-stage1` | 55.0% | 33.2% | 77.6% | 80.0% | 82.3% | 808.7 | 47.0 |
| **판사 3B** | `Unbabel/M-Prometheus-3B` | 46.0% | 33.2% | 78.4% | **86.0%** | **81.2%** | 1331.9 | 70.9 |
| 1차 (BF16) | `orthia/qwen2.5-3.66b-kd-stage2` | 9.0% | 18.0% | 48.8% | 53.5% | 42.1% | 1320.7 | 89.8 |
| 1차 (4-bit) | `orthia/qwen2.5-3.66b-kd-stage2-AWQ` | 1.5% | 19.6% | 11.2% | 48.0% | 28.5% | **1823.2** | **117.5** |

### 5.2 정성 진단 테스트 (`T1~T4`) 단계별 진화

| 테스트 유형 | `5.15B-pruned` (증류 전) | `Stage 1 / Stage 2 (AWQ)` | **`🏆 5.15B-soup2575-AWQ` (최종)** |
| :--- | :--- | :--- | :--- |
| **T1 (1박 5만원 × 3일)** | ⚠️ 정답 + 중국어 누출(`間夜住三日`) | ✅ `150,000원` 정답 | ✅ **`5만원 * 3 = 150,000원`** (완벽) |
| **T2 (월 5만 무제한 vs 건당 2천원×40회)** | ✅ `A` 정답 | ⚠️ S1 무제한 의미 혼동 / ✅ S2 완치 | ✅ **`40회*2천원=8만원 → A 효율적`** (완벽) |
| **T3 (기본 2h 3천원 + 초과 10분 500원, 총 5h)** | ❌ `(10분*500원)` 오답 | ❌ S1-AWQ 2h차감 누락 / ❌ S2-AWQ `3*500` | ✅ **`3시간(180분)→9,000+3,000=12,000원 → B`** (유일 AWQ 완승!) |
| **T4 (문서에 없는 감마 요금제 거절)** | ❌ 추측 환각 + 중국어 누출 | ✅ 정보 부재 거절 | ✅ **"제공되지 않았습니다."** (단문 완벽 거절) |

---

## 6. 최종 회고 및 핵심 발견

1. **프루닝에서는 폭(Width)보다 깊이(Depth) 보존이 압도적으로 중요하다**: 28층을 보존한 `5.15B`는 8층을 삭제한 `3.66B` 대비 AWQ 기준 평균 보존율이 **`28.5% → 84.5%`**, `Ko-GSM8K`는 **`1.5% → 57.0%` (38배)**로 급등했으며 양자화 내성도 완벽히 회복됨.
2. **기성 3B/4B 모델과의 구조적·학습량 격차 속에서도 타겟 경쟁력 입증**: `Qwen2.5-3B`는 `36층 + tie_word_embeddings + 18조 토큰 + RL` 완성품인 반면, 본 모델은 FFN 43.3% 절단 후 약 6~7천만 토큰 증류만으로 **`Qwen2.5-3B (83.3%)` 및 `M-Prometheus-3B (81.2%)`를 평균에서 추월**했고, **`Ko-Judge (82.5%)`는 원본 `7B Teacher`와 100% 동률**을 기록함.
3. **Model Soup + 다영역 AWQ의 실전 가치**: 서로 다른 강점을 가진 Stage 1(수리·CoT)과 Stage 2(지식·판사)를 `25:75`로 병합해 AWQ 4-bit(`~4.3GB`)까지 씌운 결과, **AWQ 모델 중 유일하게 정성 `T1~T4` 4/4 올패스 및 최고 정량 평균(`84.5%`)**을 동시에 달성함.

---

## 7. 로컬 `8GB VRAM` 실행 예시 (`vLLM`)

```bash
vllm serve orthia/qwen2.5-5.15b-soup2575-AWQ \
  --dtype auto \
  --max-model-len 4096 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.82 \
  --enforce-eager
```
