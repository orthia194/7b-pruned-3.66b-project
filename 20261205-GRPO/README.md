# 7b-pruned-project-GRPO

# 🚀 Qwen2.5-7B 구조적 프루닝 · 지식 증류 · Model Soup · GRPO(RLVR)를 통한 한국어 경량 모델 구축 (`8GB VRAM` 로컬 배포)

> **프로젝트 최종 요약**: `Qwen/Qwen2.5-7B-Instruct`(`7.62B`)를 직접 **Width-Only 구조적 프루닝(`5.15B`) → 2단계 지식 증류(`7B Forward KL` → `32B Symmetric JSD`) → Model Soup(`25:75`) → GRPO(RLVR) 강화학습 → AWQ 4-bit 양자화**까지 풀 파이프라인으로 구축한 프로젝트.
> * **BF16 최고 성능작 (`orthia/qwen2.5-5.15b-grpo`)**: 원본 7B 대비 4과목 평균 **`87.6%`** 보존 (`Ko-GSM8K 62.0%`, **`Ko-Judge 86.0%`로 원본 7B `82.5%` 및 `Qwen3-4B 82.0%` 추월**, `M-Prometheus-3B` 동률).
> * **4-bit 로컬 8GB 최적 밸런스 (`orthia/qwen2.5-5.15b-soup2575-AWQ`)**: 평균 **`84.5%`** 보존 (`Qwen2.5-3B 83.3%` · `M-Prometheus-3B 81.2%` 종합 추월, 정성 `T1~T4` 4/4 올패스, L4 기준 단일 추론 `1.69배` 가속).
> * **4-bit 로컬 8GB 수리·판사 특화 (`orthia/qwen2.5-5.15b-grpo-AWQ`)**: 평균 **`83.2%`** (`Ko-GSM8K 58.0%` AWQ 최고점, **`Ko-Judge 85.5%`로 양자화 후에도 원본 7B 추월**).

---

## 1. 프로젝트 배경, 전략 진화 및 환경

### 1.1 단계별 진화 요약
1. **1차 실험 (`7.62B → 3.66B`) — 과도한 프루닝의 한계 규명**
   * Depth(`28 → 20층`) + Width(`FFN 18,944 → 9,216`) 동시 `-52%`(본체 `-61%`) 삭감 후 3단계 KD 및 AWQ(`3.53 GB`) 수행.
   * *한계*: 속도는 최대 3.18배 빨라졌으나 다단계 추론(`Ko-GSM8K 9.0%`)이 붕괴되고 **AWQ 시 `1.5%`로 양자화 붕괴(`vs 7B 28.5%`)** 발생.
2. **2차 실험 (`7.62B → 5.15B`) — 프루닝 스윗스팟 + KD + Model Soup**
   * **Depth(28층) & Attention(28Q/4KV) 100% 보존 + SwiGLU FFN Width-Only(`18,944 → 10,752`)**로 피벗.
   * `Stage 1 (7B Forward KL)` + `Stage 2 (32B 4-bit Symmetric JSD)` + `Model Soup (25:75)` + `AWQ 4-bit` 결합으로 **`vs 7B 84.5%`** 달성 및 양자화 붕괴 `0%` 극복.
3. **3차 확장 (`5.15B + GRPO RLVR`) — 자기 탐색 강화학습을 통한 7B 추월 도전**
   * 기성 소형 모델(`Qwen2.5-3B`, `Qwen3-4B`)이 보유한 **Post-Training RL** 격차를 메우기 위해, `soup2575` 기반 **규칙 검증 보상 기반 강화학습(`GRPO`)** 적용 → **`83.0% → 87.6%` (+4.6%p) 도약** 및 **`Ko-Judge 86.0%`로 원본 7B 추월**.

### 1.2 실험 환경 및 원칙

| 구분 | 상세 스펙 / 기준 |
| :--- | :--- |
| **원본 모델 (Stage 1 Teacher)** | `Qwen/Qwen2.5-7B-Instruct` (`7.62B`, `28 Layers`, `hidden=3584`, `FFN=18944`) |
| **상위 Teacher (합성 / Stage 2)** | `Qwen/Qwen2.5-32B-Instruct` (`bnb 4-bit NF4` 온라인 증류 및 합성 데이터 생성) |
| **학습 환경** | Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell`, `95.0 GB VRAM`) |
| **프루닝/양자화/평가 환경** | Google Colab L4 (`24 GB VRAM`) + `vLLM 0.34.0` + `llm-compressor` *(GRPO 계열은 G4 평가)* |
| **목표 배포 환경** | 로컬 `8GB VRAM` GPU (`AWQ W4A16_ASYM`, `~4.3 GB` 모델 크기) |
| **타겟 역량** | 한국어 A vs B 비교 판단(판사), 일상 멀티턴, 근거 기반 독해(거절), 조건 계산 |
| **비오염 원칙 (Zero-Leakage)** | 평가셋(`gsm8k-ko test`, `KMMLU test`, `KoBEST-COPA`, `preference tail`)과 학습·RL셋 완전 분리 |

---

## 2. 아키텍처 설계 & 전체 파이프라인

### 2.1 프루닝 아키텍처 비교 (`3.66B` vs `5.15B`)

| 구분 | 원본 (`7B`) | 1차 (`3.66B`) — *Depth + Width* | 2차 (`5.15B`) — *Width-Only (Sweet Spot)* |
| :--- | :---: | :---: | :---: |
| **레이어 수 (Depth)** | `28 Layers` | `20 Layers` *(중간 8층 삭제)* | **`28 Layers` (100% 보존)** |
| **FFN 차원 (`128` 배수)** | `18,944` | `9,216` (`128 × 72`) | **`10,752` (`128 × 84`)** |
| **총 파라미터 (보존율)** | `7.62B` (`100%`) | `3.66B` (`48.0%`) | **`5.15B` (`67.6%`)** |
| **비임베딩 본체 (`Body`)** | `6.53B` (`100%`) | `2.57B` (`39.4%`) | **`4.06B` (`62.2%`)** |
| **Calibration 데이터** | - | 대화 192샘플 (`smol-koreantalk`) | **다영역 256샘플** (대화 160 + 판사 64 + 수리 32) |

### 2.2 전체 학습·강화학습·양자화 파이프라인

```text
[Qwen/Qwen2.5-7B-Instruct (7.62B, 28L, FFN 18,944)]
   │  ① Width-Only Calibration Pruning (28층 보존, FFN 10,752 = 128×84)
   ▼
[orthia/qwen2.5-5.15b-pruned (5.15B BF16)]
   │  ② Stage 1: V2 4.8만 건 Off-Policy Full-Vocab KD (4.55h, 2,253 steps)
   │     • Body-Only Full FT (4.06B), 85% Forward KL (T=1.5) + 15% CE, 7B Teacher
   ▼
[orthia/qwen2.5-5.15b-kd-stage1 (eval_loss 0.3716)]
   │  ③ Stage 2: Zero-Leakage 지식·독해·수리 2만 건 정밀 정렬 (2.25h, 602 steps)
   │     • 85% Symmetric JSD (beta=0.5, T=1.2) + 15% CE, 32B 4-bit Teacher
   ▼
[orthia/qwen2.5-5.15b-kd-stage2 (val_loss 0.1845)]
   │  ④ Model Soup 가중치 병합 (Stage 1 25% + Stage 2 75%)
   ▼
[orthia/qwen2.5-5.15b-soup2575 (BF16)] ──▶ [AWQ 4-bit] ──▶ [🏆 5.15b-soup2575-AWQ (84.5%, 8GB 밸런스 1위)]
   │
   │  ⑤ GRPO (RLVR Round 1): 6,500 프롬프트 × 8 Rollouts (500 steps, LoRA r=64 병합)
   │     • 규칙 검증 보상(수리 + 판사 60자 조건 + 거절 + 4지선다) + 한자/반복 가드
   ▼
[🏆 orthia/qwen2.5-5.15b-grpo (BF16 최고점 87.6%)]
   ├──▶ [AWQ 4-bit] ──▶ [orthia/qwen2.5-5.15b-grpo-AWQ (83.2%, GSM8K 58.0% / Judge 85.5%)]
   └──▶ [GRPO R2 (400 steps, 추가 실험)] ──▶ [5.15b-grpo-r2 (84.3%, KMMLU 망각으로 R1 Early-Stop 확정)]
```

### 2.3 GRPO (RLVR) 상세 설계

* **왜 GRPO를 도입했는가?**: SFT·지식 증류(KD)는 모범 답안을 모방하는 단계라, 모델이 스스로 올바른 추론 경로를 탐색하고 오류를 걸러내는 **Post-Training RL** 능력이 빠져 있었음.
* **학습 방식 (On-Policy Group Relative Optimization)**:
  * `TRL GRPOTrainer` + `vLLM colocate` (`num_generations=8`, `max_completion_length=640`, `temperature=0.9`).
  * 매 스텝 프롬프트 4개당 8개씩(`32`개)의 궤적을 직접 생성하고, 그룹 내 상대 점수(Advantage, `loss_type="dapo"`, `scale_rewards="group"`)로 정답 경로를 강화.
  * **`LoRA (r=64, alpha=128, bias="none")` + `beta=0.02` KL 페널티**: 별도 Reference 모델(10.3GB) 로드 없이 LoRA on/off만으로 KL을 제어해 지식 망각을 억제했으며, 학습 후 `merge_and_unload()`로 순수 BF16 복원.
* **3종 규칙 검증 보상함수(Verifiable Rewards) & Reward Hacking 방어**:
  1. `accuracy_reward` (`weight 1.0`):
     * **수리(`math`)**: 최종 숫자 정확 일치(`+1.0`).
     * **A/B 판사(`judge`)**: 정답 일치만 보지 않고 **최소 60자 이상의 비교 근거 설명**을 작성한 경우에만 `+1.0` 부여(단순 2지선다 찍기 편법 차단, 60자 미만 찍기는 `0.2`).
     * **근거 거절(`mrc_refuse`)**: 문서에 없는 정보 추측 시 `-0.5` 페널티, 간결한 거절 문구(`220자` 이하) 시 `+1.0`.
     * **독해/객관식(`mrc_answer`, `choice3/4`)**: 정답 매칭 시 `+1.0`.
  2. `format_reward` (`weight 0.25`): `정답:`, `[최종 판정: A/B]` 포맷 준수 (+ Round 2에서는 `950자` 이내 간결성 보너스 추가).
  3. `korean_clean_guard_reward` (`weight 0.5`): 중국어/한자(`[\u4e00-\u9fff]`) 누출 시 `-1.0`, 20자 구절 4회 이상 반복 루프 시 `-1.0`, 빈 응답 `-0.5`.

---

## 3. 데이터셋 구축 현황 (Zero-Leakage)

| 단계 / 버전 | 허깅페이스 저장소 | 규모 | 세부 구성 |
| :--- | :--- | :---: | :--- |
| **KD V1** | `orthia/qwen2.5-3.66b-kd-ko-dataset` | **29,826건** | 공개 20k(`smol-koreantalk`, `preference`, `orca-math-ko`) + 32B 위키 RAG·멀티턴 합성 9.8k |
| **KD V2** | `orthia/qwen2.5-3.66b-kd-ko-dataset-v2` *(Public)* | **52,064건**<br>*(Train 51,064 / Val 1,000)* | V1 리플레이 12.3k + 비중복 공개 35k(`kullm-v2` 포함) + 32B 약점 정조준 합성 4.9k(정액/단위환산/거절) |
| **KD Stage 2** | `orthia/qwen2.5-5.15b-kd-stage2-dataset` *(Public)* | **20,500건**<br>*(Train 20,000 / Val 500)* | `GLAN-qna-kr-300k`(6k) + `klue-mrc`(2.5k) + `kobest boolq`(1k) + `OpenOrca-KO`(1.5k) + `KOpen-platypus`(2k) + `orca-math-ko tail`(2k) + V2 리플레이(5k) |
| **GRPO R1** | `orthia/qwen2.5-5.15b-grpo-dataset` *(Public)* | **6,500 프롬프트** | `gsm8k-ko train`(2,000) + `orca-math-ko`(1,500) + `preference[:100k]`(1,200) + `klue-mrc`(1,000: 거절 500/정답 500) + `kobest hellaswag`(800) |
| **GRPO R2** | `orthia/qwen2.5-5.15b-grpo-r2-dataset` *(Public)* | **5,400 프롬프트**<br>*(필터 후 5,304)* | 조건/단위환산/할인 수리 합성(800) + `gsm8k-ko` 장문(1,000) + `orca-math[50k:120k]`(1,000) + `hellaswag[800:]`(1,200) + `klue-nli`(600) + `preference[100k:150k]`(800) |

---

## 4. 주요 엔지니어링 트러블슈팅 & 실험 인사이트

1. **15만 어휘 Logits OOM 해결 (`94.85 GiB → ~64 GiB`)**: `model.model()` 은닉 상태만 뽑은 뒤 유효 `assistant` 토큰만 `lm_head` + 청크(`256/1024`) + `checkpoint`로 계산.
2. **G4 KD 속도 6배+ 가속 (`예상 30시간 → 4.55시간`)**: 얼린 `lm_head`의 `FP32→BF16` 반복 캐스팅 병목 제거, 95GB 환경에서 `gradient_checkpointing` 해제, `transformers 5.x` 신규 API `train_sampling_strategy="group_by_length"` 적용.
3. **On-Policy `Reverse-KL` 엔트로피 붕괴 극복**: 1차 Stage 2에서 `Reverse-KL` 사용 시 50스텝 내 반복 루프 붕괴 → 순수 대칭 `JSD (beta=0.5)`로 교정해 2차 Stage 2에서도 `val_loss 0.1944 → 0.1845` 단조 수렴.
4. **채점기(`eval_one.py`) 파서 버그 6건 수정**: 한글 조사(`A입니다`, `A번`) 앞 `\b` 정규식 실패(`→ (?=$|[^A-Za-z0-9])`), `.upper()` 선적용으로 영문 관사 `"a"` 오인, `[\d,]+` 쉼표 단독 매칭, `\boxed{}` 미지원, `max_tokens=120~160` 조기 절단(`→ 512~768`), `<think>`/`<!` HTML 복붙 잘림 방지(`chr(60)` 처리).
5. **Stage 1 vs Stage 2 "시소 현상"을 비용 0원 `Model Soup(25:75)`으로 돌파**: Stage 2의 지식 상승(`KMMLU +5.2%p`)과 단답형 독해 투입에 따른 수리/CoT 하락을 `0.25*S1 + 0.75*S2` 병합으로 동시 복원(`84.5%` AWQ).
6. **GRPO Round 1 vs Round 2 — RL Early Stopping의 중요성 확인**:
   * **Round 1 (`500 steps`)**: `kl 0.0004 → 0.0133`, `len ~200-280`으로 안정적 탐색하며 **`83.0% → 87.6%`** 수직 상승 (`GSM8K +8.5%p`, `Judge +6.5%p`).
   * **Round 2 (`+400 steps`)**: `[T3]` 조건 계산 풀이는 완치했으나, 백과 지식 데이터 부재 속 좁은 태스크 편중 RL이 계속되며 **`KMMLU`가 `34.8% → 30.8%` (`-4.0%p`)**로 하락해 평균 `84.3%`로 후퇴(`kl ~0.0012` 정체). → **검증 최고점인 `Round 1 (87.6%)`을 최종 모델로 확정(Early Stopping)**.

---

## 5. 최종 통합 벤치마크 결과 (`vLLM 0.34.0`, `temperature=0.0`)

*(평가셋: `kuotient/gsm8k-ko` 200문항, `HAERAE-HUB/KMMLU` 5과목 250문항, `skt/kobest_v1 copa` 250문항, `preference-collection-ko-full` Unseen 200문항 + `T1~T4` 정성 진단)*

### 5.1 전체 모델 리더보드 (`vs 7B 평균` 순)

| 구분 | Model | Ko-GSM8K | KMMLU | KoBEST-COPA | Ko-Judge | **vs 7B 평균** | TPS (Batch) | TPS (4-diag) | 측정 GPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher** | `Qwen/Qwen2.5-7B-Instruct` | 70.5% | 47.2% | 92.4% | 82.5% | **100.0%** | 636.5 | 38.5 | L4 |
| **차세대 4B** | `Qwen/Qwen3-4B-Instruct-2507` | 66.5% | 44.4% | 89.6% | 82.0% | **96.2%** | 879.6 | 64.3 | L4 |
| **🥇 GRPO R1 (BF16)** | **`orthia/qwen2.5-5.15b-grpo`** | **62.0%** | 34.8% | **78.0%** | **86.0%** | **87.6%** | *4784.2* | - | G4 |
| **🏆 4-bit 밸런스** | **`orthia/qwen2.5-5.15b-soup2575-AWQ`** | **57.0%** | **35.2%** | 76.4% | **82.5%** | **84.5%** | **892.7** | **64.9** | L4 |
| GRPO R2 (BF16) | `orthia/qwen2.5-5.15b-grpo-r2` | 61.0% | 30.8% | 76.8% | 84.5% | 84.3% | *4803.4* | - | G4 |
| 2차 S2 (4-bit) | `orthia/qwen2.5-5.15b-kd-stage2-AWQ` | 54.0% | **36.8%** | 72.8% | 83.0% | 83.5% | 909.6 | 71.1 | L4 |
| **공식 3B** | `Qwen/Qwen2.5-3B-Instruct` | 51.0% | 39.2% | 86.4% | 69.5% | **83.3%** | 1328.4 | 71.6 | L4 |
| **🥈 4-bit 수리/판사** | **`orthia/qwen2.5-5.15b-grpo-AWQ`** | **58.0%** | 31.6% | 74.0% | **85.5%** | **83.2%** | *5052.8* | - | G4 |
| Soup 25:75 (BF16) | `orthia/qwen2.5-5.15b-soup2575` | 53.5% | 36.4% | 76.4% | 79.5% | 83.0% | - | - | L4 |
| 2차 S1 (4-bit) | `orthia/qwen2.5-5.15b-kd-stage1-AWQ` | 57.0% | 31.6% | 77.6% | 82.0% | 82.8% | 1061.2 | 65.8 | L4 |
| 2차 S2 (BF16) | `orthia/qwen2.5-5.15b-kd-stage2` | 53.5% | 36.4% | 76.0% | 78.5% | 82.6% | 809.6 | 75.8 | L4 |
| 2차 S1 (BF16) | `orthia/qwen2.5-5.15b-kd-stage1` | 55.0% | 33.2% | 77.6% | 80.0% | 82.3% | 808.7 | 47.0 | L4 |
| Soup 50:50 (BF16) | `5.15b-soup-5050` *(로컬 실험)* | 56.5% | 31.6% | 76.8% | 81.5% | 82.3% | 809.6 | 67.6 | L4 |
| **판사 3B** | `Unbabel/M-Prometheus-3B` | 46.0% | 33.2% | 78.4% | **86.0%** | **81.2%** | 1331.9 | 70.9 | L4 |
| 1차 (BF16) | `orthia/qwen2.5-3.66b-kd-stage2` | 9.0% | 18.0% | 48.8% | 53.5% | 42.1% | 1320.7 | 89.8 | L4 |
| 1차 (4-bit) | `orthia/qwen2.5-3.66b-kd-stage2-AWQ` | 1.5% | 19.6% | 11.2% | 48.0% | 28.5% | 1823.2 | 117.5 | L4 |

> **⚠️ TPS 참고**: `L4 (24GB)`와 `G4 (95GB Blackwell)`은 GPU 아키텍처가 달라 *기울임체*로 표시된 G4 TPS는 L4 TPS와 직접 비교할 수 없습니다. 동일 L4 기준 `5.15B AWQ`는 원본 `7B` 대비 배치 약 `1.40~1.67배`, 단일 약 `1.69~1.85배` 빠릅니다.

### 5.2 정성 진단(`T1~T4`) 단계별 변화 요약

| 테스트 유형 | `5.15B-pruned` (증류 전) | `Stage 1 / 2 (AWQ)` | `Soup 25:75 (AWQ)` | `GRPO R1` / `R2 (BF16)` |
| :--- | :--- | :--- | :--- | :--- |
| **T1 (1박 5만원 × 3일)** | ⚠️ 정답 + 중국어 누출 | ✅ 정답 | ✅ 정답 | ✅ R1 / ✅ R2 정답 |
| **T2 (월 5만 vs 건당 2천원×40)** | ✅ 정답 | ⚠️ S1 혼동 / ✅ S2 | ✅ 정답 | ✅ R1 / ✅ R2 정답 |
| **T3 (기본 2h 3천 + 초과 10분 500, 총 5h)** | ❌ `(10분*500원)` 오답 | ❌ AWQ 계산 실수 | ✅ **완벽 정답 (`12,000원`)** | ⚠️ R1 2h차감 누락 / ✅ **R2 완벽 정답** |
| **T4 (문서에 없는 감마 요금제 거절)** | ❌ 추측 환각 + 중국어 누출 | ✅ 거절 | ✅ 거절 | ✅ R1 / ✅ R2 완벽 거절 |

---

## 6. 최종 결론 및 배포 모델 선택 가이드

1. **최고 성능이 필요할 때 (`16GB+ VRAM` / BF16)**:
   * **`orthia/qwen2.5-5.15b-grpo`** (`vs 7B 87.6%`, `Ko-GSM8K 62.0%`, `Ko-Judge 86.0%`)
   * `GRPO` 한 사이클만으로 수리(`+8.5%p`)와 판사(`+6.5%p`)가 폭발적으로 상승해 **한국어 판사에서 원본 7B(`82.5%`)를 추월**.
2. **로컬 `8GB VRAM` GPU 실전 배포 추천 (AWQ 4-bit, `~4.3 GB`)**:
   * **범용 밸런스형**: **`orthia/qwen2.5-5.15b-soup2575-AWQ`** (`vs 7B 84.5%`, `Qwen2.5-3B`·`M-Prometheus-3B` 종합 추월, `T1~T4` 4/4 완벽)
   * **수리·판사 특화형**: **`orthia/qwen2.5-5.15b-grpo-AWQ`** (`Ko-GSM8K 58.0%`, **`Ko-Judge 85.5%`로 4-bit 상태에서도 7B 추월**)

```bash
# 로컬 8GB GPU 서빙 예시 (vLLM)
vllm serve orthia/qwen2.5-5.15b-soup2575-AWQ \
  --dtype auto --max-model-len 4096 --max-num-seqs 8 \
  --gpu-memory-utilization 0.82 --enforce-eager
```
