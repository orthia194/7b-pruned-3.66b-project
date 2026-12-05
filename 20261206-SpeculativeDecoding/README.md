# ⚡ LLM 경량화·최적화 시리즈 2탄 (중간 점검): 한국어 특화 초경량 Speculative Decoding (Route 1 완료)

> **1탄 요약**: `Qwen2.5-7B-Instruct` → SwiGLU FFN Width-Only 프루닝(`5.15B`) + Full-Vocab KD + Model Soup + GRPO + AWQ  
> **2탄 목표**: 1탄에서 구축한 **`orthia/qwen2.5-5.15b-soup2575-AWQ`**(로컬 8GB 타겟) 및 **`orthia/qwen2.5-5.15b-grpo`** / **`Qwen2.5-7B-Instruct`**의 **품질 손실 없이** 단일 요청 추론 속도(`Batch=1 TPS`)를 극대화하는 한국어 전용 Draft 구축.

현재 **Route 1 (Standalone 초경량 한국어 Draft 모델: `8L` & `12L`)** 구축 및 `vLLM 0.34.0` 실측 벤치마크까지 완료했으며, 이후 **Route 2 (`EAGLE-3` 1-Layer Speculator)** 및 **전체 벤치마크(`eval_one.py`) 최종 무손실 검증**을 이어서 진행할 예정입니다.

---

## 1. 공개 자산 목록 (Hugging Face `orthia`, All Public)

* **한국어 On-Policy 롤아웃 데이터셋**: `orthia/qwen2.5-5.15b-sd-onpolicy-ko-26k`  
  (`5.15B-soup2575` & `5.15B-grpo`가 직접 생성한 한국어 일반·지식·독해·수리 CoT·판사 추론 ~26k)
* **8층 초경량 한국어 Draft (AWQ 타겟 속도 최적화)**: `orthia/qwen2.5-draft-8L-ko`  
  (전체 `255.5M` / 본체 `119.3M`, `vocab_size=152,064`)
* **12층 밸런스 한국어 Draft (BF16/7B 타겟 가속 최적화)**: `orthia/qwen2.5-draft-12L-ko`  
  (전체 `315.2M` / 본체 `178.9M`, `vocab_size=152,064`)

---

## 2. 핵심 엔지니어링 발견: 왜 기성 `0.5B`는 `AWQ`에서 빨라지지 않았나?

본격 학습 전 `vLLM 0.34.0`(`G4` GPU, `Batch=1`) 스모크 테스트에서 기성 `Qwen2.5-0.5B-Instruct`를 `152,064` 어휘로 패딩해 붙여본 결과, 두 타겟 사이에 극명한 차이가 나타났습니다.

| 조합 (`K=5`, `CUDA Graph ON`) | Base TPS | Spec TPS | Speedup | Acceptance Rate ($\tau$) |
| :--- | :---: | :---: | :---: | :---: |
| `5.15B-GRPO (BF16)` + 기성 `0.5B (24L)` | 135.1 tok/s (`7.4ms`) | 227.2 tok/s (`4.4ms`) | **1.681x** | 51.5% (`3.57 / 6`) |
| `5.15B-soup2575-AWQ` + 기성 `0.5B (24L)` | 289.9 tok/s (`3.5ms`) | 297.8 tok/s (`3.4ms`) | **1.027x** | 47.3% (`3.37 / 6`) |

* **원인 분석 (메모리 대역폭 & 레이어 수 병목)**:
  * 기성 `0.5B (BF16)`은 가중치(`~1.0GB`)와 **24개 레이어** 실행 비용으로 1스텝당 **`~1.45ms`**가 소요됩니다.
  * `K=5`로 초안을 5번 돌리면 Draft만 `7.25ms`가 드는데, 이미 4-bit로 경량화된 `5.15B-AWQ`는 본체 1스텝이 **`3.45ms`**로 매우 빨라 Draft 비용이 Target 검증 이득을 상쇄해 버렸습니다.
  * 또한 `enforce_eager=True` 상태에서는 24층 × 5스텝 커널 런치 오버헤드로 속도가 역전(`0.82x ~ 0.99x`)되므로, Speculative Decoding 실측 시 **`enforce_eager=False` (CUDA Graph)**가 필수임을 확인했습니다.
  * `K=5 → K=3` 단축과 `FP8` 적용만으로도 기성 `24L`의 AWQ 속도가 `1.027x → 1.229x` (`352.2 tok/s`)까지 개선되었으나, **`24L` 구조상 한국어 증류를 75%까지 올려도 AWQ 물리적 상한은 `~1.40x`에 머문다**는 계산이 도출되었습니다.

---

## 3. Route 1 구축 파이프라인: 다이어트 + 한국어 On-Policy `AdaSPEC` 증류

### 3.1 어휘 호환 패딩 (`151,936 → 152,064`)
* `Qwen2.5-0.5B`의 `tie_word_embeddings=True`를 유지한 채 `resize_token_embeddings(152064)` 확장.
* 추가된 128행(`151,936..152,063`)은 평균 임베딩 초기화 대신 기존 미사용 패딩 슬롯(`151,665..151,792`) 가중치를 복사해 더미 토큰 logit을 억제(`실어휘 max 20.50 vs 더미 -0.72`, 원본 구간 logit 오차 `0.000000`).

### 3.2 Block Influence(BI) 기반 레이어 다이어트 (`24L → 12L / 8L`)
한국어 On-Policy 샘플 256건에서 레이어별 입출력 코사인 변화량($BI_i = 1 - \mathbb{E}[\cos(h_{\text{in}}, h_{\text{out}})]$)을 측정해 핵심 층을 우선 보존했습니다.
* **측정 특징**: 초반 특징 추출층(`L0: 0.9575`, `L1~6: 0.106~0.199`)과 후반 출력 정렬층(`L16: 0.1180`, `L22: 0.1188`, `L23: 0.3818`)의 중요도가 압도적으로 높고 중간층(`L9~14, L18, L21`)은 변화량이 작음(`0.059~0.070`).
* **선별된 12L (`178.9M` 본체, `0.72ms/step`)**: `[0, 1, 2, 3, 4, 5, 6, 7, 15, 16, 22, 23]`
* **선별된 8L (`119.3M` 본체, `0.49ms/step`)**: `[0, 1, 2, 3, 4, 16, 22, 23]`

### 3.3 Dual-Teacher Online Full-Vocab KD + `AdaSPEC` 2단계 증류
`soup2575`와 `grpo` 두 타겟 모두에서 망각 없이 높은 수락률을 내기 위해, 매 옵티마이저 스텝마다 두 Teacher의 마이크로배치를 교차 투입했습니다 (`26k` On-Policy 데이터, `152,064` 어휘 청크 KL + gradient checkpointing).

1. **Stage 1 (`90% Forward KL (T=1.0) + 10% CE`, `1.5 ep`, `LR=1.5e-4`)**:
   * `12L`: Val Top-1 일치율 `4.8% → 81.26%` (`soup 80.39% / grpo 82.13%`)
   * `8L`: Val Top-1 일치율 `1.2% → 77.75%` (`soup 76.84% / grpo 78.67%`)
2. **Stage 2 (`AdaSPEC` 선택적 토큰 필터링, `100% Forward KL (T=1.0)`, `1.0 ep`, `LR=5e-5`)**:
   * Stage 1 모델을 Reference 판별기로 고정해, 작은 Draft가 맞히기 불가능한 상위 25% 고난도 토큰의 손실 가중치를 `0.1`로 낮추고 학습 가능한 75% 토큰(`1.0`)에 분포 정렬 집중.
   * `12L`: Val Top-1 `80.81% → 81.25%`, 실측 수락률 추가 상승 (`AWQ +1.2%p`, `GRPO +1.6%p`)
   * `8L`: Val Top-1 `77.28% → 77.89%`, 실측 수락률 상승 (`AWQ 49.8% → 50.4%`)

---

## 4. 실측 벤치마크 결과 (`vLLM 0.34.0`, `G4` GPU, `Batch=1`, `CUDA Graph ON`)

*(평가: 한국어 종합 20문항 — 상식·요약·수리 CoT·판사 비교·논리·JSON·파이썬 코딩, `max_tokens=256`, `temperature=0.0`)*

| Target 모델 | Draft 구성 | K | Single TPS (`ms/tok`) | **가속 배수** | Acceptance Rate ($\tau$) | 포지션별 수락률 (`p0~pK-1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`5.15B-soup2575-AWQ`** | Baseline (단독) | - | 290.0 (`3.45ms`) | 1.000x | - | - |
| *(4-bit 로컬 타겟)* | 기성 `0.5B (24L)` | 3 | 360.0 (`2.78ms`) | 1.244x | 60.8% (`2.82 / 4`) | `75% / 59% / 48%` |
| | `12L AdaSPEC` | 3 | 443.0 (`2.26ms`) | 1.527x | **56.5%** (`2.70 / 4`) | `72% / 55% / 43%` |
| | `8L Stage 1` | 3 | 466.2 (`2.15ms`) | 1.608x | 49.8% (`2.50 / 4`) | `67% / 48% / 35%` |
| | `8L AdaSPEC` | 3 | 460.8 (`2.17ms`) | 1.589x | 50.3% (`2.51 / 4`) | `67% / 48% / 36%` |
| | **`8L AdaSPEC + FP8`** | **3** | **473.2 (`2.11ms`)** | **1.632x** | 50.4% (`2.51 / 4`) | `67% / 48% / 36%` |
| **`5.15B-grpo`** | Baseline (단독) | - | 135.2 (`7.39ms`) | 1.000x | - | - |
| *(16-bit BF16 타겟)* | **`12L AdaSPEC`** | **5** | **289.2 (`3.46ms`)** | **2.139x** | **50.4%** (`3.52 / 6`) | `76% / 59% / 47% / 38% / 32%` |
| | `8L AdaSPEC` | 5 | 278.8 (`3.59ms`) | 2.062x | 41.9% (`3.10 / 6`) | `70% / 51% / 38% / 29% / 23%` |
| **`Qwen2.5-7B-Instruct`** | Baseline (단독) | - | 92.4 (`10.82ms`) | 1.000x | - | - |
| *(원본 16-bit 타겟)* | **`12L AdaSPEC`** | **5** | **183.1 (`5.46ms`)** | **1.981x** | 34.6% (`2.73 / 6`) | `61% / 42% / 29% / 23% / 18%` |
| | `8L AdaSPEC` | 5 | 182.3 (`5.49ms`) | 1.973x | 31.2% (`2.56 / 6`) | `57% / 39% / 27% / 20% / 14%` |

### 🔍 핵심 해석
1. **16-bit 모델을 4-bit 속도로 가속 (`2.14x`)**: `5.15B-grpo (BF16)` + `12L AdaSPEC` 조합이 `289.2 tok/s`를 기록해, **16-bit 원본 정밀도를 유지한 채 4-bit AWQ 단독 추론 속도(`290.0 tok/s`)와 동급**에 도달했습니다.
2. **4-bit AWQ 타겟에서도 `1.63x` 돌파**: 기성 `0.5B (K=5)` 기준 `1.027x`로 정체되던 `5.15B-AWQ`를 `8L + FP8 + K=3` 조합으로 `473.2 tok/s (1.632x)`까지 끌어올렸습니다.
3. **범용성 입증**: 학습 데이터에 포함되지 않은 원본 `Qwen2.5-7B-Instruct`에서도 별도 튜닝 없이 `1.98x` 가속을 확인했습니다.

---

## 5. `vLLM` 사용 예시

```python
from vllm import LLM, SamplingParams

# 1) 4-bit AWQ 타겟 가속 (8L + FP8, K=3 추천)
llm = LLM(
    model="orthia/qwen2.5-5.15b-soup2575-AWQ",
    speculative_config={
        "method": "draft_model",
        "model": "orthia/qwen2.5-draft-8L-ko",
        "quantization": "fp8",
        "num_speculative_tokens": 3,
    },
)

# 2) 16-bit BF16 타겟 가속 (12L, K=5 추천)
# llm = LLM(
#     model="orthia/qwen2.5-5.15b-grpo",
#     speculative_config={
#         "method": "draft_model",
#         "model": "orthia/qwen2.5-draft-12L-ko",
#         "num_speculative_tokens": 5,
#     },
# )
