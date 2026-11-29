# 7b-pruned-3.66b-project

# 📉 Qwen2.5-7B 구조적 프루닝 및 다단계 지식 증류를 통한 3.66B 한국어 경량 모델 구축 (중간 점검 리포트)

> **프로젝트 목표**: `Qwen2.5-7B-Instruct` (7.62B) 모델을 **Structured Pruning + Multi-Stage Knowledge Distillation + AWQ 4-bit 양자화**를 통해 **로컬 8GB VRAM 환경**에서 구동 가능한 `3~4B` 한국어 특화 모델(판사 비교 · 멀티턴 문맥 · RAG 독해)로 경량화하고, 동일 체급 오픈 모델(`Qwen2.5-3B`, `Qwen3-4B`, `Phi-4-mini` 등)과 정량·정성 비교 수행

---

## 1. 프로젝트 배경 및 환경

| 구분 | 상세 스펙 / 기준 |
| :--- | :--- |
| **원본 모델 (Teacher)** | `Qwen/Qwen2.5-7B-Instruct` (`7.62B`, 28 Layers, `hidden=3584`, `FFN=18944`) |
| **증류 상위 선생 모델** | `Qwen/Qwen2.5-32B-Instruct` (합성 데이터 생성 및 Stage 2 4-bit On-Policy Teacher) |
| **학습 환경** | Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell`, `94.97 GiB VRAM`) |
| **목표 배포 환경** | 로컬 `8GB VRAM` GPU (`AWQ 4-bit` + `vLLM` / RAG 파이프라인 동시 구동) |
| **비오염 원칙 (Zero-Leakage)** | 기존 보유 평가셋을 배제한 순수 공개·합성 벤치마크 중심 평가 |

---

## 2. 핵심 아키텍처 설계 & 파이프라인

```text
[Qwen2.5-7B-Instruct (7.62B, 7.32GB+)]
   │  ① 2단계 순차 구조적 프루닝 (Block Influence Depth + SwiGLU FFN Width, 128배수 정렬)
   ▼
[orthia/qwen2.5-3.66b-pruned (3.66B, 7.32GB BF16)]
   │  ② Stage 1: V1 3만 건 Off-Policy Hybrid Logits KD (0.3 CE + 0.7 JSD, 7B Teacher)
   ▼
[orthia/qwen2.5-3.66b-kd-stage1-clean]
   │  ③ Stage 1.5: V2 5.2만 건 약점/체력 보강 KD (0.35 CE + 0.65 JSD, 7B Teacher)
   ▼
[orthia/qwen2.5-3.66b-kd-stage1_5]
   │  ④ Stage 2: 정예 4,500건 50:50 Hybrid GKD (32B 4-bit Teacher, Symmetric JSD)
   ▼
[orthia/qwen2.5-3.66b-kd-stage2 (BF16, 7.32GB)]
   │  ⑤ llm-compressor AWQ W4A16_ASYM 양자화 (group_size=128)
   ▼
[orthia/qwen2.5-3.66b-kd-stage2-AWQ (3.53GB, -51.8%)]
```

### 2.1 Qwen2.5 아키텍처 분석 및 프루닝 설계
* **임베딩 비중 문제 식별**: `Qwen2.5-7B`는 `vocab_size=152,064`, `tie_word_embeddings=false` 구조로 인해 **Embedding + LM Head만 약 `1.09B`(14.3%)**를 차지함. 레이어만 자르는 Depth Pruning 시 3.6B 목표를 맞추려면 28층 중 17층을 제거해야 해 추론 깊이가 치명적으로 손상됨.
* **AWQ 커널 호환성 제약 반영**: AWQ `group_size=128` 및 `vLLM` Marlin 커널 호환을 위해 `hidden_size(3584)`와 GQA Attention 헤드(`28Q / 4KV`)는 100% 보존하고, 모든 레이어에 균일한 **128의 배수** 차원 유지.
* **2단계 순차 Calibration 프루닝** (`smol-koreantalk` 192샘플 Calibration):
  1. **Depth Pruning (`28 → 20 Layers`)**: ShortGPT 방식 **Block Influence(BI)**(층 입출력 코사인 유사도) 측정, 앞단 2층(0, 1)과 뒷단 2층(26, 27) 보호 후 기여도가 낮은 중간 8층 제거.
  2. **Re-calibration & FFN Width Pruning (`18,944 → 9,216`, `128 × 72`)**: 20층 상태에서 신호 흐름 재측정 후 `down_proj` 입력 RMS 활성값 × 가중치 L2 노름 기준으로 뉴런 선별 절단.
* **결과**: `7.62B → 3.66B` (`~52%` 압축, 트랜스포머 본체 `6.53B → 2.57B` 약 `39.4%` 잔존).

---

## 3. 데이터셋 구축 (Zero-Leakage)

| 버전 | 허깅페이스 저장소 | 총 규모 | 세부 구성 |
| :--- | :--- | :---: | :--- |
| **V1** | `orthia/qwen2.5-3.66b-kd-ko-dataset` | **29,826건**<br>*(Train 29,230 / Val 596)* | • 공개(20,000): 한국어 멀티턴(`smol-koreantalk` 10k) + A/B 판사 50:50 균형(`preference-collection-ko-full` 7k) + 수리 문장제(`orca-math-ko` 3k)<br>• **32B 합성(9,826건, 파싱률 98.26%)**: 위키피디아(`20231101.ko`) 다중문서 비교·거절 RAG QA + 6턴 생활계산 멀티턴 |
| **V2** | `orthia/qwen2.5-3.66b-kd-ko-dataset-v2` | **52,064건**<br>*(Train 51,064 / Val 1,000)* | • V1 핵심 32B 합성·판사 리플레이(`~12,300`) + 비중복 신규 공개 35,000건(`kullm-v2` 한국어 지시 포함)<br>• **32B 약점 정조준 합성(4,926건, 파싱률 98.5%)**: 정액/무제한 조건 함정 + `천원↔만원` 단위 변환 + 신규 위키 비교/거절 RAG |

---

## 4. 주요 엔지니어링 트러블슈팅

1. **95GB GPU에서 발생한 15만 어휘 Logits OOM (`94.85 GiB → ~64 GiB` 절감)**
   * *원인*: 전체 시퀀스 `[B, L, 152,064]` Logits 생성 및 청크 루프 내 Autograd 그래프 누적(`chunk_size=512`당 `298 MiB` × 다수 청크).
   * *해결*: **Hidden-State-First** 전략으로 `model.model()`의 은닉 상태(`[B, L, 3584]`)만 추출한 뒤, Loss 마스킹에서 살아남은 **`assistant` 토큰만 `lm_head`를 통과**시키고 청크 계산(`chunk_size=256`)에 `torch.utils.checkpoint`를 적용해 메모리 ~30GB 절감 및 연산 가속.
2. **Stage 2 On-Policy Reverse-KL 엔트로피 붕괴(무한 반복 루프) 해결**
   * *원인*: `75% On-Policy (0.6 Reverse-KL + 0.4 JSD)` + `LR=1.5e-5` 설정 시 50스텝 만에 Mode Collapse 발생 (`+ 100GB = + 100GB = ...` 반복 루프).
   * *해결*: GKD 표준 **순수 대칭 JSD(`beta=0.5`)** 교체, **On:Off 50:50 비율** 조정, **`LR=5e-6` / `T=1.0`** 안정화 및 롤아웃 반복 붕괴 샘플 필터링으로 반복 루프 100% 제거 (`OnPolicy_JSD ~0.10`, `OffPolicy_KD ~0.38`).
3. **Stage 1.5 수렴 검증**
   * `1,596 steps` (1 Epoch) 기준 `train_loss: 0.5040` vs `eval_loss: 0.5101`, `grad_norm: 0.96~1.20`으로 과적합 없이 안정적 수렴 확인.
4. **AWQ 4-bit 압축 결과 (`llm-compressor W4A16_ASYM`)**
   * `7.32 GB (BF16) → 3.53 GB (AWQ)`로 **51.8% 경량화** 달성 (`lm_head` 제외, `V2 validation` 256샘플 Calibration).

---

## 5. 중간 벤치마크 평가 결과 (`vLLM`, `temperature=0.0`)

### 5.1 정량 성능 및 추론 속도(TPS) 비교

| Model | Ko-GSM8K (%) | KMMLU (%) | KoBEST-COPA (%) | Ko-Judge (%) | TPS (Batch) | TPS (4-diag) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `orthia/qwen2.5-3.66b-kd-stage1-clean` | 3.0 | 26.4 | 0.8* | 25.5* | 1438.2 | 71.5 |
| `orthia/qwen2.5-3.66b-kd-stage2` (BF16) | 7.0 | 21.2 | 3.6* | 24.5* | 1456.7 | 89.6 |
| `orthia/qwen2.5-3.66b-kd-stage2-AWQ` | 0.5 | 22.0 | 8.0* | 44.0* | **2094.5** | **113.3** |
| `Qwen/Qwen2.5-3B-Instruct` | 52.5 | 26.0 | 85.6 | 71.0 | 1316.1 | 69.8 |
| `Qwen/Qwen3-4B-Instruct-2507` | **63.0** | 14.0* | 34.0* | 64.0 | 962.3 | 82.1 |
| `microsoft/Phi-4-mini-instruct` | 58.5 | **34.8** | 69.2 | 78.0 | 900.4 | 63.3 |
| `Unbabel/M-Prometheus-3B` | 49.5 | 22.4 | 50.0 | 46.0 | 1317.2 | 80.7 |
| `Qwen/Qwen2.5-7B-Instruct` (Original) | 67.5 | 33.6 | 90.4 | 83.0 | 657.9 | 38.9 |

> **⚠️ 측정 시 발견된 채점기(Parser) 이슈 (`*` 표시 항목)**:
> * `KoBEST-COPA`(0.8%~8.0%) 및 `Ko-Judge`(24.5%), `Qwen3-4B`의 `KMMLU`(14.0%) 등 무작위 확률(25%~50%)보다 비정상적으로 낮게 나온 수치는 `max_tokens=120~160` 길이 제한 절단 또는 `정답: A` 포맷 미준수(서술형 답변)로 인해 정규식 파서가 빈 값(`""`)을 오답 처리한 왜곡이 포함됨. (재측정 시 `max_tokens=512` 및 포맷 추출 보완 예정)

### 5.2 정성 진단 테스트 (`T1~T4`) 요약

| 테스트 유형 | Stage 2 (BF16) | Stage 2 (AWQ 4-bit) | Qwen2.5-3B (공식) |
| :--- | :--- | :--- | :--- |
| **T1 (단순 산수: 1박 5만원 × 3일)** | ✅ `5만원 × 3일 = 15만원` 정답 | ❌ `3박 30만원` 등 환각 발생 | ✅ 정답 |
| **T2 (조건+단위: 월 5만 무제한 vs 건당 2천원×40회)** | ⚠️ `5만` vs `8만` 계산 후 결론 뒤집힘 | ❌ `1년간 144만 / 576만` 붕괴 | ⚠️ 계산 진행 |
| **T3 (다단계 단위: 5시간 초과요금 계산)** | ❌ `2시간*3천원 + 10분*500원` 오답 | ❌ `4500원` 오답 | ⚠️ 시간→분 변환 오류 (`3*500=1500원`) |
| **T4 (RAG 환각 거절: 문서에 없는 감마 요금제)** | ❌ `3만원`으로 환각 | ❌ `3만원` + 엉뚱한 나눗셈 환각 | ✅ **"정보 제공되지 않음"** 완벽 거절 |

---

## 6. 중간 회고 및 핵심 발견 (Key Takeaways)

1. **추론 속도 향상 확인**: 원본 `7B` 대비 `Stage 2 BF16`은 배치 TPS **2.21배**(`657.9 → 1456.7`), `AWQ 4-bit`는 **3.18배**(`2094.5`) 및 단일 스트리밍 기준 **2.91배**(`38.9 → 113.3 tok/s`)의 극적인 추론 속도 개선을 달성함.
2. **과도한 구조적 프루닝(`-52%`)과 소량 KD의 한계**:
   * 임베딩(1.09B) 제외 시 트랜스포머 본체를 `6.53B → 2.57B`로 **약 61% 절단**(8개 층 제거 + FFN 51% 축소)한 상태에서 `~8만 건`(약 `0.08B` 토큰, Minitron 논문 `50B~90B` 토큰의 `~1/1000` 수준)의 증류만으로는 **한국어 유창성은 복원되었으나 다단계 수리·논리(`Ko-GSM8K 7%`) 및 환각 제어 회로는 공식 3B(`52.5%`) 대비 큰 격차**를 보임.
3. **고압축 프루닝 모델의 4-bit 양자화 취약성**:
   * 여유 뉴런(Redundancy)이 절반 이상 제거된 상태에서 `W4A16_ASYM` 4-bit 양자화를 적용하자 `Ko-GSM8K`가 `7.0% → 0.5%`로 급락하며 기본 1단계 산수(`T1`)마저 훼손됨.

---

## 7. 향후 개선 및 실험 계획 (Next Steps)

1. **[1단계 — 벤치마크 채점기 정밀도 보완]**
   * `eval_one.py`의 출력 길이 제한 상향(`max_tokens=512`) 및 서술형·포맷 변형 답변을 정확히 추출하도록 정규식 파서를 개선하여, 기존 `3.66B` 모델군과 `Qwen3-4B` 등의 왜곡 없는 기준 점수를 재확립함.

2. **[2단계 — 아키텍처 전략 피벗: Width-Only 완화 프루닝 (`7.62B → 5.15B`)]**
   * **프루닝 방식 전환 (`Depth+Width -52%` → `Width-Only -32.4%`)**: 다단계 추론 회로 단절을 막기 위해 **트랜스포머 `28 Layers`와 Attention 헤드는 100% 보존**하고, SwiGLU FFN 폭만 `18,944 → 10,752` (`128 × 84`)로 축소하여 전체 `67.6%`(추론 본체 `62.2%`) 파라미터를 확보함.
   * **다영역 Calibration 적용**: 일상 대화(`160`) · A/B 판사(`64`) · 수리 문장제(`32`) 총 `256`개 샘플로 프루닝 단계에서부터 추론·비교 핵심 뉴런을 선별 보호함.
   * **하드웨어 제약(`G4` 확보 난항 → `L4 / A100 40GB`) 대응**:
     * **L4 (24GB)**: `5.15B` Width-Only 프루닝, AWQ 양자화, `vLLM` 벤치마크 평가 수행.
     * **A100 (40GB)**: 기존에 구축 완료한 `V2 5.2만 건` 데이터셋을 재활용하되, `LoRA (r=64)` + `7B BF16` Teacher Logits KD(또는 경량 Full FT)를 적용해 메모리 병목 없이 효율적으로 지식을 복원함.
   * **AWQ 4-bit 양자화 내성 개선**: 여분 뉴런 보존을 통해 `W4A16_ASYM` 양자화 이후에도 계산·추론 정확도 붕괴를 억제하고, **약 `4.33 GB` 수준으로 로컬 `8GB VRAM` 구동 기준 충족**.

3. **[3단계 — 유사 체급 오픈 모델과의 정량·정성 최종 검증]**
   * 보완된 평가 파이프라인에서 `5.15B (BF16 / AWQ)` 모델과 `3.66B` 모델 간의 **프루닝 적정선(Sweet Spot) 트레이드오프**를 정량 입증하고,
   * 유사 체급 경쟁 모델(`Qwen2.5-3B`, `Qwen3-4B`, `Phi-4-mini`, `M-Prometheus-3B`) 대비 **대등하거나 우위에 서는 성능 달성 여부**를 최종 검증함. *(필요 시 최신 세대 `Qwen3-8B` 기반 동일 완화 프루닝 확장 실험으로 추가 상향 여지 탐색)*
