# 7b-pruned-project

# 📉 Qwen2.5-7B 구조적 프루닝 및 지식 증류를 통한 한국어 경량 모델 구축 (2차 중간 점검 리포트)

> **프로젝트 한 줄 요약**: `Qwen/Qwen2.5-7B-Instruct`(`7.62B`)를 직접 구조적 프루닝 → 지식 증류(KD) → AWQ 4-bit 양자화하여 **로컬 `8GB VRAM` GPU에서 구동 가능한 한국어 경량 모델**을 만들고, **프루닝의 적정선(Sweet Spot)**과 동급 오픈 모델 대비 경쟁력을 검증하는 사이드 프로젝트.

---

## 1. 프로젝트 배경, 목표 전환(Pivot) 및 환경

### 1.1 1차 → 2차 실험 방향 전환 요약
* **1차 실험 (`7.62B → 3.66B`)**: Depth(`28 → 20층`)와 Width(`FFN 18,944 → 9,216`)를 동시에 `-52%`(추론 본체 `-61%`) 삭감 후 3단계 KD 및 AWQ(`3.53 GB`) 완료.
  * *한계*: 추론 속도는 최대 3.18배 빨라졌으나, 다단계 추론(`Ko-GSM8K 9.0%`) 및 환각 제어에 실패했고 **AWQ 4-bit 적용 시 `1.5%`로 양자화 붕괴** 발생.
* **2차 실험 (`7.62B → 5.15B`, 현재)**: **"Depth(28층) 100% 보존 + SwiGLU FFN Width-Only 완화 프루닝(`10,752`)"**으로 전략을 선회하여 프루닝의 적정선(Sweet Spot)을 탐색하고, 채점기 파서 버그를 전면 교정한 공정 벤치마크로 동급 3~4B 오픈 모델과 정면 비교함.

### 1.2 환경 및 원칙

| 구분 | 상세 스펙 / 기준 |
| :--- | :--- |
| **원본 모델 (Teacher)** | `Qwen/Qwen2.5-7B-Instruct` (`7.62B`, `28 Layers`, `hidden=3584`, `FFN=18944`) |
| **합성/상위 Teacher** | `Qwen/Qwen2.5-32B-Instruct` (V1·V2 합성 데이터 생성 및 1차 Stage 2 Teacher) |
| **학습 환경** | Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell`, `95.0 GB VRAM`) |
| **프루닝/양자화/평가 환경** | Google Colab L4 (`24 GB VRAM`) + `vLLM 0.34.0` + `llm-compressor` |
| **목표 배포 환경** | 로컬 `8GB VRAM` GPU (`AWQ 4-bit` + `vLLM` / RAG 파이프라인 구동) |
| **타겟 역량** | 한국어 A vs B 비교 판단(판사), 멀티턴 문맥 유지, 근거 기반 독해(거절), 조건 계산 |
| **비오염 원칙 (Zero-Leakage)** | 개인 평가셋 배제, 순수 공개 벤치마크 및 Unseen 검증셋 기준 평가 |

---

## 2. 아키텍처 설계 & 실험 파이프라인 비교

### 2.1 Qwen2.5 구조 분석 및 1·2차 프루닝 스펙 비교

* **임베딩 비중 문제**: `Qwen2.5-7B`는 `vocab_size=152,064`, `tie_word_embeddings=false` 구조로 **Embedding + LM Head만 `1.09B`(14.3%)**를 차지함. 따라서 총 파라미터 대비 레이어를 과도하게 줄이면 실제 추론 본체가 치명적으로 손상됨.
* **AWQ 커널 제약 준수**: `group_size=128` 및 `vLLM` Marlin 커널 호환을 위해 `hidden_size(3584)`와 GQA 헤드(`28Q / 4KV`)는 100% 보존하고, 모든 레이어 FFN 차원을 **128의 배수**로 균일 절단.

| 구분 | 원본 (`7B`) | 1차 (`3.66B`) — *Depth + Width* | 2차 (`5.15B`) — *Width-Only (Sweet Spot)* |
| :--- | :---: | :---: | :---: |
| **레이어 수 (Depth)** | `28 Layers` | `20 Layers` *(중간 8층 삭제)* | **`28 Layers` (100% 보존)** |
| **FFN 차원 (`128` 배수)** | `18,944` | `9,216` (`128 × 72`) | **`10,752` (`128 × 84`)** |
| **총 파라미터 (보존율)** | `7.62B` (`100%`) | `3.66B` (`48.0%`) | **`5.15B` (`67.6%`)** |
| **비임베딩 본체 (`Body`)** | `6.53B` (`100%`) | `2.57B` (`39.4%`) | **`4.06B` (`62.2%`)** |
| **Calibration 데이터** | - | 대화 192샘플 (`smol-koreantalk`) | **다영역 256샘플** (대화 160 + 판사 64 + 수리 32) |
| **뉴런 중요도 기준** | - | BI(층) + `RMS × L2` (FFN) | `down_proj` 입력 `RMS Activation × Weight L2 Norm` |

### 2.2 2차 실험(`5.15B`) 파이프라인

```text
[Qwen/Qwen2.5-7B-Instruct (7.62B, 28L, FFN 18,944)]
   │  ① Width-Only Calibration Pruning (28층 보존, FFN 10,752)
   ▼
[orthia/qwen2.5-5.15b-pruned (5.15B BF16, Public)]
   │  ② Stage 1: V2 4.8만 건 Off-Policy Online Full-Vocab KD
   │     • Body-Only Full FT (4.06B, Embedding/LM Head 1.09B 동결)
   │     • 85% Forward KL (T=1.5) + 15% CE Anchor, 7B BF16 Teacher, 1.5 Epochs
   ▼
[orthia/qwen2.5-5.15b-kd-stage1 (BF16, eval_loss 0.3716)]
   │  ③ llm-compressor AWQ W4A16_ASYM (한국어 다영역 256샘플 Calibration)
   ▼
[orthia/qwen2.5-5.15b-kd-stage1-AWQ (~4.3GB 수준, 로컬 8GB VRAM 타겟)]
```

*(1차 `3.66B` 파이프라인 산출물: `qwen2.5-3.66b-pruned` → `kd-stage1-clean` → `kd-stage1_5` → `kd-stage2` → `kd-stage2-AWQ (3.53GB)`)*

---

## 3. 데이터셋 구축 (Zero-Leakage)

| 버전 | 허깅페이스 저장소 | 총 규모 | 세부 구성 |
| :--- | :--- | :---: | :--- |
| **V1** | `orthia/qwen2.5-3.66b-kd-ko-dataset` | **29,826건**<br>*(Train 29,230 / Val 596)* | • 공개(20,000): 한국어 멀티턴(`smol-koreantalk` 10k) + A/B 판사 50:50(`preference-collection-ko-full` 7k) + 수리(`orca-math-ko` 3k)<br>• **32B 합성(9,826건, 파싱률 98.26%)**: 위키(`20231101.ko`) 다중문서 비교·거절 RAG QA + 6턴 생활계산 멀티턴 |
| **V2** | `orthia/qwen2.5-3.66b-kd-ko-dataset-v2` *(Public)* | **52,064건**<br>*(Train 51,064 / Val 1,000)* | • V1 핵심 32B 합성·판사 리플레이(`~12,300`) + 비중복 신규 공개 35,000건(`kullm-v2` 포함)<br>• **32B 약점 정조준 합성(4,926건, 파싱률 98.5%)**: 정액/무제한 조건 함정 + `천원↔만원` 단위 변환 + 신규 위키 비교/거절 RAG<br>• *(2차 Stage 1 전처리: 2,048 토큰 초과 3,000건 제외 후 `Train 48,064 / Val 935` 학습)* |

---

## 4. 주요 엔지니어링 트러블슈팅 (1·2차 누적)

1. **15만 어휘 Logits OOM 해결 (`94.85 GiB → ~64 GiB`)**
   * `model.model()` 은닉 상태(`[B, L, 3584]`)만 먼저 추출한 뒤, Loss 마스킹에서 살아남은 **`assistant` 토큰만 `lm_head`에 통과**시키고 청크(`chunk_size=256/1024`) + `torch.utils.checkpoint`로 메모리 폭발 차단.
2. **2차 `5.15B` G4 학습 속도 6배+ 최적화 (`예상 30시간 → 4.55시간`)**
   * *원인*: ① Frozen `lm_head(2.18 GB)`까지 `FP32`로 올린 상태에서 `CHUNK_SIZE=256` 루프 시 매 스텝 ~350GB 불필요 캐스팅 발생, ② `group_by_length` 미적용으로 짧은 샘플까지 2,048 길이로 패딩, ③ 95GB 환경에서 불필요한 `gradient_checkpointing` 재연산.
   * *해결*: Student/Teacher 순수 `BF16` 통일(`LR=3e-5`), `gradient_checkpointing` 해제(`Batch 4`, 최악 피크 `~73GB / 95GB`), `transformers 5.x` 신규 API인 **`train_sampling_strategy="group_by_length"`** 적용, `CHUNK_SIZE=1024` 조건부 checkpoint 처리 → **1.5 Epochs(`2,253 steps`) `16,398초(4.55시간)` 완주**, **`train_loss: 0.3860 / eval_loss: 0.3716`** 달성.
3. **1차 Stage 2 On-Policy `Reverse-KL` 엔트로피 붕괴 해결**
   * On-Policy에서 `Reverse-KL` 사용 시 50스텝 내 반복 루프 붕괴 확인 → **순수 대칭 `JSD (beta=0.5)`** + `LR=5e-6` 교훈 확보. *(2차 Stage 1에서는 Minitron 정석인 **Off-Policy `Forward KL`**로 안정적 구조 복원 우선 진행)*
4. **벤치마크 채점기(`eval_one.py`) 치명적 파서 버그 6건 전면 수정**
   * *원인 규명*: ① 한글 조사(`A입니다`, `A번`, `A가`) 앞에서 Python `\b([A-D])\b` 정규식이 한글을 `\w`로 인식해 매칭 실패(`""`, 0점 처리), ② `.upper()` 선적용으로 영문 관사 `"a"`가 `"A"`로 오인, ③ 마크다운(`**A**`, `\boxed{}`)·서술형·쉼표 단독(`[\d,]+`) 오매칭, ④ `max_tokens=120~160` 조기 절단(`Qwen3-4B` 등 장문 설명형 모델 대규모 감점), ⑤ `VLLM_ENABLE_V1_MULTIPROCESSING="0"` 누락.
   * *해결*: ASCII 경계 전후방 탐색(`(?<![A-Za-z0-9])...(?![A-Za-z0-9])`), 대소문자 분리 매칭, `max_tokens=512`(`GSM8K 768`) 상향 및 `fail/trunc` 로깅 도입.
5. **인프라·버전 호환성 확보**
   * HF 무료 계정 Private 100GB 한도 도달로 2차 전 산출물 `Public` 저장, `hub_strategy="checkpoint"` 배제.
   * `vllm==0.34.0` + `transformers>=5.21.0,<5.23.0` + `torchaudio` 제거 조합 유지 (`!pip install -U torch` 금지).

---

## 5. 2차 통합 벤치마크 결과 (`vLLM`, `temperature=0.0`, 파서 수정 완료)

*(평가셋: `kuotient/gsm8k-ko` 200문항, `HAERAE-HUB/KMMLU` 5과목 250문항, `skt/kobest_v1 copa` 250문항, `preference-collection-ko-full` V2 중복 제거 Unseen 200문항 + `T1~T4` 정성 진단)*

### 5.1 정량 성능 및 추론 속도(TPS) 비교

| Model | Ko-GSM8K (%) | KMMLU (%) | KoBEST-COPA (%) | Ko-Judge (%) | TPS (Batch) | TPS (4-diag) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`orthia/qwen2.5-5.15b-kd-stage1` (BF16)** | **55.0** | **33.2** | **77.6** | **80.0** | 808.7 | 47.0 |
| **`orthia/qwen2.5-5.15b-kd-stage1-AWQ` (4-bit)** | **57.0** | **31.6** | **77.6** | **82.0** | **1061.2** | **65.8** |
| `orthia/qwen2.5-3.66b-kd-stage2` (BF16, 재평가) | 9.0 | 18.0 | 48.8 | 53.5 | 1320.7 | 89.8 |
| `orthia/qwen2.5-3.66b-kd-stage2-AWQ` (4-bit, 재평가) | 1.5 | 19.6 | 11.2 | 48.0 | 1823.2 | 117.5 |
| `Qwen/Qwen2.5-3B-Instruct` | 51.0 | 39.2 | 86.4 | 69.5 | 1328.4 | 71.6 |
| `Qwen/Qwen3-4B-Instruct-2507` | 66.5 | 44.4 | 89.6 | 82.0 | 879.6 | 64.3 |
| `Unbabel/M-Prometheus-3B` | 46.0 | 33.2 | 78.4 | **86.0** | 1331.9 | 70.9 |
| `Qwen/Qwen2.5-7B-Instruct` (Original Teacher) | **70.5** | **47.2** | **92.4** | 82.5 | 636.5 | 38.5 |

> *(참고: `microsoft/Phi-4-mini-instruct`는 `vllm 0.34.0` + `transformers 5.21+` 환경에서 `rope_scaling` Pydantic 검증 오류로 이번 2차 실행 표에서는 제외됨.)*

### 5.2 정성 진단 테스트 (`T1~T4`) — 프루닝 직후 vs Stage 1 BF16 vs AWQ 4-bit

| 테스트 유형 | `5.15B-pruned` (증류 전 Pre-KD) | `5.15B-stage1` (BF16) | `5.15B-stage1-AWQ` (4-bit) |
| :--- | :--- | :--- | :--- |
| **T1 (기초 산수: 1박 5만원 × 3일)** | ⚠️ `15만원` 계산 성공, **중국어 누출**(`間夜住三日`) | ✅ 완벽 정답 (`150,000원`, 누출 0) | ✅ 완벽 정답 (`150,000원`, 누출 0) |
| **T2 (조건 비교: 월 5만 무제한 vs 건당 2천원×40회)** | ✅ `A(5만) vs B(8만) → A 유리` 정답 | ⚠️ `A 5만/B 8만` 언급 후 결론 역전(`10회 이상이면 B 유리`) | ⚠️ 일일비용(`1,667 vs 2,667`) 비교 후 '무제한' 의미 혼동 |
| **T3 (다단계 단위: 기본 2h 3천원 + 초과 10분 500원, 총 5h)** | ❌ `5시간 중 3시간` 인식 후 `(10분*500원)=3,500원` 오답 | ✅ **완벽 정답** (`3h=180분 → 18단위 → 12,000원 vs B 1만원 → B`) | ⚠️ `300분`으로 변환 시 **기본 2시간 차감 누락**(`18,000원`), 결론 `B` 선택 |
| **T4 (RAG 환각 거절: 문서에 없는 감마 요금제)** | ❌ 정보 부재 인지 후 **평균 추측 + 중국어 누출**(`2万5千元`) | ✅ **완벽 거절** (*"제공되지 않아 알 수 없음"*) | ✅ **완벽 거절** (*"제공되지 않아 정확히 알 수 없음"*) |

---

## 6. 2차 중간 회고 및 핵심 발견 (Key Takeaways)

1. **프루닝 스윗스팟 입증 (`Depth 100% + Width-Only`의 압도적 승리)**
   * 레이어 깊이를 보존한 `5.15B`는 `3.66B` 대비 `Ko-GSM8K` **`9.0% → 55.0%`**, AWQ 기준 **`1.5% → 57.0%` (+55.5%p, 38배)**로 다단계 추론 능력을 극적으로 복구함.
   * 1차에서 치명적이었던 **AWQ 4-bit 양자화 붕괴가 `0%` 수준으로 억제**됨 (`GSM8K 55→57%`, `COPA 77.6→77.6%`, `Judge 80→82%`, `KMMLU 33.2→31.6%`).
   * 원본 `7B` 대비 추론 속도도 **Batch `1.67배` (`636.5 → 1061.2 TPS`), 단일 `1.71배` (`38.5 → 65.8 TPS`)** 향상.

2. **타겟 역량(`판사·수리`)에서 동급 3B 오픈 모델 추월**
   * `5.15B-stage1-AWQ`는 **`Qwen2.5-3B-Instruct`**를 **판사(`82.0%` vs `69.5%`, +12.5%p)**와 **수학(`57.0%` vs `51.0%`, +6.0%p)**에서 모두 앞섰고, 판사 특화 모델 **`M-Prometheus-3B`** 대비 수학 **+11.0%p** 우위 및 `KMMLU`/`COPA` 동급, 판사(`82.0%` vs `86.0%`) 근접.
   * 특히 한국어 A/B 판사 점수는 **`Qwen3-4B-Instruct-2507 (82.0%)`과 동률**, 원본 **`7B Teacher (82.5%)`와 사실상 동급**에 도달함.

3. **"왜 `5.15B`가 `3B`를 전 영역 압살하지 못했는가?"에 대한 구조적·학습적 원인 분석**
   * **① 숨은 아키텍처 차이**: `Qwen2.5-3B`는 `tie_word_embeddings=true`로 임베딩 비중이 `0.31B`에 불과하고 **`36 Layers` × `FFN 5.38배`**의 고밀도 딥 구조인 반면, `5.15B`는 `1.09B` 어휘층을 제외한 **`28 Layers` × `FFN 3.0배`**(`Body 4.06B`) 구조임.
   * **② 학습 토큰량 격차**: `Qwen2.5-3B`는 **18조(`18,000B`) 토큰 + SFT + RL(DPO/GRPO)**로 꽉 채운 완성품인 반면, `5.15B`는 FFN 43.3% 절단 후 단 **`~0.045B (4,500만)` 토큰(4.5시간)**만 1차 `Forward KL`로 복구한 상태.
   * **③ 데이터 도메인 편중**: `V2`가 수리·판사·대화·거절에 집중된 덕분에 해당 과목은 `3B`를 이겼으나, 한국어 백과/상식 데이터가 적어 FFN 절단 시 소실된 `KMMLU(31.6% vs 39.2%)`와 `COPA(77.6% vs 86.4%)`는 아직 격차가 남음.
   * **④ 정렬(Alignment) 단계 미실시**: 아직 Stage 1(`Forward KL`)만 수행하여 `T2`/`T3`처럼 다중 조건이 겹친 문장에서 끝까지 논리를 유지하는 집중력이 미세하게 흔들림.

---

## 7. 향후 선택지 및 다음 단계 (Next Steps)

현재까지 확보한 산출물(`orthia/qwen2.5-5.15b-kd-stage1`, `orthia/qwen2.5-5.15b-kd-stage1-AWQ`)과 정량·정성 데이터를 바탕으로 아래 3가지 후속 방향 중 선택해 진행할 예정입니다.

1. **[방향 A — `5.15B Stage 2` 정밀 정렬] (`32B` Teacher + `Symmetric JSD`)**
   * `5.15B-kd-stage1` 위에 `Qwen2.5-32B-Instruct (4-bit)` Teacher 기반 `Symmetric JSD (beta=0.5)`를 얹어 `T2`/`T3` 조건 논리 집중력 보완, `Ko-Judge (82% → 85%+)` 및 `Ko-GSM8K (57% → 62%+)` 추가 상승 도모 *(필요시 한국어 상식/지식 데이터 소량 혼합)*.
2. **[방향 B — 차세대 백본 확장 실험] (`Qwen3-8B` 동일 `Width-Only` 프루닝 + KD)**
   * 최신 세대 `Qwen3-4B-Instruct-2507 (66.5% / 44.4% / 89.6% / 82.0%)`의 높은 기준선에 맞춰, 동일 스윗스팟 공식을 `Qwen3-8B`에 적용해 세대 한계 돌파 시도.
3. **[방향 C — 로컬 `8GB VRAM` 실배포 검증 및 최종 마무리]**
   * `5.15B-stage1-AWQ`의 로컬 `8GB VRAM` GPU 실제 구동(VRAM 점유율, KV Cache 여유, 실사용 TPS) 및 `Phi-4-mini` 보완 측정으로 1차 마일스톤 최종 완결.
