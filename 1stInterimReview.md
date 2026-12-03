# 7b-pruned-project

# 📉 Qwen2.5-7B 구조적 프루닝 및 다단계 지식 증류를 통한 3.66B 한국어 경량 모델 구축 (중간 점검 리포트)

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
