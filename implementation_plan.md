# 0D Plasma Simulation Implementation Plan

이 문서는 Ar/O2 혼합 가스를 사용하는 0차원(0D) Global Model 플라즈마 시뮬레이션 코드의 구현 계획입니다. 보고서 작성을 위해 수식을 수학적 기호(Symbol)와 LaTeX 포맷으로 자세히 기술했습니다.

## 1. Goal Description
전자 밀도($n_e$), 이온 밀도($n_i$), 중성 입자 밀도($n_n$), 그리고 전자 온도($T_e$) 등의 시간에 따른 변화율을 계산하는 파이썬 기반의 0차원 Global Model 시뮬레이터 개발. 코드는 리눅스 환경에서도 문제없이 실행되도록 작성되며 `scipy.integrate.solve_ivp`를 활용한 상미분방정식(ODE) 솔버로 구성됩니다.

---

## 2. 반응 데이터베이스 (Ar / O2 Plasma Chemistry)

플라즈마 모델의 정확성은 반응 데이터(Reaction Database)에 의존합니다. 주요 데이터 소스로는 **LXCat (Phelps, Biagi, Quantemol 데이터베이스)** 등이 사용되며, 시뮬레이션에 포함될 핵심 반응들은 다음과 같습니다.

### 2.1. Argon (Ar) Reactions
*   **e + Ar $\rightarrow$ e + Ar (Elastic Scattering)**
*   **e + Ar $\rightarrow$ e + Ar$^*$ (Excitation)**: 대표적으로 4s, 4p 등의 메타스테이블(Ar$^m$) 및 여기 상태.
*   **e + Ar $\rightarrow$ 2e + Ar$^+$ (Ionization)**: 기저 상태에서의 이온화.
*   **e + Ar$^*$ $\rightarrow$ 2e + Ar$^+$ (Stepwise Ionization)**: 여기 상태에서의 이온화.
*   **Ar$^*$ + Ar$^*$ $\rightarrow$ e + Ar$^+$ + Ar (Penning Ionization)**
*   **e + Ar$^+$ $\rightarrow$ Ar (Recombination)**: 벽(Wall)에서의 재결합 및 볼륨 내 재결합.

### 2.2. Oxygen (O2) Reactions
산소는 분자 기체로 해리(Dissociation) 및 음이온(Negative ion) 생성이 있어 복잡합니다.
*   **e + O$_2$ $\rightarrow$ e + O$_2$ (Elastic Scattering)**
*   **e + O$_2$ $\rightarrow$ e + O$_2(v)$ (Vibrational / Rotational Excitation)**: 전자 에너지 손실의 주요 원인.
*   **e + O$_2$ $\rightarrow$ e + O$_2^*$ (Electronic Excitation)**: singlet delta ($a^1\Delta_g$), singlet sigma 등.
*   **e + O$_2$ $\rightarrow$ e + O + O (Dissociation)**: 산소 원자 생성.
*   **e + O$_2$ $\rightarrow$ 2e + O$_2^+$ (Ionization)**
*   **e + O$_2$ $\rightarrow$ 2e + O$^+$ + O (Dissociative Ionization)**
*   **e + O$_2$ $\rightarrow$ O$^-$ + O (Dissociative Attachment)**: 음이온 생성 (저온 전자에서 활발).
*   **e + O$^-$ $\rightarrow$ 2e + O (Electron Detachment)**
*   **O$^-$ + O$_2^+$ $\rightarrow$ O + O$_2$ (Ion-Ion Recombination)**
*   **O$^-$ + Ar$^+$ $\rightarrow$ O + Ar (Cross-species Recombination)**
*   **O + Wall $\rightarrow$ 1/2 O$_2$ (Wall Recombination)**

### 고려할 입자(Species) 목록
*   **Electrons**: e
*   **Neutrals/Excited**: Ar, Ar$^*$, O$_2$, O$_2(^1\Delta_g)$, O
*   **Positive Ions**: Ar$^+$, O$_2^+$, O$^+$
*   **Negative Ions**: O$^-$

---

## 3. 지배 방정식 (Governing Equations)

0차원 시뮬레이션(Global Model)은 공간적 치수를 단순화하여 챔버 내부의 공간 평균 밀도 및 온도를 시간에 대한 상미분방정식(ODE)으로 계산합니다. 연속 방정식(연쇄 보존)과 에너지 보존 방정식이 모델의 핵심입니다.

### 3.1. 입자 보존 방정식 (Particle Balance)

임의의 입자종 $X$(전자, 이온, 중성종, 래디컬 등)의 공간 평균 밀도 $n_X$에 대한 시간 변화율은 다음과 같이 주어집니다.

$$ \frac{dn_X}{dt} = \sum_{j} R_{gen,j}^X - \sum_{k} R_{loss,k}^X - \Gamma_{wall}^{X} \left( \frac{A_{eff}}{V} \right) + \frac{Q_X}{V} - \frac{n_X}{\tau_{pump}} $$

**항별 의미 (Definitions):**
*   **$n_X$**: 입자종 $X$의 체적 밀도 ($\text{m}^{-3}$).
*   **$R_{gen,j}^X, R_{loss,k}^X$**: 체적 내에서의 입자 생성 및 소멸 반응률 ($\text{m}^{-3}\text{s}^{-1}$). 두 입자 $A$와 $B$의 충돌 반응에 대해 반응률은 $R = k(T_e) \cdot n_A \cdot n_B$로 계산되며, 반응 속도 상수 $k(T_e)$는 전자 온도 $T_e$의 함수(Arrhenius 형태 등)입니다.
*   **$\Gamma_{wall}^{X}$**: 챔버 벽으로 유실되는 입자의 면적당 선속(Flux, $\text{m}^{-2}\text{s}^{-1}$).
    *   양이온의 경우 원통형 챔버 반경 $R$과 높이 $L$에 대해 가장자리 밀도 비율(edge-to-center ratio) $h_R, h_L$과 보옴 속도(Bohm Velocity) $u_B = \sqrt{\frac{e T_e}{M_i}}$에 의해 결정됩니다. 플럭스는 대략 $\Gamma_{wall}^i \approx u_B \cdot n_i \cdot h_{R,L}$ 와 같은 형태를 띱니다.
*   **$A_{eff}$**: 유효 표면적(Effective surface area), **$V$**: 플라즈마 부피(Volume).
*   **$Q_X$**: 외부 가스 주입량(Flow rate). 단위 변환을 거쳐 입자 유입률(rate of particle inflow)로 환산됩니다.
*   **$\tau_{pump}$**: 진공 펌프에 의한 가스의 체류 시간(Residence time).

### 3.2. 전자 에너지 보존 방정식 (Electron Energy Balance)

플라즈마에서 전자의 단위 체적당 에너지 $\frac{3}{2} n_e e T_e$의 시간별 변화는 가열(Heating)과 냉각(Cooling) 메커니즘의 균형으로 기술됩니다.

$$ \frac{d}{dt} \left( \frac{3}{2} n_e e T_e \right) = \frac{P_{abs}}{V} - P_{coll} - P_{wall} $$

상기 식에서 좌변을 전개하고, $\frac{dn_e}{dt}$를 대입하여 $T_e$에 대한 명시적인 변화율 $\frac{dT_e}{dt}$ 수식을 도출하여 ODE 솔버에 적용합니다.

**항별 의미 (Definitions):**
*   **$T_e$**: 전자의 온도 ($\text{eV}$). 전자 에너지 단위 변환을 위해 기본 전하량 $e$를 곱합니다.
*   **$P_{abs}$**: 외부로부터 플라즈마로 흡수된 총 파워량 (Total absorbed power, $\text{W}$).
*   **$P_{coll}$**: 전자와 중성 기체(또는 이온) 간의 비탄성 충돌(Inelastic collision) 및 탄성 충돌(Elastic collision)에 의해 잃는 단위 체적당 에너지 손실률 ($\text{W} \cdot \text{m}^{-3}$).
    *   $P_{coll} = \sum_{j} (E_{th, j} \cdot k_j(T_e) \cdot n_e \cdot n_{\text{target, } j}) \cdot e$
    *   $E_{th, j}$는 이온화(Ionization), 전자 여기(Excitation), 분자 해리(Dissociation) 등을 일으키는 반응 $j$의 문턱 에너지(Threshold energy, $\text{eV}$).
*   **$P_{wall}$**: 전자가 챔버 벽(Wall)으로 빠져나가며 소모되는 에너지 손실률. 쉬스(Sheath)를 거쳐 벽으로 입사하는 전자 플럭스에 보존되는 에너지를 곱해 계산합니다.
    *   $P_{wall} = \Gamma_{wall}^{e} (\varepsilon_e + \varepsilon_i) \left( \frac{A_{eff}}{V} \right) \cdot e$
    *   $\varepsilon_e$: 전자가 벽에 도달할 때 가지는 평균 운동 에너지 ($\approx 2 T_e$).
    *   $\varepsilon_i$: 이온이 쉬스 전위차 $\Phi_{sheath}$에 의해 가속되어 벽을 때리면서 손실되는 에너지와, 전자가 쉬스 전위를 넘기 위해 극복해야 하는 암실 전압 등의 보정항이 포함됩니다. 통상 쌍극성 확산(Ambipolar diffusion) 가정 하에 쉬스 전위 $\Phi_s = \frac{T_e}{2} \ln \left( \frac{M_i}{2 \pi m_e} \right)$를 사용하여 $\varepsilon_i \approx \frac{T_e}{2} + \Phi_s$로 산출됩니다.

> [!NOTE] 
> 음이온의 온도($T_{-}$), 양이온 및 중성 입자의 가스 온도($T_i, T_g$)는 복잡성을 줄이기 위해 통상 가변 상태가 아닌 고정값(예: $300\text{ K}$)으로 가정하는 경우가 많습니다. 필요할 경우 중성 기체 에너지 보존 방정식을 추가할 수 있습니다.

---

## 4. 파이썬 코드 구조 (Code Architecture)

코드는 객체 지향적으로 구성하여 향후 종 추가나 반응 추가가 쉽도록 설계합니다. Linux 환경 실행을 고려해 CLI에서도 깔끔히 작동하도록 돕습니다.

```text
plasma_sim/
├── main.py               # 시뮬레이션 설정, 실행 및 결과 플롯 엔트리 포인트
├── constants.py          # 물리 상수 (e.g., e, k_B, m_e, M_Ar, M_O2)
├── chemistry.py          # 반응 속도 상수(Rate coefficients) 및 데이터 관리
├── global_model.py       # ODE 방정식 정의 및 SciPy solver 인터페이스
├── reactor.py            # 반응기 크기(Volume, Area), 압력, Flow 등 설계
└── requirements.txt      # 의존성 (scipy, numpy, matplotlib 등)
```

## 5. Verification Plan
*   **단일 가스 테스트**: 먼저 순수 Ar 가스와 순수 O2 가스 조건에서 각각 $T_e$, $n_e$가 5~100 mTorr, 100~1000 W 범위 내에서 문헌 값(예: Lieberman's Principles of Plasma Discharges)과 유사하게 2~5 eV 범위와 $10^{15} \sim 10^{17}$ m$^{-3}$의 전자 밀도로 수렴하는지 확인합니다.
*   **혼합 가스 교차 검증**: Ar/O2 혼합 비율에 따른 산소 해리도 및 O- 음이온 농도의 상대적 거동을 테스트하여 음이온 생성 로직이 잘 동작하는지 검토합니다.

---
## User Review Required
> [!IMPORTANT]
> 1. 시뮬레이션을 구현할 때 반응 속도 상수(Rate Constant)들을 **단순한 Arrhenius 피팅 방정식**으로 사용할지, 아니면 **Cross-section 데이터를 파일로 불러와서 Boltzmann 적분 (EEDF 계산)** 을 통해 구할지 선택해야 합니다. 일반적인 실용 모델은 식별된 Arrhenius 식(혹은 경험적 함수)을 도입하여 계산 속도를 높이는 편입니다.
> 2. **이온 및 중성기체 온도 ($T_{ion}, T_{gas}$)**: 방정식을 포함하여 직접 온도를 풀게(variable) 만들지, 아니면 일정 값(예: 300K ~ 500K)으로 고정(Constant)시킬지 확인해 주시면 설계에 반영하겠습니다.
