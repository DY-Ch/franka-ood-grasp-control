# ECE 276C 受控基準實驗計畫

目標是讓 Classical Impedance、Direct RL 與 Residual RL 在相同的物理致動能力和測試回合下比較，同時保留各自的控制策略。共用致動、配對訓練、checkpoint/resume 與統一評估流程已實作。最新執行狀態與命令見[執行說明](controlled_benchmark_execution.md)。本次不執行 Direct RL 訓練。[基準設定](../results/controlled_benchmark/config.json)

## 舊比較的公平性問題

- 歷史比較已配對物體樣本，但 Classical Impedance 與 Direct RL 的名義閉合上限為 35 N，Residual RL 則可由 17.5 N 基準加上最多 52.5 N 修正，合計達 70 N。舊評估的動作飽和率無法確認限位保護後的施力或雙指接觸力。部分歷史結果也缺少 checkpoint 雜湊，舊版 Direct RL 訓練是否啟用重力補償仍無法完整確認。[歷史結果](../results/README.md)
- 現行手臂路徑先依各自的動作尺度換算力矩，再加入模型重力補償和選用的關節速度阻尼，最後依實體關節上限裁切。獨立 Classical 與 Residual 環境沿用 10% 的手臂尺度預設，Direct RL 入口可另設尺度和阻尼。Classical 控制器本身含笛卡兒與關節速度阻尼，Panda 場景則已將內建位置驅動的剛度與阻尼設為零。[致動路徑](../scripts/franka_impedance/envs/direct_rl_env.py) · [阻抗控制器](../scripts/franka_impedance/controllers/cartesian_impedance.py) · [場景設定](../scripts/franka_impedance/cfg/grasp_scene_cfg.py)
- 現行 Residual 先把有號基準夾爪施力加上學習修正，再依合力方向轉回正規化命令。獨立 Classical 與 Direct RL 走 20 N 張開及預設 35 N 閉合的映射，Residual 路徑採 1.05 N 張開及 17.5 N 閉合的基準尺度。環境依雙指的預測剩餘行程縮放命令，可選主動煞車，最後由共用介面將命令裁切到實體上限，並只送到耦合雙指中的主動指關節。[殘差合成](../scripts/franka_impedance/controllers/residual_effort.py) · [手指保護](../scripts/franka_impedance/envs/direct_rl_env.py) · [致動裁切](../scripts/franka_impedance/controllers/effort_control.py)
- 舊訓練的物體分布與樣本預算不一致。現行兩個 RL 入口共用 PPO 建構器，但部分超參數設定不同。Direct RL 與 Residual RL 也使用不同的抓取獎勵分支，Residual RL 另加入殘差懲罰。[Direct 訓練入口](../scripts/train_direct_rl.py) · [Residual 訓練入口](../scripts/train_residual_rl.py) · [抓取獎勵](../scripts/franka_impedance/envs/grasp_rewards.py) · [殘差懲罰](../scripts/franka_impedance/envs/residual_rl_env.py)

## Phase 1 共用致動模式

- 在 `eval_cartesian_impedance.py`、`eval_direct_rl.py`、`eval_residual_rl.py`、`train_direct_rl.py` 或 `train_residual_rl.py` 加上 **`--controlled-benchmark`** 即可啟用。預設沿用歷史致動映射。訓練設定與評估指標會記錄 `controlled_benchmark`。評估入口的旗標設定共用致動模式；兩個 PPO 訓練入口則同時載入 manifest 的配對訓練參數。新的 `eval_controlled_benchmark.py` 統一處理配對、ON/OFF、OOD 與彙整。
- 對每個手臂關節，先形成控制力矩（Residual 包含基準與學習修正），加入模型重力補償，並計入阻尼後，再將**總命令**裁切至該關節施力上限的 **±50%**，隨即送到致動器。此模式固定停用額外的環境關節速度阻尼，古典阻抗控制器內部的阻尼保留。若總命令飽和，重力補償也會受限。
- 主動指關節命令先限制在 **−35 N（閉合）至 +20 N（張開）**。Residual 的基準與學習修正先以牛頓合成，再用同一組上下限及雙指預測行程保護。保護依兩指中較小的預測剩餘行程，在距限位 **2 mm** 內逐步降低命令，預測使用 **兩個控制步**。三種方法皆停用額外主動煞車。送出前再次裁切到共用命令上限與 Panda 實體上限的交集。[共用環境](../scripts/franka_impedance/envs/direct_rl_env.py) · [致動器介面](../scripts/franka_impedance/controllers/effort_control.py)
- 舊 checkpoint 的觀測與動作維度相容。重現歷史設定時，沿用原設定及不帶旗標的模式。若明確使用旗標載入舊權重，輸出代表新致動映射下的試驗。配對基準仍使用全新訓練的權重。

## 共用物理與成功判定

共用 **120 Hz** 控制頻率，每個控制步使用 **8 個 Newton 子步**，評估逾時 **12 秒（1,440 步）**。方塊最低角連續 **0.5 秒**離桌至少 **0.10 m** 即達幾何成功。主要指標為接觸驗證成功，要求同一段期間每指的方塊法向接觸力都 **大於 0.5 N**。回合在幾何成功或逾時時結束。

## 配對 PPO 訓練提案

Direct RL 與 Residual RL 都從頭訓練。每回合均勻抽樣方塊質量 **0.7–1.5 kg**、摩擦係數 **0.06–0.22**。初次試驗採種子 **42**、**64** 個平行環境、每次更新每環境收集 **128** 步，共 **300** 次 PPO 更新與 **2,457,600** 筆環境轉移。每回合最長 **12 秒**。

在科學上適合的範圍內對齊 PPO 超參數與任務獎勵，保留古典阻抗先驗、學習殘差及各方法的觀測與動作表示。兩種方法依共同的累計轉移里程碑存檔及評估，包含 **2,457,600** 筆的配對預算終點，以比較樣本效率。續訓沿用累計轉移數。

## 評估實驗

| 條件 | 質量（kg） | 摩擦係數 |
| --- | --- | --- |
| Nominal | 0.1–0.5 | 0.20–0.80 |
| Hard | 0.5–1.3 | 0.08–0.25 |
| Extreme | 0.8–1.6 | 0.05–0.18 |
| Held-out | 1.7–2.1 | 0.025–0.045 |
| Mass shift（僅質量 OOD） | 1.7–2.1 | 0.06–0.22 |
| Friction shift（僅摩擦 OOD） | 0.7–1.5 | 0.025–0.045 |

- **A. 配對控制器比較**　以條件、種子、環境及回合索引配對，使三種方法使用相同的樣本。四種條件皆回報接觸驗證與幾何成功率、裁切後送出的逐關節手臂力矩與主動指施力，以及各指的方塊法向接觸力。
- **B. 未知物體屬性的穩健性**　初期維持方塊形狀，策略不接收質量或摩擦係數。宣稱 held-out 的屬性，其抽樣範圍須與訓練範圍完全不相交。單一屬性偏移另行標記。Nominal 的摩擦仍重疊，Hard 和 Extreme 的兩項屬性皆有重疊，因此這三組不能稱為完全分布外。其他物體形狀留待後續。
- **C. Residual ON/OFF 消融**　兩組載入同一份 Residual RL checkpoint。ON 啟用學習修正，OFF 將所有學習修正歸零。兩組共用相同的古典阻抗基準、施力上限及測試回合，另列獨立 Classical Impedance 作為參照。
- **D. 延長 Direct RL 訓練**　兩種 RL 先在 **2,457,600** 筆轉移時比較，再從本次全新 Direct RL 的 checkpoint 繼續訓練至累計 **2 倍（600 次更新，4,915,200 筆）**及 **4 倍（1,200 次更新，9,830,400 筆）**。在共同里程碑用同一評估流程評估所有已儲存的 checkpoint。舊的 1,100 次更新 checkpoint 僅供歷史參考。

## 原實作順序與最新對照

1. **先驗證 Phase 1。** 張量測試與三種控制路徑的 Newton runtime smoke 已通過；實際 Panda 施力上限為前四軸 87 Nm、後三軸 12 Nm、主動指 70 N，共用命令上限為其手臂 50% 與夾爪 −35/+20 N。
2. **再定義訓練與評估規格。** PPO、任務獎勵、殘差正則化、checkpoint 里程碑、held-out 與單一屬性分布、種子、回合數、環境數及施力統計方式已納入 manifest 與執行說明。
3. **實作並驗證後再收集資料。** reward parity、gate timing、OFF 歸零、checkpoint 累計計數與配對檢查已具備 regression tests。真實 Residual checkpoint 載入與 resume 已通過。完整 Residual 訓練與 A–C 中不依賴新 Direct 權重的部分依最新結果目錄追蹤；Direct 訓練與 D 不在本次執行範圍。

實作與驗證已擴充至統一評估、ON/OFF、OOD、回歸測試及真實 Newton/RSL-RL checkpoint 檢查。正式評估採種子 123、456、789，每種條件每個種子 32 回合、32 個平行環境；以實際 episode properties 與 canonical draws 驗證配對。Direct 訓練與依賴新 Direct checkpoint 的比較留給後續。[基準目錄](../results/controlled_benchmark/README.md)
