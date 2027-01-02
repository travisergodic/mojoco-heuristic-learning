# Heuristic Learning：走路與無人機競速

用程式碼策略解 MuJoCo 控制任務，不訓練神經網路，也不用梯度。兩個任務：

- [雙足走路和跑步](#雙足走路)（`hl_walker/`）
- [無人機競速](#無人機競速)（`hl_race/`）

# 雙足走路

在 Gymnasium `Walker2d-v5`（MuJoCo 雙足機器人）上，用**程式碼策略**走路和跑步：不訓練神經網路，也不用梯度。

方法參考翁家翌的 [Learning Beyond Gradients](https://github.com/Trinkle23897/learning-beyond-gradients) 和 [Beating Neural Nets](https://github.com/Trinkle23897/beating-neural-nets)。程式為重新實作。EnvPool 內建他的 Walker2d 策略，開發時沒有讀它的原始碼，只拿公布的分數作參考。

## 結果

| 策略 | 說明 | 種子 | 平均分 | 最低 | 速度 m/s | 跌倒 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `cpg_warpfb@walk` | 走路，目標 1.3 m/s | holdout | 2376 | 2365 | 1.38 | 0/50 |
| `cpg_warpfb` | 跑步，追求最大 reward | holdout | 5909 | 5891 | 4.91 | 0/50 |
| `mpc` | 跑步＋線上規劃（需動力學模型） | holdout | 6125 | 6048 | 5.13 | 0/50 |
| `cpg` | 最初的時鐘版 | holdout | 1955 | 1771 | 0.96 | 0/50 |
| `fsm` | 事件驅動狀態機（放棄） | holdout | 3221 | 1993 | 2.50 | 28/50 |

holdout 是 50 個搜尋從未用過的種子（1000–1049），每局最多 1000 步（8 秒）。

影片：[走路](results/walk.mp4)、[跑步](results/run.mp4)

![樣本效率](results/sample_efficiency.png)

參考分數：他公布的 Walker2d-v5 heuristic 為 7406.50，SAC 為 6955.86（EnvPool、256 個種子）。種子、環境實作和 MuJoCo 版本都不同，只能看量級。**本專案目前低於這兩者。**

## 使用

```bash
pip install -e '.[test]'
pytest tests
python -m hl_walker.evaluate cpg_warpfb --split holdout --no-log   # 重現分數
python -m hl_walker.diagnose cpg_warpfb@walk                       # 步態數據
MUJOCO_GL=egl python -m hl_walker.diagnose cpg_warpfb@walk --video walk.mp4
python -m hl_walker.search cpg_warpfb --gens 60 --horizon 500      # 調參（只用 dev 種子）
python -m hl_walker.report                                         # 重畫曲線
```

## 策略怎麼走

`cpg_warpfb` 每步只做四件事，全部只用公開觀測：

1. **時鐘**：左右腿差半個週期，決定髖、膝、踝的目標角
2. **觸地校正**：用關節角推算腳底高度，看到落地就把時鐘往實際步伐拉
3. **平衡回饋**：依軀幹傾角、角速度和前進速度修正目標角，支撐腿另有一組髖修正
4. **PD 控制**：把關節拉向目標角

`cpg_warpfb@walk` 是同一份程式、另一組參數，目標是約 1.3 m/s、不騰空、左右交替、少出力。

`mpc` 在 `cpg_warpfb` 上加線上規劃：每步在自己的 MuJoCo 模型裡比較 12 組修正，往前看約 0.9 秒，選最好的執行。分數比純步態高約 3.7%，代價是需要機器人的動力學模型，計算量也大得多。

## 對應他的設計

| 他的做法 | 這裡 |
| --- | --- |
| 更新程式碼，不更新網路權重 | `hl_walker/policies/`，每個版本加一個機制 |
| dev／holdout／audit 種子分開 | `envs.py`；`ledger.py` 拒絕在 dev 以外調參，audit 尚未使用 |
| 失敗也留下的 `trials.jsonl` | `results/trials.jsonl`、`summary.csv` |
| 先看失敗模式再改 | `diagnose.py`：觸地、騰空、飽和、跌倒前狀態、影片 |
| 結構改動和調參分開 | 帳本的 `change` 欄位，另跑同預算對照組 |
| CPG → 諧波 → residual MPC | `cpg.py` → `mpc.py` |
| 簡化與回歸測試 | 移除無效機制；`tests/` |

迭代過程與失敗方向見 [docs/iteration_notes.md](docs/iteration_notes.md)。

# 無人機競速

在慕尼黑工業大學的 [lsy_drone_racing](https://github.com/learnsyslab/lsy_drone_racing)（Crazyflie 穿越 4 道門，共過門 5 次）上，用同一套方法飛 level 2。level 2 是課程競賽用的難度：門和柱子隨機偏移，飛到 0.7 m 內才看得到真實位置，機身重量也會變。

## 結果

| 計畫 | 場景 | 成功率 | 平均時間 |
| --- | --- | ---: | ---: |
| `race3`（快） | level 2，audit 200 局 | 76.5% | 4.48 s |
| `race3` | level 2，官方 `sim.py` 100 局 | 77% | 4.51 s |
| `safe3`（穩） | level 2，audit 200 局 | 79.5% | 4.74 s |
| `safe3` | level 2，官方 `sim.py` 100 局 | 82% | 4.72 s |
| `race3` | level 0、1，各 64 局 | 100% | 4.43、4.41 s |
| 線上規劃＋`safe3` 的控制參數 | level 3（隨機賽道），holdout 200 局 | 63% | 6.30 s |

時間只計成功的局，和官方計分相同。audit 是調參從未用過的種子，全程只用一次。

官方排行榜（2026-12-09 版）以 20 局計分，成功率至少 50%。當時第 1 名是 3.34 s／80%，第 7 名 4.29 s／65%，第 8 名 4.58 s／50%。`race3` 的 4.5 s 落在第 7、8 名之間，**離前三名還有 0.6 秒以上**。種子和局數不同，也沒有實際提交，只能看量級。

影片（半速）：[race.mp4](results/race/race.mp4)

![各版本的時間與成功率](results/race/progress.png)

## 使用

它需要較舊的 MuJoCo（< 3.11），請另開虛擬環境。

```bash
pip install -e '.[race,test]'
pytest tests/test_race.py
python -m hl_race.evaluate race3 --split audit --no-log      # 重現分數
python -m hl_race.diagnose race3                             # 在哪裡、撞到什麼
MUJOCO_GL=egl python -m hl_race.diagnose race3 --video race.mp4 --seed 3
python -m hl_race.search race3 --save new --minutes 15       # 調參
python -m hl_race.online safe3 --no-log                      # level 3
python -m hl_race.official race3 --repo PATH_TO_lsy_drone_racing   # 官方 sim.py
```

要在官方專案裡使用，把 `hl_race/controller.py` 設為控制器，並設定 `env.control_mode = "state"`。

## 策略怎麼飛

計畫是每次過門一個節點（時間、位置、速度、加速度），寫在**門自己的座標系**裡，門移動時節點就跟著走。每步做四件事，只用公開觀測：

1. 依目前已知的門位置，用五次多項式把參考軌跡接到下一個節點
2. 軌跡太靠近柱子或門框時，平滑地繞開
3. 機身落後或偏重時，放慢參考軌跡的時鐘
4. 算出需要的推力方向和角速度，同時在線估計實際推重比

節點的初稿由質點模型規劃，再和控制參數一起在模擬器裡用 CMA-ES 調整。

## 對應他的設計

| 他的做法 | 這裡 |
| --- | --- |
| 先探測環境再寫策略 | 量出姿態反應、推力上限、看門距離，決定改用 `state` 模式 |
| 先看失敗模式再改結構 | `diagnose.py`：撞到什麼、第幾道門、當時機身重量 |
| 結構改動和調參分開 | 帳本的 `change` 欄位；轉正機頭另跑同預算對照組，無效就移除 |
| 種子分開 | dev／train 調參，holdout 抓到過擬合（81% → 69%），最後以 audit 定案 |
| 失敗也留下 | `results/race/trials.jsonl`，包括官方腳本的 0/20 |
| 簡化與回歸測試 | 逐項關掉的消融、`tests/test_race.py` |

迭代過程、失敗方向和消融數字見 [docs/race_iteration_notes.md](docs/race_iteration_notes.md)。`hl_race/levels/` 的設定檔來自 lsy_drone_racing（MIT）。
