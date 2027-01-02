# Heuristic Learning 走路模擬

在 Gymnasium `Walker2d-v5`（MuJoCo 雙足機器人）上，用**程式碼策略**走路和跑步：不訓練神經網路，也不用梯度。

方法參考翁家翌的 [Learning Beyond Gradients](https://github.com/Trinkle23897/learning-beyond-gradients) 和 [Beating Neural Nets](https://github.com/Trinkle23897/beating-neural-nets)。程式為重新實作。EnvPool 內建他的 Walker2d 策略，開發時沒有讀它的原始碼，只拿公布的分數作參考。

## 結果

| 策略 | 說明 | 種子 | 平均分 | 最低 | 速度 m/s | 跌倒 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `cpg_warpfb@walk` | 走路，目標 1.3 m/s | holdout | 2349 | 2337 | 1.35 | 0/50 |
| `cpg_warpfb` | 跑步，追求最大 reward | holdout | 5909 | 5891 | 4.91 | 0/50 |
| `mpc` | 跑步＋線上規劃（需動力學模型） | holdout | 6125 | 6048 | 5.13 | 0/50 |
| `cpg` | 最初的時鐘版 | holdout | 1955 | 1771 | 0.96 | 0/50 |
| `fsm` | 事件驅動狀態機（放棄） | holdout | 3221 | 1993 | 2.50 | 28/50 |

holdout 是 50 個搜尋從未用過的種子（1000–1049），每局最多 1000 步（8 秒）。

走路步態的品質（同樣 50 個 holdout 種子）：

| | 舊版（拖腳滑行） | 現在 |
| --- | ---: | ---: |
| 步幅（落地時兩腳距離） | 0.04 m | 0.38 m |
| 著地腳打滑 | 0.98 m/s | 0.31 m/s |
| 騰空時間 | 1.2% | 0.7% |
| 出力（動作平方平均） | 0.47 | 0.22 |

走路版的 reward 不高是預期的：環境獎勵速度，而它刻意只走 1.35 m/s。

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

`cpg_warpfb@walk` 是同一份程式、另一組參數，目標是約 1.3 m/s、步幅大、腳不打滑、不騰空、左右交替、軀幹直立、少出力。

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
