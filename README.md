# Heuristic Learning 走路模擬

在 Gymnasium `Walker2d-v5`（MuJoCo）上，用程式碼策略走路：不訓練神經網路、不用梯度。
方法參考翁家翌的 [Learning Beyond Gradients](https://github.com/Trinkle23897/learning-beyond-gradients)。

> 實驗進行中，正式結果會在 holdout 評估後補上。

```bash
pip install -e '.[test]'
pytest tests
python -m hl_walker.evaluate cpg_warpfb --no-log   # 重現分數
python -m hl_walker.diagnose cpg_warpfb            # 看步態
```

## Humanoid-v5（`hl_humanoid`）

17 個關節的人形跑步。同樣沒有神經網路、沒有梯度；設計參考翁家翌 Ant 的路線（節律步態 + PD → 姿態回饋 → 諧波與接觸 → residual MPC）。
最終策略 `launch@lead` 只讀公開觀測，每次決策約 0.1 ms（控制週期 15 ms）。

```bash
python -m hl_humanoid.evaluate launch@lead --split holdout --no-log   # 重現分數
python -m hl_humanoid.stress launch@lead --split audit --episodes 100 # 壓力測試
python -m hl_humanoid.diagnose launch@lead                            # 看步態
python -m hl_humanoid.show launch@lead demo.mp4 --scenario push_any_1.0
```

| 官方環境 | 局數 | 平均 | 最低 | 跌倒 | 速度 |
|---|---|---|---|---|---|
| holdout | 50 | 7113 | 7071 | 0 | 2.16 m/s |
| audit | 100 | 7117 | 7079 | 0 | 2.16 m/s |

怎麼走到這裡（壓力測試欄是各版本在 dev 上的跌倒數，所以只能比較前後趨勢）：

| 版本 | 新增的東西 | dev 平均 | 速度 | 壓力測試跌倒 |
|---|---|---|---|---|
| `cpg` | 左右反相節律 + PD | 653 | 0.14 | |
| `balance` | 軀幹姿態／速度回饋 | 4902 | 0.40 | |
| `harmonic@fast` | 接觸重置、二次諧波、加重速度 | 5699 | 0.80 | 78/112 |
| `harmonic@run3` | 虛擬吊帶課程，從零學跑 | 4679 | 2.20 | |
| `stride@b` | 步幅平均的速度／傾角調節 | 7430 | 2.66 | 111/168 |
| `stride@tough` | 搜尋時隨機推擠與改變環境 | 7167 | 2.19 | 14/280 |
| `stride@swift` | 更大干擾、速度權重 4 倍 | 7110 | 2.16 | 4/280 |
| `launch@lead` | 依初始傾斜決定先跨哪隻腳 | | | 見下 |

虛擬吊帶只是搜尋時的輔助外力，會逐步收到 0；所有列出的分數都沒有它。

### 演示的安全範圍

`results/humanoid/stress_launch@lead_audit.csv`（每項 100 局）與 `limits_launch@lead_audit.csv`（每項 24 局）：

- **零跌倒：** 標準環境、連跑 60 秒（100 局）與 5 分鐘（24 局）、任意方向 1 m/s 推擠、摩擦 0.4–1.5 倍、軀幹 +30% 重、馬達 -10%、上下坡 2 度、感測雜訊。
- **偶爾跌倒：** 5 倍初始擾動 3/100、所有輕度干擾同時發生 11/100、上坡 5 度 1/24、1.5 m/s 推擠 6/24、兩倍感測雜訊 2/24。
- **不要演示：** 2 m/s 推擠、下坡 5 度、馬達 -20%、摩擦 2.5 倍，幾乎必跌。

### 沒有成功的嘗試

- Residual MPC：沒有閉迴路尾段時 8 組設定全部跌倒；補上尾段後 4 組有 3 組站得住，但比即時慢 10 倍以上，未採用。
- 搜尋起步姿態（`launch@swift`）：800 局跌 33 次，原本是 36 次，沒有實質改善。
- 直接對慢速步態加推擠（`harmonic@fastkick`）：只會變慢，仍然一推就倒。

已知限制：步態是針對這個模型調的；最快的 `stride@b` 有 2.66 m/s，但一受干擾就跌，所以選了較慢但穩的版本。
壓力測試的項目在開發期間就看過（seed 沒有），因此它證明的是這些情況，不是任意情況。
