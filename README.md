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
