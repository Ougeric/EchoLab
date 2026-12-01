# 已验证的 GUES 基线

本目录存档现有复现证据。保存基线时未修改原有训练源码。

- 历史验证日期：2026-11-30。
- 任务：DDR → APTOS / GDRBench B。
- seed=1234，batch=64，3662 张图，58 个 batch。
- ACC=0.761605679956308，QWK=0.8185142291568579。
- `comparison.json` 是现有 `outputs/verification/comparison.json` 的原样副本。
- `source_manifest.json` 保存纳入基线的原有源码、配置和环境说明的 SHA256。

原版与 EchoLab 的全部类别预测和指标一致；前 57 个 batch 的 logits 逐位一致，最后 14 张有小于 1e-5 的浮点差异。最终 VAE 不逐位相同。详细事实保留在 comparison.json 和 REPRODUCTION.txt 中。

这些是既有 GPU 运行的证据，不代表保存本目录时重新运行了完整训练。数据、预测数组和权重没有上传。
