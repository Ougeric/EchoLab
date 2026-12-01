# EchoLab

基于 GUES 提取的糖尿病视网膜病变分级在线适应实验项目。

当前基线只训练 VAE，分类器冻结；目标标签仅用于计分。每个 batch 更新一次，完整目标数据流只经过一遍。

已记录的 DDR → APTOS 复现结果：ACC 76.160568%、QWK 81.851423%。这是 2026-11-30 的既有 GPU 验证记录，并非每次打开项目后重新运行的结果。完整协议、依赖和运行命令见 [REPRODUCTION.txt](REPRODUCTION.txt)，数值对照与源码校验值见 [reports/baseline](reports/baseline)。

源码、配置、环境版本和小型结果摘要纳入 Git。数据、源模型权重和大型训练输出保存在本地，按 REPRODUCTION.txt 的外部路径准备；从 GitHub 克隆源码不包含这些外部资源。

## 版本管理

- `main`：已验证的 GUES 基线。
- `baseline/gues-v1`：固定基线分支，后续实验不移动它。
- `exp/phase-v1`：频域相位一致性实验。
- 记录运行时实际使用的提交编号、完整配置、随机种子和结果路径；失败实验也保留记录。

普通克隆使用 `git`。当前受限工作区的 `.git` 不可写，版本元数据保存在被忽略的 `.git-local/`，使用 `bash git-local` 执行相同命令。进入项目根目录后：

```bash
bash git-local status
bash git-local log --oneline --decorate --graph --all
bash git-local diff baseline/gues-v1 exp/phase-v1
```

切换版本前先提交需要保留的修改。从基线新建查看分支不会删除实验分支：

```bash
bash git-local switch -c inspect/baseline baseline/gues-v1
bash git-local switch exp/phase-v1
```

在实验分支上撤销最近一次普通提交，可用 `bash git-local revert HEAD`，它会保留原提交和撤销记录。

## 相位一致性实验

`exp/phase-v1` 增加了可关闭的频域相位损失，默认 `FREQUENCY.PHASE_WEIGHT=0.0` 完全跳过 FFT。方法、运行命令和局限见 [docs/PHASE_EXPERIMENT.md](docs/PHASE_EXPERIMENT.md)。

每次训练保存 `config.yml`、`run.json`（代码版本、是否有未提交修改、源码和输入校验值、环境）、`metrics.json` 和预测。输出目录必须为空，重复运行使用新的目录名；现有记录不会被覆盖。
