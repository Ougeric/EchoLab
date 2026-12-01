# 第一项实验：频域相位一致性

## 研究假设

GUES 生成图像改变外观时，加入相位一致性约束可能减少结构变化，并改善跨域 DR 分级。这是需要验证的假设。相位保持并不保证病灶形态完全不变：仅改变振幅的模糊也能消除细节。本模块没有显式估计设备风格，也没有对齐源域振幅。

## 实现

- 保留 VAE、显著图监督、混合系数、分类器冻结和一遍在线更新协议。
- 从同一次训练前向取得最终图像 `mixed = 0.8*x + 0.2*reconstruction`；不额外运行 VAE。
- 反归一化 RGB，不裁剪像素，在 float32 下逐通道计算全谱 FFT。
- 排除直流项，原图非直流振幅小于 `max(EPS, MIN_RELATIVE_AMPLITUDE * 原图最大非直流振幅)` 的频点不参与。
- 原图分支停止梯度；有效频点完全由原图决定。预测频点的低振幅只做分母数值保护，不移除该频点。
- 每个样本/通道计算有效频点的 `1-cos(相位差)` 均值，然后对 batch/通道平均。用复数单位向量内积计算，避免相位跳变。无有效频点时该通道贡献零。
- 总损失：原 GUES 损失 + `FREQUENCY.PHASE_WEIGHT * phase_loss`。
- 权重为零时完全跳过 FFT，不添加前向、随机采样或损失项。

配置默认值：`PHASE_WEIGHT=0.0`、`EPS=1e-6`、`MIN_RELATIVE_AMPLITUDE=1e-3`。示例配置权重 0.1 仅是探索起点，未按目标测试标签选择。

`FFT_DEVICE=auto` 根据硬件和编译 CUDA 版本选择 FFT 设备。当前 PyTorch 1.13.0+cu117 / RTX 4090 环境实测多个 FFT 尺寸均出现 CUFFT_INTERNAL_ERROR，与 [PyTorch 已有问题](https://github.com/pytorch/pytorch/issues/88038)一致。旧 CUDA（<11.8）与 Ada 或更新 GPU 的组合使用可微 CPU FFT，再把标量损失传回 GPU；梯度仍传回 GPU 上的 VAE，分类器和 VAE 继续使用 GPU。无需更换原基线环境，也不填充或修改图像尺寸。其他 CUDA 环境默认在 GPU 计算 FFT。可显式设为 `cpu` 或 `cuda`，实际设备记录在 run.json；强制 cuda 不会掩盖运行错误。

## 开始一次实验

先提交代码、检查工作区干净，再运行。以下命令在项目根目录执行；GPU 编号根据服务器空闲情况选择。原始数据和源权重需要按 REPRODUCTION.txt 准备。

```bash
bash git-local status
bash git-local rev-parse HEAD

# 关闭模块的对照。run01 已存在时改为 run02，不覆盖目录。
PYTHONDONTWRITEBYTECODE=1 ../GUES/.runtime/envs/gues/bin/python train_gues.py \
  --config_file configs/uda_gdrbench_B.yml \
  MODEL.DEVICE_ID 6 FREQUENCY.PHASE_WEIGHT 0.0 \
  OUTPUT_DIR outputs/ddr2aptos/phase_off/seed1234/run01

# 开启模块；除相位项外使用相同数据、seed、batch 和增强协议。
PYTHONDONTWRITEBYTECODE=1 ../GUES/.runtime/envs/gues/bin/python train_gues.py \
  --config_file configs/experiments/ddr2aptos_phase.yml \
  MODEL.DEVICE_ID 6 \
  OUTPUT_DIR outputs/ddr2aptos/phase_w0p1/seed1234/run01
```

`run.json` 的 git_commit 才是运行源码的版本，后续添加实验报告可能产生新的提交。git_dirty=true 表示运行时还有未提交修改；源码 SHA256 可核查，但应先提交再做正式实验。

## 验证

```bash
PYTHONDONTWRITEBYTECODE=1 ../GUES/.runtime/envs/gues/bin/python -m unittest discover -s tests -v

PYTHONDONTWRITEBYTECODE=1 ../GUES/.runtime/envs/gues/bin/python tools/verify_gues.py \
  --implementation echolab --gpu 6 --phase-weight 0.0 \
  --output-dir outputs/phase_v1/disabled/run01

PYTHONDONTWRITEBYTECODE=1 ../GUES/.runtime/envs/gues/bin/python tools/verify_gues.py \
  --implementation echolab --gpu 6 --phase-weight 0.1 \
  --output-dir outputs/phase_v1/enabled/run01
```

检查关闭模块与原基线的样本顺序、输入、初始 VAE、分类器、logits 和最终指标；检查开启模块时梯度有限、分类器权重不变且无梯度、相位损失正常。一次权重、一次 seed 的结果不证明方法优越，也不用于选择最优测试参数。

## 保存与恢复

基线：`baseline/gues-v1` 分支及 `baseline-gues-v1` 标签。实验：`exp/phase-v1`。已有历史见 `bash git-local log --oneline --decorate --graph --all`。

先提交未保存的修改，再从基线创建查看分支：`bash git-local switch -c inspect/baseline baseline-gues-v1`。返回实验：`bash git-local switch exp/phase-v1`。只撤销最近一次普通修改：在实验分支执行 `bash git-local revert HEAD`。

已配置 GitHub 写入认证后，使用下列命令将基线、标签及实验分支一起推送；不强制改写远程历史：

```bash
bash git-local push --atomic origin main baseline/gues-v1 exp/phase-v1 refs/tags/baseline-gues-v1
```

GitHub 连接器的 Contents 写权限与本地 Git 认证是两条独立通道。连接器返回 403 时需要修复 GitHub App 的仓库写入授权；HTTPS Git 提示 Username 则需要在服务器终端配置认证。不要把 Token 或私钥写入代码或聊天。
