# Muon 的有限步正交化与外层优化

如果把矩阵更新再向极因子靠近一步，目标函数就会更早降到阈值吗？

本实验使用 Muon 的经验五次多项式。NS4、NS5 分别指四次与五次内迭代。三个例子分别检查首次达标、实际耗时和相同训练字符数下的损失。

* 对二次目标 $f(W)=\|W\|_F^2/2$，从 $\operatorname{diag}(35,12)$ 出发，步长 1，无动量、无衰减、归一化不加稳定项。NS5 首步比 NS4 更接近极因子，但达到 $f\le640$ 用了两步，NS4 用了一步。两种方向都调到长度 $\sqrt2$ 后结论仍成立。可用纯 Python 精确分数核验。
* 在条件数 30 的最小二乘问题上，共同步长 0.02，首达相对损失 $10^{-3}$ 的步数均值从 127.0 降至 120.2，本机首达时间均值从 4.07 增至 4.53 毫秒。
* 在 616,448 参数的字符模型上，每次训练 1,228,800 个目标字符，六个种子的末次验证损失均为 NS5 更低。按种子取 NS5 减 NS4，均值与样本标准差为 −0.01325 ± 0.01410 nat/字符。这些数字依赖模型、学习率和预算。

## 快速核查

实验环境为 Apple M5、macOS arm64、Python 3.12.16。以下命令从工程根目录执行。其他平台建议使用 Python 3.12 和 `requirements.txt`。同平台复现可把安装命令中的文件换为 `requirements-macos-arm64.lock`，它还固定了传递依赖。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_proof.py
python -m unittest discover -v
python verify_matrix.py
python verify_lm.py
python report.py
```

安装依赖后上述核查无需联网。请使用正常模式的 Python，以启用断言。快速测试包括矩阵梯度中心差分、奇异值映射、零与秩亏矩阵、短程求解、因果遮罩、分组、实际更新及配对采样。两项核验器检查随附记录的完整性与一致性。核对原始文件字节还可使用 `shasum -a 256 -c SHA256SUMS`。

`report.py` 默认为随附的 `results/` 生成以下文件，保存在 `generated/`。PDF 图可直接使用，TeX 文件为表体。若只需要矩阵实验，可使用 `--matrix-only`。

| 输出 | 记录来源 |
| --- | --- |
| spectrum.pdf、diag.tex | matrix/fixed.csv |
| bounds.pdf | matrix/bounds.csv |
| trajectories.pdf | matrix/curves.csv |
| length.tex、tuned.tex | matrix/final.csv |
| language.pdf、lm.tex | lm/main.csv、lm/control.csv、lm/run.json |

## 从头运行

矩阵任务与训练任务相互独立。下列命令把新结果写入 `rerun/`，保留随附记录。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python matrix.py pilot
python matrix.py all --out rerun/matrix
python verify_matrix.py --root rerun/matrix
python train.py fetch
python train.py pilot
python train.py run --out rerun/lm
python train.py control --out rerun/lm
python verify_lm.py --root rerun/lm
python report.py --data rerun --out rerun/generated
```

[矩阵实验详解](MATRIX.md) 给出生成分布、秩截断、两个梯度界、配对设计、超参数网格和计时定义。矩阵数据由 NumPy 生成。随附记录涵盖 34 个输入和 8 种变换、72 条界核查轨迹、540 次候选步长试验和 390 条评估轨迹。预算内未达标的情况保留在 final.csv 中。

### 语料与训练

首次 `fetch` 从 [char-rnn 固定提交](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt) 获取 Tiny Shakespeare，保存到 `data/input.txt`。本工程不分发原始语料。也可以手动保存同一文件，或向训练命令传入 `--data` 指定文件。保持原始字节及换行符，SHA-256 应为

```text
86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
```

全长 1,115,394 个 ASCII 字符。按原顺序切成训练 1,003,854、选参 55,770、验证 55,770。按训练段字符排序建立 65 字符词表。评估按连续的 64 个目标切块，每块有一个前导输入，共计 871 块。每段最后不足一块的目标不计入均值。训练段随机有放回地抽窗，样本下标由独立生成器以种子加 100000 生成。

- 模型有三层、四头、宽 128，前馈层宽 512。隐藏层 12 个矩阵含 589,824 个参数，其余 26,624 个参数包括未共享的输入与输出、位置嵌入和归一化参数。混合配置用 FP32，动量 0.95，Nesterov 混合，分母为 Frobenius 范数加 1e-7，形状系数为行列比与 1 中较大值的平方根。所有组衰减率 0.01。AdamW 系数为 0.9、0.95。
- `lm_config.json` 固定步长网格、种子与模型。种子 29 下，每种主配置试 3 个学习率，运行 300 步。全 AdamW 按选参损失选择，NS4 与 NS5 对同一候选的选参损失取均值后共选。入选值为 0.001 和 0.02，均在搜索边界。混合组其余参数用 0.003 的 AdamW。
- `run` 包含 9 次选参和 18 次主训练。正式种子 31 至 36，每步 16 个窗口，每次 1200 步。主方法按种子轮换顺序。`control` 补跑 6 次分组 AdamW，隐藏矩阵沿用全 AdamW 入选值，其余参数与混合组同为 0.003。完整结果依次存为 tune.csv、main.csv 和 control.csv。
- 每次训练结束后原子保存记录。在同一输出目录重复命令会跳过已完成组合，未结束的单次训练从头开始。配置、设备或依赖改变时请换新目录。试跑和正式结果分开，默认 CPU 四线程。计时包含按预生成下标取批、前反向传播和更新，排除验证、诊断和写盘。训练记录包含首步开销。机器负载及其他任务会影响耗时。
- `train_loss` 为记录间隔的训练损失均值，`eval_loss` 为当前选参或验证段损失。吞吐量按累计训练字符数除以累计秒数。两个 SHA-256 字段分别标记初始参数和完整训练窗口下标。每条 Muon 记录的 `err4` 与 `err5` 用同一首层 QKV 混合梯度重算，以 FP64 紧极因子为参照，记录相对 Frobenius 误差。所用输入来自本行所属训练轨迹。
- 单独检查一种子的完整四配置训练，可在获取语料后运行 `python verify_lm.py --replay 31`。这将验证原始记录并在 CPU 上从头重算其非计时字段。严格相等依赖相同软件与硬件。跨平台时浮点运算和 SVD 实现可导致差异，建议比较多种子分布。

## 方法和来源

* [Jordan 等的 Muon 说明](https://kellerjordan.github.io/posts/muon/) 与 [固定版本的实现](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)。经验系数、混合动量和形状缩放依据该实现。上游 MIT 许可文本见 [LICENSE-Muon.txt](LICENSE-Muon.txt)，适用于来自该实现的部分。
* [Li 与 Hong](https://arxiv.org/abs/2502.02900v2) 研究精确极因子。[Kim 与 Oh](https://arxiv.org/abs/2601.19156v1) 研究 Taylor 多项式的有限步误差。[Wang 等](https://arxiv.org/abs/2609.33152v1) 的对齐和长度估计启发了这里对加法分母的核查。
* [Liu 等](https://arxiv.org/abs/2502.16982v1) 讨论语言模型训练与缩放。[AdamW](https://arxiv.org/abs/1711.05101v3) 提供对照更新。[Transformer](https://arxiv.org/abs/1706.03762) 提供模型背景。
