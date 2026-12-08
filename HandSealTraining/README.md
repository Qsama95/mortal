# 凡人五行起手式训练

OpenCV 从游戏摄像头采集 JPEG，PyTorch 和 torchvision 用 ImageNet 预训练的 MobileNetV3-Small 做迁移学习，ONNX Runtime 检查导出的模型，Unity 可用 Inference Engine（Sentis）加载。模型识别单帧中的五种起手式和无有效手印画面。连招顺序、持续时间和施法条件由游戏逻辑判断。

## 1. 在 PyCharm 开始采集

在 PyCharm 打开这个目录，选择装好 [requirements.txt](requirements.txt) 的 Python 3.12 解释器，右键运行 [collect_hand_seals.py](collect_hand_seals.py)。已有兼容的虚拟环境可以直接复用。

数字键、数据目录和模型输出都按 [labels.json](labels.json) 的顺序对应。启动时终端会显示完整手型提示。左右以做动作的人为准。

| 按键 | 标签 | 采集时核对 |
| --- | --- | --- |
| `1` | `none` | 空画面、自然放手、结印起止、换印和未成形的相似动作。开窗时默认选中 |
| `2` | `metal` 金式 | 前臂平举，两拳小指侧贴合，拳底开口朝镜头 |
| `3` | `wood` 木枝 | 右手食指和小指竖起，左手小指横伸到右手外侧 |
| `4` | `water` 水式 | 按最新实拍在胸前横向扣合，横伸的手指在上方叠合，弯曲的手指在下方相扣 |
| `5` | `fire` 火掌 | 右掌立起，左手食指和中指并拢抵住右掌中心 |
| `6` | `earth` 土拳 | 左手掌心朝上，托住右拳 |

按空格倒计时 3 秒后开始录制，每 0.25 秒取一帧，满 24 张自动停止。再按空格开新批次。倒计时中按空格可取消，录制中按空格可暂停，恢复时会接着同一批次。切换标签会另开批次，按 `Esc` 退出并保留已保存的图片。可用 `--samples`、`--interval`、`--countdown` 调整采集参数。

Windows PowerShell 在本目录执行同样的采集命令。

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python .\collect_hand_seals.py
& $python .\collect_hand_seals.py --holdout
```

正常采集放入 `data/hand-seals/<标签>/<批次ID>/0001.jpg`。带 `--holdout` 的采集放入 `data/holdout/`，专门留给独立测试。摄像头默认编号 `0`，可用 `--camera 1` 切换。在 PyCharm 的运行参数里也可以填 `--holdout`。

首轮每类先录 **5 组训练和验证素材，再单独录 1 组测试素材**，六类共约 864 张。每组开始前重新摆手，组间换一项条件，例如距离、机位、光照、背景或手在画面中的位置。同一场景里也录其他类别，避免模型把背景当成手印。做正式手印时先在倒计时内摆好，确保两只手和关键接触点完整入画。过渡动作归入 `none`，其中也录几组容易误触发的动作，例如双拳靠近但尚未贴合、单拳悬在掌上、双手在胸前接近但尚未扣合。独立测试批次从空手重新录制。错录照片可在训练前删掉。

## 2. 首轮训练、验证与预览

```powershell
& $python .\pipeline.py train --run models/v1
& $python .\pipeline.py evaluate --run models/v1
& $python .\pipeline.py predict --run models/v1
& $python .\pipeline.py export --run models/v1
```

- `train` 按标签以整组划分训练和验证，每类至少两组有效素材。每类约五分之一的批次用于验证，至少一组。默认 10 轮、batch size 16、学习率 `0.0003`、种子 42。优化用 AdamW 与按类频率加权的交叉熵，以验证集宏平均召回率选最佳权重，平局用准确率。训练增强包括小幅旋转、平移、缩放、亮度和对比度变化。验证与测试不做训练增强。
- `evaluate` 读取 `data/holdout/`，按 `0.65` 阈值报告每类召回、预测去向和 `none` 误触发。测试集按独立批次维护，选轮次和训练都用不到这些图片。
- `predict` 打开摄像头预览，可加 `--camera 1`，也可用 `--image <图片路径>` 只测一张照片。
- 每个版本的权重、训练和测试报告放在对应的 `models/vN/` 下。训练与导出默认保护已有版本。

第一次在未缓存 ImageNet 权重的机器上训练，torchvision 会下载 MobileNetV3-Small 预训练权重。

## 3. 补录与旧样本回归检查

不同背景、光线或机位出了问题，就在原采集目录补录对应手型与相似的 `none`。再另录一组有代表性的画面作为验证效果的独立证据。每次新训练用新版本目录，同一标签集合和顺序下可直接对照上次的权重。持续复用旧独立测试批次，便于逐帧对比。

```powershell
& $python .\pipeline.py train --run models/v2
& $python .\pipeline.py evaluate --run models/v2 --baseline models/v1/gestures.pt
& $python .\pipeline.py export --run models/v2
```

重点看 `regressions`（旧模型原本答对、这版答错）和 `new_none_false_triggers`（原本安静的 `none` 画面新触发了某个手势），再看新场景上的逐类结果。两者用同一组测试图片与同一阈值。改变标签或顺序时需重新训练，并更新 Unity 对应表。

## 4. Unity 模型接口

`export` 在 `models/vN/unity/` 生成 `hand-seals.onnx`、输入输出配置 `hand-seals.json`、合成测试图 `hand-seals-smoke.png` 和参考输出 `hand-seals-smoke.json`。导出时用 ONNX Runtime 校验测试图输出与 PyTorch 的一致性。

| 项目 | 契约 |
| --- | --- |
| ONNX | Opset 15，固定单帧输入 |
| `images` | `float32[1,3,224,224]`，NCHW，RGB，像素除以 255 后为 `[0,1]` |
| 方向和缩放 | 整帧用双线性缩放至 224 × 224，张量第 0 行是画面上边。无裁剪、填充和镜像，ImageNet 归一化在模型内 |
| `logits` | 默认 `float32[1,6]`，顺序为 `none, metal, wood, water, fire, earth`，以 `hand-seals.json` 的 `labels` 为准 |
| 判定 | 对 logits 做一次 Softmax。低于默认阈值 `0.65` 或命中 `none_index` 时无手型触发 |

接入时先在 Unity 用合成图对齐所有 logits，再用真实摄像头验证光照、动作切换和连续帧触发。自拍镜像只用于预览。通过配置读取标签顺序和 `none_index`，凡人首版约定 `none` 位于索引 0。
