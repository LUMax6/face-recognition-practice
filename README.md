# 基于深度学习的人脸识别系统实现

## 直接运行演示

双击 `demo.cmd`，或在 PowerShell 中运行 `.\demo.cmd`。演示使用优化后的 `models/orl-metric.pt` 和预录入的 `metric-demo.sqlite3`，启动后自动识别一张留出的 ORL 测试图。可点「识别图片」，从 `demo_samples` 选择留出的测试照片。也可点「开始识别」连接摄像头，或通过界面采集 10–20 张图像录入新的参与者。

本机已在 `.venv` 安装 MTCNN 1.0.0 和 TensorFlow 2.22.1，并复用本机 Anaconda 的 PyTorch 和 OpenCV。演示数据来自 [剑桥大学 AT&T/ORL 人脸数据库](https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html)，共 40 人、400 张灰度照片。照片本身是近景人脸图，训练时直接缩放到 224×224，界面用 MTCNN 在输入图像中检测并裁剪人脸。数据归档与原图位于 `data`。训练过程与评估结果见实践报告。启动脚本在图片和摄像头模式中均使用作业指定的 0.85 阈值。ORL 留出图正确率为 90.0%，优化后实体摄像头单人复测为 20/20，取帧到返回结果最慢 164.0 ms。摄像头输入使用 640×480，YuNet 在长边 320 像素的画面上定位人脸，裁剪使用原始帧。验收用的图片路线仍可用此前的 MTCNN。摄像头录入时采集正面、轻微左转和轻微右转，匹配时使用同一身份的整体模板与相似样本对模板。

YuNet 模型来自 [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)，本地权重和模型许可证位于 `models`。

### 重现本机演示

```powershell
.venv\Scripts\python.exe pipeline.py prepare --source data/orl --output prepared_orl --pre-cropped
.venv\Scripts\python.exe pipeline.py train --splits prepared_orl/splits.json --checkpoint models/orl.pt --epochs 20 --batch 24
.venv\Scripts\python.exe seed_demo.py --splits prepared_orl/splits.json --checkpoint models/orl.pt --originals prepared_orl/originals.json
.venv\Scripts\python.exe pipeline.py evaluate --splits prepared_orl/splits.json --checkpoint models/orl.pt --originals prepared_orl/originals.json --output models/orl-evaluation.json
.venv\Scripts\python.exe optimize_metric.py
.venv\Scripts\python.exe benchmark_live.py --split val --refresh-gallery
.venv\Scripts\python.exe benchmark_live.py --split test
.venv\Scripts\python.exe optimize_group.py
```

可在参与者明确同意后运行真人实测。窗口提示录入和测试两个阶段。请在录入阶段分别正视、轻微左转、轻微右转，测试阶段自然改变表情或朝向。脚本只在内存中保留临时录入，退出后仅保留检测、识别数量与耗时统计。

```powershell
.venv\Scripts\python.exe webcam_test.py --backend msmf --camera 0
```

### 2–5 人同框验收

检测到至少 4 张人脸时，演示使用小脸专用投影，融合普通裁剪和关键点对齐后的特征，余弦阈值仍为 0.85。按原 640×480 合成回放复测，4 人组为 37/40（92.5%），5 人组为 34/40（85.0%）。优化权重为 `models/orl-group-metric.pt`，演示数据库包含对应的参考特征。

先确认所有参与者同意参与。摄像头模式会依次将参与者临时编号为 P1–P5，各录入 10 张。每个人数做四轮，每轮采 5 帧。根据窗口的 `L->R` 指示，以预览画面从左到右的顺序站位，确认后按空格开始该轮。Esc 可停止。临时照片和特征只在内存中处理，`models/multiface-camera.json` 只保存聚合统计。

```powershell
.venv\Scripts\python.exe multiface_test.py camera --participants 5 --backend msmf --camera 0
```

没有足够参与者时，可用下面的命令复现合成画面回放。它不打开摄像头，优化后结果保存在 `models/multiface-replay-optimized.json`。加 `--baseline` 可重跑原模型。

```powershell
.venv\Scripts\python.exe multiface_test.py replay
```

## 从头配置和采集自定义数据

建议使用 Python 3.11 或 3.12。以下命令在本目录的 PowerShell 中执行。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

将公开数据集和自采图像分别放在独立目录，每个人一个子目录。公开数据可采用课程附件列出的 LFW。自采图像应来自同意参与的人员，每人尽量采集 20 张，覆盖不同光照、表情和小幅转头。空格采集，Esc 退出。采完一人后更换目录名再执行。

```powershell
.venv\Scripts\python.exe collect.py data/custom/person01
.venv\Scripts\python.exe pipeline.py prepare --source data/lfw data/custom --output prepared
.venv\Scripts\python.exe pipeline.py train --splits prepared/splits.json --epochs 20
.venv\Scripts\python.exe pipeline.py evaluate --splits prepared/splits.json
.venv\Scripts\python.exe app.py
```

首次训练需要由 torchvision 获取 ImageNet 预训练权重。默认使用 CPU。训练机器已配置可用的 CUDA 版 PyTorch 时，可以对训练、评估和界面命令分别传入 `--device cuda`。摄像头编号可用 `--camera` 指定。重新预处理时使用新的输出目录。模型默认保存为 `models/best.pt`，训练曲线数据保存在 `models/best.history.json`，测试指标保存在 `evaluation.json`。

## 界面操作

1. 点击「开始识别」。画面显示每张检测到的人脸的位置、识别结果和当前帧处理时间。
2. 点击「停止 / 取消」，然后点击「录入新人脸」。输入姓名或编号，每次点击「采集一张」时画面只保留一张脸。采集 10–20 张后点击「保存录入」。
3. 在身份列表中选中一项，点击「删除所选」并确认。程序同时删除该身份的样本图像和特征向量。
4. 可以直接录入训练集中没有出现的身份。每份模型有独立的数据库记录，更换模型后需要用新模型重新录入。

项目默认在本地保存裁剪图和特征。演示结束后可通过界面删除参与者的人脸记录。训练源图和预处理输出应妥善保管。

## 文件

| 文件 | 用途 |
| --- | --- |
| app.py | Tkinter 界面、摄像头和运行时录入 |
| collect.py | 摄像头采集训练图片 |
| face_core.py | MTCNN 和 YuNet 检测、MobileNetV2 特征、余弦匹配和 SQLite |
| benchmark_live.py / webcam_test.py | 640×480 离线回放与单人 webcam 复测 |
| pipeline.py | 预处理、训练、测试 |
| 实践报告.md | 方法、验收口径和当前结果 |
