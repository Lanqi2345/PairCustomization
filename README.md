# 计算机图形学课程项目

本项目基于 PairCustomization 官方代码完成论文复现、自定义图片对训练、消融实验及参数对比。核心模型、双 LoRA 训练算法、Style Guidance 和 ReNoise 反演来自原项目；我们的工作主要是组织复现实验、准备补充数据、配置训练、实现消融入口，以及批量生成、拼图和评价结果。

- 官方仓库：<https://github.com/PairCustomization/PairCustomization>
- 我们的仓库：<https://github.com/Lanqi2345/PairCustomization>
- 论文：<https://arxiv.org/abs/2405.01536>
- 保留的原版说明：[README_official.md](README_official.md)

为了避免提交文件过于庞大，部分实验结果放在我们的仓库中，提交文件中只保留少量关键输出。

以下路径均相对于 `PairCustomization/`，命令均在该目录执行。运行示例使用 **Linux / Bash、单张 NVIDIA GPU**；Windows 下建议使用具备 CUDA 的 WSL2 或 Linux 服务器。

## 1. 官方代码结构说明

官方项目主要由模型管线、训练脚本、推理示例和示例数据组成：

```text
PairCustomization/
├── modules/                         # SDXL 风格引导与图像编辑管线
│   └── ReNoise_Inversion_Modules/    # 真实图片反演模块
├── training_scripts/                # 双 LoRA 训练代码与启动脚本
├── evaluation_scripts/              # 单风格、多风格、真实图片编辑和 ControlNet 示例
├── data/
│   ├── dog_digital_art_style/        # 官方狗的数字艺术图片对
│   └── man_painting_style/           # 官方人物绘画图片对
├── PairCustomizationFlux/           # 官方 FLUX 扩展，本课程使用 SDXL
└── requirements.txt                 # 环境依赖
```

我们在上述框架上补充实验脚本和数据，并调整了部分官方示例的运行配置。

## 2. 本项目新增代码与实验数据说明

本项目在官方 SDXL 实现的基础上，新增了论文复现、自定义风格训练、消融分析、参数对比及结果评价脚本。各文件的功能与对应实验如下。

### 2.1 实验脚本与公共工具

| 文件 | 功能说明 |
| --- | --- |
| `evaluate_a1.py` | 对比基础 SDXL、纯文本风格提示与官方数字艺术 LoRA，生成三行五列对比图 |
| `evaluate_a2.py` | 对比基础 SDXL、数字艺术风格、绘画风格与双风格组合，生成四行四列对比图 |
| `evaluate_a3.py` | 基于官方示例图像及补充的真实照片，开展数字艺术与绘画风格编辑实验 |
| `evaluate_a3_man.py` | 对真实图像编辑实验中的人物照片单独执行风格编辑，并复用其他结果更新对比图 |
| `evaluate_c.py` | 对比官方权重与本地训练的数字艺术风格权重，评估自定义海报、水墨风格的图像生成与真实图像编辑效果 |
| `evaluate_c_retrain_v2.py` | 使用新版训练图片对获得的权重，开展海报与水墨风格的生成及真实图像编辑实验 |
| `evaluate_c_four_weights.py` | 比较原版与新版海报、水墨风格共四组权重在狗、猫、马三类内容上的生成效果 |
| `train_d1.py` / `evaluate_d1.py` | 执行内容与风格子空间交叉正交约束的消融训练，并与完整方法进行对比 |
| `train_d1_man_painting.py` / `evaluate_d1_man_painting.py` | 基于官方人物绘画图片对，开展完整方法与交叉正交约束消融设置的训练及对比实验 |
| `evaluate_d2.py` | 对比常规 LoRA 加载方式与 Style Guidance，支持 DreamSim 感知距离评价 |
| `evaluate_e.py` | 分析真实照片重建、风格引导强度及介入时间对编辑结果的影响，支持 DreamSim 评价 |
| `evaluate_e_grid.py` | 联合设置风格引导强度与介入时间，生成二维参数网格对比图 |
| `evaluate_z1.py` | 针对学校、教室与教学楼提示词，开展单风格及混合风格生成测试 |
| `train_z2_baselines.py` / `evaluate_z2.py` | 配置并调用 DreamBooth LoRA 与 Visual Sliders 基线，与本地训练的数字艺术风格权重进行对比，支持 DreamSim 评价 |
| `train_retrain_v2.py` | 校验新版海报、水墨训练图片对及配置，调用官方训练器完成对应风格训练 |
| `train_simple_ink.py` / `evaluate_simple_ink.py` | 基于简单水墨狗图片对开展风格训练与跨内容生成测试 |
| `evaluation_common.py` | 提供模型加载、采样、反演调用、图像拼接、运行配置记录及 DreamSim 距离计算等公共功能 |
| `compare_two_images.py` | 提供两张图像的并排拼接功能 |
| `README.md` | 说明代码结构、文件归属、环境配置与实验运行方法 |

**消融实现说明：** `train_d1.py` 通过在内存中替换官方训练器的初始化逻辑，为内容与风格子空间分别构造独立的固定正交基。该设置保留各子空间内部的正交性，但不再保证两者之间的交叉正交性。不修改官方训练器源文件。消融入口及实验组织代码由本项目新增，底层训练与推理框架沿用官方实现。

**第三方代码说明：** 本项目包含 DreamBooth LoRA 与 Visual Sliders 的第三方源码，仅保留基线调用、参数配置、兼容处理与对比评价脚本，测试时，还需要额外下载。

### 2.2 补充数据与实验输出

| 路径 | 内容说明 |
| --- | --- |
| `data/realimage/` | 用于真实图像编辑实验的补充测试图像 |
| `data/tram_poster_style/`、`data/wash_drawing_style/` | 自定义海报风格与水墨风格训练图片对 |
| `data/tram_poster_style_v2/`、`data/wash_drawing_style_v2/` | 新版训练图片对，以及数据来源、预处理方式和文件校验记录；清单注明源图像及风格编辑由 AI 生成 |
| `data/dog_ink_style_simple/` | 简单水墨狗训练图片对、源图像及数据清单 |
| `test_outputs/` | 生成图像、对比拼图及运行配置记录的输出目录；其中 `image_pairs/` 存放双图拼接结果 |

为了避免提交文件过于庞大，部分实验结果放在我们的仓库中，提交文件中只保留少量关键输出。
