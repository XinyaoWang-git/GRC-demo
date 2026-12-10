# Multimodal Sentiment Recognition Demo

交互式多模态目标情感分析面板。三个入口对应 Twitter 社交媒体、Amazon 商品评论、HAMOS 酒店评论。选择样本和分析目标，比较 Frozen Teacher 与 TCE，再展开验证器、门控和残差分析。

## 发给客户 / 离线打开

完整解压后用 Chrome / Edge 打开 `index.html`。可以浏览数据、已保存的真实推理、统计和修正过程。**离线模式不会重新执行模型**，界面会注明历史结果；新目标必须连接 GPU 后端。外部原始图片需要联网，失效时显示提示，不用无关图片替代。

## 已部署 GPU 环境

在已配置服务器的 `/root/autodl-tmp/multimodal-sentiment-demo` 内运行：

```bash
bash start_gpu.sh
```

服务默认只监听服务器本机。用户在自己电脑建立 SSH 隧道（使用自己的 SSH 登录凭据）：

```bash
ssh -N -p 56408 -L 18767:127.0.0.1:18765 root@connect.bjb1.seetacloud.com
```

访问 `http://127.0.0.1:18767`。已有服务运行时无需再次启动。服务依赖租用 GPU 实例保持开机。压缩包不包含服务器密码或私钥。

## 实际支持范围

| 数据 / 模型 | 实际执行 | 边界 |
|---|---|---|
| Twitter · DASCO + TCE retrained | Frozen Teacher 的文本/查询骨干，以及新训练 TCE、三状态验证器、门控；支持原标注目标及有有效依存范围的额外名词 | CLIP 图像 token 使用作者缓存，不重新编码任意原图；这是新单种子训练结果，不是原论文多种子复现结论 |
| 三领域 · Qwen + TCE raw image transfer | 输入原图、文本、指定目标；实际运行 Qwen2.5-VL-3B 四次前向，再运行训练好的修正模块 | 修正模块在 Twitter train 训练、dev 选权重；商品/酒店属于跨领域迁移，未做领域专门微调；酒店100条子集 Accuracy 从78%降至66%，不应称为领域增益；超过长度或图片无法访问会报错 |
| 原论文 DASCO records | 三个核验论文案例的历史回放 | 与本次新训练结果分开标注 |
| Qwen feature adapter seed 701 | 原迁移实验冻结特征的适配器前向 | 保留作对照，utility 的真实语义不同，不能当成主线 Repair |
| 导入 JSON / JSONL | 浏览自有数据；连接 GPU 后可选 raw image transfer 推理 | 需提供有效目标、文本和可访问的公共 HTTPS 图片；不会继承或伪造标签 |

Amazon 星级只作为评论元数据，没有目标级 gold 标签。HAMOS 使用真实方面标签。Accuracy / Corrected / Harmed 只统计有目标标签和成对预测的样本，界面显示分母。批处理按小批次更新进度。

## 新训练结果

Twitter-2017 独立测试集 1,234 个目标；DASCO 教师 Accuracy **79.58%**，本次 TCE **79.82%**，Macro-F1 **77.51%**。权重由开发集选择，测试集不参与调参。详见 `training/mainline/test_result.json` 和锁定校验文件。

Qwen 迁移修正模块也重新训练了 Trust / Uncertain / Repair，而不是给旧权重的三个输出改名。它属于不同骨干的迁移实现，不能将其指标与 DASCO 主线混写。

## 在其他机器启动

简单浏览服务器：Python 3.10+ 运行 `python server.py --port 18765`，不装模型时仅支持回放。安装 `requirements.txt` 可运行随包的冻结特征适配器。

完整 GPU 推理需要分别配置两个 conda 环境：DASCO 的已核验环境使用 PyTorch 2.5.1+cu121 / transformers 4.46.3；Qwen 使用 PyTorch 2.5.1 / transformers 4.51.3。通过 `DASCO_RUN_ROOT`、`QWEN_PYTHON`、`QWEN_MODEL_PATH`、`DEMO_PYTHON` 指向自己的路径。

**便携 ZIP 包含前后端代码、训练源码与配置、轻量修正权重、真实数据和推理记录；不包含大型骨干和完整缓存数据。** 完整 DASCO checkpoint、Qwen 骨干及图像 token 位于已配置 GPU 服务器，迁移部署需一并复制；具体目录见 `docs/部署与权重.md`。

中文录屏步骤见 `docs/中文演示指南.md`。请完整转发文件夹或 ZIP，不要只发 HTML。

## 完整数据分析（v10）

搜索、类别、目标、情感和结果筛选现在同时联动列表、图表及导出。支持教师/TCE准确率与Macro-F1、Corrected/Harmed、转换矩阵、混淆矩阵、全部方面对比，以及固定队列的批量执行、停止、失败明细与耗时。

商品场景新增349个独立方面目标（97条评论、8类），全部来自真实原图推理。关键词只提出目标，不生成情感标签或预测。可以自行跨筛选评论创建新目标并重新计算。

操作和指标口径详见 `docs/数据分析使用说明.md`。新建分析保存在页面内存；请导出后再刷新。此前完整模型资源包继续适用，无需重下权重。
