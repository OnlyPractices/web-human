# WebHuman

*We Blend Human*

**输入一张人像，输出一个与照片对齐的 Blender 3D 头像。** 同时支持 [Claude Code](https://code.claude.com) 和 [Codex](https://developers.openai.com/codex) 的插件，包含四个技能和它们调用的脚本。

[English](README.md)

插件以一个生成的头部网格和同一人的多视角图片为输入，用最小二乘把所有内容对齐到图片：

- **相机**：由关键点、耳朵、轮廓和光流求出每张照片的头部朝向，以及共用焦距。
- **头部**：按照片调整网格，重建眼睛，平滑眉区和嘴部的坑洼，把所有照片去光照后融合成 4K 贴图。
- **减面**：三角面和四边面各一份，眼睛、嘴唇、鼻子、耳朵处保留更多面。
- **头发**：由各角度的头发抠图解出体积、发际线、走向和颜色，生成约 18 万根发丝。
- **光照**：反解出人像照片的光，存为一张环境图加一盏主光。
- **成图**：用照片原机位和各个角度渲染 Cycles 图，并给出分数。

## 安装

**Claude Code**

```
/plugin marketplace add OnlyPractices/web-human
/plugin install web-human@web-human
```

**Codex**

```bash
codex plugin marketplace add OnlyPractices/web-human
codex plugin add web-human@web-human
```

安装后请新开一个会话。

## 使用

把图片和网格放进一个文件夹，然后直接说：

> 用 ./inputs 里的图片做一个和照片对齐的 3D 头像

也可以自己运行：

```bash
python3 plugins/web-human/scripts/bust.py init --inputs inputs
python3 plugins/web-human/scripts/bust.py setup
python3 plugins/web-human/scripts/bust.py run head hair light color stills report
```

[需要哪些图片](plugins/web-human/skills/web-human/references/inputs.md) · [全部设置](plugins/web-human/skills/web-human/references/config.md) · [常见问题与原因](plugins/web-human/skills/web-human/references/pitfalls.md) · [更新记录](CHANGELOG.md)（英文）

## 四个技能

| 技能 | 用途 |
|---|---|
| `web-human` | 整个流程：准备图片、执行顺序、如何判断结果 |
| `head-fit` | 相机、网格、眼睛、贴图、减面 |
| `hair-fit` | 由头发抠图解算发丝 |
| `photo-light` | 反解照片光照、材质、发色、成图、评分 |

## 环境要求

- Blender 5.0 或更新版本；启动工具只需 Python 3。`setup` 会建立独立环境（Python 3.10–3.12，或 [uv](https://docs.astral.sh/uv/)），并下载 MediaPipe 人脸关键点模型。
- 16 GB 内存。渲染峰值约 7 GB，渲染时请关闭其他 Blender 窗口。
- 任意图生 3D 工具生成的网格。插件本身不生成网格。

## 局限

- **目前只在一个头部上测试过。** 从原始输入完整重跑，头部分数与手工制作的原版一致（11 个视角平均 PSNR 20.2 dB、SSIM 0.58），渲染出的头发轮廓在 8 张图上平均重合 0.88。只给 4 张头发图（正、左、右、背）时，头发流程也能跑通。换其他人可能需要调整 `bust.json`。
- 面向成人头部、中短发、大致平视拍摄的照片。胡须只做平滑；不处理眼镜、帽子和披散的长发。
- 在 Apple Silicon Mac 上开发。Linux 配 NVIDIA 或 AMD 显卡应该可用，但没有试过。
- 四边面网格没有手工布置的环线，做表情动画前需要重新拓扑。
- 皮肤比照片柔和，头发对比度略低。

## 关于人物图片

头像就是人的肖像。请使用自己的、已获本人同意的，或虚构角色的图片。本仓库不包含任何人的图片或模型。

## 许可

[MIT](LICENSE)。Blender、MediaPipe 和人脸关键点模型各有自己的许可，不包含在本仓库中。
