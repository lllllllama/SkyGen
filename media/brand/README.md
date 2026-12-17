# SkyGen 标识与视觉资产规范

[返回中文首页](../../README.md) · [English README](../../README.en.md) · [路线图](../../docs/roadmap.md)

<img src="icon.svg" alt="SkyGen 图标" width="96" align="right">

**并行折翼与验真节点（Parallel Chevrons + Verified Node）**：上方实色折翼与下方淡色折翼象征多槽全双工并行流水（`Full-Duplex Pipeline`），下方薄荷绿 / 青绿实心圆点代表通过物理验真与 SHA-256 校验的有效示教节点。该几何造型与演示视频（`skygen/movie.py` 及 `media/skygen.mp4`）、透明主题字标、横幅及社交卡片保持完全统一。

## 透明双主题字标（README 顶部居中）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo-dark.svg">
    <img src="logo-light.svg" alt="SkyGen 透明字标" width="320">
  </picture>
</p>

## 深色横幅与社交预览

<p align="center">
  <img src="banner.svg" alt="SkyGen 深色横幅（1600 × 400）" width="100%">
</p>

## 文件清单

| 文件 | 规格 | 用途 |
| :--- | :--- | :--- |
| `logo-light.svg` · `logo-dark.svg` | 透明 SVG（路径化） | README 顶部 `<picture>` 双主题自适应居中字标 |
| `arch-light.svg` · `arch-dark.svg` | 920 × 172 SVG | README 运行时四阶段架构图（浅/深色自适应） |
| `icon.svg` · `icon-512.png` · `icon-64.png` | SVG / 512 / 64 | 头像、favicon、文档站图标 |
| `banner.svg` · `banner-preview.png` | 1600 × 400 | 深色展示横幅（`SIMULATE / PIPELINE / VERIFY`） |
| `social.svg` · `social-preview.png` | 1280 × 640 | GitHub Social Preview（Settings → General → Social preview） |
| `../showcase/card_*.png` | 640 × 360 (16:9) | README 具身仿真矩阵三联图（LIBERO / MuJoCo / 双视角纯 RGB） |

## 配色与字体

| 颜色 | 色值 | 用途 |
| :--- | :--- | :--- |
| Deep Slate / Navy | `#0b1220` / `#08101d` | 深色主底色、浅色模式字标 `Gen` 与上折翼 |
| Slate Mist | `#64748b` / `#8fa3bf` | 双色字标 `Sky` 与次要文字 |
| Teal / Mint | `#0f766e` / `#52f2c1` | 浅/深色验真主强调色、通过校验节点与进度条 |
| Royal Blue | `#2563eb` / `#60a5fa` | 仿真与对照流式强调色 |
| Terracotta / Orange | `#c2410c` / `#fb923c` | 消融/采编强调色 |
| Crisp White | `#f1f6ff` | 深色模式主字标 `Gen` 与主标题 |

字标采用 **Quicksand Bold**，标签与 HUD 徽章采用 **JetBrains Mono**（均为 SIL Open Font License 1.1）。字标、横幅与社交卡片中的文字已全部转为矢量路径，渲染不依赖本机字体。
