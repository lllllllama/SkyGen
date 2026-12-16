# SkyGen 标识规范

[返回中文首页](../../README.md) · [English README](../../README.en.md) · [路线图](../../docs/roadmap.md)

<img src="icon.svg" alt="SkyGen 图标" width="96" align="right">

图标是一个 7 × 7 点阵。暗色小点是待采样的布局网格，蓝、橙两组大点是叠放的两个方块，颜色与演示里的物块一致。薄荷绿的点由小到大落向塔顶，表示一条通过校验的轨迹。点阵造型呼应 BAIZ 标识。

## 横幅与社交预览

<p align="center">
  <img src="banner.svg" alt="SkyGen README 横幅（1600 × 400）" width="100%">
</p>

## 文件清单

| 文件 | 规格 | 用途 |
|---|---|---|
| `icon.svg` · `icon-512.png` · `icon-64.png` | SVG / 512 / 64 | 头像、favicon、文档站图标 |
| `banner.svg` · `banner-preview.png` | 1600 × 400 | README 顶部横幅，标签 `SIMULATE / CAPTURE / VERIFY` |
| `social.svg` · `social-preview.png` | 1280 × 640 | GitHub 社交预览，在仓库 Settings → General → Social preview 上传 |

## 配色与字体

| 颜色 | 色值 | 用途 |
|---|---|---|
| Navy | `#08101d` | 主背景 |
| Panel | `#0f1c30` | 渐变高光、卡片 |
| Mint | `#52f2c1` | 强调色、通过校验的轨迹 |
| Blue | `#2f6bff` | 上方方块 |
| Orange | `#ff5a1f` | 下方方块 |
| Mist | `#8fa3bf` | 次要文字 |
| White | `#f1f6ff` | 主要文字 |

字标采用 Quicksand Bold，标签采用 JetBrains Mono，均为 SIL Open Font License 1.1。SVG 中的文字已全部转为路径，渲染不依赖本机字体。
