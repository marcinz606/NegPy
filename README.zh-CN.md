<div align="center">
  <img src="media/icons/icon.svg" width="96" height="96" alt="NegPy 标志"><h1>NegPy</h1>

  [![CI](https://github.com/marcinz606/NegPy/actions/workflows/ci.yml/badge.svg)](https://github.com/marcinz606/NegPy/actions/workflows/ci.yml)
  [![Release](https://img.shields.io/github/v/release/marcinz606/NegPy)](https://github.com/marcinz606/NegPy/releases)
  [![Downloads](https://img.shields.io/github/downloads/marcinz606/NegPy/total)](https://github.com/marcinz606/NegPy/releases)
  [![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)

  [![Platform](https://img.shields.io/badge/platform-linux%20%7C%20macos%20%7C%20windows-lightgrey)](#getting-started)
  [![Film](https://img.shields.io/badge/film-C41%20%7C%20B%26W%20%7C%20E6-red?logo=googlephotos&logoColor=white)](docs/PIPELINE.md)
  [![Languages](https://img.shields.io/badge/languages-EN%20%7C%20日本語%20%7C%20한국어%20%7C%20中文%20%7C%20DE%20%7C%20VI%20%7C%20NB%20%7C%20IT-informational)](docs/USER_GUIDE.md)

  [![Python](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
  [![Rust](https://img.shields.io/badge/rust-negpy__core-orange?logo=rust)](negpy_core)
  [![GPU](https://img.shields.io/badge/GPU-WebGPU-005A9C)](docs/PIPELINE.md)
  [![Qt](https://img.shields.io/badge/UI-PyQt6-41CD52?logo=qt&logoColor=white)](https://www.riverbankcomputing.com/software/pyqt/)
  [![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
  [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

  [![Stars](https://img.shields.io/github/stars/marcinz606/NegPy?style=flat&logo=github)](https://github.com/marcinz606/NegPy/stargazers)
  [![Contributors](https://img.shields.io/github/contributors/marcinz606/NegPy)](https://github.com/marcinz606/NegPy/graphs/contributors)
  [![Discord](https://img.shields.io/badge/discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/JySNzUWgwy)

  **[English](README.md) · 简体中文**
</div>

NegPy 能把胶片底片和反转片的扫描件转成成品照片。我写它是因为想要一款专为胶片扫描而生的工具，而不只是做反色。它模拟胶片与相纸，并加入了冲印店扫描仪的各种便利功能。支持 Linux、macOS 和 Windows。

![NegPy 主窗口](docs/media/0720.webp)

[用户指南](docs/USER_GUIDE.md)介绍了每一个面板和控件（每个面板上的 ⓘ 会在应用内打开对应的指南）。[PIPELINE.md](docs/PIPELINE.md) 讲解了背后的数学原理。

## 语言

桌面界面支持英语、简体中文、日语（日本語）、韩语（한국어）、德语（Deutsch）、越南语（Tiếng Việt）、挪威博克莫尔语（Norsk bokmål）和意大利语（Italiano）。面板指南除越南语外均已翻译。在**偏好设置 → 界面 → 语言**中选择语言，然后重启 NegPy。**跟随系统**会跟随系统语言，不支持的语言使用英语。缺失的面板翻译会回退为英语。意大利语还有 [README](README.it.md) 和[翻译文档](docs/it/)。想更新或添加翻译，请看 [CONTRIBUTING.md](CONTRIBUTING.md#translations)。

简体中文的翻译覆盖了整个界面、消息、引导和用户指南。

## 功能

### 转换

* 按每个通道各自的感光特性去除橙色色罩：不需要相机配置文件，也不用取边框颜色。
* 印相在密度空间中基于 H&D 曲线（趾部、直线部、肩部）构建，并像暗房相纸一样按 ISO-R 点数定反差等级。
* 自动密度和自动反差会为每帧测光，使其达到可调节的目标。
* 相纸配置来自 Ilford、Kodak、Foma 和 Fuji 的官方数据表。
* 支持彩色负片、黑白和反转片模式。反转片按拍摄原样打开，可选用自动密度和自动反差处理褪色胶片，并可对包围曝光进行 HDR 合并。

### 胶卷

* 资料库是一列胶卷：可以是导入的文件夹，也可以是由任意画面组成的虚拟胶卷。
* 可为整卷设置胶片模式、裁切、校准、测光、RAW 解码、镜头和元数据等默认值，每帧也可以单独覆盖。
* 胶卷分析会让一卷胶片、或其中一个场景里的每一帧都获得相同的基准。
* 支持保留/淘汰筛选、半格分割、拼接，以及按元数据搜索，或按内容搜索（需主动开启）。

### 拍摄

* 胶片扫描仪：通过 USB 连接的 Plustek OpticFilm 8200i SE、8200i、8100 V2、8300i SE、135i、7600i v1 和 7600i v2，以及 Nikon Coolscan、Reflecta、Pacific Image 和所有 SANE 支持的设备。
* 联机相机扫描（macOS 和 Linux），包括使用 [Scanlight](https://github.com/jackw01/scanlight) 的窄带 RGB 拍摄和亚像素三色合并（[指南](docs/CAMERA_SCANNING.md)）。
* 平场校正、针对窄带光的传感器校准，以及从文件中读取的镜头校正。
* 支持相机 RAW、TIFF、DNG、JPEG XL，以及 Pakon、Coolscan NEF、Flextight FFF 和 Noritsu 等扫描仪格式。

### 编辑

* 减光与加光支持多边形、椭圆形和卡纸边缘蒙版，每个蒙版都有各自的强度、羽化、反差等级和色调上限。
* 去除灰尘、毛发和划痕：可自动处理、可从红外通道获取，也可手动涂抹，同时保留胶片颗粒。
* 暗房工具：试条、色彩环绕试样、阶梯楔、区域叠加、点密度计和区域定位。
* 反差蒙版、俯仰与摆动、边缘加光、锉宽片夹和卡纸边。
* 黑白照片支持丽斯、蓝晒和调色工艺。
* 通过 wgpu 进行 GPU 渲染（Vulkan、Metal 或 DX12），另有 Rust 编写的多核 CPU 路径，效果相同。

### 输出

* ICC 色彩管理、显示器配置文件检测和软打样。
* 导出为 JPEG、TIFF、PNG、WebP 和 JPEG XL，支持边框、预设、接触印相和[文件命名模板](docs/TEMPLATING.md)。
* 可导出 16 位 TIFF 拼合母版供其他编辑器使用，或导出跳过整个处理流程的线性文件。
* 器材与拍摄元数据写入 EXIF 和 XMP。

### 你的数据

* 非破坏性：源文件永远不会被修改。
* 编辑保存在本地 SQLite 数据库中，按文件内容索引，因此文件移动后编辑仍在。可选的 `.negpy` 附属文件保存在扫描件旁边。
* 撤销历史和已命名的工作样片在重启后依然保留。
* [键盘快捷键](docs/KEYBOARD.md)可以重新映射。

## 开始使用

推荐从源码运行 NegPy：`main` 分支上一有修复就能马上用，而且系统不会对未签名的应用弹出警告。具体步骤见 [CONTRIBUTING.md](CONTRIBUTING.md#development-setup)：安装 `uv` 和 `rustup`，然后运行 `make install` 和 `make run`。

也可以从[发布页面](https://github.com/marcinz606/NegPy/releases)下载对应系统的构建版本。有新版本时，⋯ 菜单上会出现一个圆点，在其帮助菜单中点击 **更新到 vX.Y.Z…** 即可安装。构建版本未经签名，首次运行时会出现警告。

### Linux

用 `chmod +x` 给 `.AppImage` 加上可执行权限，然后运行它。

可选步骤，用于 SANE 和相机扫描：
```
sudo apt install libsane        # Debian/Ubuntu
sudo pacman -S sane libgphoto2  # Arch
```

### Nix

```bash
nix run github:marcinz606/NegPy
```
或将其添加为 flake 输入：
```nix
{
  inputs.negpy.url = "github:marcinz606/NegPy";
  outputs = { self, nixpkgs, negpy, ... }: {
    # negpy.packages.<system>.default
  };
}
```

### macOS

1. 打开 `.dmg`，把 NegPy 拖到 `/Applications`。
2. 在终端中运行 `xattr -cr /Applications/NegPy.app`。
3. 启动它。

可选步骤，用于 SANE 和相机扫描（[Homebrew](https://brew.sh/)）：
```
brew install sane-backends libgphoto2
```

要构建 DMG，请设置 `NEGPY_MACOS_ARCH=x86_64`（Intel）或 `NEGPY_MACOS_ARCH=arm64`（Apple Silicon）。

### Windows

忽略警告，运行安装程序。

Plustek OpticFilm 扫描仪需要 WinUSB 驱动，请用 [Zadig](https://zadig.akeo.ie/) 安装，以替代 SilverFast 驱动。详见 [PLUSTEK_WINDOWS.md](docs/PLUSTEK_WINDOWS.md)。Windows 上不支持相机扫描。

## 数据位置

所有数据都在 `Documents/NegPy` 中。在 Windows 上，如果该文件夹被阻止访问，NegPy 会让你另选一个，并建议使用 Local AppData。`NEGPY_USER_DIR` 可以覆盖以上两者。

* `edits.db`：你的编辑。
* `settings.db`：应用设置。
* `cache/`：缩略图，可以安全删除。
* `export/`：默认导出文件夹。
* `icc/`：相纸和打印机配置文件。
* `override.toml`：启动覆盖配置（见下文）。

## 故障排除

如果 NegPy 启动时崩溃或渲染异常，请编辑 `override.toml`（首次运行时自动生成）。`[performance]` 中的大多数值也可以在偏好设置（`Ctrl + ,`）里改，但以文件为准。

```toml
[rendering]
# 选项："auto"、"vulkan"（Linux/Win）、"dx12"（Win）、"metal"（macOS）、"cpu"
backend = "vulkan"

[display]
# Qt 场景图后端。选项："auto"、"vulkan"、"d3d12"、"metal"、"opengl"、"software"
qt_rhi_backend = "auto"

# 窗口系统插件（仅 Linux）。选项："auto"、"xcb"、"wayland"
qt_platform = "auto"

[performance]
# 限制 GPU 纹理尺寸（像素），显存小的显卡用得上。"auto" 表示不限制。
max_texture_size = "auto"

# 强制开启/关闭高清预览。取消注释可覆盖已保存的偏好设置。
# force_hq_preview = false

# 交互预览的长边（像素，512–8192）。数值越大，画布越清晰，每帧占用的显存也越多。
# preview_render_size = 1600

# 预览缓存大小——把最近看过的照片保留在内存中，以便即时切换。
# 内存小的机器请调低这些值。取消注释可覆盖默认值（约 1.2 GB / 8 张照片）。
# preview_cache_max_bytes = 1200000000
# preview_cache_max_entries = 8

[logging]
# "debug", "info", "warning", "error"
level = "info"
```

`backend = "cpu"` 可在 GPU 后端崩溃时关闭 GPU 渲染。

## 更多

* [路线图](docs/ROADMAP.md)
* [更新日志](docs/CHANGELOG.md)
* [参与贡献](CONTRIBUTING.md)

## 许可证

[GPL-3](LICENSE)。

## 支持

如果你喜欢 NegPy，请给我买一卷胶片，让我有更多测试素材 :)

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/marcinzawalski)
