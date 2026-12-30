# 龙泡泡桌面指针 · LongPaopao Cursor

一款极低占用的 **Windows 纯原生 C++20 桌面龙泡泡鼠标伴侣**——零 `.NET`、零 `WebView2`、零 GPU 渲染上下文（不创建任何 D3D/Vulkan/OpenGL 上下文），官方预编译单文件仅约 **365 KB**，双击即用。

当前首个实装形象为 **黍泡泡（Shu Bean）**，使用纯 CPU AVX2 8 路 SIMD 真 3D 解析 SDF（有向距离场）实时渲染，兼具圆润立体手感、平滑解析抗锯齿与高刷游戏兼容性。

![黍泡泡全角度与 Q 版动作预览](docs/preview.png)

---

## 核心特性

* **纯原生极致轻量（Route 3+）**
  * **纯 C++20 + Win32 API**：官方独立发布版无需安装 WebView2、.NET 或任何外部 VC++ 运行库 DLL，单文件绿色便携运行。
  * **零 GPU 渲染上下文 / ~10–15 MB 内存**：纯 CPU 4 线程动态任务窃取 + AVX2 8 路分块圆锥步进渲染，不创建任何 D3D/Vulkan/OpenGL 上下文，不抢占游戏显存与渲染管线。
  * **极致低占用高刷**：支持 `30 / 60 / 120 FPS` 刷新率上限与高精度 `WaitableTimer` 帧节奏控制，并内置睡眠身体缓存与局部 `Zzz` 裁剪。在 Ryzen 9 7945HX 上实测（渲染耗时）：`204×204` 平均 **~1.58 ms/帧（630+ FPS 上限）**，`306×306`（150% DPI）平均 **~2.77 ms/帧（360+ FPS 上限）**，睡眠态平均 **~1.37 ms/帧**。
  * **平滑解析抗锯齿**：连续 3D `minDist` 解析外描边与暖白贴纸框 + SDF 次近材质平滑内缝线 + 切平面 4× 贴花抗锯齿。
* **角色与多段 Q 版互动动画**
  * **360° 真 3D 造型**：无颈水滴白团子、粗短双叉黄→钴蓝渐变龙角、右角乳白玉珠串、左角细白绳环与素面朱红布条、3 枚连续黄三角背刺、双侧对称 5 格灰稻田“X”格纹、4 枚低矮圆润小黄脚、深钴蓝 3D 祥云卷尾。
  * **丝滑过渡状态机**：
    * 追逐移动 → 急停缓冲回弹 → 待机眨眼 → 犯困点头打盹 → 扭动慢慢趴下收爪 → 睡觉冒 `Zzz` → 醒来伸懒腰弹起；
    * 左/右键点击：`> <` 扑跳；按住拖拽：压低肚皮前推；滚动滚轮：弹跳翻滚；
    * **中键点击**：触发经典 **“拉长豆（Long Bean）”** 竖直拉长；
    * **附近轻柔来回抚摸**：`^ ^` 开心伸舌蹦跳冒爱心；**快速剧烈晃动**：`O O` 惊吓压扁冒三刺惊叹号；
    * **追逐速度可选**：支持 **涡轮加速**（持续追逐按时间平滑飙升并触发彩虹冲刺，跨屏 1 秒到位；半路反向甩鼠触发真实惯性急刹滑行与正面丝滑掉头，随后从慢跑重新起速）与 **原速** 两种模式。
* **游戏与复杂桌面场景友好**
  * **纯 Raw Input 鼠标监听**：仅订阅鼠标 HID，**零键盘钩子、零进程注入**，兼容高回报率电竞鼠标与反作弊环境。
  * **默认不破坏原系统/游戏指针**：保留原始系统指针与游戏/软件自绘光标，不冲突、无崩溃丢指针风险。
  * **全屏/游戏自动静默**：自动检测独占全屏、无边框全屏游戏以及 FPS 光标区域锁定，自动隐藏窗口并释放开销；日常打字/按退格键隐藏系统光标时不会误消失。
  * **实用托盘开关**：尺寸（小/中/大）、追逐速度（涡轮加速/原速）、刷新率上限、**选字/输入时透明度百分比可调（100% / 80% / 60% / 40% / 25% / 15%）**、贴纸白边开关、截图/录屏隐身（`WDA_EXCLUDEFROMCAPTURE`），配置自动保存至同目录 `preferences.ini`（不写 C 盘）。

---

## 运行要求与快速使用

* **系统与硬件要求**：Windows 10（1803 及以上）或 Windows 11 **x64**，需支持 **AVX2** 指令集的处理器（2013 年后的主流 Intel/AMD 处理器均已支持）。

1. 前往 [Releases](https://github.com/leaf0329/longpaopao-cursor/releases) 下载 `ShuBeanCursorDesktop.exe`。
2. 直接双击运行，系统托盘会出现迷你黍泡泡图标：
   * **双击托盘图标**：暂停 / 恢复龙泡泡；
   * **右键托盘图标**：调整尺寸、速度、帧率、选字半透明百分比、演示动作或退出；
   * **悬停托盘图标**：实时查看当前帧率与单帧渲染耗时。

---

## 从源码构建

支持 **GNU Make（MinGW-w64 / MSYS2 / Clang / Linux 交叉编译）**、**CMake** 与 **MSVC PowerShell 脚本** 三种方式：

### 方式一：Make（MinGW-w64 / MSYS2 / Linux 交叉编译）

```bash
make
# 也可单独构建或运行基准测试：
# make desktop / make cli / make benchmark / make clean
```

### 方式二：CMake（MSVC / MinGW / Ninja / Visual Studio）

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

### 方式三：MSVC 一键脚本（Visual Studio 2022 Build Tools）

```powershell
.\build.ps1
```

构建产物位于 `build\`：
* `build\ShuBeanCursorDesktop.exe`：无控制台窗口的桌面主程序（双击即用）
* `build\ShuBeanCursor.exe`：命令行版，支持离线出图与性能基准测试：

```powershell
# 运行 100% DPI (204x204)、150% DPI (306x306) 与睡眠缓存渲染基准测试
.\build\ShuBeanCursor.exe --benchmark

# 生成 12 宫格全角度 + Q 版动作预览图
.\build\ShuBeanCursor.exe --preview-sheet .\build\preview_sheet.png
```

---

## 致谢与声明

* 桌面光标伴侣交互创意致敬 Bitan Paul（[@bitan_builds](https://x.com/bitan_builds)）的 *Cat Cursor* 概念，以及社区各开源原生实现带来的性能优化思路。
* 本项目为纯个人兴趣制作的**非商业同人开源小工具**，形象原型灵感源自《明日方舟》黍泡泡（龙泡泡）相关设定，相关角色版权归原版权方所有；代码部分采用 [MIT License](LICENSE) 开源。
