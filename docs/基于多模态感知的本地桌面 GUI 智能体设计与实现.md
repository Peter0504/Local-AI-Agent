基于多模态感知的本地桌面 GUI 智能体设计与实现
第一周技术研究与开发报告（Week 1）
作者： 黄子奇
项目名称： Local AI Agent
研究阶段： Week 1 — Perception and Action Execution
项目仓库： https://github.com/Peter0504/Local-AI-Agent

Abstract
本项目旨在设计并实现一套基于本地计算环境的桌面 GUI 智能体系统，通过屏幕视觉感知、光学字符识别（OCR）、图形界面元素定位及自动化动作执行，实现对 Windows 桌面应用程序的程序化操作。项目采用模块化架构，将环境感知、目标定位、动作执行、结果验证和运行日志分别封装，为后续多模态大语言模型（VLM）集成及复杂任务规划奠定基础。
第一周的研究工作主要集中于基础感知与执行模块的设计和实现。感知模块使用 MSS 获取屏幕图像，结合 EasyOCR/PaddleOCR 适配接口及 Windows UI Automation 提取界面语义信息与元素坐标；动作执行模块通过结构化动作协议和 PyAutoGUI 实现鼠标、键盘和应用程序操作。此外，系统引入动作参数校验、安全过滤、视觉状态差异检测及操作前后文本验证机制，构建初步的 Perceive–Act–Verify 闭环。
当前代码已形成可供后续智能体调用的基础系统框架，但尚未集成本地 VLM 的自主推理与任务规划能力。下一阶段将重点实现模型驱动的动作生成和任务执行。
关键词： GUI Agent；Optical Character Recognition；UI Automation；Desktop Automation；Action Verification；Local AI

1. Introduction
1.1 Research Background
近年来，多模态大模型的发展使人工智能系统逐渐从传统的文本理解与生成，拓展至具有环境感知和交互能力的AI Agent。
桌面 GUI 智能体通过获取计算机屏幕状态、识别图形界面元素并执行鼠标键盘操作，能够在无需直接调用应用内部 API 的情况下完成跨应用操作任务。
然而，GUI 自动化存在以下技术挑战：
图形界面中的目标元素缺乏统一的数据表示形式。
不同应用程序的 UI 结构、屏幕分辨率及 DPI 缩放存在差异。
OCR 可能受到图像分辨率、语言及界面背景的影响。
动作执行成功不等价于用户任务完成。
在本地离线环境中需要同时考虑计算开销、数据隐私和操作安全。
因此，本项目采用分层模块化架构，首先建立独立于大模型推理的感知与动作执行基础设施，再逐步整合多模态模型与任务规划模块。
1.2 Week 1’s research goal
本阶段主要验证本地桌面智能体底层技术架构的可行性。
具体研究目标包括：
建立 Windows 屏幕截图及窗口区域捕获功能。
实现 OCR 文本识别、坐标框提取和可视化。
引入 Windows UI Automation 作为补充定位信息源。
建立统一的鼠标、键盘和应用操作协议。
实现动作输入验证、安全过滤及执行结果反馈。
构建基础的 Perceive–Act–Verify 循环。
2. System Architecture
2.1 Overall Architecture design
系统采用模块化设计，主要包含感知层（Perception Layer）、目标定位层（Target Grounding）、动作执行层（Action Execution Layer）与验证记录层（Verification and Logging Layer）。
系统基础流程可表示为：
Screen Capture → OCR / UI Automation → Target Localization → Action Execution → State Verification → Logging
其中，感知模块负责获取当前界面状态，目标定位模块将文本查询映射至可操作坐标，动作模块负责调用操作系统交互接口，验证模块则通过再次观察界面评估动作产生的结果。
第一周的动作指令主要来自 CLI 命令或预定义 JSON，不涉及自主大模型决策。
2.2 Perception Layer
感知层使用 MSS 获取屏幕图像，并通过统一的 Perceiver 接口调用 OCR 引擎及 UI Automation 读取器。
系统支持以下感知信息：
原始屏幕截图及窗口区域图像
OCR 识别文本与对应 Bounding Box
文本置信度（Confidence Score）
UI Automation 控件名称、类型及位置
屏幕坐标与截图像素坐标的转换信息
感知结果统一封装为 PerceptionResult，以便后续模块调用。
2.3 Targeting and Action Execution Layer
目标定位模块首先尝试通过 Windows UI Automation 查找匹配的控件；若无法定位，则回退至 OCR 文本匹配。
OCR 匹配策略按照精确匹配、子字符串匹配和模糊匹配进行优先级排序。
执行层采用统一的 Action 数据结构，支持点击、双击、移动、拖拽、滚动、文本输入、组合键及应用启动等操作。
这种设计可以使后续 VLM 输出结构化动作，而无需直接依赖底层操作系统接口。
3. Methodology and Implementation
3.1 Screen Capture and Coordinate Mapping
屏幕捕获模块基于 MSS 实现，允许开发者选择完整显示器或指定窗口区域。
由于截图图像的像素坐标与 Windows 操作系统的逻辑坐标可能受到 DPI 缩放影响，系统在图像捕获阶段记录坐标原点与缩放比例。
对于图像内目标点 ((x_p,y_p))，实际屏幕坐标可表示为：
[
x_s=L+s_xx_p,\qquad y_s=T+s_yy_p
]
其中 (L,T) 为截图区域在桌面坐标系中的原点，(s_x,s_y) 为坐标变换比例。
通过显式维护该映射关系，系统能够减少因窗口偏移或显示缩放造成的错误点击。
3.2 OCR Recognition and Text Localization
系统通过统一的 OCREngine 抽象接口支持 EasyOCR 与 PaddleOCR。
当前默认配置使用 EasyOCR，并支持中英文界面文字识别。OCR 模型权重配置为本地读取，禁止运行期间自动下载。
识别处理流程包括图像尺寸调整、文本检测、字符识别、置信度过滤及坐标恢复。
对于原始宽高为 ((W,H)) 的截图，当最长边超过设定阈值 (M) 时，采用缩放比例：
[
r=\min\left(1,\frac{M}{\max(W,H)}\right)
]
模型输出的坐标框随后按照 (1/r) 映射回原始截图空间。
系统还通过最低置信度阈值、无效坐标框过滤和纯标点过滤降低部分识别噪声。
3.3 UI Automation and Multi-Source Target Localization
单纯依赖 OCR 容易受到字体、分辨率和界面渲染方式的影响。
为增加定位信息来源，系统引入 Windows UI Automation 读取控件树信息。
当用户请求定位指定文本时，系统优先根据控件名称与可点击属性选择 UIA 目标，若匹配失败，则使用 OCR 识别结果执行回退查找。
该机制提供一种规则驱动的多源定位策略，但其相对于纯 OCR 方法的准确率提升仍需要通过后续消融实验进行验证。
3.4 Structured Action Protocols and Execution
动作执行模块使用 Action 类描述操作类型和对应参数。
例如，点击操作需要提供屏幕坐标或目标元素 ID，文本输入操作需要提供字符串，组合键操作需要提供键名列表。
动作执行前进行参数类型及结构校验，减少非法指令对系统运行的影响。
此外，安全模块针对部分高风险快捷键和危险命令文本执行规则过滤。应用启动通过允许列表限制可启动的程序范围。
上述机制属于原型级防护措施，尚不能保证对全部潜在危险操作的覆盖。
3.5 Operational Verification and Closed-Loop Feedback
GUI 自动化的重要问题是动作执行成功不代表任务真实完成。
本系统采用操作前后双重观察机制：
捕获动作前界面状态 (S_t)。
执行动作 (a_t)。
等待应用界面完成状态更新。
重新捕获状态 (S_{t+1})。
分析屏幕变化及预期文本是否出现。
记录执行结果、异常信息与耗时。
对于图像变化验证，系统统计超过预设差异阈值的像素变化比例；对于文本验证，则检查预期内容是否在操作后新出现。
进一步地，测试辅助模块允许通过文件系统状态、窗口标题或 UI Automation 信息建立独立于 OCR 的验证条件，从而区分执行层错误与感知层错误。
4. Experiments and Evaluation
4.1 Test Environment
主要目标平台为 Windows 桌面环境。
实验涉及 Python、MSS、EasyOCR、PaddleOCR 适配接口、PyAutoGUI、Windows UI Automation、OpenCV 与 PyYAML。
正式实验应记录 Python 版本、操作系统版本、CPU/GPU 型号、内存配置及 OCR 推理设备，确保结果可复现。
4.2 Evaluation
为评价系统感知与执行性能，本项目采用以下评估指标：
Task Success Rate
[
SR=\frac{N_{\text{successful tasks}}}{N_{\text{total tasks}}}
]
Mean Perception Latency
[
T_{\text{perception}}=\frac{1}{N}\sum_{i=1}^{N}t_i
]
此外，记录动作执行失败次数、目标查找失败次数、验证失败次数及 UIA/OCR 目标来源分布。
4.3 Current Process & Verification
项目代码已提供屏幕捕获、OCR 调试、文本点击、预定义动作执行及感知延迟基准测试接口。
配置中包含低于 2 秒的感知延迟目标，CLI 可以通过多轮运行报告平均延迟和第 95 百分位延迟。
当前还包含针对中英文输入行为的配置测试记录，但完整的测试日志、运行环境及可复现结果仍需统一整理。
因此，本阶段暂不将尚未独立确认的延迟目标或任务成功率作为最终实验结论。
5. Challenges and Limitations
OCR 推理性能： OCR 模型的检测和识别开销会随图像尺寸、文本数量及计算设备变化，需要进一步比较 CPU/GPU 推理性能和图像缩放策略。
界面定位鲁棒性： UI Automation 不适用于全部图形控件，而 OCR 在动态界面及复杂视觉背景下可能出现误识别，需要探索多源融合与目标去重。
输入法兼容性： Windows 中英文输入法状态可能影响自动化文本输入的稳定性，需要继续验证 Unicode 输入与不同键盘布局的兼容性。
验证机制局限： 屏幕发生变化不必然说明任务成功，文本未出现也不必然意味着操作失败。后续需要引入任务级状态判断。
缺乏自主规划： 当前系统以预定义动作和文本查询为主要输入，尚未实现自然语言任务理解、模型驱动决策与多步骤规划。
6. Future Work
第二周将基于现有感知、执行和验证基础设施，重点开发多模态模型驱动的智能体决策层。
核心工作包括本地 VLM 模型接入、截图与界面元素信息的 Prompt 封装、结构化 JSON 动作生成、动作解析与安全校验，以及基于自然语言指令的基础任务规划。
同时，计划利用现有 StepRunner 接口将模型生成的动作与底层执行模块连接，建立可扩展的模型推理与环境反馈循环。
7. Conclusion
第一周完成了本地 GUI Agent 基础系统的代码框架建设，围绕屏幕感知、文本识别、UI 控件定位、结构化动作执行和结果验证建立了相对独立的功能模块。
本阶段的主要工程成果是构建了可供上层智能体调用的底层交互接口，并初步形成了具有日志记录和状态验证能力的操作闭环。
后续工作的重点将从确定性 GUI 自动化转向由多模态模型驱动的自主决策系统，并通过系统化实验评估其任务成功率、感知效率和操作鲁棒性。
References
[1] Local AI Agent Repository. https://github.com/Peter0504/Local-AI-Agent
[2] Jaided AI. EasyOCR. https://github.com/JaidedAI/EasyOCR
[3] PaddlePaddle. PaddleOCR. https://github.com/PaddlePaddle/PaddleOCR
[4] Microsoft. UI Automation Overview. Microsoft Learn.
[5] PyAutoGUI Documentation. https://pyautogui.readthedocs.io/
