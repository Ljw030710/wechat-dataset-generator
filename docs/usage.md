# 使用指南

[返回项目首页](../README.md) · [技术设计](architecture.md)

这套工具完成三件事：

1. 使用私聊或群聊专用的 Prompt Chaining，通过 DeepSeek、CLIProxyAPI 或自定义兼容接口生成固定 JSON 格式的聊天数据集。
2. 把 JSON 分别渲染成微信风格的私聊或群聊 PNG 截图。
3. 将截图和日程标签配对，导出 LLaMA-Factory 使用的 ShareGPT 格式数据。

生成器不从固定主题、人物、地点、物品或句式池中随机搭配。模型先开放构思场景，再使用“人物关系 + 聊天目的 + 具体事件 + 情绪变化 + 细节信息”等结构完成规划、成稿与审校。每段对话限制为 10–12 条短消息；截图采用 iPhone X 的 `1125:2436` 屏幕比例，默认固定为 `900×1949`，不会随对话变成长图或短图。

## 项目目录

```text
Createdate/
├── README.md                 # 项目介绍和快速开始
├── LICENSE                   # MIT 许可证
├── pyproject.toml            # Python 依赖及工具配置
├── uv.lock                   # 依赖版本锁定
├── scripts/                  # 生成、渲染和导出脚本
├── tests/                    # 自动化测试
├── examples/                 # 两段虚构演示 JSON
├── docs/                     # 使用文档和预览图
└── assets/                   # 头像和界面素材及来源说明
```

本项目发布生成工具，不分发作者的工作数据或训练数据集。
`data/`、`output/`、`llamafactory_*/`、`work/` 和 `archive/` 是本地工作目录，
已在 `.gitignore` 中排除；运行相应生成或导出命令时会按需创建输出目录。
首次体验请使用 [README 中的快速开始](../README.md#快速开始)，无需下载完整数据集。

所有命令均在项目根目录执行，脚本入口统一使用 `scripts/` 前缀。
`data/`、`output/` 等相对路径仍以运行命令时的目录为准。

`scripts/` 中的文件按用途分为：

| 用途 | 文件 |
| --- | --- |
| 完整流程 | `run_pipeline.py` |
| 生成私聊、群聊 | `generate_private_dataset.py`、`generate_group_dataset.py` |
| 渲染私聊、群聊 | `render_private_chat.py`、`render_group_chat.py` |
| 导出训练数据 | `export_llamafactory_dataset.py`、`export_group_llamafactory_dataset.py` |
| 合并与整理数据 | `merge_llamafactory_datasets.py`、`organize_all_datasets.py` |
| 追加会话数据 | `append_conversations.py` |
| 公共能力 | `dataset_generation.py`、`conversation_identity.py`、`date_expressions.py`、`schedule_evidence.py`、`annotation_cache.py`、`chat_render_cli.py`、`wechat_screenshot.py` |

`.venv/` 是本地虚拟环境，`__pycache__/`、`.pytest_cache/`、`.ruff_cache/`
是工具自动生成的缓存，已在 `.gitignore` 中忽略。

## 安装

需要 Python 3.11 或更高版本。项目使用 `uv`：

```bash
uv sync
```

## 一条命令完成全流程

配置好下方的 `.env` 后，一次完成 **生成 → 渲染 → 导出**：

```bash
# DeepSeek 私聊，全流程生成 1 条用于查看效果
uv run python scripts/run_pipeline.py private --provider deepseek -n 1 -o output/pipeline/private

# 群聊，使用 .env 中配置的提供商
uv run python scripts/run_pipeline.py group -n 10 -o output/pipeline/group

# 使用已有示例，不调用模型，也不需要 API Key
uv run python scripts/run_pipeline.py private --source examples/private_demo.json -o output/pipeline/demo
```

指定目录中会生成：

```text
output/pipeline/private/
├── conversations.json       # 会话及原始日程；生成时逐条保存
├── images/                  # 渲染的 PNG
└── llamafactory/             # 可迁移的训练数据包
    ├── images/
    ├── *_train.json
    ├── *_eval.json
    ├── annotations_schedule.json
    ├── stats.json
    └── dataset_info.json
```

- `-o` 是结果目录，默认 `output/pipeline/private` 或 `output/pipeline/group`。
- `-n` 是该目录的**目标总条数**，默认 5；已有 1 条时指定 `-n 10` 只补齐 9 条。
- `--mix` 按日程数分配比例（如 `--mix "1:0.55,0:0.20,2:0.20,3:0.05"`），支持无日程负样本（`0`）和 2–3 项多日程；与 `--source` 互斥。不指定时默认全部生成 1 项日程。
- `--source` 接受已有会话 JSON 数组，跳过生成并保存一份会话快照；不能与 `-n`、`--direction` 或 `--mix` 同用。
- `--provider`、`--model`、`--base-url` 与单步命令一致；`--direction` 指定生成方向。
- `--font` 指定中文字体，`--width` 指定截图宽度；绿色气泡固定对应 `participants[0]`，与导出标签保持一致。
- 默认 `--label-mode schedule` 从源日程本地提取标签；`teacher` 会额外使用所选模型标注。
- 默认 `--eval-ratio 0.1`。同一对话的不同导入时刻成组划分，验证比例大于零时至少分配一整组。`--eval-ratio 0` 可全部放入训练集。

新生成的私聊和群聊会额外进行一次标签证据核验，仅依据聊天正文与消息日期（不含具体发送时刻）核对标签原话引用（`k=0` 执行反向核验，`k≥2` 逐项核验）。无须增加参数；顺利生成一条需五次模型请求，修复与重试会增加请求数。
核验是模型辅助检查，仍需人工抽检；已有会话续跑、`--source` 和 `schedule` 导出不会自动追溯核验旧数据。

程序先检查字体和素材，再执行生成。任何阶段失败都会停止后续步骤，已完成的文件保留。
修正问题后使用相同目录和命令重跑，会复用已保存的会话，重新渲染并导出；更换创作方向或模型后希望重新生成时，请使用新的输出目录。
结果目录应专用于一次数据批次。重新导出时会自动清理 `llamafactory/images/` 中已不在当前源数据内的过期 PNG，并保留 `annotations_*.json` 与 `teacher_cache.json` 缓存；中间渲染目录 `images/` 中的旧图片不会自动删除。
已有生成、渲染、导出命令仍可单独使用，详见后续章节。

## API Key 配置

推荐配置一次本地 `.env`，以后直接运行。先在项目根目录执行：

```bash
cp -n .env.example .env
```

用编辑器打开 `.env`，填写需要使用的一组配置。默认 DeepSeek 只需填写密钥：

```dotenv
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=你的密钥
DEEPSEEK_MODEL=deepseek-chat
```

保存后直接运行，下次打开终端也不用重新配置：

```bash
uv run python scripts/generate_private_dataset.py -n 10
```

私聊、群聊生成器及导出器的 `--label-mode teacher` 共用此配置。`LLM_PROVIDER` 可选 `deepseek`、`cliproxy`、`custom`，未配置时仍默认 DeepSeek。
配置优先级为：**显式命令行参数 > 终端环境变量 > 项目根目录 `.env` > 内置默认值**。密钥没有命令行参数，仍可沿用之前的 `export` 方式。
程序按脚本位置定位项目根目录，不读取其他工作目录的 `.env`；解析配置不会修改进程环境，也不会展开值中的 `${...}`。
若终端中曾设置同名变量，修改 `.env` 后需先 `unset` 对应变量，或打开没有预设变量的新终端。

密钥未设置或为空时会在发送请求前报错。本地截图、`schedule` 标注和测试不需要密钥。
`.gitignore` 已排除 `.env`，只发布不含真实密钥的 `.env.example` 模板。

如果密钥曾经暴露，应在提供商控制台撤销并重新生成。

## 可选：配置 CLIProxyAPI

默认的 CLIProxyAPI 地址和模型写在 [dataset_generation.py](../scripts/dataset_generation.py)：

```python
CLIPROXY_API_URL = "http://127.0.0.1:8317/v1/chat/completions"
CLIPROXY_MODEL = "gemini-3.7-flash-high"
```

API Key 优先读取 `CLIPROXY_API_KEY` 环境变量；未设置时读取 Homebrew 配置
`/opt/homebrew/etc/cliproxyapi.conf` 中的第一项 `api-keys`。运行生成命令时明确传入
`--provider cliproxy`，就只会访问本机 CLIProxyAPI，不会请求 DeepSeek。`sol` 仍可作为
旧命令的兼容别名。

查看代理当前实际可用的模型（代理配置变更后也适用）：

```bash
uv run python scripts/generate_private_dataset.py --provider cliproxy --list-models
```

默认使用 `gemini-3.7-flash-high`。如需切换，在命令中传入模型 ID：

```bash
uv run python scripts/generate_private_dataset.py --provider cliproxy --model gemini-3.7-flash-high -n 10 -o data/private_dataset.json
```

也可在 `.env` 中设置 `LLM_PROVIDER=cliproxy`、`CLIPROXY_API_KEY` 和 `CLIPROXY_MODEL`，后续省略命令中的服务商和模型参数。

## 自定义模型服务

保留默认 DeepSeek 和 CLIProxyAPI 的同时，`--provider custom` 可以连接其他兼容服务。
生成器和 `teacher` 导出共用以下配置：

| 模式 | 密钥 | 接口地址 | 模型 |
| --- | --- | --- | --- |
| `deepseek`（默认） | `DEEPSEEK_API_KEY` | 内置 DeepSeek 地址 | `DEEPSEEK_MODEL` 或 `--model`，默认 `deepseek-chat` |
| `cliproxy` | `CLIPROXY_API_KEY` 或代理配置文件 | 本机 CLIProxyAPI | `CLIPROXY_MODEL` 或 `--model` |
| `custom` | `LLM_API_KEY` | `LLM_BASE_URL` 或 `--base-url` | `LLM_MODEL` 或 `--model` |

在项目根目录的 `.env` 中填写以下配置，将密钥、地址和模型替换为实际值：

```dotenv
LLM_PROVIDER=custom
LLM_API_KEY=你的密钥
LLM_BASE_URL=https://your-provider.example/v1
LLM_MODEL=your-model-id
```

随后生成私聊或群聊：

```bash
uv run python scripts/generate_private_dataset.py \
  -n 1 -o data/custom_private.json

uv run python scripts/generate_group_dataset.py \
  -n 1 -o data/custom_group.json
```

`--base-url` 和 `--model` 优先于对应环境变量。基础地址需要包含服务商要求的路径，例如 `/v1` 或 `/compatible-mode/v1`；程序追加 `/chat/completions`，也接受已包含该后缀的完整地址。
密钥只从 `LLM_API_KEY` 读取，不要求以 `sk-` 开头，不会回退到 DeepSeek 的密钥。自定义地址仅在选择 `custom` 时使用。

兼容接口需要接受 Bearer 鉴权、`messages`、`temperature`、`stream: false` 和 `response_format: {"type": "json_object"}`，并在 `choices[0].message.content` 返回 JSON 文本。
项目当前没有为不同服务商自动改写协议或移除不支持的参数；使用其他原生协议的接口需要额外适配。
`--list-models` 仍仅查询本机 CLIProxyAPI，自定义模型 ID 请从服务商获取。

`teacher` 标注同样支持这些模型参数。例如，已有私聊 JSON 和截图时：

```bash
uv run python scripts/export_llamafactory_dataset.py \
  --source data/custom_private.json \
  --images output/custom_private \
  --output output/custom_teacher \
  --label-mode teacher --provider custom
```

上例的截图需先用 `render_private_chat.py` 渲染到 `output/custom_private`。群聊使用对应的群聊导出脚本。
`schedule` 模式始终在本地运行，不创建模型客户端，也不要求配置密钥。
`schedule` 模式每次都根据当前源数据重新计算标签，可直接向同一输出目录重新导出。
`teacher` 模式使用 `teacher_cache.json` 保存每条标签及其请求指纹；只有源内容、服务商、接口地址、模型、标注提示和采样温度均未变化时才复用。修改其中任一项后，受影响的样本会重新调用模型标注，其他样本继续复用。
缓存不会记录 API Key，单独更换密钥不会触发重新标注。标注逻辑版本变化时也会使缓存失效。
旧版本的 `annotations_teacher.json` 没有请求指纹，下次 `teacher` 导出会重新标注并建立缓存，可能产生 API 费用。导出的 `annotations_*.json` 仍保持原格式，并只包含本次源数据中的会话。
修改对话正文后，需先重新渲染截图再导出；标签缓存不会检查图片与源对话是否一致。

## 第二步：生成固定格式数据集

私聊和群聊只使用两个独立生成入口。`generate_private_dataset.py` 包含私聊的五要素公式和完整提示链；`generate_group_dataset.py` 包含群聊的场景公式和完整提示链。`dataset_generation.py` 提供模型接口、固定 JSON 校验、重试和批量写入等公共能力，不负责提供题材或模板。

生成 10 条私聊：

```bash
uv run python scripts/generate_private_dataset.py --provider cliproxy -n 10 -o data/private_dataset.json
```

生成 10 条群聊：

```bash
uv run python scripts/generate_group_dataset.py --provider cliproxy -n 10 -o data/group_dataset.json
```

默认不限定题材。如果希望给模型一个开放方向，可以使用可选参数，例如：

```bash
uv run python scripts/generate_private_dataset.py --provider cliproxy -n 10 -o data/private_dataset.json \
  --direction "围绕不同年龄和关系中的真实沟通，不限定具体行业或事件"
```

`--direction` 只提供创作意图，不会变成固定词库。批量生成时，最近生成的主题会传给下一条，减少关系和事件重复。私聊数据会依次经过：

1. 五要素场景蓝图：自主构思人物关系、聊天目的、具体事件和一个未来仍需执行的明确约定，此时锁定绿色气泡负责人、任务、日期、时间和可选提醒，但不写台词。
2. 人物与节拍规划：继承蓝图，规划人物语言习惯、10–12 个消息节拍和小波折，并确保右侧绿色发送者亲自说出最终任务、日期和时间，此时仍不写完整台词。
3. 对话成稿：同时依据蓝图与节拍生成自然、简短的聊天 JSON；`schedule` 必须与蓝图中的最终约定完全一致。
4. 对照质检：再次读取原始蓝图、节拍和草稿，逐项检查内容覆盖、真实感与固定格式，并消除“时间不变”“还是那个安排”等无法直接抽取的模糊表达。

群聊使用独立公式“群聊关系 + 眼前事项 + 成员状态 + 明确约定 + 自然落点”，四段链依次负责场景蓝图、人物互动节拍、群聊成稿和对照质检。它会额外检查至少三人发言、成员位置与语气不同、避免机械轮流、信息逐步出现，默认锁定绿色方明确参与的一项未来约定（指定 `--mix` 时按比例生成 0–3 项）。

质检后还有本地硬校验。生成阶段会在 2024–2028 年间抽样参考日期（并提升 12 月下旬比例以覆盖跨年场景），按 40% 具体月日 / 30% 相对日期（今天/明天/后天/大后天） / 30% 星期（周X/本周X/下周X）分配日期表达风格。日期换算以消息日期 `d` 为基准：`周X` 取严格晚于 `d` 的最近一个周X（当天同星期视为有歧义并拒绝），`下周X` 取下一个自然周（周一开始）的周X，`M月D日` 取不早于 `d` 的最近有效公历日期。`schedule` 允许包含可选 `note` 字段，非空时必须在绿色气泡中出现并通过证据核验；通过 `--mix` 还可按比例生成无日程负样本（反向核验）及 2–3 项日期时间互不相同的多日程样本。

## 固定 JSON 格式

私聊顶层只能有以下 5 个字段；群聊会在末尾额外包含 `group_name`，作为截图标题使用。
下面仅展示字段结构，消息已省略，不能作为完整训练样本；可直接运行的完整数据见
[私聊示例](../examples/private_demo.json)和[群聊示例](../examples/group_demo.json)：

```json
{
  "conversation_id": "conv_private_20260712_101500_0001",
  "messages": [
    {
      "speaker": "小林",
      "text": "明天下午的电影先取消吧，我临时有事。",
      "time": "2026-07-12 10:15"
    }
  ],
  "participants": [
    "小林（临时有事）",
    "阿哲（负责订票）"
  ],
  "schedule": [
    {
      "date": "2026-07-18",
      "owner": "小林",
      "task": "重新购买电影票",
      "time": "17:00"
    }
  ],
  "topic": "朋友取消电影并改期"
}
```

固定规则：

- `conversation_id`、`messages`、`participants`、`schedule`、`topic` 不得缺少或增加。
- `conversation_id` 必须由 1–120 个英文字母、数字、下划线或连字符组成，不能使用系统保留文件名（如 `CON`、`NUL`）。同一批次或续跑文件内必须唯一，且不得仅大小写不同。
- 截图与导出共用 `<conversation_id>.png` 命名规则。重复 ID 或非法字符会明确报错，不再自动替换字符或增加数字后缀。旧数据若含冒号、空格、路径分隔符等，请先修改源 JSON 的 ID，再重新渲染并导出。
- 群聊必须额外包含 `group_name`：2–12 个字符的正常群名，例如“周末搭子群”；它不能是事件摘要。`topic` 仍用于概括本次聊天内容。
- `messages` 固定 10–12 条；每条最多 28 个汉字，建议保持在 8–22 字。
- 消息字段固定为 `speaker`、`text`、`time`。
- 时间固定为 `YYYY-MM-DD HH:MM`，并按时间递增。
- 私聊恰好 2 位参与者；群聊为 3–5 位参与者。
- `speaker` 使用参与者括号前的姓名。
- `schedule` 只记录聊天结束后仍有效的最终安排（0–3 项）。默认生成 1 项明确约定，使用 `--mix` 可混合 0/1/2/3 项。
- 日程字段顺序为 `date`、`owner`、`task`、`time`，可选末尾追加 `note`（旧数据缺少 `note` 时导出视为空字符串）。
- 不添加 `chat_type`。程序通过参与者人数判断私聊或群聊，因此仍兼容给定的示例结构。

数据集输出为 JSON 数组；截图脚本也兼容单个会话对象、JSONL 和包含 JSON 文件的目录。

## 第三步：生成截图

生成数据后，私聊数据使用私聊渲染脚本：

```bash
uv run python scripts/render_private_chat.py data/private_dataset.json -o output/private
```

群聊数据使用群聊渲染脚本：

```bash
uv run python scripts/render_group_chat.py data/group_dataset.json -o output/group
```

默认将 `participants[0]` 作为“我”，显示在右侧绿色气泡。可切换身份：

```bash
uv run python scripts/render_private_chat.py data/private_dataset.json \
  --self "阿哲" \
  -o output/private
```

群聊截图会显示其他成员的姓名；私聊截图不显示多余姓名标签。两个入口都会检查参与人数、消息数量和单条长度。遇到 10–12 条消息时会自动使用紧凑排版，以保持固定手机截图尺寸。

仍保留 `wechat_screenshot.py` 作为自动判断类型的兼容入口。它同样固定为 `1125:2436`，内容放不下时会要求缩短对话，不会扩展成长截图；新数据集仍建议使用上面的两个严格入口。

当前唯一保留的样式默认使用项目内的非人物动画头像素材板（只含动物、风景、植物和日常物品）。底部输入栏使用固定的 `assets/ui/wechat-footer.png` 整图素材，渲染时直接粘贴，不再用代码绘制按钮图标。

## 测试

```bash
uv run pytest -q
```

不需要模型 API Key 即可运行本地测试和截图生成。生成器和导出器的 `teacher` 模式会调用命令指定的模型提供商，默认使用 DeepSeek。
使用 `--provider cliproxy` 时，生成器连接本机代理，代理仍可能将请求转发到上游服务；这不代表模型在本机离线运行。

## 代码风格

Python 代码参照 [Google Python 风格指南](https://zh-google-styleguide.readthedocs.io/en/latest/google-python-styleguide/contents.html)：
使用 4 空格缩进、80 字符目标行宽，按标准库、第三方库和项目模块分组导入。
通过模块名访问函数和类，类型注解所需的名称可以直接导入。

公共接口和复杂逻辑使用 Google 风格文档字符串；参数含义、返回值或异常不直观时，
补充 `Args`、`Returns`、`Raises`，并说明原地修改和文件写入等副作用。
行内注释解释约束或处理原因，不重复描述代码已经表达的操作。
模型提示词属于运行数据，保留原文及空白；不为满足行宽而改变提示词内容。

Ruff 配置和版本已纳入 `pyproject.toml` 与 `uv.lock`，覆盖格式、导入排序、
常见错误和文档字符串规范；业务语义和注释是否有用仍需人工检查。

```bash
uv run ruff format .
uv run ruff check .
```

只检查、不修改文件时运行 `uv run ruff format --check .`。

## 导出 LLaMA-Factory 图片文本对

截图工作流保持不变。私聊数据和截图生成完成后，运行独立导出器：

```bash
uv run python scripts/export_llamafactory_dataset.py \
  --source data/private_dataset.json \
  --images output/private \
  --output llamafactory_data \
  --label-mode schedule
```

导出器把 `participants[0]` 视为右侧绿色气泡发送者，使用源消息标注绿色气泡中最终有效的日程，
白色气泡只用于解析上下文。新版 Prompt Chain 会让动作、日期和自然钟点直接出现在绿色气泡中，
并让 `schedule.owner` 固定指向该发送者，从而减少截图内容与监督答案之间的歧义。监督输出固定为：

```json
{
  "items": [
    {
      "title": "在静安书店见面",
      "date": "2026-07-18",
      "time": "15:00",
      "note": "记得带上方案"
    }
  ]
}
```

`schedule` 模式在本地筛选首位参与者的有效事项。按每条消息的日期理解相对时间，按导入时刻过滤过期项。可用 [双时间锚点](#双时间锚点) 的离线示例检查输出。
如需让标注模型阅读绿色气泡文本并生成/补充标注，可使用
`--label-mode teacher`。`llamafactory_data/` 会包含复制后的图片、按聊天内容分组的训练与验证 JSON、
可断点续跑的标注缓存、`stats.json`（记录各 `k` 值分布与 `note` 覆盖率），以及可直接放在 LLaMA-Factory `dataset_dir` 中使用的 `dataset_info.json`。

## 双时间锚点

“明天”相对于说这句话的日期。判断约定是否过期时使用本次导入时间。截图顶部的钟只反映拍摄时间。按以下方式使用离线虚构样例，原图与原始消息均保留。

~~~bash
uv run python scripts/run_pipeline.py private --source examples/time_private.json -o output/time_check/private
uv run python scripts/run_pipeline.py group --source examples/time_group.json -o output/time_check/group
uv run python scripts/merge_llamafactory_datasets.py --private output/time_check/private/llamafactory --group output/time_check/group/llamafactory --output output/time_check/combined
~~~

源会话保留聊天结束时的 `schedule`。请先合并改期，移除取消和已完成事项。历史数据重新导入时，本地模式依靠这些已标注的候选，无需重新请求语言模型。`llamafactory/annotations_schedule.json` 是本次导入对应的最终答案。约定已过期时，答案可能为 `{"items":[]}`，原候选留在 `past_due_review.json`，便于人工判断。当前只按本人发言中的时间表达作一致性校验，不自动推断复杂对话中的取消对象。

| 字段 | 用法 |
|---|---|
| `messages[].time` | 当地发言时间，格式为 `YYYY-MM-DD HH:MM`。相对日跟随原消息，不能用最后一条消息替代 |
| `conversation_anchor_datetime` | 由最后消息派生的会话参考时间，跨午夜时仍须看各条日期。无法确认时为 `null` |
| `captured_at` | 拍摄时间，默认取最后消息时间。相同图片晚些导入不改变顶栏时钟 |
| `imported_at` | 本条样本的模拟当前时刻，缺省为拍摄时间 |
| `timezone` | IANA 时区名，缺省 `Asia/Shanghai`。两个时刻须用带偏移量的 ISO 8601 格式 |
| `anchor_reliable` / `anchor_source` | 日期不可靠时填 `false` 和 `import_fallback`。隐藏日期分隔符与训练输入的拍摄日期，无法确定的日期时间用 `null`，原话存入备注 |

要求最后发言不晚于拍摄，拍摄不晚于导入。明确的时刻早于导入时才判过期，恰好相等仍保留。只有日期时保留至该日结束。明确承诺但未指定日期时，`schedule` 中的 `date` 与 `time` 可同时为 `null`。同一条包含多个无法换算的时间时，应逐项在源 `note` 中保留原话。

- 新生成默认用 `--time-mode mixed`，由消息内容与 `--seed` 决定模拟延迟，不依赖机器当前时间和答案。拍摄相对会话结束延后 0–4 分钟。导入相对拍摄随机延后 0–14 分钟、1–24 小时、1–2 天或 2–5 天，四档近似权重为 65%、20%、10%、5%。`--time-mode immediate` 可模拟直接导入。
- `--source` 默认保留已有时刻。无元数据的旧会话按即时导入兼容，仍导出时间信息。可给历史输入指定 `--time-mode mixed`，已有显式时间保持不变。用 `--imported-at 2026-09-21T16:00:00+08:00` 覆盖导入时间，另可给出 `--captured-at`。复现实验请使用新输出目录。
- SFT 的 user 消息带图和时间信息，assistant 只返回 `items`。`time_context.json` 保存来源与分组。带新时间的源会话必须与重新渲染的图片对应，换图或改拍摄时间后要重渲染。改导入时间可复用原图。
- 已有合并集如要保持旧分区，可用 `scripts/rebuild_time_dataset.py --review <待复核.jsonl> -o <新目录>`。要求每行有 `id`，原始 `data/private_dataset.json` 和 `data/group_dataset.json` 包含所有未隔离的会话。额外的 `clock_pairs_train.jsonl`、`clock_pairs_eval.jsonl` 每相邻两行引用同一张图，先于和晚于约定导入，各自只在原分区使用。它们没有登记进默认训练集。

## 语义评测

### 生成专用补充集

在仓库根目录运行以下命令。输出路径必须是新目录，原训练集和验证集均保持不变。

```bash
uv run python scripts/semantic_pack.py --out output/semantic_demo
```

如已有双时间数据，可在上面的命令中追加 `--legacy output/bubbletodo_dual_time_v1`，同时为已有主验证集和早晚对照生成 `legacy_eval.jsonl`。旧数据不猜测取消原因，没有核实的等义标题时保留空列表。

| 文件 | 用途 |
|---|---|
| `wechat_schedule_combined_train.json` | 192 张补充训练图，每个输入只有一份待办 JSON |
| `wechat_schedule_combined_eval.json` | 48 张验证图，题材物品和部分措辞与新增训练集分开 |
| `semantic_eval.jsonl` | 按导出次序编号的评测信息，含可见消息、本人角色、时间、等义标题、关键事实、引用和被取消或被替代的事项 |
| `legacy_eval.jsonl` | 可选，按原导出次序生成 main 和 pair 标识 |

八类私聊各有 24 张训练图、6 张验证图。包括单件、双件、三件、全部取消、取消其一、改期其一、仅对方执行和双方分工。每张图都使用受控模板，时间集中于次日。适合做专项诊断，不能据此推算真实微信准确率。用同一聊天的多种导入时间做对照时，所有版本留在同一个分区。

评测信息不注册到 `dataset_info.json`，模型的输入只有截图和原有时间指令。只有在明确引用的原文里才能增加执行细节。新样本中的等义动词通过成对词表生成，未枚举的正确表述可以由复核确认。

### 离线硬性检查

预测文件每行是一条 JSON，最少含 `id` 和 `text`。编号取自评测文件，`text` 保留原始模型输出字符串。可附加 `gold` 做错位检查。必须提供所选评测文件的全部编号。脚本按编号对齐，拒绝重复、遗漏或多余的记录。

```bash
uv run python scripts/semantic_score.py output/semantic_demo/semantic_eval.jsonl \
  output/predictions.jsonl --out output/scores.json
```

- 输出结构错误单独报告。错误 JSON 不能算作正确空数组。
- 日期按消息当天换算相对日期，导入时间决定事项是否仍有效。明确的日期和时刻精确到分钟。
- `slot_matches` 只计时间对齐数量。整组时刻正确也可能把动作和时间配反。`known_matches` 要求同一项同时满足标题、备注和日期时间，允许已收录的等义标题、条目重排，禁止一个预测重复配对。
- `blocked_title_hits` 只反映文字相同的被排除事项，无法覆盖所有改写。结合 `cancelled` 和 `other` 分组的误建数判断。早晚测试单列有无切换和时刻条件。
- 选模型时分别比较有效事项的完整性、遗漏、取消和过期误建，保留始终输出空数组的对照。JSON 逐字分数仅用于回查。

### 可选的 DeepSeek Flash 复核

此步骤需要联网，涉及对外发送合成数据及模型费用。先检查输入只含可分享的合成文本。以下示例只选三条，裁判接收文本、角色、时间、核心事实、参考答案和候选输出。模型名称、图片、场景设定和本地路径不进入请求正文。

```bash
printf '%s\n' '["challenge-000","challenge-001","challenge-002"]' > output/ids.json
uv run python scripts/semantic_review.py prepare output/semantic_demo/semantic_eval.jsonl \
  --predictions output/predictions.jsonl --tag run1 --ids output/ids.json --out output/jobs.jsonl
uv run python scripts/flash_judge.py output/jobs.jsonl --ledger output/ledger.jsonl --budget 3
uv run python scripts/semantic_review.py join output/semantic_demo/semantic_eval.jsonl \
  --predictions output/predictions.jsonl --tag run1 --ids output/ids.json \
  --ledger output/ledger.jsonl --out output/reviewed.jsonl
```

调用时从终端隐藏输入密钥。使用 [DeepSeek Flash 官方接口](https://api-docs.deepseek.com/quick_start/pricing/)，不依赖造数服务设置。每条最多请求一次。预算按同一个 ledger 的累计预约数计算，包含失败和中断。恢复时用相同文件与标签，重复编号不重新收费。切换模型输出、题目和裁判指令时保留旧记录，使用新标签。不要上传日志和工作数据。

程序核对裁判返回的枚举、条目对应、本人引文和消息序号。返回的 `verified` 仅表示通过这些程序检查。即使原文引用正确，模型仍可能误读候选标题。`needs_review` 表示需要检查证据和候选事实。未知改写保留待确认状态，时刻、数量、取消或身份错误不可由裁判覆盖。离线校准时应单列正确同义、相似但动作错误、对象替换、改期、整项取消和只取消其一，记录误放与误拒。

### 成组验证确认、取消和改期

```bash
uv run python scripts/contrast_pack.py --out output/contrast_demo
```

每组包含 7 张受控私聊截图，分为两个前缀。第一种前缀只涉及一件事，生成保留、全部取消两版。第二种先明确两件事，生成保留两件、取消第一件、取消第二件、改第一件时间、再加第三件共五版。在同一前缀中只改变第 7 条消息，其他消息、人物和时间不变。每张图输出一份 JSON。完整对照组不跨分区，新增物品与上次的专项验证词表分离。训练集有 24 组共 168 张，验证集有 6 组共 42 张。

验证时用单独的预测文件和本目录的 `semantic_eval.jsonl`。该文件的编号从 `challenge-000` 开始，不能直接与其他版本相同编号的文件拼接。可按 `family` 检查同一组多张图是否同时预测正确。模板间有大量共享内容，只能按 6 个验证组解释测试范围。

截图时刻与导入时刻相同的样本适合训练模型提取当时仍有效的承诺。实际导入更晚时，可以先保留截图时刻的候选，再用程序根据真实导入时刻逐项过滤。保持原图和消息日期不变，避免把“明天”移动到导入后的第二天。只有日期的事项保留到当地当天结束。无法确定日期时保留待确认信息，不能猜测具体时刻。不要将尚未筛选的候选直接作为提醒写入日历。
