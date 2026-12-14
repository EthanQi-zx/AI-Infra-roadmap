# 从零手搓一次 LoRA 微调：Linux 服务器 + Python 虚拟环境

这份教程带你完成一条真正能运行的路线：先用几条自己写的中文问答训练一个开源小模型，再加载训练结果，让它回答新问题。这里的 **LoRA（低秩适配）** 是一种节省训练资源的方法：保留模型原来的大部分参数，只训练额外添加的一小部分参数。**参数**是模型从训练中学到的数值。

我们的目标是学习完整过程，不是靠十几条数据造出一款可靠的客服产品。你会看见数据如何进入模型、模型怎么计算错误、怎样更新参数，以及怎样把训练成果重新加载出来。

## 1. 先看全貌

项目模拟一家名叫「星芽书店」的虚构店铺，让模型学习回答营业时间、地址等问题。它适合用来理解微调如何改变模型的回答习惯；真实信息经常变化时，把资料放在可更新的知识库里供模型查询，往往比反复训练更合适。

这次选 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)：它是已经学过大量语言知识、并经过指令训练的小模型。**预训练权重**是这些已有知识对应的数值文件。相比从零训练，微调能复用它的语言能力；相比修改所有参数的全量微调，LoRA 需要训练和保存的参数更少。

```text
你写的店铺问答
    ↓ 整理成逐行存放的训练数据
把文字转换成数字，并标记哪些答案需要学习
    ↓
加载原模型 + 加入少量可训练的 LoRA 参数
    ↓
模型猜答案 → 计算猜错多少 → 更新 LoRA 参数 → 重复
    ↓
保存 LoRA 参数 → 重新加载原模型和 LoRA 参数 → 输入问题 → 输出回答
```

**训练**是用示例调整参数；**推理**是训练结束后用模型生成回答。**数据集**就是集中存放的示例；我们自己生成一个很小的数据集，不需要下载第三方数据集。

## 2. 开始前：确认你的电脑

这条路线面向 **Linux 服务器、Python 3.11.4 和 NVIDIA 显卡**。NVIDIA 显卡负责加速计算；这里的 **GPU** 就是显卡上的计算处理器。**显存**是显卡自己的工作内存，和电脑普通内存不同。

- 建议 NVIDIA 显卡至少有 8 GB 显存，16 GB 更宽裕；是否足够取决于具体显卡、驱动、其他程序和系统状态，无法保证。
- 建议至少预留 6 GB 工作目录空间，另为下载缓存预留数 GB。模型主要权重文件约 988 MB，下载及安装时的额外空间取决于环境。服务器可用空间和配额需要你确认。
- 首次下载需要能访问 [Hugging Face 模型页面](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 和 Python 软件包源。Hugging Face 是提供模型文件的平台。
- 没有 NVIDIA 显卡、显卡驱动过旧，或者你使用 AMD/Intel 显卡时，这份 GPU 安装路线不能直接照搬：这里需要你确认设备和可用方案。不要把下面的 CUDA 安装命令当成所有显卡通用方案。

在 **Linux 终端，任意目录**执行：

```bash
nvidia-smi
```

这条命令查看 NVIDIA 驱动是否能识别显卡。找到显卡名称、`Driver Version`、显存总量和当前使用情况；如果命令不存在或看不到显卡，先确认你是否位于有 GPU 的计算节点，必要时联系管理员检查驱动。输出中的 `CUDA Version` 表示驱动支持的 CUDA 版本上限，并不代表你本机安装的 CUDA 开发工具版本。**CUDA** 是 NVIDIA 提供的显卡计算平台。

如果服务器由任务调度系统管理，什么时候可以直接使用 GPU、如何申请 GPU，需要你确认服务器的使用规则；不要假定登录节点有可用显卡。

> 版本匹配：本教程安装自带 CUDA 12.1 运行组件的 PyTorch 2.5.1，因此通常不需要单独安装 CUDA Toolkit。**PyTorch** 是负责模型计算和训练的 Python 软件库。驱动必须足够新，具体兼容性取决于你的驱动；若 `torch.cuda.is_available()` 为 `False`，先检查驱动和安装来源，不要盲目反复安装不同版本。安装命令参照 [PyTorch 官方历史版本页面](https://pytorch.org/get-started/previous-versions/)。

## 3. 创建项目和环境

下面约定项目目录为 `/home/qizixiang/qizixiang_nfs_data/Lora微调Qwen2.5-0.5B-Instruct`。你说目前目录为空，下面会从零创建所需文件。路径包含中文，建议按示例加引号。命令在 Linux 终端执行；下面的示例按常见的 bash 终端编写。

### 3.1 选择 Python

**Python** 是我们写训练代码使用的编程语言。你当前的 `python --version` 显示 3.11.4，本教程直接用它创建虚拟环境，不需要为了本教程另装 Python 3.10。你看到的 `(base)` 说明当前很可能处于 Conda 基础环境；**Conda** 是一种管理软件和 Python 环境的工具。下面的 `.venv` 仍是单独的 Python 虚拟环境，它会使用创建时选定的 Python。

在 **Linux 终端，任意目录**执行：

```bash
python --version
which python
```

第一行确认版本仍为 `Python 3.11.4`，第二行显示当前 Python 的实际路径。这里需要你确认：换一个登录窗口或计算节点后，`python` 是否仍指向这个版本。如果不是，先切回提供 Python 3.11.4 的环境，或使用服务器提供的对应 Python 可执行文件路径。

### 3.2 创建文件夹与虚拟环境

**虚拟环境**是项目专用的 Python 软件安装目录，可以避免不同项目的软件版本互相干扰。`mkdir -p` 允许目录已存在时重复执行，也会在需要时创建上级目录。

在 **Linux 终端，任意目录**执行：

```bash
cd '/home/qizixiang/qizixiang_nfs_data/Lora微调Qwen2.5-0.5B-Instruct'
mkdir -p data models outputs
python -m venv .venv
```

`cd` 进入项目，`mkdir` 创建数据、模型和结果目录，最后一行创建 `.venv` 虚拟环境；这一行可能需要几分钟。

接下来在 **Linux 终端，项目目录**执行：

```bash
source .venv/bin/activate
python --version
which python
```

第一行让当前终端使用该虚拟环境；版本应为 `Python 3.11.4`，路径应位于项目的 `.venv/bin/python`。提示符可能仍包含 `(base)`，以 `which python` 的实际路径为准。以后重新登录或打开新终端，都要先进入项目目录并重新激活。训练结束可执行 `deactivate` 退出虚拟环境。

若 `venv` 创建失败，先看报错：缺少 `venv` 或 `ensurepip` 时，需要服务器提供对应 Python 的虚拟环境组件；没有管理员权限时请联系管理员，不要直接修改系统 Python。

### 3.3 设置缓存并安装依赖

**依赖**是代码需要调用的软件包；**缓存**是下载后留存、便于以后复用的文件。Linux 服务器没有 Windows 的 D 盘，原先约定的 `D:\codex-tmp` 路径不能直接套用。这里需要你确认服务器上允许存放缓存、有足够空间的目录；可以向管理员询问，也可以确认已有的专用缓存位置。**NFS** 是让多台机器共享文件的存储方式，共享目录是否适合放缓存取决于服务器规定。

先把下面第一行的占位路径改成你确认过的绝对路径，例如管理员指定的缓存目录下面的 `lora-demo`；不要原样执行占位路径。`export` 只影响当前终端和从它启动的程序，新终端需要重新设置。

在 **Linux 终端，项目目录，已激活虚拟环境**执行：

```bash
export LORA_CACHE_ROOT='/这里填写已确认的服务器缓存目录/lora-demo'
export PIP_CACHE_DIR="$LORA_CACHE_ROOT/pip"
export HF_HOME="$LORA_CACHE_ROOT/huggingface"
export PYTHONDONTWRITEBYTECODE=1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==4.46.3 peft==0.13.2 accelerate==1.1.1 huggingface_hub==0.26.2 safetensors==0.4.5
```

`pip` 是 Python 的软件包安装工具。第二条安装命令使用 PyTorch 官方的 CUDA 12.1 软件包来源；最后一条安装模型加载、LoRA 和权重读写所需的库。固定版本是为了让教程中的接口保持一致。`PYTHONDONTWRITEBYTECODE=1` 减少项目中自动产生的 Python 字节码缓存。

如果普通 Python 软件包下载缓慢，可以把**最后一条**命令改成以下写法；镜像是软件包的另一份下载站点，可用性取决于网络环境。不要把 PyTorch 的 CUDA 安装命令也换成这个普通镜像，否则可能装不到所需版本。

```bash
python -m pip install transformers==4.46.3 peft==0.13.2 accelerate==1.1.1 huggingface_hub==0.26.2 safetensors==0.4.5 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3.4 一条命令检查环境

在 **Linux 终端，项目目录，已激活虚拟环境**执行：

```bash
python -c "import sys, torch, transformers, peft; print('Python:', sys.version.split()[0]); print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda); print('GPU 可用:', torch.cuda.is_available()); print('显卡:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '未识别'); print('Transformers:', transformers.__version__, 'PEFT:', peft.__version__)"
```

预期能看到 Python 3.11.4、PyTorch 2.5.1、CUDA 12.1、`GPU 可用: True` 和你的显卡名称，以及 Transformers 4.46.3、PEFT 0.13.2。版本显示可能带有 `+cu121` 后缀。如果 `GPU 可用` 为 `False`，先确认计算节点、GPU 分配、驱动和安装版本，再继续；只看到 CUDA 版本号还不能证明 GPU 可用。

## 4. 准备原模型与数据

### 4.1 下载预训练权重

我们将模型放在 `models/Qwen2.5-0.5B-Instruct`。在 **Linux 终端，项目目录，已激活虚拟环境**执行：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/Qwen2.5-0.5B-Instruct', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.tiktoken', '*.jinja'])"
```

这条命令从官方模型仓库下载模型权重及处理文字所需文件。权重主体约 988 MB，其他文件和缓存占用另计，文件可能随上游更新。若网络失败，请先确认网络或平台访问条件；是否需要代理、镜像或登录取决于你的环境，不要在教程里硬填来历不明的镜像地址。

模型目录内可能出现 `.cache` 下载元数据，这是续传等用途的辅助文件。先保留，不要把它当成需要立刻清理的垃圾。

### 4.2 手写数据生成程序

**JSONL** 是一种文本格式：每一行都是一个独立的 JSON 对象；**JSON** 是用键和值表示数据的文本格式。我们把训练例子和检查例子分开：检查例子不参与训练，用来观察模型能否回答换一种说法的问题。

在项目目录新建 `prepare_data.py`。例如在 **Linux 终端，项目目录**执行 `nano prepare_data.py`，输入下面的代码后按 `Ctrl+O`、回车保存，再按 `Ctrl+X` 退出。**nano** 是终端里的文本编辑器；服务器是否安装了 nano 需要你确认，也可以使用你熟悉的编辑器。代码文件均以 UTF-8 保存，并放在项目目录；后续模块同样用编辑器打开对应文件。

这段代码把人工编写的问题和答案写进两个文件。训练集仅 10 条、检查集 2 条，文本量只有几 KB；它们完全虚构。删除 `encoding="utf-8"` 后，默认编码会受环境影响，中文读写可能失败。

```python
import json
from pathlib import Path

train = [
    ("星芽书店几点营业？", "星芽书店每天早上九点开门。"),
    ("星芽书店几点关门？", "星芽书店每天晚上九点关门。"),
    ("星芽书店在哪里？", "星芽书店位于青禾路十八号。"),
    ("这家书店周末营业吗？", "星芽书店周末营业，时间是早上九点到晚上九点。"),
    ("星芽书店可以带宠物吗？", "星芽书店欢迎装在宠物包里的小型宠物。"),
    ("店里有咖啡吗？", "星芽书店提供咖啡和茶。"),
    ("星芽书店能开发票吗？", "星芽书店可以开具电子发票。"),
    ("书店支持哪些付款方式？", "星芽书店支持现金、微信和支付宝。"),
    ("星芽书店可以退书吗？", "未拆封且保留小票的书可在七天内退货。"),
    ("星芽书店有停车位吗？", "星芽书店门口有少量停车位。"),
]
check = [
    ("星芽书店早上什么时候开？", "星芽书店每天早上九点开门。"),
    ("我去星芽书店，该去哪个地址？", "星芽书店位于青禾路十八号。"),
]

Path("data").mkdir(exist_ok=True)
for name, rows in [("train", train), ("check", check)]:
    with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
        for question, answer in rows:
            f.write(json.dumps({"question": question, "answer": answer}, ensure_ascii=False) + "\n")
    print(name, len(rows), "条")
```

**小检查点**：在 **Linux 终端，项目目录，已激活虚拟环境**执行：

```bash
python prepare_data.py
head -n 2 data/train.jsonl
```

应看到 `train 10 条`、`check 2 条`，以及两行中文数据。再次运行会覆盖这两个生成的数据文件；如果你手改过它们，请先备份。

预期目录结构如下；模型和结果中还会有其他文件：

```text
Lora微调/
├─ .venv/                         项目专用 Python 环境
├─ data/train.jsonl                10 条训练例子
├─ data/check.jsonl                2 条检查例子
├─ models/Qwen2.5-0.5B-Instruct/  原模型及文字处理文件
├─ outputs/                        稍后保存训练结果
└─ prepare_data.py
```

## 5. 手搓训练程序

我们用已有模型结构，而不是从零写一个语言模型：本次学习重点是把数据、LoRA 和训练循环接起来。接下来新建 `train.py`；按顺序把每个代码块**追加到同一个文件末尾**，不要把前一块删掉。每块末尾保存一次。检查点中的命令都在 **Linux 终端，项目目录，已激活虚拟环境**执行。

### 5.1 配置与导入

这一块集中放路径和训练设置，避免在多处重复修改。**轮次（epoch）**表示完整看一遍训练集；`12` 只是这个玩具例子的起点，训练多久、是否能记住取决于你的设备和数据。`MAX_LENGTH` 限制单条文字转换后占用的长度，减少显存占用；本例宁可报错，也不默默截掉答案。

将下面内容输入 `train.py`：

```python
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

MODEL_DIR = "models/Qwen2.5-0.5B-Instruct"
TRAIN_FILE = "data/train.jsonl"
OUTPUT_DIR = "outputs/starbud-lora"
MAX_LENGTH = 256
EPOCHS = 12
LEARNING_RATE = 0.0002
```

`AutoTokenizer` 负责将文字转换为数字；`AutoModelForCausalLM` 加载能逐步生成文字的模型。**学习率**控制每次更新参数的步长，太大容易训练不稳定，太小则学习缓慢。若把 `MODEL_DIR` 写错，加载时会报找不到文件。

**小检查点**：

```bash
python -c "import train; print(train.MODEL_DIR, train.EPOCHS)"
```

应打印模型路径和 `12`。这里只导入配置，尚未开始训练。

### 5.2 加载数据并转换成模型可读的数字

模型不能直接计算汉字，需要先把文字切成 **token（词元）**：它是模型处理文字的基本单位，可能是一个字、一段文字或特殊标记。**分词器**负责文字与这些数字编号之间的转换。

我们用模型自带的**对话模板**给问题和答案加上角色标记。模型的任务是接着问题生成答案，所以训练时让它只为答案部分计算错误：问题本身作为提示，不要求模型背诵。这里将问题对应的标签设为 `-100`，这是 PyTorch 损失计算中常用的忽略标记。

将下面代码追加到 `train.py`：

```python
def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_row(row, tokenizer):
    user = [{"role": "user", "content": row["question"]}]
    dialogue = user + [{"role": "assistant", "content": row["answer"]}]

    # generation prompt 是提示模型接下来应由助手回答的角色标记。
    prefix = tokenizer.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(dialogue, tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix:
        raise ValueError("对话模板的提示前缀不一致，请检查模型和分词器版本")
    if len(full) > MAX_LENGTH:
        raise ValueError(f"样本超过 {MAX_LENGTH} 个词元，请缩短文本或调整 MAX_LENGTH")
    if len(full) <= len(prefix):
        raise ValueError("答案为空，无法计算训练损失")

    return {
        "input_ids": torch.tensor(full, dtype=torch.long),
        # -100 屏蔽问题，只让答案和结束标记参与学习。
        "labels": torch.tensor([-100] * len(prefix) + full[len(prefix):], dtype=torch.long),
    }
```

这里让完整对话中的答案和结束标记参与学习。若删掉前缀一致性检查，模板不匹配时可能错误屏蔽答案；若把 `-100` 改成问题编号，模型也会被要求预测问题，训练目标就变了。

**小检查点**：下面命令用第一条数据检查转换结果，`答案词元` 必须大于 0；首次加载分词器可能稍慢。

```bash
python -c "import train; from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained(train.MODEL_DIR, local_files_only=True); x=train.encode_row(train.load_rows(train.TRAIN_FILE)[0], t); print('总词元:', len(x['input_ids']), '答案词元:', (x['labels'] != -100).sum().item())"
```

这里没有另存一份分词结果：训练开始时会在内存中转换，产物是 `input_ids` 和 `labels` 两组数字。找不到分词器文件时，检查第 4.1 节下载是否完成。

### 5.3 加载模型并加入 LoRA

**注意力层**是模型在处理一句话时关联不同位置文字的计算部分。这里给注意力层里的 `q_proj` 和 `v_proj` 两处加 LoRA，作为容易理解、计算量较小的起点；不同模型的层名称可能不同，这些名称专门对应本教程的模型。

追加到 `train.py`：

```python
def build_model():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    config = LoraConfig(
        task_type="CAUSAL_LM",  # 让模型根据前文继续生成文字
        r=8,                    # LoRA 的内部尺寸；越大通常越占资源
        lora_alpha=16,          # 控制 LoRA 更新的缩放
        lora_dropout=0.05,      # 训练时随机屏蔽一小部分，减轻死记硬背
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, config)
    model.config.use_cache = False  # 训练时关闭生成用的缓存
    model.print_trainable_parameters()
    return model.to("cuda")
```

`float32` 表示每个数值通常用 32 位存储；它比部分低精度方案占用更多显存，但更容易理解。`get_peft_model` 把 LoRA 接到原模型上并冻结原模型的多数参数；如果漏掉它，就不会得到本教程要训练的 LoRA 参数。`local_files_only=True` 要求只读本地文件，有缺失时立即报错，便于发现下载问题。

**小检查点**：这会加载约 1 GB 权重并占用显存，结束后进程退出、释放本次占用。

```bash
python -c "import train; m=train.build_model(); print('模型已放到:', next(m.parameters()).device)"
```

预期打印可训练参数数量、比例和 `cuda:0`；具体数值由模型与软件版本决定。若提示显存不足，先关闭其他占显存的程序；仍不足时需要更大显存或另选低显存方案，这里不能保证 8 GB 一定够。

### 5.4 自己写训练循环

**损失（loss）**是衡量模型预测与正确答案差多少的数字。训练循环先算损失，再通过**反向传播**计算每个可训练参数应如何调整，最后由**优化器**执行更新。这里一次只处理一条数据，避免为了凑齐不同长度而编写额外填充逻辑；代价是速度较慢。

追加到 `train.py`：

```python
def run_training():
    if not torch.cuda.is_available():
        raise RuntimeError("没有可用的 NVIDIA GPU，请先完成环境检查")
    random.seed(42)
    torch.manual_seed(42)  # 固定随机种子，方便比较；不同设备仍可能有差异

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    rows = load_rows(TRAIN_FILE)
    if not rows:
        raise ValueError("训练数据为空")
    examples = [encode_row(row, tokenizer) for row in rows]
    # 每次取一条：默认会在最前面加一个批次维度。
    loader = DataLoader(examples, batch_size=1, shuffle=True)
    model = build_model()
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=LEARNING_RATE
    )

    for epoch in range(EPOCHS):
        total = 0.0
        for batch in loader:
            batch = {key: value.to("cuda") for key, value in batch.items()}
            optimizer.zero_grad()        # 清除上一次的梯度，避免意外累加
            loss = model(**batch).loss  # 模型计算答案部分的损失
            loss.backward()             # 计算可训练参数的梯度
            optimizer.step()            # 根据梯度更新 LoRA 参数
            total += loss.item()
        print(f"轮次 {epoch + 1}/{EPOCHS}，平均损失 {total / len(loader):.4f}", flush=True)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)  # 保存 LoRA 参数，不复制原模型
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("训练结果已保存到:", OUTPUT_DIR)


if __name__ == "__main__":
    run_training()
```

**梯度**告诉优化器，参数朝哪个方向调整有助于减小损失。删除 `loss.backward()` 就没有新梯度；删除 `optimizer.step()` 则即使算出了梯度也不会更新参数；删除 `zero_grad()` 会让梯度跨步骤累加，改变训练效果。`model.train()` 开启训练模式。`save_pretrained` 保存的是 LoRA **适配器**，即这次新增的参数文件；它需要和原模型一起加载，不能当成完整原模型单独使用。

**小检查点**：先检查语法，这不会训练模型，也不会写入编译后的文件。

```bash
python -c "import ast; ast.parse(open('train.py', encoding='utf-8').read()); print('语法检查通过')"
```

### 5.5 开始训练

在 **Linux 终端，项目目录，已激活虚拟环境**执行：

```bash
python train.py
```

每完成一轮会打印平均损失，共 12 轮；用时取决于显卡和环境。损失大体下降说明模型更擅长预测训练例子的答案，但具体数值和是否单调下降无法预先保证。损失下降也不等于真实业务准确，更不保证模型不会编造信息。

如果出现 `CUDA out of memory`，即显存不足，先关闭其他使用显卡的程序并重试；本例已经一次只处理一条数据。缩短示例文字可以降低用量，但不要把 `MAX_LENGTH` 改小后忽略报错，因为代码会拒绝过长样本。如果始终装不下，这里需要你确认显卡规格，再考虑更大显存或适合设备的其他路线。

**小检查点**：

```bash
ls -l outputs/starbud-lora
```

应看到 `adapter_config.json`、`adapter_model.safetensors` 和分词器文件。若程序中途报错，不能仅凭目录存在认定训练成功；应先确认屏幕出现保存完成消息。再次训练会覆盖同名结果，要保留旧结果时先改 `OUTPUT_DIR` 或备份。

## 6. 手搓推理程序

推理时要先加载同一个原模型，再把训练得到的适配器接上。我们固定输入格式和生成方式，方便把训练前、后放在同一条件下观察。下面两块依次输入新的 `infer.py`。

### 6.1 加载模型

这段代码检查命令行参数：`base` 只加载原模型，`lora` 加载原模型和适配器。**命令行参数**是运行程序时在文件名后面附带的选项。如果路径指向了不同的原模型，适配器可能无法正确加载或产生不可靠结果。

```python
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_DIR = "models/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "outputs/starbud-lora"


def load_model(mode):
    if not torch.cuda.is_available():
        raise RuntimeError("没有可用的 NVIDIA GPU，请先完成环境检查")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.float32, local_files_only=True
    )
    if mode == "lora":
        model = PeftModel.from_pretrained(model, ADAPTER_DIR, local_files_only=True)
    model = model.to("cuda")
    model.eval()  # 切换到推理模式，关闭训练时的随机屏蔽
    return tokenizer, model
```

若漏掉 `PeftModel.from_pretrained`，程序只会使用原模型，训练结果没有参与回答。若漏掉 `model.eval()`，训练时启用的随机行为可能影响比较结果。

**小检查点**：在 **Linux 终端，项目目录，已激活虚拟环境**执行：

```bash
python -c "import ast; ast.parse(open('infer.py', encoding='utf-8').read()); print('加载模块语法正确')"
```

### 6.2 生成回答

这里再次使用同一个对话模板，避免训练时和推理时的输入格式对不上。模型会逐个生成词元；我们只解码新生成的部分，避免把问题也打印成答案。`do_sample=False` 表示每一步选当前分数最高的词元，便于观察，但这不保证所有设备上的结果完全一致。

追加到 `infer.py`：

```python
def answer(question, tokenizer, model):
    messages = [{"role": "user", "content": question}]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    ).to("cuda")
    with torch.inference_mode():  # 推理不计算梯度，减少资源消耗
        output = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("base", "lora"):
        raise SystemExit("用法：python infer.py base 或 python infer.py lora")
    tokenizer, model = load_model(sys.argv[1])
    print("输入问题，直接回车退出。")
    while True:
        question = input("你：").strip()
        if not question:
            break
        print("模型：", answer(question, tokenizer, model))


if __name__ == "__main__":
    main()
```

`max_new_tokens=80` 限制最多生成多少新词元；设得太小会截断答案。去掉切片 `output[0, inputs["input_ids"].shape[1]:]` 会把输入问题也一起解码。`torch.inference_mode()` 关闭训练用的梯度记录，降低推理时的资源占用。

**小检查点**：

```bash
python -c "import ast; ast.parse(open('infer.py', encoding='utf-8').read()); print('推理程序语法正确')"
```

## 7. 比较训练前后

在 **Linux 终端，项目目录，已激活虚拟环境**先运行原模型：

```bash
python infer.py base
```

输入 `星芽书店早上什么时候开？`，记下回答，直接回车退出。再运行训练后的模型：

```bash
python infer.py lora
```

输入同一个问题，再试 `我去星芽书店，该去哪个地址？`。这两句来自没有参与训练的 `data/check.jsonl`，参考答案分别是早上九点和青禾路十八号。逐条人工比较：是否答出了正确事实、有没有多编细节。`check.jsonl` 是人工检查清单，推理脚本不会自动读取它。

**预期结果**：程序能加载模型并生成中文回答；训练后是否答对、是否比原模型更好，取决于训练结果，不能预先保证。若原模型本来就猜对，或微调后仍答错，查看 12 轮损失、确认加载的是 `lora`，再尝试增加不同问法的真实示例。只有两条检查问题无法证明模型具有可靠泛化能力；真实任务需要更多独立检查数据。

## 8. 常见问题与下一步

- **中文显示乱码**：确认 `.py` 和 `.jsonl` 文件以 UTF-8 保存；可执行 `locale` 检查终端的语言和编码设置。终端字体与远程连接软件也可能影响显示，具体取决于你的环境。
- **运行脚本找不到文件**：先执行 `pwd`，确认位于 `/home/qizixiang/qizixiang_nfs_data/Lora微调Qwen2.5-0.5B-Instruct`；相对路径都从当前工作目录解析。模型下载不完整也会引发文件缺失。
- **`No module named ...`**：通常是当前窗口没有激活 `.venv`，或安装时用的不是同一个 Python。执行 `python -c "import sys; print(sys.executable)"`，确认路径位于项目的 `.venv` 下。
- **显存不足**：关闭其他 GPU 程序、缩短样本，或换更大显存。降低训练轮次只缩短时间，通常不会明显降低单步峰值显存。
- **训练后仍答错**：先验证损失和适配器确实加载，再检查问答质量。这个演示集太小，模型可能记住个别措辞而没有学会稳定回答。实际使用时应增加覆盖不同问法的训练例子，并保留独立检查集。
- **训练结果怎么带走**：`outputs/starbud-lora` 只包含适配器及分词器文件；重新推理还需要匹配的原模型、代码和依赖版本。保留整个项目能更方便地复现，具体结果仍会受硬件和软件环境影响。

官方参考：[模型卡片](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)、[PyTorch 历史版本安装](https://pytorch.org/get-started/previous-versions/)、[PEFT 的 LoRA 配置说明](https://huggingface.co/docs/peft/en/package_reference/lora)。本教程只给出一条明确的实验路线，具体驱动兼容性、下载可用性和训练效果都需要在你的环境中实际确认。
