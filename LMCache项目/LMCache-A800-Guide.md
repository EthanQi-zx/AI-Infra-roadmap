# 单卡 A800 上的 LMCache 实战｜从第一次推理到改写缓存淘汰策略

**八周主线**　用同一张 A800、同一个模型和同一批请求，回答两个问题。长文被重复提问时，从主机内存或磁盘取回以前的计算结果，什么时候比重新计算快？短时间涌入大量只读一次的文档时，怎样保住常用文档的缓存？

你已经会 Python 和 PyTorch。这里从一条请求出发，先得到可复现的基线，再接入 LMCache，最后在真实的缓存代码里实现一个策略。全程只启动一个本地推理服务，使用一张卡。预计每周投入 8～12 小时，可按验收情况调整。

| 周次 | 要解决的问题 | 留下的成果 |
|---|---|---|
| 第 1 周 | 一个前缀能复用到哪里，能占多少内存？ | 分块边界测试、容量计算 |
| 第 2～3 周 | 谁命中了缓存，用户实际等了多久？ | 可复跑的请求脚本、逐请求记录、三组对照 |
| 第 4 周 | 内存放不下时，磁盘能接住吗？ | 磁盘读写证据、两级缓存实验 |
| 第 5～6 周 | 加上主机缓存究竟何时划算？ | 两种长度、不同复用间隔的对照报告 |
| 第 7～8 周 | 能否让常用前缀抵抗一次性请求的冲击？ | 策略代码、单元测试、正反两组实验 |

**如何使用**　第一次按顺序执行到第 2 阶段，先拿到四条请求的原始日志。第 3 阶段起复用这些脚本。实验按天拆开做也可以，每次回到同一工作目录继续。

**验证范围**　教程按发布版源码和软件包元数据编写。已核对下文的依赖组合、文件路径、配置项和日志格式。本地已对脚本做语法检查，并用模拟响应验证计时和统计流程。文中的“预期”是验收条件或理论推算。Linux A800 上的实际导入、显存占用、后端命中和性能均**需核实**。不设虚构的提速门槛。

---

## 0. 环境搭建与第一次推理

### 0.1 先固定实验版本

选用 LMCache 0.3.9、vLLM 0.11.0、PyTorch 2.8.0 和 Python 3.12。vLLM 是负责运行模型、分配显存和调度请求的推理引擎。LMCache 提供一个连接器，让 vLLM 能够把历史计算结果存到显卡之外，再按需取回。教程使用 vLLM 的 V1 引擎与 `LMCacheConnectorV1`。

| 项目 | 本教程采用的条件 | 理由 |
|---|---|---|
| 系统 | Linux x86_64，推荐 Ubuntu 22.04，单张空闲 A800 80GB | 与依赖解析目标一致。A800 的 GPU 计算能力为 8.0 |
| 驱动与 CUDA | 建议 Linux 驱动 **570.124.06 或更高**，PyTorch 包自带 CUDA 12.8 运行库 | CUDA 是 GPU 程序使用的软件平台。此处取 12.8 Update 1 的配套驱动线，较旧驱动的兼容模式需核实 |
| 模型 | `Qwen/Qwen2.5-7B-Instruct`，BF16 | 每个缓存数值占 2 字节。模型的缓存大小容易按配置算清 |
| 主机资源 | 建议至少 32 GiB 可用内存、完整实验建议预留 100 GiB 本地固态盘空间 | 依赖、模型和每轮文件缓存都会占空间。只做前两阶段可先预留 50 GiB |

版本选择依据来自 [LMCache 0.3.12 文档中的历史兼容表](https://github.com/LMCache/LMCache/blob/v0.3.12/docs/source/getting_started/installation.rst)、[LMCache 0.3.9 构建配置](https://github.com/LMCache/LMCache/blob/v0.3.9/pyproject.toml)、[vLLM 0.11.0 包元数据](https://pypi.org/pypi/vllm/0.11.0/json) 和 [NVIDIA CUDA 12.8.1 发布说明](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)。兼容表把 LMCache 0.3.9 与 vLLM 0.11.x 列为兼容。固定历史版本是为了让代码、配置和日志彼此对应。

以下所有命令在 **Linux Bash** 里按顺序运行。带 `cat > 文件名` 的整块命令会创建或覆盖同名文件，第一次请在新目录练习。每条命令块后的文字给出预期结果。

```bash
nvidia-smi
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv
uname -m
free -h
df -h .
```

**预期**　看到一张 A800，显存约 80 GB，驱动达到上表建议，机器架构为 `x86_64`。检查 GPU 空闲量、内存的 `available` 列、当前磁盘的 `Avail` 列。若服务器分配了其他卡号，后续按实际分配选择设备。调度系统已限制可见卡时，沿用它的设置。

`nvidia-smi` 顶栏的 CUDA Version 表示驱动支持的版本上限。实际使用的运行库由下面的 PyTorch 检查给出。这里安装预编译包，可跳过本机 CUDA 编译工具包与 `nvcc`。

### 0.2 用 Conda 隔离环境，安装同一时间点的依赖

假定已安装 Conda。先进入有足够空间的本地固态盘目录。以下命令选用物理卡 0，调度系统已设置可见卡时跳过最后一行。

```bash
mkdir lmcache-lab
cd lmcache-lab
conda create -n lmc039 python=3.12 pip -y
conda activate lmc039
export CUDA_VISIBLE_DEVICES=0
```

**预期**　Conda 创建并激活 `lmc039`，当前目录为 `lmcache-lab`。后续重新登录时回到此目录、激活相同环境并恢复可见卡设置。

uv 是一个安装 Python 软件包的工具。用发布时间截止日期限制间接依赖，避免老版推理引擎搭配几年后才发布的库。`--only-binary` 要求安装已有的预编译包。

```bash
python -m pip install uv==0.9.13
uv pip install --python "$(which python)" --exclude-newer 2025-11-15 --only-binary :all: \
  torch==2.8.0 vllm==0.11.0 lmcache==0.3.9 transformers==4.56.2 \
  openai==1.109.1 pydantic==2.11.9
python -m pip check
python -m pip freeze > requirements.lock.txt
```

**预期**　安装完成，出现 `No broken requirements found.`，目录里有版本清单。此组合已针对 Linux x86_64、glibc 2.35、Python 3.12 做过仅解析依赖的检查，解析到 `nvidia-cuda-runtime-cu12==12.8.90`。真实下载、安装和二进制加载仍需下面两次验证。若自建镜像缺少文件上传时间字段，可切回官方 PyPI 后重试。

```bash
python - <<'PY'
from importlib.metadata import version
import torch
for name in ("torch", "vllm", "lmcache", "transformers"):
    print(name, version(name))
print("CUDA runtime", torch.version.cuda)
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
assert torch.cuda.get_device_capability(0) == (8, 0)
assert torch.cuda.is_bf16_supported()
import lmcache.c_ops
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import LMCacheConnectorV1
print("connector", LMCacheConnectorV1.__name__)
PY
```

**预期**　四个版本与上面一致，PyTorch 版本可能带 `+cu128` 后缀。出现 `CUDA runtime 12.8`、`A800`、`(8, 0)`、`connector LMCacheConnectorV1`。若出现 `undefined symbol`，表示扩展和运行库之间的函数接口对不上。先核对这四个版本、当前解释器和导入路径，再在干净环境中按同一组版本重装。

### 0.3 固定模型，先让 vLLM 单独回答一个问题

Hugging Face 是托管模型权重的平台。下面的长串字符指定模型仓库的一次确切提交，避免不同复现实验下载到不同版本。模型只下载一次。

```bash
hf download Qwen/Qwen2.5-7B-Instruct \
  --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir model
du -sh model
```

**预期**　下载完成，`model` 中有 `config.json`、分词器文件和模型权重，体积约 15 GB。分词器负责在文字和模型读取的数字编号之间转换。[模型配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/config.json)

```bash
cat > smoke.py <<'PY'
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    model = LLM(model="./model", dtype="bfloat16", tensor_parallel_size=1,
                max_model_len=8192, gpu_memory_utilization=0.50,
                enforce_eager=True, enable_prefix_caching=False)
    params = SamplingParams(temperature=0, max_tokens=16)
    answer = model.generate(["The capital of France is"], params)[0].outputs[0]
    assert answer.token_ids and answer.text.strip()
    print("SMOKE_OK", len(answer.token_ids), repr(answer.text))
PY
python smoke.py
```

**预期**　首次加载会较慢。最后出现 `SMOKE_OK`、1～16 之间的生成长度和非空文本，进程正常退出。具体措辞需核实。`enforce_eager=True` 让推理按普通方式执行，减少首次调试时的额外准备工作。后续各组统一沿用它。

### 0.4 找到实际执行的源码

本文的源文件路径均以相应软件包的仓库根目录为起点。先在已安装的包里阅读，这样看到的代码就是实验使用的版本。需要外部对照时打开 [LMCache 0.3.9 源码](https://github.com/LMCache/LMCache/tree/v0.3.9) 和 [vLLM 0.11.0 源码](https://github.com/vllm-project/vllm/tree/v0.11.0)。

```bash
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
ls "$SITE/lmcache/v1/cache_engine.py"
ls "$SITE/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py"
grep -nE 'def (store|lookup|retrieve)\(' "$SITE/lmcache/v1/cache_engine.py"
```

**预期**　前两行路径存在，最后列出 `store`、`retrieve`、`lookup` 三个入口。`SITE` 指向当前环境的软件包目录，换终端时重新执行第一行。

---

## 1. 第 1 周｜算出能复用多少，验证分块边界

**目标**　输入两段只差一个位置的提示词，能在运行模型前算准可复用的完整块数。

模型把文字拆成 token，即自己处理的最小文本单位。读取一整段输入并建立中间结果的过程叫**预填充**。之后逐个生成 token 的过程叫**解码**。注意力机制需要回看前文，每一层为每个历史 token 保留两组数据，分别叫 Key 和 Value，简称 **KV**。保存它们就能省去一部分重复预填充。

这里把连续 256 个 token 作为一个 LMCache 缓存块，源码称为 `chunk`。每个块有一个用于快速匹配的数字指纹，叫哈希。它由前面所有块的指纹和当前内容共同决定。开头变了，后面即使内容相同，通常也不能直接复用。实验关闭不足一整块的尾部保存。

**按顺序读**

| 仓库内文件 | 只跟踪这些内容 |
|---|---|
| `lmcache/v1/config.py` | `chunk_size` 和 `save_unfull_chunk`。后一个参数的拼写就是 `unfull` |
| `lmcache/v1/token_database.py` | `ChunkedTokenDatabase._chunk_tokens`、`_prefix_hash`、`process_tokens` 怎样产生区间和指纹 |
| `lmcache/v1/cache_engine.py` | `lookup` 遇到首个缺失块时返回哪个结束位置 |
| `lmcache/v1/storage_backend/local_cpu_backend.py` | 搜索 `chunk_bytes`，核对每块字节数的计算 |

**要写的代码**　建立 `boundary.py`。直接调用这一版的分块函数，输入完全一致、首位变化、块边界前后变化、不足一块的尾部变化四类样本。这里的位置从 0 开始计数。

```bash
cat > boundary.py <<'PY'
import json
from pathlib import Path
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.token_database import ChunkedTokenDatabase

cfg = json.loads(Path("model/config.json").read_text())
layers = cfg["num_hidden_layers"]
heads = cfg["num_key_value_heads"]
dim = cfg["hidden_size"] // cfg["num_attention_heads"]
per_token = 2 * layers * heads * dim * 2
print("bytes/token", per_token, "MiB/chunk", per_token * 256 / 2**20)
assert per_token == 57344

config = LMCacheEngineConfig(chunk_size=256, save_unfull_chunk=False)
db = ChunkedTokenDatabase(config=config)

def chunks(ids):
    return list(db.process_tokens(tokens=ids, make_key=False))

original = [42] * 1056
reference = chunks(original)
assert len(reference) == 4
for pos, expected in [(None, 1024), (0, 0), (255, 0), (256, 256),
                      (511, 256), (512, 512), (1024, 1024)]:
    other = original.copy()
    if pos is not None:
        other[pos] = 43
    matched = 0
    for a, b in zip(reference, chunks(other)):
        if a != b:
            break
        matched = a[1]
    print(pos, matched)
    assert matched == expected
print("BOUNDARY_OK")
PY
python boundary.py
```

**预期与验收**　出现 `bytes/token 57344 MiB/chunk 14.0` 和 `BOUNDARY_OK`，7 个边界样例通过。第 255 位变化可复用 0，第 256 位变化可复用 256，第 1024 位变化可复用 1024。这里只验证可匹配的上限，实际缓存可能已被淘汰。

**手算一次**　模型有 28 层，每层保存 4 组 KV，每组宽度 128，BF16 每个数 2 字节。每 token 占 `2 × 28 × 4 × 128 × 2 = 57,344` 字节。1 MiB 是 2²⁰ 字节，1 GiB 是 1024 MiB。4096 个 token 的前缀约占 224 MiB，1 GiB 理论可装 73 个完整块，也就是 4 段完整的 4096 前缀再加 9 块。实际还受缓冲区、正在使用的块和内存分配影响。

---

## 2. 第 2～3 周｜把 vLLM 与 LMCache 接起来

**目标**　用相同的四个请求分辨显存复用、CPU 复用和重新计算，并把每次请求的等待时间与服务日志对上。

### 2.1 先跟踪一条请求

vLLM 自己也能把重复开头留在显存里，叫**自动前缀缓存**，下文简称 APC。把它和 LMCache 同时打开时，两个系统可能都认识同一段输入。先做三个独立对照。

| 模式名 | vLLM 显存前缀复用 | LMCache | 回答的问题 |
|---|---|---|---|
| `base` | 关 | 关 | 全部重新计算需要多久？ |
| `gpu` | 开 | 关 | 原生显存命中有多快？ |
| `cpu` | 关 | 仅主机内存 | 从内存取回能省多少预填充？ |

这里关闭 APC 只影响**请求之间**的前缀复用。模型生成当前回答时依然会使用显存里的 KV。

**按顺序读**　下表前两行属于 vLLM 仓库，其余属于 LMCache 仓库。

| 文件 | 跟着一个请求找什么 |
|---|---|
| `vllm/v1/core/sched/scheduler.py` | 搜索 `get_num_new_matched_tokens`，看调度器怎样合并本地已算长度与外部命中长度 |
| `vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py` | `LMCacheConnectorV1` 把调用转给哪个实现 |
| `lmcache/integration/vllm/vllm_v1_adapter.py` | 先读 `get_num_new_matched_tokens`，再读 `start_load_kv` 和 `wait_for_save` |
| `lmcache/v1/lookup_client/lmcache_lookup_client.py` | 搜索 `pin=True`。查询时暂时保住要读取的块，避免传输前被淘汰 |
| `lmcache/v1/cache_engine.py` | `lookup` 查连续前缀，`retrieve` 取回，`store` 写入 |
| `lmcache/v1/gpu_connector.py` | 只看 `from_gpu` 和 `to_gpu` 的参数，确认数据搬运方向 |

读取时画出两条路径。新文档是“查询未命中 → vLLM 计算 → 保存完整块”。重复文档是“查询 → 扣掉显存已有部分 → 取回缺少的 KV → 计算剩余输入”。生成答案仍然要花时间。

### 2.2 写请求发生器和计时器

**要写的代码**　建立 `client.py`。先读 `workload`，再读 `complete`。服务端接口接受 token 编号列表，直接指定编号能保证前缀长度精确一致。这里用合成输入测系统性能，这里的结论只涵盖缓存与计时表现。

四条诊断请求依次是 A、A、A′、B。前两个完全相同。A′ 只改最后一个编号，B 从第一个编号开始就不同。每段包括 `P` 个前缀 token 和 32 个尾部 token。令 `P=4096`，LMCache 只保留 16 个完整块。尾部留下 32 个 token，可以避开整条输入全部命中时的末位重算特例。

用户点击发送后，直到收到第一段非空生成文本的时间，记为本文的 **TTFT**，即首段可见文本等待时间。它包含本地接口开销；若首个 token 暂时无法解码成文字，计时略晚于设备生成首个 token 的时刻。在本实验中，单个请求从本机发出，计时从提交给网络接口前开始。服务把答案拆成多条消息逐步送回，称为流式返回。只收到响应头时不能停表。

```bash
cat > client.py <<'PY'
import json
import random
import time
import uuid
from http.client import HTTPConnection

def get(path):
    conn = HTTPConnection("127.0.0.1", 8000, timeout=5)
    try:
        conn.request("GET", path)
        res = conn.getresponse()
        body = res.read().decode()
        if res.status != 200:
            raise RuntimeError((res.status, body[:300]))
        return body
    finally:
        conn.close()

def prompt(doc, length, tail=0):
    rng = random.Random(doc)
    prefix = [1000 + doc] + [rng.randrange(100, 20000) for _ in range(length - 1)]
    return prefix + [300] * 31 + [400 + tail]

def workload(profile, length, cycles):
    if profile == "check":
        yield "first", 1, 0
        yield "same", 1, 0
        yield "tail", 1, 1
        yield "other", 2, 0
        return
    gap = 6 if length == 4096 else 20
    for i in range(cycles):
        hot = 1 if profile == "steady" else 100 + i
        yield "seed", hot, 0
        yield "near", hot, 1
        for j in range(gap):
            yield "scan", 10000 + i * gap + j, 0
        target = hot
        if profile == "shift":
            distance = 4 if length == 4096 else 17
            target = 10000 + (i + 1) * gap - distance
        yield "far", target, 2

def complete(ids):
    rid = uuid.uuid4().hex
    payload = dict(model="lab", prompt=ids, max_tokens=16, temperature=0,
                   stream=True, ignore_eos=True, add_special_tokens=False,
                   stream_options={"include_usage": True}, request_id=rid)
    data = json.dumps(payload).encode()
    conn = HTTPConnection("127.0.0.1", 8000, timeout=180)
    first = usage = None
    pieces = []
    done = False
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/completions", data, {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError((res.status, res.read()[:500]))
        for line in res:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                text = choice.get("text") or ""
                if text and first is None:
                    first = time.perf_counter()
                pieces.append(text)
        end = time.perf_counter()
    finally:
        conn.close()
    if not done or first is None or not usage:
        raise RuntimeError("流不完整、没有可见文本或缺少 usage")
    assert usage["prompt_tokens"] == len(ids), usage
    assert usage["completion_tokens"] == 16, usage
    return dict(rid=rid, n=len(ids), out=usage["completion_tokens"],
                ttft_ms=1000 * (first - start), elapsed_s=end - start,
                text="".join(pieces))
PY
python -m py_compile client.py
```

**预期**　没有语法错误。`usage` 是服务返回的真实输入、输出 token 数。脚本要求生成满 16 个 token，使各组解码工作量一致。`rid` 是每条请求的唯一编号，稍后用它关联日志。

### 2.3 写统一启动脚本

**要写的代码**　建立 `run.py`。它每轮启动新服务，等模型就绪后发三条独立预热请求，再写测量记录并关闭服务。预热用来排除第一次执行时加载代码、分配缓冲区等一次性成本。每个实验使用新目录；下文的名称只用一次，重跑时换个名称。

这里刻意把 vLLM 的显存 KV 空间设为 `1152 × 16 = 18432` 个 token，约 1008 MiB。vLLM 的显存分配单位称为 `block`，本实验每个 16 token。LMCache 每个 `chunk` 256 token。两种大小互相整除。**这是一项人为限制容量的压力实验**，这样可以用少量文档触发淘汰。正式报告中须标明这个条件。

```bash
cat > run.py <<'PY'
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import yaml
from client import complete, get, prompt, workload

def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("mode", choices=["base", "gpu", "cpu", "disk", "mixed",
                                    "stack", "protect"])
    p.add_argument("profile", choices=["check", "steady", "shift"])
    p.add_argument("--length", type=int, choices=[1024, 4096], default=4096)
    p.add_argument("--cycles", type=int, choices=range(1, 101), default=1, metavar="N")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--natural", action="store_true")
    args = p.parse_args()
    if not args.name.replace("-", "").replace("_", "").isalnum():
        p.error("请使用字母、数字、短横线或下划线命名")
    return args

def launch_config(a, folder):
    env = os.environ.copy()
    env.update(LMCACHE_USE_EXPERIMENTAL="True", VLLM_USE_V1="1", PYTHONHASHSEED="0", PYTHONUNBUFFERED="1",
               LMCACHE_LOG_LEVEL="DEBUG" if a.debug else "INFO")
    env.pop("LMCACHE_CONFIG_FILE", None)
    cmd = ["vllm", "serve", "./model", "--served-model-name", "lab",
           "--host", "127.0.0.1", "--port", "8000", "--dtype", "bfloat16",
           "--tensor-parallel-size", "1", "--max-model-len", "8192",
           "--max-num-seqs", "1", "--max-num-batched-tokens", "8192",
           "--gpu-memory-utilization", "0.50", "--block-size", "16",
           "--enforce-eager", "--seed", "0"]
    if not a.natural:
        cmd += ["--num-gpu-blocks-override", "1152"]
    apc = a.mode in ("gpu", "stack")
    cmd.append("--enable-prefix-caching" if apc else "--no-enable-prefix-caching")
    if a.mode in ("base", "gpu"):
        return cmd, env

    config = dict(chunk_size=256, local_cpu=a.mode != "disk",
                  max_local_cpu_size=1.0, save_unfull_chunk=False,
                  save_decode_cache=False, use_layerwise=False,
                  enable_async_loading=False, cache_policy="LRU")
    if a.mode in ("disk", "mixed", "stack"):
        config.update(local_disk="file://" + str(folder / "kv"),
                      max_local_disk_size=4.0)
    if a.mode == "protect":
        overlay = Path("overlay").resolve()
        if not (overlay / "lmcache/v1/storage_backend/cache_policy/protect.py").is_file():
            raise RuntimeError("先完成第 5 阶段")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(overlay), env.get("PYTHONPATH")]))
        config["cache_policy"] = "PROTECT"
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    env["LMCACHE_CONFIG_FILE"] = str(path)
    connector = dict(kv_connector="LMCacheConnectorV1", kv_role="kv_both")
    cmd += ["--kv-transfer-config", json.dumps(connector)]
    return cmd, env

def wait_ready(proc, folder):
    for _ in range(600):
        if proc.poll() is not None:
            break
        try:
            if "lab" in [m["id"] for m in json.loads(get("/v1/models"))["data"]]:
                return
        except (OSError, RuntimeError):
            pass
        time.sleep(1)
    raise RuntimeError(f"服务未就绪，检查 {folder}/server.log")

def measure(a, folder):
    for doc in (8001, 8002, 8003):
        complete(prompt(doc, a.length))
    if a.profile == "check":
        time.sleep(2)
    (folder / "before.txt").write_text(get("/metrics"))
    with (folder / "rows.jsonl").open("w") as f:
        for tag, doc, tail in workload(a.profile, a.length, a.cycles):
            row = complete(prompt(doc, a.length, tail))
            row.update(tag=tag, doc=doc, tail=tail)
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            if a.profile == "check":
                print(tag, row["n"], round(row["ttft_ms"], 2), "ms", row["rid"])
                time.sleep(2)
    (folder / "after.txt").write_text(get("/metrics"))

def main():
    a = arguments()
    with socket.socket() as port:
        port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port.bind(("127.0.0.1", 8000))
    folder = Path("runs", a.name).resolve()
    folder.mkdir(parents=True)
    cmd, env = launch_config(a, folder)
    (folder / "meta.json").write_text(json.dumps(dict(args=vars(a), cmd=cmd), indent=2))
    print("日志目录", folder, flush=True)
    with (folder / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            wait_ready(proc, folder)
            measure(a, folder)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=30)
    print("RUN_OK", a.name)

if __name__ == "__main__":
    main()
PY
python -m py_compile run.py
python run.py b0 base check
python run.py g0 gpu check
python run.py c0 cpu check
```

**预期**　语法检查无报错。三次启动依次出现 `first / same / tail / other`，每行输入长度均为 4128，最后分别显示 `RUN_OK b0`、`RUN_OK g0`、`RUN_OK c0`。一个模式启动失败时先解决对应问题。每轮独立加载一次模型，启动耗时不计入首段等待时间。

`config.yaml` 是便于人读写的参数文件。`kv_both` 表示同一个服务既写缓存也读缓存。`save_decode_cache=False` 限定保存输入阶段，`save_unfull_chunk=False` 丢弃不足 256 的尾块。`use_layerwise=False` 和 `enable_async_loading=False` 让读取走按整块同步取回的路径，方便逐步跟踪。后台磁盘写入有自己的执行流程。

```bash
cat runs/c0/config.yaml
grep -E 'LMCache hit tokens|Stored [0-9]+ out|Retrieved [0-9]+ out' runs/c0/server.log | tail -n 14
grep '^vllm:prefix_cache_hits_total' runs/g0/{before,after}.txt
```

**预期**　CPU 组配置显示 `local_cpu: true`、`chunk_size: 256`。日志中能看到查询、保存、取回。显存组的 `prefix_cache_hits_total` 有正增量。这个指标统计 vLLM 命中的 token 数，取自 `vllm/v1/metrics/loggers.py`。运行时若指标名存在差异，需核实实际输出，不能用缺失字段填零。

### 2.4 写汇总器，分清“查到”“计划取回”和“实际取回”

`LMCache hit tokens` 表示 LMCache 查询匹配到的连续前缀长度。`need to load` 是扣除显存已算部分，并考虑末位重算后，还计划从外部加载的长度。`Retrieved …` 记录实际取回结果。三者分别回答不同问题。下方汇总器按请求编号关联前两个字段；实际搬运另查 `Retrieved` 行。没有请求编号的搬运日志不强行逐条归属。

**要写的代码**　建立 `report.py`，按实验组和请求类型汇总。把样本从小到大排，排在 95% 位置的数称为 P95，反映较慢请求的等待时间。这里用向上取整的顺序统计量，少于 20 条时暂不报 P95。全组吞吐量按实际输出 token 总数除以各请求耗时之和计算，表示单客户端串行处理速度，不包含人为暂停。

```bash
cat > report.py <<'PY'
import json
import math
import re
import statistics
import sys
from pathlib import Path

pattern = re.compile(r"Reqid: cmpl-([0-9a-f]{32})[^,]*, Total tokens (\d+), "
                     r"LMCache hit tokens: (\d+), need to load: (-?\d+)")

def read_run(name):
    path = Path("runs", name)
    args = json.loads((path / "meta.json").read_text())["args"]
    rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines()]
    assert (path / "after.txt").exists(), "该轮未完整结束"
    expected = 4 if args["profile"] == "check" else args["cycles"] * (
        9 if args["length"] == 4096 else 23)
    assert len(rows) == expected and len({r["rid"] for r in rows}) == expected
    if args["mode"] in ("base", "gpu"):
        return args, rows
    hits = {}
    with (path / "server.log").open(errors="replace") as log:
        for line in log:
            m = pattern.search(line)
            if m:
                rid, n, hit, load = m.groups()
                hits.setdefault(rid, set()).add((int(n), int(hit), int(load)))
    for r in rows:
        choices = hits.get(r["rid"], set())
        if len(choices) != 1:
            raise ValueError(f"查询日志缺失或多义，请核实 {r['rid']}")
        n, hit, load = next(iter(choices))
        assert n == r["n"] and 0 <= hit <= n
        r.update(hit=hit, load=max(load, 0))
    return args, rows

def gpu_delta(name):
    def counter(file):
        lines = Path("runs", name, file).read_text().splitlines()
        values = [float(line.split()[1]) for line in lines
                  if re.match(r"^vllm:prefix_cache_hits_total(?:\{|\s)", line)]
        if not values:
            raise ValueError(f"{file} 缺少显存命中计数，请核实指标名")
        return sum(values)
    return counter("after.txt") - counter("before.txt")

def show(name):
    args, rows = read_run(name)
    speed = sum(r["out"] for r in rows) / sum(r["elapsed_s"] for r in rows)
    print(name, args["mode"], args["profile"], "serial_out_tok/s", round(speed, 2))
    if args["mode"] in ("gpu", "stack"):
        print("GPU 匹配 token 增量", gpu_delta(name))
    for tag in dict.fromkeys(r["tag"] for r in rows):
        group = [r for r in rows if r["tag"] == tag]
        times = sorted(r["ttft_ms"] for r in group)
        size = len(times)
        p95 = round(times[math.ceil(size * .95) - 1], 2) if size >= 20 else "样本少"
        fields = ["LM=未启用"]
        if "hit" in group[0]:
            fraction = sum(r["hit"] for r in group) / sum(r["n"] for r in group)
            fields = [f"LM匹配率={fraction:.2%}",
                      f"平均计划加载={sum(r['load'] for r in group)/size:.1f}"]
        print(tag, "n", size, "median_ms", round(statistics.median(times), 2),
              "p95_ms", p95, *fields)

if __name__ == "__main__":
    for name in sys.argv[1:]:
        show(name)
PY
python report.py b0 g0 c0
```

**预期与验收**　每组 4 条有效记录。显存组还会输出按前后快照计算的 GPU 匹配 token 增量。`b0` 和 `g0` 显示 LM 未启用。`c0` 的 `first` 和 `other` 匹配率应为 0，`same` 和 `tail` 理想匹配为 `4096 / 4128 = 99.22%`，平均计划加载 4096，日志中能找到正数的 `Retrieved`。对照 `g0` 的显存命中增量。若出现缺失、多个不同结果或数量不符，按编号查原始日志，确认成功后再进入性能实验。不要把 4 条请求的耗时当作性能结论。

---

## 3. 第 4 周｜验证磁盘真的读回了 KV

**目标**　先强制走文件后端，再让 1 GiB 主机热缓存自然发生淘汰，找出取回磁盘数据的证据。

**按顺序读**

| LMCache 文件 | 需要看懂的操作 |
|---|---|
| `lmcache/v1/storage_backend/__init__.py` | 即使 `local_cpu=False`，仍要创建 CPU 分配器给磁盘读写提供缓冲区 |
| `lmcache/v1/storage_backend/storage_manager.py` | `batched_put` 向启用的后端提交写入，`contains` 按顺序寻找位置，`batched_get` 按位置读取 |
| `lmcache/v1/storage_backend/local_cpu_backend.py` | `batched_submit_put_task` 中的 `use_hot` 决定是否常驻，`allocate` 处理空间不足 |
| `lmcache/v1/storage_backend/local_disk_backend.py` | `submit_put_task`、`async_save_bytes_to_disk`、`insert_key`、`get_blocking`、`read_file` |
| `lmcache/v1/cache_engine.py` | `_process_tokens_internal` 按后端分组读取，处理取回失败的情况 |

在这版配置里，主机内存和磁盘都启用后，保存时就会向两边提交写入。CPU 中经常被访问的部分称为**热缓存**。磁盘可以保留已经离开热缓存的块。磁盘写入在后台运行，写完才登记索引。文件存在、写入已提交、后续请求真正读回是三件事。

### 3.1 先拿到没有歧义的磁盘读回样本

模式 `disk` 关闭 CPU 常驻热缓存，保留 1 GiB 主机缓冲空间，磁盘上限设为 4 GiB。`mixed` 同时开启 CPU 和磁盘，APC 仍关闭。`--debug` 打开详细日志，只在诊断时用。

```bash
python run.py d0 disk check --debug
python report.py d0
du -sh runs/d0/kv
grep -E 'Disk write size|Disk read size|Retrieved [0-9]+ out' runs/d0/server.log | head -n 8
```

**预期**　出现 `RUN_OK d0`，目录有内容。第一批日志可能全是写入，下一步对整份日志计数。重复请求预期出现磁盘读和正数的 `Retrieved`。如果 `same` 未命中而 `tail` 命中，检查前一次写入是否已完成；诊断时可增加 `check` 分支的等待，再用新名称重跑。等待的秒数本身不能证明写入成功。

**要写的代码**　建立 `io_check.py`，从详细日志提取成功读写的次数与字节数，并核对是否发生 CPU 淘汰。它统计的是这一轮服务的总量，含预热，不能直接当作某条请求的精确命中率。

```bash
cat > io_check.py <<'PY'
from pathlib import Path
import re
import sys

for name in sys.argv[1:]:
    log = Path("runs", name, "server.log").read_text(errors="replace")
    for action in ("write", "read"):
        sizes = [int(n) for n in re.findall(rf"Disk {action} size: (\d+) bytes", log)]
        print(name, action, len(sizes), "MiB", round(sum(sizes) / 2**20, 2))
        assert sum(sizes) > 0, f"{action} 证据不足，请检查 DEBUG 日志和配置"
    retrieved = [int(n) for n in re.findall(r"Retrieved (\d+) out of", log)]
    assert sum(retrieved) > 0, "未看到实际取回"
    print("retrieved_tokens", sum(retrieved),
          "cpu_eviction_events", log.count("chunks from cpu memory"))
PY
python io_check.py d0
```

**预期**　`write`、`read` 两列次数和 MiB 都大于 0，`retrieved_tokens` 大于 0。`d0` 可以没有 CPU 淘汰。Linux 会用空闲内存缓存文件内容，称为**页缓存**。默认文件读取可能由页缓存提供，因此结论限于“经过文件后端”，物理固态盘读量需另测。

### 3.2 把常用前缀挤出 CPU，再访问它

`steady` 表示反复访问同一篇常用文档。每轮先发一次 `seed` 建立缓存，立刻发 `near` 测短间隔复用，再用 `scan` 读一系列从未出现过的新文档，最后发 `far` 回访。`near` 和 `far` 只改变尾部。4096 长度下插入 6 篇，共约 1344 MiB，超过 1 GiB CPU 缓存。三条预热请求也各有独立前缀。

```bash
python run.py c1 cpu steady --cycles 1 --debug
python run.py m1 mixed steady --cycles 1 --debug
python report.py c1 m1
python io_check.py m1
grep -E 'LMCache hit tokens|Retrieved [0-9]+ out|Disk read size' runs/m1/server.log | tail -n 22
```

**预期与验收**　两组各有 9 条有效请求。两组的 `near` 均应有正匹配；观察 `c1` 的 `far` 是否因淘汰失去前缀。`m1` 需要同时看到 CPU 淘汰、正数的文件读量和实际取回。用 `far` 请求编号定位查询，再检查其后的读回日志。如果 CPU 仍能完整命中，核对生效的配置和每篇文档编号，继续增加插入文档数并同步修改汇总器的条数校验。只有文件写入证据时，本阶段尚未通过。

**避免误读**　这一版磁盘索引保存在服务进程内，诊断要在同一次服务运行中先写后读。每次启动脚本都使用独立目录。4 GiB 是单次实验的磁盘限额，多轮实验会累积。保留 `meta.json`、`config.yaml`、日志、样本和计数器快照；每轮结束后用磁盘占用命令确认后续实验的空间。

---

## 4. 第 5～6 周｜做出能复核的性能对照

**目标**　在相同的显存预算下，量化显存已命中、显存刚淘汰、磁盘可以找回三种情况各自的收益和代价。

### 4.1 先选清楚比较对象

**源码阅读**　vLLM 的 `vllm/v1/core/kv_cache_utils.py` 负责显存块数量覆盖，`vllm/v1/metrics/loggers.py` 注册显存命中计数器。LMCache 的 `lmcache/integration/vllm/vllm_v1_adapter.py` 决定计划加载多少 token，`lmcache/v1/cache_engine.py` 输出取回耗时和数据量。

新增模式 `stack` 表示同时开启 APC、1 GiB CPU 热缓存和 4 GiB 文件后端。它和 `gpu` 的差值回答“在原生显存缓存上增加 LMCache 有多少收益”。`base` 与 `cpu` 的差值回答“在没有显存复用时，单独取回 CPU 缓存是否划算”。分别给出两组结果。

| 变量 | 设定 |
|---|---|
| 输入长度 | 1024 或 4096 个共享 token，另加 32 个尾部 token |
| 复用间隔 | `near` 紧跟在建立缓存之后。`far` 中间插入 20 篇短文或 6 篇长文，输入总量均超过两万 token |
| 固定项 | 同一模型提交、BF16、单请求串行、每次输出 16 token、相同显存块上限、相同请求顺序 |
| 采样 | 每个配置先运行 30 轮，`near` 和 `far` 各有 30 个样本。正式报告建议至少 3 次独立启动，轮换各组先后顺序 |
| 指标 | TTFT 中位数和 P95、串行输出 token/s、LMCache 匹配率、显存命中增量、生成文本一致性 |

**要写的代码**　建立 `sweep.sh`，把同一组场景依次交给四个模式。先跑一轮验证管线，再做完整实验。正式测量时关掉详细日志。长跑会反复写盘，先用 trial 确认数据和耗时符合预期。每轮开始前确认本地磁盘有空间，尤其是 `stack`。

```bash
cat > sweep.sh <<'SH'
set -e
label=$1
cycles=$2
shift 2
for length in 1024 4096
do
  for mode in "$@"
  do
    name="$label-$length-$mode"
    python run.py "$name" "$mode" steady --length "$length" --cycles "$cycles"
    python report.py "$name" > "runs/$name/summary.txt"
    cat "runs/$name/summary.txt"
  done
done
SH
bash sweep.sh trial 1 gpu stack
```

**预期**　得到 4 个目录，1024 组各 23 条、4096 组各 9 条记录；每份汇总都有 `seed / near / scan / far`。若显存组没有命中，先检查 `before.txt`、`after.txt` 与服务启动参数。

```bash
bash sweep.sh r1 30 base cpu gpu stack
bash sweep.sh r2 30 stack gpu cpu base
bash sweep.sh r3 30 cpu base stack gpu
```

**预期**　完整运行会累计写入数百 GiB 的数据，旧文件会随本轮缓存淘汰，磁盘写入总量与保留容量不同。全部完成后有 24 份 `summary.txt`。每次独立启动，1024 组有 690 条测量记录，4096 组有 270 条。每份报告的 `near` 和 `far` 均显示 `n 30` 及 P95。脚本遇到错误会停止，已经成功的轮次可以保留；失败项用新名称单独补跑。

### 4.2 比较输出，再算速度变化

**要写的代码**　建立 `compare.py`。它检查两组输入顺序和输出是否一致，再计算中位数变化。数值为正表示等待缩短，为负表示等待增加。性能实验有时会因计算顺序变化导致个别生成文本不同，须记录并复查第一处差异。

```bash
cat > compare.py <<'PY'
import sys
from statistics import median
from report import read_run

a, b = sys.argv[1:]
x, left = read_run(a)
y, right = read_run(b)
for field in ("length", "cycles", "profile", "natural", "debug"):
    assert x[field] == y[field], field
bad = []
for old, new in zip(left, right, strict=True):
    assert all(old[k] == new[k] for k in ("tag", "doc", "tail", "n", "out"))
    if old["text"] != new["text"]:
        bad.append((old["rid"], new["rid"]))
print(a, b, "text_diff", len(bad), "/", len(left), "first", bad[:1])
for tag in dict.fromkeys(r["tag"] for r in left):
    before, after = [median(r["ttft_ms"] for r in group if r["tag"] == tag)
                     for group in (left, right)]
    print(tag, f"{before:.2f} -> {after:.2f} ms", f"缩短 {(before-after)/before:.2%}")
PY
python compare.py b0 c0
python compare.py r1-4096-gpu r1-4096-stack
python compare.py r1-1024-base r1-1024-cpu
```

**预期**　打印 `text_diff`、首个差异编号和各类请求的等待变化。理想情况是 `text_diff 0`。若存在差异，先用相同设置重复运行基线，核实输入编号、模型版本和生成参数，再隔离第一个不一致样本；未解释的差异必须在报告中披露。合成测试的文本一致率只反映这批输入的一致性。

**再做一次默认容量复核**　`--natural` 表示取消显存块数覆盖，仍用 50% 的显存预算。在 80 GB 卡上，这批文档可能一直留在显存，新增缓存层的收益可能很小。

```bash
python run.py native-g gpu steady --cycles 30 --natural
python run.py native-s stack steady --cycles 30 --natural
python compare.py native-g native-s
python report.py native-g native-s
grep -E 'GPU KV cache size|num_gpu_blocks_override' runs/native-g/server.log | head -n 4
```

**预期**　两组各 270 条测量记录。核实实际 GPU 缓存容量，检查 `stack` 的匹配长度与计划加载量。即使 LMCache 知道该前缀，显存已有时计划加载量也可能为 0。若该版本没有打印容量行，查看 `meta.json` 中的启动参数和显存命中增量。

### 4.3 把报告写成可以被质疑和复算的结论

复制下表到自己的 `results.md`，每行填一个配置与请求类型，三轮独立结果分别保留。建议画两张图，一张用柱形比较 `near` 与 `far` 的等待中位数，另一张画每次启动的 P95 散点。数据量小时保留原始散点。

| 轮次 / 模式 | 显存 KV 上限 | 前缀长度 / 类型 | 样本数 | TTFT 中位数 / P95（ms） | LM 匹配率 / 计划加载 token | 全组输出 token/s | 输出差异数 |
|---|---:|---|---:|---|---|---:|---:|
| r1 / gpu | 18432 | 4096 / far | 30 | 待填 | 未启用 | 待填 | 待填 |
| r1 / stack | 18432 | 4096 / far | 30 | 待填 | 待填 | 待填 | 待填 |

- **匹配率**按组内匹配 token 总数除以输入 token 总数。不能和 GPU 命中率相加，二者可能覆盖同一段。
- **等待缩短比例**为 `(基线耗时 − 实验耗时) / 基线耗时`。若匹配率从 40% 到 60%，写“增加 20 个百分点”。
- **判断代价**时一起看 `scan`。新文档可能因写入缓存变慢。全组吞吐量包含这些新文档，能反映为后续复用支付的代价。
- **寻找分界**时先看 `near` 和 `far` 是否出现相反结论。需要更精确的区间时，在 `client.py` 将间隔改成参数，试 0、2、4、6、8 篇，按实际间隔修改 `report.py` 的记录数校验。只有两端数据时只报告两个测点。

**验收**　24 份正式汇总完整，另有默认容量的两组复核；至少对一组正收益或负收益用显存命中增量、LMCache 计划加载及实际取回日志解释。逐轮报告波动。若多轮方向不一致，标为“结果不稳定”。整个实验只覆盖单客户端串行场景。

---

## 5. 第 7～8 周｜给常用前缀一小块保护空间

**目标**　在 LMCache 的 CPU 后端实现一项可切换的淘汰策略，能用真实推理验证它的收益和失效条件。

### 5.1 为什么值得改这里

默认的 LRU 会优先淘汰最久没有再用的块。若 6 篇一次性长文连续到来，一篇刚刚重复使用过的文档也可能被挤走。我们给最近确实被重复访问过的块排一条有上限的队列，淘汰时优先找队列外的块。若只有受保护的块可以淘汰，允许回退。**永远跳过正在被使用、不可淘汰的块。**

这是一项教学用的策略实验，保护上限先设为 32 块，即约 448 MiB，占用的是原有 1 GiB 缓存中的一部分。策略只在 CPU 模式中测试。使用现有的默认策略作为基线，最终是否值得采用由两组实验决定。

**按顺序读**

| LMCache 文件 | 要追踪的行为 |
|---|---|
| `lmcache/v1/storage_backend/cache_policy/base_policy.py` | 创建容器、命中、写入、强制删除、选择候选者五个接口 |
| `lmcache/v1/storage_backend/cache_policy/lru.py` | `update_on_hit` 如何调整顺序，`get_evict_candidates` 如何检查 `can_evict` |
| `lmcache/v1/storage_backend/cache_policy/__init__.py` | `POLICY_MAPPING` 怎样把配置名称转换成实例 |
| `lmcache/v1/storage_backend/local_cpu_backend.py` | `touch_cache` 逆序更新被命中的块，`allocate` 调用策略，`remove` 在不同路径下是否通知策略 |

### 5.2 在本地副本里开发

**要写的代码**　复制已安装包到 `overlay`。这个目录仅在 `protect` 模式启动时排在 Python 搜索路径前面。保留原包里的已编译扩展，改动集中在两个 Python 文件。以下复制命令首次运行一次。

```bash
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
mkdir overlay
cp -R "$SITE/lmcache" overlay/
POLICY=overlay/lmcache/v1/storage_backend/cache_policy
ls "$POLICY/lru.py"
```

**预期**　列出副本中的 `lru.py`。若目录已存在，核对原有工作，避免再次覆盖。若换了终端，重新设置 `SITE` 和 `POLICY`。

```bash
cat > "$POLICY/protect.py" <<'PY'
from collections import OrderedDict
from lmcache.v1.storage_backend.cache_policy.lru import LRUCachePolicy

class ProtectPolicy(LRUCachePolicy):
    """Prefer evicting one-use chunks, with a bounded recent-hit list."""

    def __init__(self, limit=32):
        super().__init__()
        if limit < 0:
            raise ValueError("limit must be non-negative")
        self.limit = limit
        self.recent = OrderedDict()

    def update_on_hit(self, key, cache_dict):
        super().update_on_hit(key, cache_dict)
        self.recent[key] = None
        self.recent.move_to_end(key)
        if len(self.recent) > self.limit:
            self.recent.popitem(last=False)

    def update_on_put(self, key):
        self.recent.pop(key, None)

    def update_on_force_evict(self, key):
        self.recent.pop(key, None)

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        if num_candidates <= 0:
            return []
        selected = []
        fallback = []
        for key, value in cache_dict.items():
            if not value.can_evict:
                continue
            if key in self.recent:
                fallback.append(key)
            else:
                selected.append(key)
                if len(selected) == num_candidates:
                    break
        return selected + fallback[:num_candidates - len(selected)]
PY
python - <<'PY'
from pathlib import Path
p = Path("overlay/lmcache/v1/storage_backend/cache_policy/__init__.py")
s = p.read_text()
anchor = "from lmcache.v1.storage_backend.cache_policy.lru import LRUCachePolicy"
entry = '"LRU": LRUCachePolicy,'
assert s.count(anchor) == 1 and s.count(entry) == 1
if '"PROTECT":' not in s:
    s = s.replace(anchor, anchor + "\nfrom lmcache.v1.storage_backend.cache_policy.protect import ProtectPolicy")
    s = s.replace(entry, entry + '\n    "PROTECT": ProtectPolicy,')
    p.write_text(s)
print("REGISTERED")
PY
PYTHONPATH="$PWD/overlay" python - <<'PY'
import lmcache
from lmcache.v1.storage_backend.cache_policy import get_cache_policy
print(lmcache.__file__)
print(type(get_cache_policy("PROTECT")).__name__)
PY
```

**预期**　显示 `REGISTERED`、指向 `overlay/lmcache/__init__.py` 的路径和 `ProtectPolicy`。普通淘汰可能不调用强制删除回调，所以保护名单设了硬上限，同一个键重新写入时清除旧记录。候选选择遍历真实缓存，名单中已经离开的键无法被选中。上线前还应测选择耗时和额外元数据开销。

### 5.3 先用小对象测试策略，再占用 A800

```bash
cat > test_policy.py <<'PY'
from types import SimpleNamespace
from lmcache.v1.storage_backend.cache_policy import get_cache_policy
from lmcache.v1.storage_backend.cache_policy.protect import ProtectPolicy

policy = get_cache_policy("PROTECT")
assert isinstance(policy, ProtectPolicy)
cache = policy.init_mutable_mapping()

def put(key, free=True):
    cache[key] = SimpleNamespace(can_evict=free)
    policy.update_on_put(key)

put("in_use", False)
put("hot")
policy.update_on_hit("hot", cache)
put("new")
assert policy.get_evict_candidates(cache) == ["new"]
assert policy.get_evict_candidates(cache, 3) == ["new", "hot"]
assert policy.get_evict_candidates(cache, 0) == []
cache["new"].can_evict = False
assert policy.get_evict_candidates(cache) == ["hot"]
cache["hot"].can_evict = False
assert policy.get_evict_candidates(cache) == []
policy.update_on_force_evict("hot")
assert "hot" not in policy.recent
for key in range(40):
    put(key)
    policy.update_on_hit(key, cache)
assert list(policy.recent) == list(range(8, 40))
cache.pop(39)
put(39)
assert 39 not in policy.recent
print("POLICY_OK")

from client import workload

def simulate(style, profile):
    rule = get_cache_policy(style)
    blocks = rule.init_mutable_mapping()
    far_hits = []
    for tag, doc, _ in workload(profile, 4096, 3):
        keys = [(doc, i) for i in range(16)]
        hits = []
        for key in keys:
            if key not in blocks:
                break
            hits.append(key)
        for key in reversed(hits):
            rule.update_on_hit(key, blocks)
        if tag == "far":
            far_hits.append(len(hits))
        for key in keys[len(hits):]:
            if key in blocks:
                continue
            if len(blocks) == 73:
                victim = rule.get_evict_candidates(blocks)[0]
                blocks.pop(victim)
            blocks[key] = SimpleNamespace(can_evict=True)
            rule.update_on_put(key)
    return far_hits

for profile in ("steady", "shift"):
    for style in ("LRU", "PROTECT"):
        print(profile, style, simulate(style, profile))
PY
PYTHONPATH="$PWD/overlay" python test_policy.py
```

**预期**　出现 `POLICY_OK`。测试覆盖不可淘汰块、优先顺序、回退、候选不足、名单上限、强制删除和重新写入。后半段用同一套请求顺序，模拟 73 个等大的块和 3 轮回访。以文档编号和块序号代替真实指纹，假定块均可回收。下表是策略模拟得到的连续匹配块数，真实内存回收与延迟由下一步检验。

| 负载 | LRU 三轮回访 | PROTECT 三轮回访 |
|---|---|---|
| 稳定热点 steady | 0、0、0 | 16、16、16 |
| 热点切换 shift | 16、16、16 | 0、0、0 |

这里的 0 只说明从开头无法连续匹配。后面仍可能有一部分块留在缓存中。

### 5.4 一组让策略发挥优势，一组专门找它的缺点

用 `steady` 检验同一篇文档被反复使用的情况。再用 `shift` 模拟读者转向新主题。旧文档连续被读两次，之后读 6 篇新长文，最后回访新文档中倒数第 4 篇。默认策略理论上有空间容纳最后 4 篇；如果保护了旧文档，新文档最前面的块可能已经被挤掉。即使后面的块还在，也无法从开头连续匹配。

```bash
python run.py p-steady protect steady --cycles 30
python run.py l-shift cpu shift --cycles 30
python run.py p-shift protect shift --cycles 30
python report.py r1-4096-cpu p-steady l-shift p-shift
python compare.py r1-4096-cpu p-steady
python compare.py l-shift p-shift
grep 'cache_policy' runs/p-steady/config.yaml
```

**预期与验收**　`cache_policy` 为 `PROTECT`；四组各 270 条有效记录。复用第 4 阶段的 `r1-4096-cpu` 作为稳定热点基线。分别记录两种负载下 `far` 的匹配率、TTFT 中位数、P95、全组输出速度和文本差异。若第 4 阶段省略了完整跑数，先补以下基线，再执行上面的汇总与比较。

```bash
python run.py r1-4096-cpu cpu steady --cycles 30
```

**预期**　只在该目录尚不存在时执行，得到 `RUN_OK r1-4096-cpu`。正式下结论前，把策略组与对照组换序再跑两轮，用新的实验名保存。

**进一步验收**　选择一次明确退化，指出是哪一个前缀的哪一块先丢失。若要验证“保护太多”这个解释，把 `limit` 依次设为 0、16、32 并另存实验结果。0 应退化到原始淘汰顺序。若任何时候出现取回错误、无法回收内存或未解释的输出差异，先解决正确性，再报告性能。

**最终交付清单**　保留 `client.py`、`run.py`、`report.py`、`compare.py`、`io_check.py`、`sweep.sh`、策略改动与测试、版本清单和结果表。展示代码时仅提交自己修改的源文件与必要说明。模型权重、整个安装包副本和生成的缓存文件都能通过教程重建。

---

## 6. 简历成果模板

把中括号全部换成自己的记录，只选择已完成且能现场复现的条目。若上游尚未合并你的代码，用“实现并验证本地原型”准确描述。

**模板一 · 第 2～4 阶段，评测工具**

> 基于 vLLM 0.11.0 与 LMCache 0.3.9 开发单卡 A800 推理评测工具，通过请求编号关联流式首段延迟与缓存查询日志，覆盖 [N] 个配置、[M] 条请求。对照显存、主机内存和本地文件后端，在 [前缀长度与复用间隔] 下测得 [方案] 相对 [基线] 的 TTFT 中位数由 [A] ms 降至 [B] ms，串行输出速度变化 [C]%。

**模板二 · 第 3～4 阶段，缓存收益边界**

> 在 [显存 KV 上限]、1 GiB 主机缓存和 4 GiB 文件缓存条件下，构造长文重复访问与一次性文档混合负载，结合逐请求查询记录和文件读取日志定位 [瓶颈]。在跨 [K] 篇文档回访时，P95 等待时间变化 [X]%，新文档首次请求额外耗时 [Y] ms；取消显存块数限制后测得 [Z]%。

**模板三 · 第 5 阶段，推理引擎二次开发**

> 为 LMCache CPU 后端实现带容量上限的热点保护策略，保留不可淘汰块检查及候选不足时的回退机制。在 [N] 轮稳定热点实验中，远距离回访的前缀匹配率较 LRU 变化 [X] 个百分点，TTFT 中位数变化 [Y]%；在热点切换负载中测得 [Z] 的代价，完成 [M] 条输出一致性对照。

---

## 7. 面试高频追问

| 追问 | 考察点 | 回答方向 | 提前准备的实验或数据 |
|---|---|---|---|
| 1. 为什么一段 4096 token 的缓存是 224 MiB？ | 容量估算 | 按 K 和 V 两份、28 层、4 个 KV 头、每头宽 128、每个数 2 字节相乘。注意使用 KV 头数 | 模型配置、`boundary.py` 输出、日志中的块大小 |
| 2. 只改开头一个 token，后面完全一样，为什么也可能全失效？ | 前缀依赖 | 后文的中间结果依赖前文。连锁指纹把这项依赖带入每个块的标识 | 位置 0、255、256、512、1024 的边界结果 |
| 3. vLLM 已有显存前缀缓存，为什么还要 LMCache？ | 层级与容量 | 显存命中时额外查询可能带来开销。显存淘汰后，外部副本仍可能节省预填充 | `gpu` 对 `stack` 的短、长间隔结果，以及取消容量限制的复核 |
| 4. 日志说命中了 4096，为什么还需要加载 0 个？ | 指标口径 | 命中是匹配长度，计划取回要扣除显存已覆盖部分；完整命中时还要考虑最后一个 token 的重算 | 同一次请求的编号、查询日志、显存计数器增量及取回日志 |
| 5. 怎么证明请求从磁盘拿到了 KV？ | 因果证据 | 关闭 APC 和 CPU 常驻，确认写入成功、文件后端读出字节、实际取回为正。物理盘读量另测 | `d0` 与 `m1` 的详细日志、读写字节数、文件系统信息 |
| 6. 为什么命中率增加，首段等待仍可能变长？ | 计算和搬运的权衡 | 比较省掉的预填充时间与查询、排队、主机到显卡传输及文件读回时间。分开看新文档和回访 | 两种长度的 `base/cpu`、`gpu/stack` 对照，以及取回耗时 |
| 7. 为什么用首段等待时间，还要测输出速度？ | 测量边界 | 前者描述等到开始回答的时长，后者包含后续生成。说明计时起止、串行限制、预热与固定输出长度 | 一条原始流式记录的计时结果、各组实际输出 token 数、三次独立启动的 P95 |
| 8. 为什么不能把所有热门块永久保留？ | 正确性和回收 | 正在使用的块不能随意回收；策略上的优先保留必须允许回退。缓存满时不能让分配一直失败 | `test_policy.py` 的全部不可淘汰、只剩保护块、重插入三个样例 |
| 9. 新策略在哪类请求下最差？ | 反例与适用范围 | 热点转移后，保留旧内容会压缩新内容的空间，缺第一块可能让后续命中失去价值 | `shift` 与 `steady` 的远距离回访结果、保护上限 0/16/32 的对照 |
| 10. 你怎么保证测到的收益能复现？ | 实验设计与正确性 | 固定软件与模型提交、请求内容与生成规则、显存预算、请求顺序和输出长度。逐轮报告差异，解释合成负载的局限 | 版本清单、`meta.json`、输出差异数、默认容量复核、新环境复跑记录 |

---

## 8. 排障速查

启动失败时，把下面命令中的 `c0` 换成出错轮次。优先看第一处具体异常及其上下文。

```bash
tail -n 35 runs/c0/server.log
python -m pip check
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv
df -h .
```

**预期**　得到有限长度的日志、依赖检查结果、显存和磁盘余量。若服务没能创建目录，先看运行脚本终端上的错误。

| 现象 | 先检查 | 怎样恢复 |
|---|---|---|
| 端口 8000 已在使用 | 前一轮是否正常退出，是否已有别的服务 | 等前一轮退出，或同时修改 `client.py` 与 `run.py` 内的端口 |
| 服务加载时显存不足 | 空闲显存、是否仍有旧进程、卡号是否正确 | 使用空闲卡。若需调整显存预算，对所有比较组统一调整并重测 |
| 启动提示主机内存分配失败 | 主机可用内存、运行环境允许锁定的内存量 | 调小 `max_local_cpu_size`，依照单前缀 224 MiB 重新计算间隔。磁盘模式仍需缓冲空间 |
| 匹配一直是零 | 服务日志中的配置路径、前缀是否相同、是否形成完整块 | 先回到 `c0` 验证四个固定输入，检查 `Stored` 和 `Retrieved` |
| 文件目录不空，读量却是零 | 是否开启详细日志、是否被更快一级命中、异步写入是否完成 | 用 `d0` 在同一进程中验证，再对比 `m1` |
| 报告提示请求编号缺失 | 对照 `rows.jsonl` 与 `server.log` 中的实际编号、日志级别和连接器版本 | 只在确认真实记录格式后修正匹配表达式，保留原始记录 |
| 同名目录已存在 | 是否已经完成该轮 | 改用新轮次名，原结果可继续分析 |

**完成标志**　能现场演示一次 CPU 命中、一次文件读回、一次策略切换，并从原始请求复算一行结果。最值得带进面试的材料是同一项改动在两种负载下表现不同的实测记录，以及你能指到的那几行源码。
