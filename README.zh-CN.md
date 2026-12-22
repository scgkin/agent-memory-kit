# Agent Memory Kit 🧠

> 可审计、本地优先的智能体长期记忆与上下文打包。零依赖，一个 SQLite 文件，每次召回都可解释。

🌐 [English](README.md) · [简体中文](README.zh-CN.md) · [Русский](README.ru.md) · [한국어](README.ko.md)

**硬约束：记忆绝对不出本地；聪明、不臃肿、反应快要准。**

## 特性
- 三类记忆（语义/情节/程序）+ 标签、重要性、来源、TTL、置顶
- 可解释混合检索：词法 + 可选本地语义（fastembed + bge-small-zh，约 90MB，离线推理），RRF 融合，`score_parts` 分项可见
- 纠错不覆盖历史：supersede 取代链 + explain 溯源 + restore
- 上下文打包：token 预算、置顶上限、不可信数据标记防注入
- 中文检索：CJK unigram+bigram，无需分词器
- 诚实遗忘：forget 物理删行；导入精确去重；近重复只报告不自动合并
- 类脑机制（确定性）：新奇度 salience、确认有帮助才强化 stability（曝光不强化）、单跳联想、consolidate 只读报告
- CLI + 实验性 MCP 适配（stdio，namespace 必填，不暴露删除）
- 多智能体共用同一数据库文件，namespace 分账隔离（非权限锁）

## 快速开始
```bash
git clone https://github.com/scgkin/agent-memory-kit
cd agent-memory-kit
python3 examples/demo.py
python3 -m unittest discover -s tests
PYTHONPATH=src python3 -m agent_memory.cli --db mem.db search "alpha deploy"
```
可选语义层：`pip install -e ".[semantic]"`（克隆后本地安装，未发布 PyPI）。

智能体自动安装部署见 [AGENTS.md](AGENTS.md)。

## 许可证
PolyForm Noncommercial 1.0.0 — **禁止商用**。版权方 scgkin。
