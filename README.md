# Moku MCP · moku-knowledge

通过 MCP 查询本地 Moku 资料，返回官方链接、型号范围和行号。公开示例包含 Moku:Go、Lab、Pro、Delta 四份 Liquid Instruments 硬件产品页和预建索引。快照日期见 [来源清单](sources/manifests/hardware.jsonl)。

## 启动

使用 Python 3.11+，在项目根目录激活虚拟环境后运行以下命令。

~~~sh
python -m pip install -r requirements-mcp.txt
python tools/kb.py validate
python tools/mcp_server.py --transport stdio
~~~

客户端可将工作目录设为仓库根目录，使用虚拟环境中的 Python 解释器启动。

~~~json
{"mcpServers":{"moku-knowledge":{"command":"python","args":["tools/mcp_server.py","--transport","stdio"]}}}
~~~

## 查询与核验

1. 调用 get_moku_coverage 检查范围和索引状态。
2. 调用 search_moku，示例参数为 {"query":"oscilloscope","model":"Pro","top":3}。
3. 将结果中的 document_id 传给 read_moku_source 的 document 参数，按 start_line 和 max_lines 回读上下文。

完整本地库可通过 --root 指向已有的兼容目录。更新来源后运行 python tools/kb.py build 重建索引。用 python -m unittest discover -s tests 运行测试。

本项目是独立的 MCP 实现。产品页来自 Liquid Instruments，资料权利归原权利人所有。
