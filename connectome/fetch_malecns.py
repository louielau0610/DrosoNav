"""从 Janelia neuPrint 拉取 male-cns:v1.0 连接组子图（匿名 Cypher 查询，无需令牌）。

取两条真实通路：
  1. 中央复合体转向通路：EPG（朝向罗盘）→ PFL3 → DNa02（转向下行神经元）
  2. 视觉膨胀逃逸通路：LPLC2 / LC4 → DNp01（巨纤维）

输出 connectome/malecns_subgraph.json：神经元表（bodyId、type、instance、somaSide、
预测递质）与连接表（突触权重）。递质用于给连接定符号：ACh 兴奋，GABA / Glu 抑制。
数据许可 CC-BY，来源 Janelia FlyEM male-cns:v1.0。
"""
import json
import pathlib
import sys
import urllib.request

URL = "https://neuprint-cns.janelia.org/api/custom/custom"
DATASET = "male-cns:v1.0"
OUT = pathlib.Path(__file__).parent / "malecns_subgraph.json"

# 通路涉及的细胞类型。CX 部分是朝向与转向，LC/LPLC 是小目标与膨胀检测，DN 是下行输出。
TYPES = [
    # 罗盘与转向
    "EPG", "PEN_a(PEN1)", "PEN_b(PEN2)", "PEG", "Delta7", "ER4d", "ER4m",
    "PFL1", "PFL2", "PFL3", "PFNd", "PFNv",
    # 视觉投射（膨胀 / 小目标）
    "LPLC1", "LPLC2", "LC4", "LC6", "LC16",
    # 下行
    "DNa01", "DNa02", "DNp01", "DNp02", "DNp03", "DNp04", "DNp06", "DNp09", "DNp11",
    # 后退行走：LC4 → PVLP141 → MDN 是连接组里查到的真实两跳通路，
    # LC4→PVLP141 有 1539 个突触，PVLP141→MDN 有 204 个突触。MDN（moonwalker 下行神经元）驱动果蝇倒退。
    "PVLP141", "MDN",
    # 向量记忆层：PFN 把「朝向 × 速度」写进扇形体，hDelta 做向量积分，
    # 再经 hDelta → PFL3 与朝向比较。连接组里 PFNd → hDeltaB 有 20165 个突触，
    # hDeltaA / hDeltaI / hDeltaM → PFL3 分别有 3881 / 3468 / 2428 个突触。
    "hDeltaA", "hDeltaB", "hDeltaI", "hDeltaM", "hDeltaC", "hDeltaJ",
]


def cypher(q):
    body = json.dumps({"cypher": q, "dataset": DATASET}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def main():
    tl = json.dumps(TYPES)

    print("查询神经元 …")
    nres = cypher(
        f"MATCH (n:Neuron) WHERE n.type IN {tl} "
        "RETURN n.bodyId, n.type, n.instance, n.somaSide, n.class, n.predictedNt, "
        "n.consensusNt, n.celltypePredictedNt, n.synweight, n.post, n.pre"
    )
    neurons = [
        dict(zip(["bodyId", "type", "instance", "somaSide", "class",
                  "predictedNt", "consensusNt", "celltypeNt", "synweight",
                  "post", "pre"], row))
        for row in nres["data"]
    ]
    print(f"  {len(neurons)} 个神经元，{len({n['type'] for n in neurons})} 种类型")

    print("查询连接 …")
    cres = cypher(
        f"MATCH (a:Neuron)-[w:ConnectsTo]->(b:Neuron) "
        f"WHERE a.type IN {tl} AND b.type IN {tl} "
        "RETURN a.bodyId, b.bodyId, w.weight"
    )
    conns = [dict(zip(["pre", "post", "weight"], row)) for row in cres["data"]]
    print(f"  {len(conns)} 条连接，总突触数 {sum(c['weight'] for c in conns):,}")

    OUT.write_text(json.dumps(
        {"dataset": DATASET, "source": "Janelia FlyEM neuPrint, CC-BY",
         "types": TYPES, "neurons": neurons, "connections": conns},
        ensure_ascii=False))
    print(f"写入 {OUT}（{OUT.stat().st_size/1e6:.1f} MB）")


if __name__ == "__main__":
    sys.exit(main())


def fetch_centroids(types=("LPLC2", "LC4", "LC6", "LC16", "LPLC1"),
                    out=None):
    """取视觉投射神经元的突触质心，作为视网膜拓扑位置的代理。

    视小叶（lobula）与视小叶板（lobula plate）中树突的位置在解剖上是视网膜拓扑的，
    所以同类型神经元的质心坐标可以按方位与仰角排序，用来把激光雷达的方位角映射到
    具体神经元上。这是近似：真正的感受野中心需要逐神经元的形态学分析。
    """
    out = out or (pathlib.Path(__file__).parent / "malecns_centroids.json")
    res = {}
    for t in types:
        r = cypher(
            "MATCH (n:Neuron)-[:Contains]->(:SynapseSet)-[:Contains]->(s:Synapse) "
            f"WHERE n.type='{t}' "
            "RETURN n.bodyId, n.somaSide, count(s), avg(s.location.x), "
            "avg(s.location.y), avg(s.location.z)"
        )
        res[t] = [dict(zip(["bodyId", "somaSide", "nsyn", "x", "y", "z"], row))
                  for row in r["data"]]
        print(f"  {t}: {len(res[t])} 个质心")
    out.write_text(json.dumps(res))
    print(f"写入 {out}")
