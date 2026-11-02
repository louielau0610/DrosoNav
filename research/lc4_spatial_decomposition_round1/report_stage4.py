"""Validate saved static outputs and write stage 4; no fitting or RNG."""
import argparse
import importlib.metadata
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TARGETS = ["DNp02", "DNp11", "normalized_difference"]


def markdown(frame, decimals=4):
    """Dependency-free table renderer for saved results."""
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "NA" if not np.isfinite(value) else f"{value:.{decimals}f}"
        return str(value)
    rows = ["| " + " | ".join(map(str, frame.columns)) + " |",
            "| " + " | ".join(["---"]*len(frame.columns)) + " |"]
    rows.extend("| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def validate(batch):
    """Check actual delivery completeness and numeric identities once."""
    stage3 = batch / "stage3"
    status = json.loads((stage3 / "execution_status.json").read_text(encoding="utf-8"))
    assert status["stage3"] == "PASS"
    config = json.loads((batch / "stage2/config.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(stage3 / "all_metrics.csv")
    folds = pd.read_csv(stage3 / "fold_metrics.csv")
    observed = pd.read_csv(stage3 / "observed_predictions.csv")
    assert len(metrics) == 28944 and len(folds) == 108540 and len(observed) == 7938
    assert len(pd.read_csv(stage3 / "fit_records.csv")) == 186
    assert len(pd.read_csv(stage3 / "permutation_tests.csv")) == 42
    numeric = ["r2","mae","rmse","residual_energy_ratio","trend_explained_fraction",
               "residual_moran_I","residual_q_spearman"]
    assert np.isfinite(metrics[numeric].to_numpy()).all()
    assert np.isfinite(folds[["r2","mae","rmse","residual_energy_ratio"]].to_numpy()).all()
    np.testing.assert_allclose(metrics.r2 + metrics.residual_energy_ratio, 1, atol=1e-12)
    np.testing.assert_allclose(metrics.r2, metrics.trend_explained_fraction, atol=1e-12)
    records = []
    for side in config["sides"]:
        source = dict(np.load(ROOT / config["data_source"] / f"prepared_{side}.npz",allow_pickle=False))
        data = dict(np.load(batch / f"data/prepared_{side}.npz",allow_pickle=False))
        assert set(source) == set(data)
        for key in source:
            np.testing.assert_array_equal(source[key],data[key])
        fixed = dict(np.load(batch / f"stage2/design/design_{side}.npz",allow_pickle=False))
        pred = dict(np.load(stage3 / f"predictions_{side}.npz",allow_pickle=False))
        n = {"L":71,"R":55}[side]
        assert pred["full"].shape == (3,n,3,201)
        assert pred["random_oof"].shape == (3,5,n,3,201)
        assert pred["spatial_oof"].shape == (3,n,3,201)
        raw = data["raw_weights"]
        expected = np.column_stack([raw,raw[:,1]/raw[:,1].sum()-raw[:,0]/raw[:,0].sum()])
        np.testing.assert_array_equal(pred["response_cases"][:,:,0],expected)
        for name,start in [("global_permutations",1),("within_bin_permutations",101)]:
            np.testing.assert_array_equal(pred["response_cases"][:,:,start:start+100],
                                          expected[fixed[name]].transpose(1,2,0))
        for key in ["full","random_oof","spatial_oof"]:
            assert np.isfinite(pred[key]).all()
        trend = pred["full"][2,:,:,0]
        np.testing.assert_allclose(trend+(expected-trend),expected,atol=1e-12)
        records.append(dict(visual_side=side,cells=n,input_arrays_exact=True,
                            all_200_null_responses_exact=True,M3_identity=True))
    return dict(stage4_validation="PASS",checks="complete outputs, unchanged arrays, fixed null responses, finite metrics/predictions, R2/rho, M3 identity",
                sides=records,no_refit=True,no_new_random_draws=True)


def figures(batch, out):
    """Plot only saved observations/predictions and fixed null distributions."""
    summary = pd.read_csv(batch / "stage3/summary_metrics.csv")
    metrics = pd.read_csv(batch / "stage3/all_metrics.csv")
    colors = {"M0":"#777777","M1":"#1f77b4","M2":"#d95f02"}
    for name in ["weights","residuals","cv_r2","residual_nulls"]:
        fig,axes = plt.subplots(2,3,figsize=(13,7.2),constrained_layout=True)
        for row,side in enumerate(["L","R"]):
            data = dict(np.load(batch / f"stage3/predictions_{side}.npz",allow_pickle=False))
            q,y = data["q"],data["response_cases"][:,:,0]
            order = np.argsort(q)
            for col,target in enumerate(TARGETS):
                ax = axes[row,col]
                scale = 1000 if col == 2 else 1
                ax.set_title(f"{side}: {target}")
                if name == "weights":
                    ax.scatter(q,y[:,col]*scale,s=18,color="#333333",alpha=.7,label="observed")
                    for j,model in enumerate(["M0","M1","M2"]):
                        ax.plot(q[order],data["full"][j,order,col,0]*scale,color=colors[model],label=model)
                    ax.set(xlabel="q (anatomical grid)",ylabel="difference x 1000" if col==2 else "synapse count")
                elif name == "residuals":
                    full = y[:,col]-data["full"][2,:,col,0]
                    oof = y[:,col]-data["random_oof"][2,:,:,col,0].mean(axis=0)
                    ax.axhline(0,color="#777777",linewidth=.8)
                    ax.scatter(q,full*scale,s=22,label="full M2 residual")
                    ax.scatter(q,oof*scale,s=28,marker="x",label="mean OOF residual")
                    ax.set(xlabel="q (anatomical grid)",ylabel="residual x 1000" if col==2 else "residual synapse count")
                elif name == "cv_r2":
                    group = summary[(summary.visual_side==side)&(summary.target==target)].set_index(["model","scheme"])
                    for scheme,offset,label in [("full",-.23,"full"),("random",0,"random OOF mean"),("spatial",.23,"spatial OOF")]:
                        ax.bar(np.arange(3)+offset,[group.loc[(m,scheme),"r2"] for m in ["M0","M1","M2"]],width=.23,label=label)
                    ax.axhline(0,color="#777777",linewidth=.8)
                    ax.set_xticks(range(3),["M0","M1","M2"])
                    ax.set(ylim=(-.55,.85),ylabel="R2 (pooled cells)")
                else:
                    group = metrics[(metrics.visual_side==side)&(metrics.target==target)&(metrics.model=="M2")&(metrics.scheme=="full")]
                    for null_type,color in [("global","#8da0cb"),("within_bin","#66c2a5")]:
                        ax.hist(group[group.case_type==null_type].residual_moran_I,bins=16,alpha=.65,label=f"{null_type} (100)",color=color)
                    value = float(group[group.case_type=="observed"].residual_moran_I.iloc[0])
                    ax.axvline(value,color="#d95f02",linewidth=2,label=f"observed {value:.3f}")
                    ax.set(xlabel="M2 full residual Moran I",ylabel="fixed null count")
                if row==0 and col==0:
                    ax.legend(fontsize=8)
        fig.savefig(out / f"{name}.png",dpi=160)
        plt.close(fig)


def report(batch):
    """Write stage 4 and its provenance after saved-output validation."""
    validation = validate(batch)
    out = batch / "stage4"; out.mkdir(exist_ok=False)
    plots = out / "figures"; plots.mkdir()
    tables = out / "tables"; tables.mkdir()
    summary = pd.read_csv(batch / "stage3/summary_metrics.csv")
    tests = pd.read_csv(batch / "stage3/permutation_tests.csv")
    stability = pd.read_csv(batch / "stage3/residual_stability.csv")
    metrics = pd.read_csv(batch / "stage3/all_metrics.csv")
    fits = pd.read_csv(batch / "stage3/fit_records.csv")
    observations = pd.read_csv(batch / "stage3/observed_predictions.csv")
    validation["matplotlib"] = importlib.metadata.version("matplotlib")
    (out / "validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    s = summary.set_index(["visual_side","target","model","scheme"])
    comparison = []
    for side in ["L","R"]:
        for target in TARGETS:
            entry = dict(side=side,target=target)
            for model in ["M1","M2"]:
                for scheme in ["full","random","spatial"]:
                    entry[f"{model}_{scheme}_R2"] = s.loc[(side,target,model,scheme),"r2"]
            entry["M2_minus_M1_full"] = entry["M2_full_R2"]-entry["M1_full_R2"]
            entry["M2_minus_M1_random"] = entry["M2_random_R2"]-entry["M1_random_R2"]
            entry["M2_full_rho"] = s.loc[(side,target,"M2","full"),"residual_energy_ratio"]
            comparison.append(entry)
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(tables / "trend_comparison.csv",index=False)
    error_rows = []
    for (side,target,model),group in summary.groupby(["visual_side","target","model"],sort=False):
        record = dict(side=side,target=target,model=model)
        for scheme in ["full","random","spatial"]:
            row = group[group.scheme==scheme].iloc[0]
            for metric in ["r2","mae","rmse","residual_energy_ratio"]:
                record[f"{scheme}_{metric}"] = row[metric]
        error_rows.append(record)
    errors = pd.DataFrame(error_rows)
    errors.to_csv(tables / "model_performance.csv",index=False)
    (tables / "model_performance.md").write_text(
        "# 全部模型指标\n\nMAE/RMSE：DN目标单位为突触数，normalized_difference无量纲。random为五次完整OOF指标均值；full为样本内。ρ与R²互补，不是第二项独立证据。\n\n"+
        markdown(errors,6)+"\n",encoding="utf-8")
    null_rows = []
    for (side,target,model,scheme),group in metrics[metrics.scheme.isin(["full","random","spatial"])].groupby(["visual_side","target","model","scheme"]):
        case_metrics = group.groupby(["case_type","permutation_id"],sort=False).r2.mean()
        observed = float(case_metrics.loc[("observed",-1)])
        for null_type in ["global","within_bin"]:
            null = case_metrics.loc[null_type].to_numpy()
            null_rows.append(dict(visual_side=side,target=target,model=model,scheme=scheme,null_type=null_type,
                                  observed_r2=observed,null_mean=float(null.mean()),
                                  null_p025=float(np.quantile(null,.025)),null_p975=float(np.quantile(null,.975))))
    pd.DataFrame(null_rows).to_csv(tables / "null_performance.csv",index=False)
    residual = tests[tests.family=="primary_residual"].merge(stability,on=["visual_side","target"],validate="one_to_one")
    residual.to_csv(tables / "residual_evidence.csv",index=False)
    decomposition = []
    for side in ["L","R"]:
        data = dict(np.load(batch / f"data/prepared_{side}.npz",allow_pickle=False))
        pred = dict(np.load(batch / f"stage3/predictions_{side}.npz",allow_pickle=False))
        truth = pred["response_cases"][:,:,0]
        frame = pd.DataFrame(dict(body_id=data["body_ids"],visual_side=side,q=data["cell_q"]))
        for j,target in enumerate(TARGETS):
            frame[target] = truth[:,j]
            frame[target+"_M2_trend"] = pred["full"][2,:,j,0]
            frame[target+"_M2_residual"] = truth[:,j]-pred["full"][2,:,j,0]
        decomposition.append(frame)
    pd.concat(decomposition,ignore_index=True).to_csv(out / "decomposition.csv",index=False)
    figures(batch,plots)
    full_table = comparison[["side","target","M1_full_R2","M2_full_R2","M2_minus_M1_full","M2_full_rho"]]
    cv_table = comparison[["side","target","M1_random_R2","M2_random_R2","M2_minus_M1_random","M1_spatial_R2","M2_spatial_R2"]]
    residual_table = residual[["visual_side","target","observed","p_upper","p_bh",
                               "random_residual_I_min","random_residual_I_max","pairwise_residual_spearman_median"]]
    negative = observations[(observations.target.isin(["DNp02","DNp11"]))&(observations.prediction<0)].copy()
    negative.to_csv(tables / "negative_count_predictions.csv",index=False)
    fits[(fits.model=="M2")&(fits.scheme=="spatial")].to_csv(tables / "spatial_training_ranges.csv",index=False)
    folds = pd.read_csv(batch / "stage3/fold_metrics.csv")
    folds[(folds.case_type=="observed")&(folds.scheme=="spatial")].to_csv(tables / "observed_spatial_fold_metrics.csv",index=False)
    negative.groupby(["visual_side","model","scheme","repeat","target"]).agg(
        negative_predictions=("prediction","size"),minimum_prediction=("prediction","min")
    ).reset_index().to_csv(tables / "negative_prediction_summary.csv",index=False)
    decision = dict(level1="supported within this specimen: strong low-dimensional spatial organization",
                    level2="no positive q-local residual clustering detected beyond the frozen four-parameter M2",
                    level3="not tested; no transferable collision or control claim",
                    decision="A priority, with C warning for smooth spatial extrapolation; B criteria not met",
                    not_evidence_of_absence=True,stage4="PASS")
    (out / "decision.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
    text = f"""# LC4 空间权重分解第一轮：正式报告

日期：2026-10-28。状态：阶段0–4完成，交付验证PASS。数据集MaleCNS v1.0，单个标本，126个LC4（L=71、R=55）。只检验真实连接权重的空间组织与剩余结构。

简单空间梯度解释相当部分权重变化；没有检出超出预定低复杂度趋势的正q局部残差聚集。总体优先情形A，对平滑模型空间外推保留情形C警示；未满足情形B。未显著不能证明没有其他残差结构，也不能推断功能有效或无效。

## 分阶段执行与验证

| 阶段 | 做了什么 | 验证结果 | 遗留问题与进入条件 |
| --- | --- | --- | --- |
| 0 | 定位原报告、方案、代码、冻结配置和原始来源 | PASS，来源清单完整 | 无阻断缺失；实际依赖与根声明不同，沿用正式环境 |
| 1 | 验证身份、核、q、零边、权重和六个Spearman | PASS，相关与旧报告四位小数一致 | 外围观看向量和上游类型未知保留；可以冻结分解 |
| 2 | 拟合前保存配置、实际折、邻接和全部置换；合成数值检查 | PASS，所有训练设计满秩，当时真实拟合0次 | 用户后续“继续推进直到4项都完成”授权连续执行，取代逐次确认；科学范围不变 |
| 3 | 一次执行全部模型、CV和每侧两类各100置换 | PASS，完整OOF、不交叠、有限性、OLS和M3恒等式通过 | 不利结果及负外推保留，不调参；可以生成报告 |
| 4 | 读取保存结果，完成交付检查、表图和下一轮接口 | PASS，无新拟合或抽样 | 本轮结束；功能研究须独立方案与授权 |

阶段0–1的[原审计报告](../../lc4_spatial_decomposition_round1_20261028_01/stage01_audit_report.md)、
[变量与来源](../../lc4_spatial_decomposition_round1_20261028_01/variables_and_sources.md)及170文件来源记录保持原样，里面的等待状态是当时的历史记录。

## 数据来源与完整性

复用 `results/spatial_visuomotor_20261028_02/b_01/frozen_A/prepared_{{L,R}}.npz`，本轮精确副本见[数据目录](../data/)。交付检查逐数组确认来源与副本一致；没有改变bodyId、侧别、细胞集合、坐标、核或权重。来源版次、文件名、日期和大小见本批 `source_inventory.json`，完整原始清单链接到前期审计，均无摘要校验值。

真实输入核L为71×867、R为55×875，来自277,290个原生LO输入位点，逐细胞行归一化。`q_i=Σ_c K_ic q_c`，柱坐标沿用 `h=hex2−hex1−1`，h<0时q=h/16，否则q=h/18。Eyemap Archive MaleCNS独立资料定义方向与中央格点子午线，双侧不翻转符号；q是无量纲解剖格点，不是视觉角度。

外围缺观看向量：L26柱/3,099位点，R38柱/3,617位点；沿用已知格点q，不补造向量。`tagged_without_author_partner`仍未知，不等于已知未标柱输入0。公共原生输入不等价于作者仅保留上游Neuron的筛选集合；旧元数据更正不改变K/q/权重。

权重是LC4→同侧DNp02/DNp11突触计数，目标bodyId为L 10197/10259、R 10117/10106，列总量L 2279/2022、R 1930/1644，历史缺边零数L 0/2、R 1/2。全部126个细胞保留，不取交集、不为未知类型填零。

历史差 `d_i=w11_i/Σ_side w11−w02_i/Σ_side w02` 沿用不变。其CV条件于已知整侧总量，不声称预测未知标本或未知整侧计数。DN名称保留，不称左右转向单元。

## 冻结方法与评价边界

见[config.json](../stage2/config.json)及[protocol.md](../stage2/protocol.md)。这是本批观察数据分析前冻结，不是声称外部注册。

六个侧别×目标分开。M0为常数；M1为截距加q；M2为含截距共4参数的自然三次回归样条，结点是训练q的0、1/3、2/3、1分位数，范围外线性延长。系数和结点只用训练折，无超参数搜索、负值裁剪、正值约束或预测后归一化。M3=y=f_M2+r是全样本分解，恒等重构不计预测成绩。

普通CV为种子28601的5次五折；空间CV为q排序连续五块。完整OOF指标采用该侧全细胞TSS，普通CV取五次完整OOF指标均值，不先平均预测。各折R²另以该折均值定义TSS，因此可明显为负，不能与全侧池化R²混淆。

每侧100张全局整行置换（种子28701）及100张五个空间分箱内置换（种子28801），两权重和d共同移动，全部重拟合相同流程。置换保留列分布及两目标关系；箱内版保留粗分布，不保留精确细趋势，也不是严格拓扑重连。

残差用预定q上4近邻二元对称图的Moran’s I及与q的Spearman。全局梯度诊断为M1普通CV R²对全局置换；主要残差检验为M2样本内残差I对箱内置换；两个家族分别BH校正六项。上尾p=(1+超出数)/101，只检验正局部聚集，不事后改成双尾或负聚集检验。OOF残差为诊断，不提升为新主要终点。

`ρ=Σr²/Σ(y−mean(y))²`，样本内和OOF分开；1−ρ=R²是同一量，不是独立佐证。残差非零不是结构检验；OOF残差包含预测误差，不等于生物噪声。

旧BIO、MOMENT、SMOOTH是刺激活动方向读出，MOMENT是活动空间矩；本轮权重回归不称旧MOMENT，不重跑旧B留出。

## 样本内趋势与剩余能量

{markdown(full_table)}

M1解释DNp02方差L57.14%、R71.51%，DNp11为L50.94%、R61.74%，d为L61.92%、R74.80%。M2额外解释的绝对R²为L 0.0081/0.0718/0.0488、R 0.0113/0.0314/0.0086（顺序02/11/d）。

M2样本内仍剩24.34%–42.05%能量，并未解释全部权重。这可包括一维q外的空间因素、核形状、计数或技术变化及其他连接组织，本轮没有将它们区分开。

![真实权重与保存的全样本趋势](figures/weights.png)

## 样本外结果与误差

{markdown(cv_table)}

M1普通CV R²为0.4763–0.7262，六项对全局置换均p=BH调整p=0.0099（100置换最小分辨率），支持当前标本内空间对应，不是动物层面推断。

M2普通CV增益：L DNp11 +0.0615、d +0.0373，L DNp02 −0.0176；右侧三个目标均下降（−0.0149/−0.0111/−0.0166）。非线性没有双侧统一收益。M0普通CV均负，基线与不利结果均保留。

全部模型样本内/普通CV/空间CV的R²、MAE、RMSE和ρ见[完整误差表](tables/model_performance.md)及[CSV](tables/model_performance.csv)。每次重复与每折在 `stage3/all_metrics.csv`、`fold_metrics.csv`。DN误差单位为突触数，d无量纲，不能直接比较其数值大小。

空间池化CV仍正，但缺块比随机缺细胞更苛刻：M2 R DNp02为0.5627，低于M1 0.6830；R DNp11为0.3932，低于M1 0.5095；L DNp02亦下降。两端测试块全部在训练q范围外：L15+14=29细胞，R11+11=22细胞；中间块无范围外点，见[训练范围](tables/spatial_training_ranges.csv)。

R DNp11最低q折训练范围[−0.3414,0.8850]，测试范围[−0.8463,−0.3618]；11细胞中8个负计数预测，最小−23.2065。该折R²=−5.2397，最高q折R²=−1.0647（各折自身TSS）。这是无正约束样条外推的限制，未截断修正或改方案。d的负值则是定义允许的正常取值。

线性M1亦有DNp11负计数预测：全样本L5/R3个，空间OOF为L11/R7个，普通OOF各重复也有。完整清单和各重复数量见[tables/negative_count_predictions.csv](tables/negative_count_predictions.csv)与[汇总](tables/negative_prediction_summary.csv)。因此M1更简约并不使其成为可直接部署的非负连接模型。

![各模型样本内与两类OOF R²](figures/cv_r2.png)

全模型/两类零模型的R²分布摘要见[null_performance.csv](tables/null_performance.csv)，每类100个值均在原始指标表，未仅保留有利对照。

## 残差结构、置换与稳定性

{markdown(residual_table)}

六项主要残差BH调整p均为0.9208，未支持正q局部聚集。M2样本内I均负（−0.1374至−0.0185），五次随机OOF的残差I亦均负；未把负值改作事后显著性发现。平均OOF残差对箱内置换上尾p为0.4554–0.9010，仅作诊断。

随机划分间残差图两两Spearman中位数高（0.9709–0.9839），但共享真实y及相近趋势，不能将此当作非随机空间结构或独立重复。全样本残差与q的Spearman绝对值≤0.0757；OLS线性正交本身不证明没有高维结构。

空间OOF部分残差I正，例如R DNp02=0.3599、DNp11=0.2158，相应箱内置换诊断p=0.5347、0.1584。外推误差可形成空间残差，不能直接解释为真实局部组织。

![全样本与平均OOF的M2残差](figures/residuals.png)

![预设零模型的M2残差I分布](figures/residual_nulls.png)

## 科学回答与下一轮决策

1. 一阶梯度解释DNp02约57%/72%、DNp11约51%/62%样本内变化（L/R），普通CV仍保留约55%/70%、48%/58%。第一层空间组织获支持。
2. 样条样本内多解释0.8–7.2个百分点，普通CV仅左侧DNp11及d有增益，不能宣称普遍非线性机制。
3. 两类池化CV均正，但不等于跨动物泛化，空间边缘外推明显脆弱。
4. 去M2趋势后仍有24%–42%能量，但预定q邻域正聚集未检出。第二层“超出简单趋势的稳定非随机局部结构”未获本轮支持。
5. 所有主要残差比较均不显著；完整保留全部置换。100置换、单标本与一维图限制检验范围，不能证明残差结构不存在。
6. 双侧均支持梯度、均无主要残差证据，但非线性收益和外推问题不完全一致，不能把126细胞当126只动物。
7. 总体情形A：优先低维空间组织，不强调逐细胞真实残差不可替代性；附情形C：样条缺块外推特别是R DNp11需谨慎。情形B的双侧主要证据条件未满足。不能据本轮扩展闭环或声称发现可迁移避障原则。

下一轮如另行开展，应检验低维趋势是否已足够，并允许BIO-FULL无额外收益。真实残差只保留为完整对照，不能称已有效机制。见[下一轮接口](next_round_interface.md)，只提出空间矩匹配的动态碰撞反事实测试，没有生成碰撞标签、场景、训练编码器或启动机器人。

首批H1/H2限定支持、H3未获支持保持不变。本轮M0–M3不是替代旧H3的检验，未改旧B成绩。

## 可复现性与输出

执行时源码副本在 `stage3/code/`、`stage4/code/`；实际折、q图和400张置换在 `stage2/design/`。版本见 `stage3/versions.json` 与 `stage4/validation.json`：Python 3.12.3、NumPy 2.4.6、SciPy 1.17.1、Pandas 3.0.3、Matplotlib 3.10.9；不需要scikit-learn，不改根依赖。

阶段3执行112,158个单响应等价拟合，真实响应558个，其余为固定零模型。这只是运算量，不是独立样本。保存28,944行指标、108,540行折指标、7,938行真实逐细胞预测及400张对应映射。`stage3_execution.log`、`stage4_execution.log`保留实际运行输出。

[decomposition.csv](decomposition.csv)保存126行原观测、M2趋势与残差，不给M3恒等式列预测优胜。全部文件、日期和大小见本批 `delivery_files.json`；来源见 `source_inventory.json`。项目无Git工作树，以明确文件名、日期、大小及执行时源码副本记录版本，不写摘要校验值。

见[复现命令](reproduce.md)。必须用新批次目录，不覆盖本批或历史结果。阶段4只读取已存结果，无再拟合、追加置换或独立复核轮次。

报告生成首次尝试因将M2的8个负预测数量误用于包含M1的全表检查而中止；失败代码、部分表图与日志保留在本批 §stage4_report_attempt01/§ 和同名日志。已修正汇总检查并完整保留M1负值；真实模型、划分、指标和置换没有修改或重跑。这是报告实现问题，不是数据矛盾或冻结分析方案变更。

## 对原四项盘点问题的最终回答

1. 已具备并使用完成本轮分析所需的全部真实逐细胞权重、核、身份和独立格点坐标。
2. 坐标、细胞身份、权重及归一化均与首批一致，没有改变研究对象或符号。
3. 未发现阻断性数据不一致。外围观看向量、上游类型未知、单标本、缓存零边及整侧归一化条件仍限制解释；负外推是模型问题，不通过改数据掩盖。
4. 阶段2–4已按最新连续推进授权完成，本轮无待确认事项；下一轮功能研究须独立方案与授权。
"""
    (out / "report.md").write_text(text.replace("`",chr(96)),encoding="utf-8")
    (out / "next_round_interface.md").write_text("""# 下一轮接口：仅定义，不执行

本轮优先低维空间组织，真实残差未满足双侧正局部聚集证据条件。以下是待独立冻结的功能研究接口，不是已验证能力或执行授权。

## 静态输入契约

- data/prepared_L.npz、prepared_R.npz保留body_ids、kernel、column_q、cell_q、hex1/hex2和raw_weights，身份和轴顺序不变。
- stage4/decomposition.csv含每侧每bodyId的q、三目标观测、M2趋势与残差。DN列单位为突触数，d无量纲，不能当第三类突触计数。
- 趋势+残差重构原观测。M2是描述拟合，未定义动态增益或控制器。负残差不能直接当兴奋性边；后续若需正约束，应在新方案预定，不重拟合本轮。
- BIO列归一化保留原始两DN总量。对照的归一化、负值处置、空间矩匹配和需要保留哪些核矩，均需未来先冻结，不由碰撞测试成绩选择。

## 待验证问题与新数据

未来空间矩匹配动态碰撞反事实测试需独立物理运动和几何碰撞标签，比较BIO-FULL、简单空间模型和有/无真实残差的任务信息。标签不得由q、DN权重、读出符号或本轮预测生成。

未来需scene_id、成组反事实/镜像关系、带时间单位的序列、独立物理轨迹与碰撞标签、输入投影、固定权重版本、训练/验证/测试场景归属。同场景时间帧及相关反事实必须整组划分，防止时间或配对泄漏。这里没有生成任何此类数据或划分。

待验证假设：低维趋势是否足以解释任务信息；空间矩及读取预算匹配后，真实残差是否增加独立留出碰撞信息。容许残差无益或有害。当前未显著不证明未来无效，高残差图重复稳定性也不是功能有效证据。

未来模型、样本量、误差/信息指标、校准和停止条件须另行冻结。旧B留出保留，不调参；未来任务研究亦不自动授权机器人、硬件或闭环。
""",encoding="utf-8")
    (out / "reproduce.md").write_text("""# 在新目录复现

从项目根运行。不重跑旧B，不联网。NEW_BATCH替换为未存在的新批次名；先创建其stage2目录，原样复制本批stage2/config.json和protocol.md，不改变模型、种子或评价定义。

```powershell
py -3 -B research/lc4_spatial_decomposition_round1/freeze_stage2.py --batch results/NEW_BATCH
py -3 -B research/lc4_spatial_decomposition_round1/check_decomposition.py --batch results/NEW_BATCH
py -3 -B research/lc4_spatial_decomposition_round1/run_decomposition.py --batch results/NEW_BATCH
py -3 -B research/lc4_spatial_decomposition_round1/report_stage4.py --batch results/NEW_BATCH
```

精确执行版本为本批stage3/code的四个文件与stage4/code/report_stage4.py，将其置于同一研究源码目录；当前源码与执行版本一致。已有结果目录拒绝覆盖。

数值版本见stage3/versions.json，绘图版本见stage4/validation.json。实际折、分箱、邻接及全部400张映射均已保存，不只依赖文字种子。这是复现说明，本次没有另行重复运行。
""".replace("`",chr(96)),encoding="utf-8")
    code = out / "code"; code.mkdir()
    shutil.copy2(HERE / "report_stage4.py",code / "report_stage4.py")
    sources = [
        ROOT / "results/lc4_spatial_decomposition_round1_20261028_01/source_inventory.json",
        ROOT / "results/lc4_spatial_decomposition_round1_20261028_01/audit_status.json",
        ROOT / "results/lc4_spatial_decomposition_round1_20261028_01/spearman_consistency.csv",
        ROOT / "results/spatial_visuomotor_20261028_02/report.md",
        ROOT / "results/spatial_visuomotor_20261028_02/coordinate_definition.json",
        ROOT / "research/spatial_visuomotor_20261028/data/lc4_dn_weights.csv",
        ROOT / "results/spatial_visuomotor_20261028_02/b_01/frozen_A/prepared_L.npz",
        ROOT / "results/spatial_visuomotor_20261028_02/b_01/frozen_A/prepared_R.npz",
        batch / "stage2/config.json",batch / "stage2/protocol.md",
        *sorted((batch / "stage3/code").glob("*.py")),code / "report_stage4.py"]
    inventory = [dict(file=p.relative_to(ROOT).as_posix(),dataset="MaleCNS v1.0 or fixed-analysis source",
                      modified_utc=datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat(),
                      bytes=p.stat().st_size) for p in sources]
    (batch / "source_inventory.json").write_text(json.dumps(inventory,indent=2),encoding="utf-8")
    (batch / "completion_status.json").write_text(json.dumps(dict(date="2026-10-28",stage0="PASS",stage1="PASS",
        stage2="PASS",stage3="PASS",stage4="PASS",decision=decision["decision"],
        next_action="Stop: static round complete; future functional task requires separate protocol and authorization."),indent=2),encoding="utf-8")
    print(json.dumps(dict(stage4="PASS",report=(out / "report.md").relative_to(ROOT).as_posix(),
                         decision=decision["decision"],new_fits=0,new_random_draws=0),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=Path,required=True)
    report(parser.parse_args().batch.resolve())
